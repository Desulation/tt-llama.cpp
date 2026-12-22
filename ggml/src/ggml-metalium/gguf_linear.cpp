// SPDX-License-Identifier: MIT

#include "gguf_linear.hpp"
#include "config.hpp"
#include "gguf-collector-share.hpp"

#include "compute-policy.hpp"
#include "metalium-log.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <variant>

#include <fmt/format.h>

#include "gguf-pack.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operation.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;
namespace distributed = tt::tt_metal::distributed;

namespace {

constexpr uint32_t MAX_PARTS = 7;  // a finish adds its own partial and up to 7 others in DEST's 8 fp32 tiles
constexpr uint32_t GLU_PARTS = 3;  // GLU: own gate and up partials and 3 others' pairs in DEST's 8 fp32 tiles
constexpr uint32_t ACT_CHUNK = 16;  // decode: activation tiles per multicast
constexpr uint32_t BATCH = 4;       // one-page groups per reader unit
constexpr uint32_t LK_PARTS = 2;    // decode: parts of a page in the codebook lookup shares
constexpr uint32_t LK_TOKEN = 0x6C6B;
constexpr uint32_t ROWS_CHUNK = 32;            // rows: activation tiles per multicast, about
constexpr uint32_t ROWS_RING = 4;              // rows: activation chunks in flight, at most
constexpr uint32_t ROWS_L1 = 1200 * 1024;      // rows: L1 its circular buffers may take per core
constexpr uint32_t ROWS_SPLIT_MAX[2] = {256, 512};  // rows: K split up to this many rows (other / codebook formats)
constexpr uint32_t MAX_RUNS = 32;              // gguf_linear_reader.cpp GGUF_RD_RUNS

enum : int { IQ2_XXS = 15, IQ1_S = 16, IQ2_S = 17, IQ3_S = 18, IQ3_XXS = 19, IQ2_XS = 20, IQ1_M = 21 };

// Codebook formats: the lookup variant, the level table's entries, and the pages of a group looked up by the reader,
// TRISC2, TRISC0 and TRISC1 in LK_PARTS parts each in decode, by the reader, TRISC2 and TRISC0 in prefill (the writer
// takes the rest).
struct lookup {
    uint32_t variant, entries;
    std::array<uint32_t, 4> shares;
    std::array<uint32_t, 3> rows;
};

lookup lookup_of(int fid) {
    switch (fid) {
        case IQ2_XXS: return {1, 256, {4, 6, 0, 0}, {3, 0, 0}};
        case IQ1_S:   return {6, 2048, {4, 6, 0, 0}, {3, 0, 0}};
        case IQ2_S:   return {7, 1024, {4, 6, 0, 0}, {3, 1, 0}};
        case IQ3_S:   return {5, 512, {3, 5, 2, 1}, {3, 1, 1}};
        case IQ3_XXS: return {11, 256, {4, 6, 0, 0}, {3, 1, 0}};
        case IQ2_XS:  return {12, 512, {4, 6, 0, 0}, {3, 1, 0}};
        case IQ1_M:   return {6, 2048, {4, 6, 0, 0}, {3, 0, 0}};
        default:      return {0, 256, {3 * LK_PARTS, 0, 0, 0}, {3, 0, 0}};
    }
}

// The data movement kernels read a level table larger than 2 KB from its L1 copy (the reader's in c_12, the writer's
// in c_10) instead of copying it into local data RAM, where it would leave the stack too little room
// (gguf_iq_lookup.h lk_local_max_bytes).
bool lk_table_in_l1(const lookup & lk) { return lk.variant && 2 * lk.entries > 2048; }

uint32_t round_up(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }

// One reader and one writer kernel over the op's cores in DM_DYNAMIC_NOC mode, each core picking its NoCs by column
// parity (one dispatch range instead of one per column), for dense ops with K <= 1024: their kernels run about as long
// as the per-range dispatch of the parity pairs, so one range helps; longer K is kernel-bound and the dynamic mode's
// per-transaction counters cost, and expert stacks are mixed.
bool dyn_noc(bool experts, uint32_t k) {
    return !experts && k <= 1024;
}

// Expert stacks keep each bank's items one run in the item order, and each core of a stacked call takes the slots'
// items held nearest it, for the formats without codebook lookups. With the writer and TRISC2 serving lookups it gains
// little and can lose (iq3_xxs); TQ1_0 is mixed.
bool stack_near(int type) {
    return lookup_of(gguf_format_of(type)->id).variant == 0 && type != GGML_TYPE_TQ1_0;
}

// The formats whose dense op's one-page groups sit back to back in c_0 (its page = a group's bytes instead of the
// power-of-two L1 page), so each reader unit of BATCH groups is one DRAM read instead of BATCH; flat or mixed for the
// rest.
bool rd_wide(int type) {
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1;
}

// The decode op's staged groups (several pages) read their code pages (contiguous in the record) in one DRAM read into
// a staging ring and copy them into their pages from local L1, instead of one read a page: q6_K, TQ2_0, q4_K (with its
// native scale pages) and IQ4_XS gain; Q5_K on the experts' ops only (on 12x10 grids IQ4_XS's split-K pairs otherwise
// wait on a few slow readers); MXFP4's experts lose, the rest are flat.
bool rd_codes_default(int type, bool dense) {
    switch (type) {
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ4_XS:
            return true;
        case GGML_TYPE_Q5_K:
            return !dense;
        default:
            return false;
    }
}

bool rd_codes(const gguf_format & f, bool dense) {
    return f.G / f.cpp > 1 && (f.code_bytes % 64 || rd_codes_default(f.ggml_type, dense));
}

// The formats whose writer prepares the scale blocks: the ones the reader's preparation bounds. q4_K and q2_K gain only
// together with the decode on the pack thread, which sfpu_pack_default therefore gives them; q3_K only on the dense op.
bool prep_w_default(int type, bool dense) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q2_K || (dense && type == GGML_TYPE_Q3_K);
}

// The weight reader's units (groups when a group is several pages) of DRAM reads in flight: two for the dense op of the
// formats whose slowest readers then catch up; one for the rest and for expert stacks, which it slows.
uint32_t rd_depth_default(int type, bool dense) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return dense ? 2 : 1;
        default:
            return 1;
    }
}
// The formats whose decode runs on the pack thread (TRISC2) while the math thread runs the matmul. Not: the ones the
// reader bounds (q8_0, q2_0, mxfp4) and the codebook formats, whose lookups use TRISC2.
bool sfpu_pack_default(int type) {
    switch (type) {
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
            return false;
        default:
            return true;
    }
}

// The rows of x's row block the matmul computes: 8, 16 or 32.
uint32_t matmul_rows(uint32_t m) { return m > 16 ? 32 : m > 8 ? 16 : 8; }

uint32_t matmul_rows(const Tensor & x) { return matmul_rows(uint32_t(x.logical_shape()[-2])); }

// The decoder's L1 page: code words from row 0, the group's scale fields from byte soff. Codebook formats land the code
// page at code_off, and the lookups fill the bytes before it.
struct merged_page {
    uint32_t rows, bytes, soff, spage, nraw, nf16, code_off;
    Tile tile() const { return Tile({rows <= 16 ? rows : rows == 32 ? 16u : 32u, rows <= 16 ? 16u : 32u}); }
};

// native: the scale block as stored (no fp32 rows; GGUF_K4_RAW).
merged_page merged_page_of(const gguf_format & f, bool native = false) {
    const int fid = f.id;
    const bool lookup = lookup_of(fid).variant != 0;
    const uint32_t code_bytes = f.code_bytes, scale_bytes = f.scale_rows * 64;
    const uint32_t nraw = native ? 0 : fid == 7 || fid == 8 || fid == 9 ? 6 : fid == 10 || fid == 6 ? 8
                        : fid == 11 || fid == IQ1_M ? 3 : fid == IQ2_XS ? 4 : 0;
    const uint32_t nf16 = native ? 0 : fid == 7 || fid == 8 || fid == 10 ? 2 : fid == 9 || fid == 6 || fid == 11 || lookup ? 1 : 0;
    const uint32_t pbytes = nf16 ? ((nraw + nf16 + 3) / 4 * 4 + 8 * nf16) * 64 : 0;
    const uint32_t code_off = fid == IQ3_S || fid == IQ3_XXS ? 512 : lookup ? 256 : 0;
    const uint32_t soff = round_up(code_off + code_bytes, 256);
    uint32_t rows = 1;
    while (rows * 64 < soff + (pbytes ? pbytes : scale_bytes)) {
        rows *= 2;
    }
    TT_FATAL(rows <= 64 && (code_off || soff == code_bytes), "gguf_linear: no L1 page for format {}", fid);
    return {rows, rows * 64, soff, pbytes ? pbytes : round_up(scale_bytes, 64), nraw, nf16, code_off};
}

// The decode op's writer prepares the scale blocks (the kernels' GGUF_PREP_W): staged pages with fp16 fields to
// convert, no lookups (those use the reader <-> writer buffers).
bool prep_on_writer(const gguf_format & f, bool dense) {
    return merged_page_of(f).nf16 && f.G / f.cpp > 1 && lookup_of(f.id).variant == 0 &&
           prep_w_default(f.ggml_type, dense);
}

// Dense q6_K and q5_K: the writer prepares the scale blocks when the plan gives a core at least DENSE_PREP_W_GROUPS groups
// (the reader's preparation bounds those or starves the decode at each group's first page: q6_K 12288x4096 -22 %,
// 4096x151936 -30 %; q5_K 5120x17408 -14 %, 4096x8192 -12 % measured); fewer groups lose (q6_K 4096x1024 +9 %, q5_K
// 5120x1024 +20 %).
constexpr uint32_t DENSE_PREP_W_GROUPS = 8;
bool dense_prep_w_type(int type) {
    return type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K;
}
bool dense_prep_w(const gguf_linear_plan & p, bool dense);

// q4_K with the pack-thread decode and K4_PIPE: native scale pages, d and dmin converted on the pack thread.
bool k4_raw_of(int type, uint32_t tc) {
    return type == GGML_TYPE_Q4_K && !tc && sfpu_pack_default(type);
}

// Whether the writer prepares the scale blocks of the op over plan p.
bool writer_prep(const gguf_linear_plan & p, const gguf_format & f, bool dense, uint32_t tc = 0) {
    return (prep_on_writer(f, dense) || dense_prep_w(p, dense)) && !k4_raw_of(p.type, tc);
}

// The dense op's collector with writer preparation: tiles it takes fewer a K tile of the activation.
constexpr double COLLECTOR_KT_TILES = 0.18;

bool dense_prep_w(const gguf_linear_plan & p, bool dense) {
    if (!dense || !dense_prep_w_type(p.type) || p.cores.empty()) {
        return false;
    }
    uint64_t groups = 0;
    for (const uint32_t n : p.items) {
        groups += n;
    }
    return groups >= uint64_t(DENSE_PREP_W_GROUPS) * p.cores.size();
}

// The divisor of kt nearest `chunk` tiles, the larger on a tie: the prefill activation chunk (one ring round trip).
uint32_t act_chunk(uint32_t kt, uint32_t chunk) {
    uint32_t best = 1;
    for (uint32_t d = 1; d <= kt; d++) {
        const uint32_t e = d > chunk ? d - chunk : chunk - d, e_best = best > chunk ? best - chunk : chunk - best;
        if (kt % d == 0 && e <= e_best) {
            best = d;
        }
    }
    return best;
}

// The nt * gpu (N tile, group) items split evenly over the cores, so an N tile can be cut between up to `ways`
// neighbouring cores; per core its segments in compute order, and the item bounds. Cores: up to the items (ways > 2),
// else up to the N tiles or twice them; fewer until no N tile spans more than `ways`. Compute order: the head of the
// last N tile (from K tile 0, so it runs while the activation streams in), the whole N tiles, the tail of the first
// N tile (its partial goes to the core holding the N tile's first groups), the finish of the last N tile. A finish
// waits only for tails, which wait for nothing, so no chain of waits forms across cores.
// light(c): with c cores, the core that takes `share` of an even share of the items (UINT32_MAX: none); every core
// keeps at least one item.
std::vector<std::vector<gguf_segment>> plan_segments(uint32_t nt, uint32_t gpu, uint32_t ncores, uint32_t ways,
                                                     std::vector<uint32_t> & bounds,
                                                     const std::function<uint32_t(uint32_t)> & light = nullptr,
                                                     double share = 1.0) {
    const uint32_t w = nt * gpu;
    uint32_t c = ways > 2 ? std::min(ncores, w) : 2 * nt <= ncores && gpu >= 2 ? 2 * nt : std::min(ncores, nt);
    for (;; c--) {
        bounds.resize(c + 1);
        const uint32_t lc = light && c > 1 ? light(c) : UINT32_MAX;
        for (uint32_t i = 0; i <= c; i++) {
            bounds[i] = uint64_t(i) * w / c;
        }
        if (lc < c) {  // cumulative weights: 1 a core, `share` for the light one
            std::vector<uint32_t> weighted(c + 1);
            bool ok = true;
            for (uint32_t i = 0; i <= c; i++) {
                const double at = i <= lc ? double(i) : double(i) - 1.0 + share;
                weighted[i] = uint32_t(std::llround(at * w / (double(c) - 1.0 + share)));
                ok &= i == 0 || weighted[i] > weighted[i - 1];
            }
            if (ok && weighted[c] == w) {
                bounds = weighted;
            }
        }
        std::vector<std::vector<gguf_segment>> segs(c);
        std::map<uint32_t, uint32_t> owner, parts;
        for (uint32_t i = 0; i < c; i++) {
            const uint32_t a = bounds[i], b = bounds[i + 1];
            std::vector<gguf_segment> head, whole, tail;
            for (uint32_t n = a / gpu; n <= (b - 1) / gpu; n++) {
                const uint32_t k0 = std::max(a, n * gpu) - n * gpu, k1 = std::min(b, (n + 1) * gpu) - n * gpu;
                if (k0 == 0 && k1 == gpu) {
                    whole.push_back({n, 0, gpu, 0});
                } else if (k0 == 0) {
                    head = {{n, 0, k1, 2}, {n, 0, 0, 3}};
                    owner[n] = i;
                } else {
                    tail = {{n, k0, k1, 1, owner.at(n), parts[n]}};
                    parts[n]++;
                }
            }
            if (!head.empty()) {
                segs[i].push_back(head[0]);
            }
            segs[i].insert(segs[i].end(), whole.begin(), whole.end());
            segs[i].insert(segs[i].end(), tail.begin(), tail.end());
            if (!head.empty()) {
                segs[i].push_back(head[1]);
            }
        }
        uint32_t most = 0;
        for (const auto & [tile, count] : parts) {
            most = std::max(most, count);
        }
        if (most < ways) {
            for (auto & ss : segs) {
                for (gguf_segment & s : ss) {
                    if (s.role == 3) {
                        s.parts = parts[s.n];
                    }
                }
            }
            return segs;
        }
    }
}

// The dense op's activation collector among `cores`: the core nearest the middle of the grid whose writer runs on NoC 0
// (odd column), else core 0; second: the even-column one (NoC 1), SIZE_MAX if none.
size_t act_collector(const std::vector<CoreCoord> & cores, CoreCoord grid, bool second = false) {
    size_t at = second ? SIZE_MAX : 0;
    uint32_t best = UINT32_MAX;
    for (size_t i = 0; i < cores.size(); i++) {
        const uint32_t d = std::abs(int(cores[i].x) - int(grid.x / 2)) + std::abs(int(cores[i].y) - int(grid.y / 2));
        if (cores[i].x % 2 == (second ? 0u : 1u) && d < best) {
            at = i;
            best = d;
        }
    }
    return at;
}

// The cores as few rectangles: the dispatcher sends a kernel's binaries once per range.
CoreRangeSet core_ranges(const std::vector<CoreCoord> & cores) {
    std::map<uint32_t, std::vector<uint32_t>> by_col;
    for (const CoreCoord & c : cores) {
        by_col[c.x].push_back(c.y);
    }
    std::vector<std::array<uint32_t, 4>> rects;  // x0, x1, y0, y1
    for (auto & [x, ys] : by_col) {
        std::sort(ys.begin(), ys.end());
        for (size_t i = 0; i < ys.size();) {
            size_t j = i;
            while (j + 1 < ys.size() && ys[j + 1] == ys[j] + 1) {
                j++;
            }
            auto prev = std::find_if(rects.begin(), rects.end(), [&](const auto & r) {
                return r[1] + 1 == x && r[2] == ys[i] && r[3] == ys[j];
            });
            if (prev != rects.end()) {
                (*prev)[1] = x;
            } else {
                rects.push_back({x, x, ys[i], ys[j]});
            }
            i = j + 1;
        }
    }
    std::vector<CoreRange> ranges;
    for (const auto & r : rects) {
        ranges.emplace_back(CoreCoord(r[0], r[2]), CoreCoord(r[1], r[3]));
    }
    return CoreRangeSet(ranges);
}

CircularBufferConfig cb_config(uint8_t index, tt::DataFormat format, uint32_t page, uint32_t pages,
                               std::optional<Tile> tile = std::nullopt) {
    CircularBufferConfig config = CircularBufferConfig(page * pages, {{index, format}}).set_page_size(index, page);
    if (tile) {
        config.set_tile_dims(index, *tile);
    }
    return config;
}

// Where plan p placed each N tile's groups: per N tile (first group, bank, offset, groups), by first group.
using held_t = std::vector<std::vector<std::array<uint32_t, 4>>>;
held_t held_of(const gguf_linear_plan & p, uint32_t gbytes) {
    held_t held(p.n / 32);
    for (size_t d = 0; d < p.cores.size(); d++) {
        uint32_t at = p.offset[d];
        for (const gguf_segment & s : p.segments[d]) {
            if (s.k1 > s.k0) {
                held[s.n].push_back({s.k0, p.bank[d], at, s.k1 - s.k0});
                at += (s.k1 - s.k0) * gbytes;
            }
        }
    }
    for (auto & h : held) {
        std::sort(h.begin(), h.end());
    }
    return held;
}

// The runs (bank, offset, groups, slot) holding the pieces (N tile, first group, end group, slot), in read order.
std::vector<std::array<uint32_t, 4>> runs_of(const held_t & held, const std::vector<std::array<uint32_t, 4>> & pieces,
                                             uint32_t gbytes) {
    std::vector<std::array<uint32_t, 4>> runs;
    for (const auto & [n, k0, k1, slot] : pieces) {
        for (const auto & [g0, bank, at, groups] : held[n]) {
            const uint32_t lo = std::max(g0, k0), hi = std::min(g0 + groups, k1);
            if (lo >= hi) {
                continue;
            }
            const uint32_t from = at + (lo - g0) * gbytes;
            if (!runs.empty() && runs.back()[0] == bank && runs.back()[1] + runs.back()[2] * gbytes == from &&
                runs.back()[3] == slot) {
                runs.back()[2] += hi - lo;
            } else {
                runs.push_back({bank, from, hi - lo, slot});
            }
        }
    }
    return runs;
}

// Stacked: each core's runs of the slots' experts (the weight's own placement, `e`) for the call's plan `p`. GLU: the
// call's N tile j of a slot is the pair (gate tile j, up tile j + n / 2) and its groups the gate's, then the up's.
std::vector<std::vector<std::array<uint32_t, 4>>> stacked_runs(const gguf_linear_plan & e, const gguf_linear_plan & p,
                                                               bool glu = false) {
    const gguf_format & f = *gguf_format_of(e.type);
    const uint32_t gbytes = f.scale_rows * 64 + f.G / f.cpp * f.code_bytes;
    const uint32_t slot_tiles = e.n / 32 / (glu ? 2 : 1), gpu = e.k / 32 / f.G;
    const held_t held = held_of(e, gbytes);
    std::vector<std::vector<std::array<uint32_t, 4>>> runs;
    for (const auto & segs : p.segments) {
        std::vector<std::array<uint32_t, 4>> pieces;
        for (const gguf_segment & s : segs) {
            const uint32_t j = s.n % slot_tiles, q = s.n / slot_tiles;
            if (s.k1 <= s.k0) {
                continue;
            }
            if (!glu) {
                pieces.push_back({j, s.k0, s.k1, q});
                continue;
            }
            if (s.k0 < gpu) {
                pieces.push_back({j, s.k0, std::min(s.k1, gpu), q});
            }
            if (s.k1 > gpu) {
                pieces.push_back({j + slot_tiles, std::max(s.k0, gpu) - gpu, s.k1 - gpu, q});
            }
        }
        runs.push_back(runs_of(held, pieces, gbytes));
    }
    return runs;
}

// One token's slots side by side: the decode op's plan of a weight `slots` times as wide (slot q's N tiles after slot
// q - 1's), its records read through runs of the expert's own placement. GLU: a weight of n / 2 tiles a slot whose rows
// are the gate row and the up row back to back (twice the groups), split with at most GLU_PARTS partials a finish,
// whose gate and up partials then fit DEST together.
gguf_linear_plan stacked_plan_of(const gguf_linear_plan & e, uint32_t slots, CoreCoord grid, bool glu = false) {
    gguf_linear_plan p{e.type, slots * e.n / (glu ? 2 : 1), e.k};
    std::vector<uint32_t> bounds;
    const uint32_t gpu = e.k / 32 / gguf_format_of(e.type)->G * (glu ? 2 : 1);
    p.segments = plan_segments(p.n / 32, gpu, grid.x * grid.y, glu ? GLU_PARTS + 1 : MAX_PARTS + 1, bounds);
    for (uint32_t i = 0; i < p.segments.size(); i++) {
        p.cores.emplace_back(i % grid.x, i / grid.x);
        p.items.push_back(bounds[i + 1] - bounds[i]);
    }
    if (!stack_near(e.type) || e.adjacent.size() != e.banks) {
        return p;
    }
    // Every expert sits in the same placement, so the banks of a core's items do not depend on the call's experts.
    // Each (core, items) pair costs its bytes' distance from each bank's nearest worker; the cheapest pairs first.
    const std::vector<CoreCoord> grid_cores = p.cores;
    const auto runs = stacked_runs(e, p, glu);
    std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> pairs;  // cost, items (index), core
    for (uint32_t i = 0; i < runs.size(); i++) {
        std::vector<uint64_t> groups(e.banks, 0);
        for (const auto & r : runs[i]) {
            groups[r[0]] += r[2];
        }
        for (uint32_t c = 0; c < grid_cores.size(); c++) {
            uint64_t cost = 0;
            for (uint32_t b = 0; b < e.banks; b++) {
                cost += groups[b] * (std::abs(int(grid_cores[c].x) - int(e.adjacent[b].x)) +
                                     std::abs(int(grid_cores[c].y) - int(e.adjacent[b].y)));
            }
            pairs.emplace_back(cost, i, c);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<bool> placed(runs.size(), false), taken(grid_cores.size(), false);
    for (const auto & [cost, i, c] : pairs) {
        if (!placed[i] && !taken[c]) {
            p.cores[i] = grid_cores[c];
            placed[i] = taken[c] = true;
        }
    }
    return p;
}

// The most partials a core of the plan adds (role 3), at least one.
uint32_t plan_parts(const gguf_linear_plan & p) {
    uint32_t parts = 1;
    for (const auto & segs : p.segments) {
        for (const gguf_segment & s : segs) {
            parts = std::max(parts, s.parts);
        }
    }
    return parts;
}

// L1 bytes of the decode op's circular buffers: `blocks` activation row blocks (c_1) of act_page bytes a tile, `slabs`
// pages of other cores' partials (c_18) and `owns` of this core's (c_20); c_0, c_16, c_17, c_2, c_11, the lookups' c_8
// to c_10 and c_12, and with `per_call` groups a call the experts' c_3 to c_5.
uint64_t decode_l1_bytes(const gguf_format & f, uint32_t kt, uint32_t blocks, uint32_t slabs, uint32_t owns,
                         uint32_t per_call, uint32_t act_page = 2048) {
    const merged_page mp = merged_page_of(f);
    const lookup lk = lookup_of(f.id);
    const uint32_t P = f.G / f.cpp;
    uint64_t bytes = uint64_t(blocks) * kt * act_page + mp.bytes * 4 * P * (P == 1 ? BATCH : 1) + 2 * 2048;
    bytes += uint64_t(slabs + owns + 1) * 4096 + (per_call ? 2 * round_up(2 * per_call, 32) + 16 : 0);
    // dense q6_K / q5_K may take the writer's preparation (dense_prep_w, by plan): counted whenever it can
    const bool prep_w = prep_on_writer(f, per_call == 0) || (per_call == 0 && dense_prep_w_type(f.ggml_type));
    bytes += (P > 1 ? (prep_w ? 4 : 3) * mp.spage : 0) + (rd_codes(f, per_call == 0) ? 2 * P * f.code_bytes : 0);
    bytes += prep_w ? 2 * 4 * 16 : 0;
    if (lk.variant) {
        const bool l1_table = lk.shares[1] + lk.shares[2] + lk.shares[3] || lk_table_in_l1(lk);
        bytes += 2 * 2 * 16 + 2 * lk.entries + (l1_table ? 2 * lk.entries + 64 : 0);
    }
    return bytes;
}

// The profiler's ideal time of a GGUF op: the DRAM bytes it moves at Blackhole's peak (as the general model) and its
// matmul's mul-adds at HiFi2 over its cores (4096 a core-cycle at LoFi, as ttnn's matmul model). The general model
// would count each DRAM tensor once, whole: for an expert stack, every expert.
using perf_model_t = tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor>;

perf_model_t perf_model(const Tensor & out, const std::vector<uint64_t> & in_bytes, uint64_t mul_adds, uint32_t cores) {
    constexpr double dram_bytes_per_ns = 512.0;
    constexpr uint64_t mul_adds_per_cycle = 4096;
    perf_model_t m;
    const uint64_t out_bytes = uint64_t(out.physical_volume()) * out.element_size();
    uint64_t bytes = out_bytes;
    for (const uint64_t b : in_bytes) {
        m.inputs_bytes.push_back(int(b));
        bytes += b;
    }
    m.outputs_bytes = {int(out_bytes)};
    const uint64_t per_cycle = uint64_t(cores) * mul_adds_per_cycle;
    m.ideal_compute_cycles = int((mul_adds * perf_model_t::fidelity_multiplier(MathFidelity::HiFi2) + per_cycle - 1) /
                                 per_cycle);
    m.ideal_compute_ns = int(std::ceil(m.ideal_compute_cycles * 1000.0 / out.device()->get_clock_rate_mhz()));
    m.ideal_bandwidth_ns = int(std::ceil(double(bytes) / dram_bytes_per_ns));
    m.ideal_ns = std::max(m.ideal_compute_ns, m.ideal_bandwidth_ns);
    return m;
}

// The level table's bytes the codebook formats' writers read, one copy per compute core.
uint64_t table_bytes(const gguf_linear_plan & p, uint64_t cores) {
    const lookup lk = lookup_of(gguf_format_of(p.type)->id);
    return lk.variant ? cores * lk.entries * 2 : 0;
}

using kblk_t = gguf_rows_kblk;

// The K (tiles) from which the K-blocked form is taken over the N-pass form.
constexpr uint32_t KBLK_MIN_KT = 256;

// Row ranges the K-blocked form may take: one (ranges re-decode their N tiles; measured ~2x slower on 1-pass shapes).
constexpr uint32_t KBLK_MAX_RANGES = 1;

// Decoded-tile and matmul costs (cycles; a weight tile decoded, one 32x32x32 HiFi2 matmul at rt = 1) weigh the range
// count: more ranges decode each N tile once per range.
constexpr uint32_t KBLK_DECODE_CYCLES = 300, KBLK_MATMUL_CYCLES = 56;

// L1 of the rows op's buffers other than the activation ring, the decoded tiles and (K-blocked) the partials.
uint32_t rows_fixed_l1(const gguf_format & f, uint32_t out_tiles) {
    const uint32_t P = f.G / f.cpp, batch = P == 1 ? BATCH : 1;
    const merged_page mp = merged_page_of(f);
    const lookup lk = lookup_of(f.id);
    const bool lk_split = lk.variant != 0;
    const uint32_t lk_tc = lk_split ? lk.rows[1] : 0, lk_t0 = lk_split ? lk.rows[2] : 0;
    uint32_t l1 = mp.bytes * 4 * P * batch + 2048 * 2 * out_tiles;
    l1 += (P > 1 ? 3 * mp.spage : 0) + (f.code_bytes % 64 ? 2 * P * f.code_bytes : 0);
    l1 += (lk_split ? 2 * 2 * 16 + 2 * lk.entries : 0) + (lk_tc + lk_t0 || lk_table_in_l1(lk) ? 2 * lk.entries + 64 : 0);
    return l1;
}

// K-paired: the L1 of the partials sent to the partner (c_17) and received from it (c_18), two fp32 tiles each.
constexpr uint32_t KPAIR_L1 = 2 * 2 * 4096;

// why (K-paired only): set to the reason when no K-paired plan fits.
std::optional<kblk_t> kblk_of(const gguf_linear_plan & p, uint32_t rows, CoreCoord grid, uint32_t kpair = 0,
                              std::string * why = nullptr) {
    const gguf_format & f = *gguf_format_of(p.type);
    const uint32_t ncomp = grid.x * grid.y - 1, nt = p.n / 32, kt = p.k / 32;
    // Formats whose merged page is under 16 rows (TQ2_0, Q1_0: 8-row pages) give wrong results in this form (measured
    // 11-19, pcc 0.25; the N-pass form is right): they keep the N-pass form.
    if (rows == 0 || merged_page_of(f).rows < 16) {
        return std::nullopt;
    }
    kblk_t b{};
    // the M chunk (b.mc) and K block (b.kb) for activation chunks of `chunk` tiles over ks K tiles, `extra` more L1
    auto size = [&](uint32_t ks, uint32_t chunk, uint32_t extra) {
        const uint32_t step = std::lcm(f.G, chunk);  // a K block: whole groups and whole activation chunks
        if (ks % step != 0) {
            return false;
        }
        const uint32_t rm = (rows + b.mg - 1) / b.mg;
        const uint32_t fixed = rows_fixed_l1(f, 4) + 2 * 2048 * chunk + extra;  // at least two activation chunks
        if (fixed >= ROWS_L1) {
            return false;
        }
        const uint32_t room = ROWS_L1 - fixed;
        // partials take up to a third of the room; the rest holds a K block of decoded tiles
        for (b.mc = std::max(1u, std::min(rm, room / 3 / (b.nl * 4096))); b.mc >= 1; b.mc = b.mc / 2) {
            const uint32_t left = room - std::min(room, b.mc * b.nl * 4096);
            const uint32_t kb = left / (b.nl * 2048) / step * step;
            if (kb >= step) {
                const uint32_t blocks = (ks + kb - 1) / kb;
                b.kb = ((ks + blocks - 1) / blocks + step - 1) / step * step;
                b.chunk = chunk;
                return true;
            }
            if (b.mc == 1) {
                return false;
            }
        }
        return false;
    };
    if (kpair) {
        // two halves of whole groups; per half kpair blocks of whole columns, a sender at each block's first core
        if (grid.y % 2 || kt % 2 || kpair > grid.x) {
            if (why) {
                *why = fmt::format("K of {} tiles or the {}x{} grid does not halve", kt, grid.x, grid.y);
            }
            return std::nullopt;
        }
        const uint32_t band = grid.y / 2, cores = band * grid.x;
        b.mg = 1;
        b.kpair = kpair;
        b.ks = kt / 2;
        b.nl = (nt + cores - 1) / cores;
        // the activation chunk: a divisor of ks, the fewest M chunks, then the nearest ROWS_CHUNK, the larger on a tie
        std::optional<std::array<uint32_t, 4>> best;  // M chunks, distance, -chunk, chunk
        for (uint32_t c = 8; c <= 2 * ROWS_CHUNK; c++) {
            if (b.ks % c == 0 && size(b.ks, c, KPAIR_L1)) {
                const std::array<uint32_t, 4> key = {(rows + b.mc - 1) / b.mc,
                                                     c > ROWS_CHUNK ? c - ROWS_CHUNK : ROWS_CHUNK - c, UINT32_MAX - c, c};
                best = best ? std::min(*best, key) : key;
            }
        }
        if (!best || !size(b.ks, (*best)[3], KPAIR_L1)) {
            if (why) {  // the least L1 a chunk of whole groups needs: one M chunk of one row block, one K step a block
                uint64_t need = UINT64_MAX;
                for (uint32_t c = 8; c <= 2 * ROWS_CHUNK; c++) {
                    const uint32_t step = std::lcm(f.G, c);
                    if (b.ks % c == 0 && b.ks % step == 0) {
                        need = std::min<uint64_t>(need, rows_fixed_l1(f, 4) + 2 * 2048 * c + KPAIR_L1 +
                                                            uint64_t(b.nl) * 4096 + uint64_t(b.nl) * 2048 * step);
                    }
                }
                *why = need == UINT64_MAX
                           ? fmt::format("the K half of {} tiles has no activation chunk of whole groups", b.ks)
                           : fmt::format("need {} KiB, have {} KiB", (need + 1023) / 1024, ROWS_L1 / 1024);
            }
            return std::nullopt;
        }
        for (uint32_t s = 0; s < kpair; s++) {
            b.blocks.push_back({s * grid.x / kpair, 0, (s + 1) * grid.x / kpair - 1, band - 1});
        }
        for (uint32_t s = 0; s < kpair; s++) {
            b.blocks.push_back({b.blocks[s][0], band, b.blocks[s][2], 2 * band - 1});
        }
        // half 0's cores (x, y, block): the senders last, so a sender computes only the N tiles the others leave
        std::vector<std::array<uint32_t, 3>> half;
        for (uint32_t s = 0; s < kpair; s++) {
            for (uint32_t y = 0; y < band; y++) {
                for (uint32_t x = b.blocks[s][0]; x <= b.blocks[s][2]; x++) {
                    if (x != b.blocks[s][0] || y != 0) {
                        half.push_back({x, y, s});
                    }
                }
            }
        }
        for (uint32_t s = 0; s < kpair; s++) {
            half.push_back({b.blocks[s][0], 0, s});
        }
        const uint32_t used = (nt + b.nl - 1) / b.nl;
        for (uint32_t h = 0; h < 2; h++) {
            for (uint32_t i = 0; i < used; i++) {
                b.units.push_back({i * b.nl, std::min(b.nl, nt - i * b.nl), 0});
                b.cores.push_back({half[i][0], half[i][1] + h * band});
                b.block.push_back(half[i][2] + h * kpair);
            }
        }
        return b;
    }
    const uint32_t chunk = act_chunk(kt, ROWS_CHUNK);
    // the range count with the least modeled time of the busiest core
    uint64_t best = UINT64_MAX;
    // one range for now: ranges re-decode their N tiles and measured ~2x slower on 1-pass shapes (Qwen3.8 11-19)
    for (uint32_t mg = 1; mg <= std::min(rows, KBLK_MAX_RANGES); mg++) {
        const uint32_t per = ncomp / mg, nl = (nt + per - 1) / per, rm = (rows + mg - 1) / mg;
        const uint64_t cost = uint64_t(nl) * kt * (KBLK_DECODE_CYCLES + uint64_t(rm) * KBLK_MATMUL_CYCLES);
        if (cost < best) {
            best = cost;
            b.mg = mg;
            b.nl = nl;
        }
    }
    if (!size(kt, chunk, 0)) {
        return std::nullopt;
    }
    for (uint32_t g = 0; g < b.mg; g++) {
        for (uint32_t n0 = 0; n0 < nt; n0 += b.nl) {
            b.units.push_back({n0, std::min(b.nl, nt - n0), g});
        }
    }
    if (b.units.size() > ncomp) {
        return std::nullopt;
    }
    return b;
}

struct operation_attributes_t {
    const gguf_linear_plan * plan;
    int type;  // the plan's type and shape, the op's attributes
    uint32_t n, k;
    bool split;  // rows: K split
    // gguf_linear_experts: the stack's experts (0: one weight), groups per call, the call (the sticks' row; runtime),
    // whether one row block of x serves every group
    uint32_t experts = 0, per_call = 0, row = 0;
    bool shared = false;
    bool resident = false;  // every group's row block and partials in L1 at once (the kernels' GGUF_RESIDENT)
    // one token (every slot runs): the slots side by side as one weight, slot q's result row q of [1, 1, k, N]
    // (GGUF_STACKED), from row q of x (diag) or its one row
    bool stacked = false, diag = false;
    // stacked: the GLU epilogue (gguf_glu) over the weight's two halves, [.., n / 2] written; 0 = none
    uint32_t glu = 0;
    // rows: the K-blocked form (kblk_of) and its row blocks (its plan depends on them); last, as the experts' and GLU
    // ops fill the members above in order
    bool kblk = false;
    uint32_t kblk_rows = 0;
    bool addend = false;  // one weight: an addend row added to the result in fp32 before it is rounded (GGUF_ADDEND)
    uint32_t kpair = 0;  // rows, K-blocked: the K-paired form's blocks per half (gguf_rows_kblk), 0 = one sender
    static constexpr auto attribute_names = std::forward_as_tuple(
        "type", "n", "k", "split", "experts", "per_call", "row", "shared", "resident", "stacked", "diag", "glu", "kblk",
        "kblk_rows", "addend", "kpair");
    auto attribute_values() const {
        return std::forward_as_tuple(type, n, k, split, experts, per_call, row, shared, resident, stacked, diag, glu, kblk,
                                     kblk_rows, addend, kpair);
    }
};

struct tensor_args_t {
    const Tensor & x;
    const Tensor & records;
    std::optional<Tensor> table;
    std::optional<Tensor> sticks;  // gguf_linear_experts (a stacked call of one weight has none: every slot is expert 0)
    std::optional<Tensor> addend;  // gguf_linear's addend: [1, 1, M, N] BFLOAT16 TILE, DRAM interleaved
};

void validate(const char * op, const operation_attributes_t & a, const tensor_args_t & t, uint64_t rows) {
    const gguf_linear_plan & p = *a.plan;
    const uint64_t experts = std::max(a.experts, 1u);
    TT_FATAL(t.x.storage_type() == ttnn::StorageType::DEVICE && t.x.buffer() != nullptr, "{}: x must be on device", op);
    TT_FATAL(t.x.device()->arch() == tt::ARCH::BLACKHOLE, "{}: Blackhole only", op);
    TT_FATAL(t.x.dtype() == DataType::BFLOAT16 && t.x.layout() == Layout::TILE, "{}: x must be BFLOAT16 TILE", op);
    TT_FATAL(t.x.padded_shape()[-1] == p.k && t.x.padded_shape().volume() == rows * 32 * p.k && rows > 0,
             "{}: x {} is not {} row blocks of K = {}", op, t.x.padded_shape(), rows, p.k);
    TT_FATAL(t.records.storage_type() == ttnn::StorageType::DEVICE && t.records.buffer() != nullptr &&
             t.records.buffer()->size() == experts * p.banks * p.page,
             "{}: the records are not {} times the plan's {} bank pages of {} bytes", op, experts, p.banks, p.page);
    TT_FATAL(t.table.has_value() == (lookup_of(gguf_format_of(p.type)->id).variant != 0),
             "{}: a codebook format needs its level table, others none", op);
    TT_FATAL(a.glu == 0 || a.stacked, "{}: the GLU epilogue runs on the stacked form only", op);
    if (a.experts) {
        TT_FATAL(t.sticks.has_value(), "{}: an expert stack needs its sticks", op);
        const Tensor & s = *t.sticks;
        TT_FATAL(s.storage_type() == ttnn::StorageType::DEVICE && s.dtype() == DataType::UINT16 &&
                 s.layout() == Layout::ROW_MAJOR && s.padded_shape()[-1] == a.per_call &&
                 a.row < s.padded_shape().volume() / a.per_call,
                 "{}: sticks {} are not UINT16 ROW_MAJOR rows of {} groups with row {}", op, s.padded_shape(),
                 a.per_call, a.row);
    }
    TT_FATAL(a.addend == t.addend.has_value(), "{}: the addend attribute and tensor disagree", op);
    if (a.addend) {
        const Tensor & r = *t.addend;
        TT_FATAL(a.experts == 0 && !a.stacked, "{}: an addend needs one weight", op);
        TT_FATAL(r.storage_type() == ttnn::StorageType::DEVICE && r.buffer() != nullptr && r.dtype() == DataType::BFLOAT16 &&
                 r.layout() == Layout::TILE && r.memory_config() == ttnn::DRAM_MEMORY_CONFIG,
                 "{}: the addend must be BFLOAT16 TILE, DRAM interleaved", op);
        TT_FATAL(r.padded_shape()[-1] == p.n && r.padded_shape().volume() == rows * 32 * p.n &&
                 r.logical_shape()[-2] == t.x.logical_shape()[-2],
                 "{}: addend {} is not x's rows of N = {}", op, r.padded_shape(), p.n);
    }
}

struct GgufLinearProgramFactory {
    struct shared_variables_t {
        std::array<std::optional<KernelHandle>, 2> reader, writer;  // by the core's column parity
        std::vector<std::vector<std::array<uint32_t, 4>>> runs;     // stacked: per core its runs (runs_of)
        std::vector<CoreCoord> cores;                               // the call's (call_plan)
        std::vector<uint32_t> segments;                             // per core
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, Tensor &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           Tensor &);
};

struct GgufLinearDeviceOperation {
    using operation_attributes_t = ttggml::operation_attributes_t;
    using tensor_args_t = ttggml::tensor_args_t;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GgufLinearProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &) {
        return GgufLinearProgramFactory{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
        validate("gguf_linear", a, t, a.experts && !a.shared ? a.per_call : 1);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
        validate_on_program_cache_miss(a, t);
    }

    // Experts: a row block per group of the call, as many rows as x's blocks; one token, a row per slot.
    static spec_return_value_t compute_output_specs(const operation_attributes_t & a, const tensor_args_t & t) {
        const uint32_t rows = t.x.logical_shape().volume() / a.k;
        const ttnn::Shape shape = a.stacked ? ttnn::Shape({1, 1, a.per_call, a.glu ? a.n / 2 : a.n})
                                : a.experts ? ttnn::Shape({1, a.per_call, a.shared ? rows : rows / a.per_call, a.n})
                                            : ttnn::Shape({1, 1, rows, a.n});
        return TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & a, const tensor_args_t & t) {
        return create_device_tensor(compute_output_specs(a, t), t.x.device());
    }

    // The plan's placement (the program holds its banks and runs), the stack's shape and x's spec key the program; the
    // addresses and the call are runtime arguments.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<GgufLinearDeviceOperation>, a.type,
                                                          a.n, a.k, a.plan->placement, a.experts, a.per_call, a.shared,
                                                          a.resident, a.stacked, a.diag, a.glu, a.addend, t.sticks.has_value(),
                                                          t.x.tensor_spec());
    }

    // DRAM bytes: the records of one weight or of the call's experts (per_call: the groups whose stick is 0xFFFF do
    // not run), x's row blocks (16x32 tiles when the matmul reads 16 rows or fewer), the level table, the output. The
    // matmul: its rows of a row block for each block or group.
    static perf_model_t create_op_performance_model(const operation_attributes_t & a, const tensor_args_t & t,
                                                    tensor_return_value_t & out);
};

// The cores and segments of a call: the weight's plan, or stacked (stacked_plan_of).
const gguf_linear_plan & call_plan(const operation_attributes_t & a, IDevice * device, gguf_linear_plan & stacked) {
    if (a.stacked) {
        stacked = stacked_plan_of(*a.plan, a.per_call, device->compute_with_storage_grid_size(), a.glu != 0);
    }
    return a.stacked ? stacked : *a.plan;
}

perf_model_t GgufLinearDeviceOperation::create_op_performance_model(const operation_attributes_t & a,
                                                                    const tensor_args_t & t,
                                                                    tensor_return_value_t & out) {
    gguf_linear_plan stacked_plan;
    const gguf_linear_plan & p = call_plan(a, t.x.device(), stacked_plan);
    const uint64_t mrows = matmul_rows(t.x), blocks = t.x.padded_shape().volume() / (32 * a.k);
    const uint64_t runs = a.experts ? a.per_call : blocks;
    const uint64_t weight = gguf_records_size(p.type, a.n, a.k) * (a.experts ? a.per_call : 1);
    const uint64_t x = blocks * (a.k / 32) * (mrows <= 16 ? 1024 : 2048);
    return perf_model(out, {weight, x, table_bytes(p, p.cores.size())}, 2 * mrows * a.k * a.n * runs,
                      p.cores.size());
}

GgufLinearProgramFactory::cached_program_t GgufLinearProgramFactory::create(const operation_attributes_t & a,
                                                                          const tensor_args_t & t, Tensor & out) {
    IDevice * device = t.x.device();
    gguf_linear_plan stacked_plan;
    const gguf_linear_plan & p = call_plan(a, device, stacked_plan);
    const gguf_format & f = *gguf_format_of(p.type);
    Program program = CreateProgram();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const CoreRange full(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1));
    const CoreRangeSet compute = core_ranges(p.cores);
    // The dense op's activation comes from two collectors, one whose writer runs on each NoC, taking alternate chunks,
    // and in chunks of 2 ACT_CHUNK tiles when the K split puts two or more cores on an N tile: when the op has more
    // cores than N tiles (its K is split).
    const bool act_cols = p.cores.size() > p.n / 32 && a.experts == 0 && !a.stacked;
    const uint32_t kt = p.k / 32;
    const uint32_t chunk = std::min(act_cols && 2 * (p.n / 32) <= p.cores.size() ? 2 * ACT_CHUNK : ACT_CHUNK, kt);
    const uint32_t P = f.G / f.cpp, code_bytes = f.code_bytes;
    const lookup lk = lookup_of(f.id);
    const uint32_t lookup = lk.variant, lk_table = lk.entries;
    const bool split = lookup != 0;
    // The pack thread's (TRISC2's) grid lookups run on its RISC-V vector unit.
    const int lk_rvv = split && lk.shares[1] ? 1 : 0;
    // With the vector lookups TRISC2 takes two more of IQ3_S's parts from the writer.
    const uint32_t more = lk_rvv && lookup == 5 ? 2 : 0;
    const uint32_t nc = lk.shares[0], tc = split ? lk.shares[1] + more : 0, t0 = split ? lk.shares[2] : 0;
    const uint32_t t1 = split ? lk.shares[3] : 0;
    // q4_K with the pack-thread decode and K4_PIPE: native scale pages, d and dmin converted on the pack thread.
    const bool k4_raw = k4_raw_of(p.type, tc);
    const merged_page mp = merged_page_of(f, k4_raw);
    const uint32_t batch = P == 1 ? BATCH : 1;
    const uint32_t parts = plan_parts(p);
    // Wide reads (dense one-page groups, 64-byte multiples): c_0's pages are the groups' bytes; the unpacker still
    // reads a whole page tile from each, past the group into padding rows the decode does not use.
    const uint32_t gbytes = f.scale_rows * 64 + P * code_bytes;
    const bool wide = rd_wide(p.type) && P == 1 && !lookup &&
                      a.experts == 0 && !a.stacked && gbytes % 64 == 0 && gbytes < mp.bytes;
    const uint32_t c0_page = wide ? gbytes : mp.bytes;

    // Experts: two groups' row blocks of the activation (one when every group shares it) and partials; resident,
    // every group's. Stacked: every slot's row block, the partials of one weight.
    const bool groups = a.experts > 0 && !a.stacked;
    const uint32_t held = a.resident ? a.per_call : 2;
    const uint32_t blocks = groups && !a.shared ? held : 1;
    const uint32_t slabs = groups ? held : 1;
    const uint32_t owns = a.resident ? a.per_call : 1;
    // The activation; the upper faces of each tile (16x32) when the matmul reads no rows past 16.
    const uint32_t mrows = matmul_rows(t.x);
    const bool act_half = mrows <= 16;
    const uint32_t act_page = act_half ? 1024 : 2048;
    CreateCircularBuffer(program, full, cb_config(1, tt::DataFormat::Float16_b, act_page, blocks * kt,
                                                  act_half ? std::optional<Tile>(Tile({16, 32})) : std::nullopt));
    // Pages copied into DEST U at a time (gguf_linear_compute.cpp GGUF_PAGE_UNIT): one-page K tiles of the
    // non-codebook formats, 4 KB a copy; the reader's pushes keep every unit whole in c_0.
    const bool sfpu_pack = sfpu_pack_default(p.type) && !tc;
    const bool unit_ok = !sfpu_pack && !lookup && f.cpp == 1;
    // GLU: one page a copy, since a unit's decoded tile and scratch sit up to a unit further on, over the up accumulator (slot 7)
    const uint32_t unit = unit_ok && !wide && !a.glu && (mp.bytes == 1024 || mp.bytes == 2048) ? 4096 / mp.bytes : 1;
    CreateCircularBuffer(program, compute, cb_config(0, tt::DataFormat::UInt32, c0_page, 4 * P * batch,
                                                     unit > 1 ? Tile({32, 32}) : mp.tile()));
    // a partial: one fp32 tile, or with the GLU epilogue the gate's and the up's
    const uint32_t part_tiles = a.glu ? 2 : 1;
    CreateCircularBuffer(program, compute, cb_config(16, tt::DataFormat::Float16_b, 2048, 2));
    CreateCircularBuffer(program, compute, cb_config(17, tt::DataFormat::Float32, 4096, part_tiles));  // as packed
    // the partials of the cores after this one, and this core's own (fp32 bits)
    CreateCircularBuffer(program, compute,
                         cb_config(18, tt::DataFormat::UInt32, 4096, slabs * parts * part_tiles, Tile({32, 32})));
    CreateCircularBuffer(program, compute, cb_config(20, tt::DataFormat::UInt32, 4096, owns * part_tiles, Tile({32, 32})));
    if (a.addend) {  // the addend's tile of the output tile a core finishes
        CreateCircularBuffer(program, compute, cb_config(21, tt::DataFormat::Float16_b, 2048, 1));
    }
    const bool dense = a.experts == 0 && !a.stacked;
    const bool prep_w = writer_prep(p, f, dense, tc);
    // The scale prep converts both fp16 halves of a word branch free on the dense op, a branch per half on expert stacks.
    const bool prep_fast = dense;
    if (P > 1) {
        CreateCircularBuffer(program, compute, cb_config(2, tt::DataFormat::UInt32, mp.spage, prep_w ? 4 : 3));
    }
    if (prep_w) {  // reader -> writer scale blocks to prepare, and the answers
        CreateCircularBuffer(program, compute, cb_config(8, tt::DataFormat::UInt32, 16, 4));
        CreateCircularBuffer(program, compute, cb_config(9, tt::DataFormat::UInt32, 16, 4));
    }
    // The writer's prep reads its scale pages ahead itself and keeps one unit of code reads in flight.
    // GGML_METALIUM_GGUF_RD_DEPTH (diagnosis): the reader's units in flight for every call (1..4), in place of the defaults
    static const uint32_t rd_depth_env = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_GGUF_RD_DEPTH", 0, 0, 4));
    const uint32_t rd_depth = rd_depth_env != 0 ? rd_depth_env : prep_w ? 1 : rd_depth_default(p.type, dense);
    // GGML_METALIUM_GGUF_PLAN_LOG=1 (diagnosis): each distinct call's plan once on stderr
    static const bool plan_log = ggml_metalium_env_flag("GGML_METALIUM_GGUF_PLAN_LOG", false);
    if (plan_log) {
        static std::mutex log_mutex;
        static std::set<std::string> said;
        const std::string line = fmt::format("Metalium gguf plan: type {} n {} k {} experts {} per_call {} stacked {} glu {} cores {} "
            "P {} code_bytes {} lookup {} shares nc {} tc {} t0 {} t1 {} rd_depth {} staged {} prep_w {} sfpu_pack {} parts {} batch {}",
            ggml_type_name(ggml_type(p.type)), a.n, a.k, a.experts, a.per_call, a.stacked, int(a.glu), p.cores.size(), P, code_bytes,
            lookup, nc, tc, t0, t1, rd_depth, rd_codes(f, dense), prep_w, sfpu_pack_default(p.type) && !tc, parts, batch);
        std::lock_guard<std::mutex> lock(log_mutex);
        if (said.insert(line).second) {
            fprintf(stderr, "%s\n", line.c_str());
        }
    }
    const bool staged_codes = rd_codes(f, dense);
    if (staged_codes) {  // the reader's group staging ring: a slot a group in flight, at least two
        CreateCircularBuffer(program, compute,
                             cb_config(11, tt::DataFormat::UInt32, std::max(rd_depth, 2u) * P * code_bytes, 1));
    }
    if (split) {  // reader <-> writer lookups, and the writer's level table
        CreateCircularBuffer(program, compute, cb_config(8, tt::DataFormat::UInt32, 16, 2));
        CreateCircularBuffer(program, compute, cb_config(9, tt::DataFormat::UInt32, 16, 2));
        CreateCircularBuffer(program, compute, cb_config(10, tt::DataFormat::UInt32, 2 * lk_table, 1));
    }
    if (tc + t0 + t1 || lk_table_in_l1(lk)) {  // the TRISCs' (and a large table's reader's) level table, mailboxes
        CreateCircularBuffer(program, compute, cb_config(12, tt::DataFormat::UInt32, 2 * lk_table + 64, 1));
    }
    const uint32_t ids = round_up(2 * a.per_call, 32);
    if (t.sticks) {  // the reader's copy of the call's sticks
        CreateCircularBuffer(program, compute, cb_config(3, tt::DataFormat::UInt32, ids, 1));
    }
    if (a.stacked) {  // zeros for the output rows past the slots
        CreateCircularBuffer(program, compute, cb_config(6, tt::DataFormat::UInt32, 1024, 1));
    }
    if (groups) {  // the writer's copy, and the count of groups that run
        CreateCircularBuffer(program, compute, cb_config(5, tt::DataFormat::UInt32, ids, 1));
        CreateCircularBuffer(program, compute, cb_config(4, tt::DataFormat::UInt32, 16, 1));
    }
    const uint32_t act_sem = CreateSemaphore(program, full, 0);
    const uint32_t act_sem2 = act_cols ? CreateSemaphore(program, full, 0) : 0;
    const uint32_t part_sem = CreateSemaphore(program, compute, 0);
    const uint32_t free_sem = groups ? CreateSemaphore(program, compute, 0) : 0;
    const uint32_t credit_sem = groups ? CreateSemaphore(program, compute, 0) : 0;

    // Collector: a core near the middle of the grid whose writer runs on NoC 0 (odd column), if there is one. The
    // multicast rectangle is the whole grid in the writer's NoC order (NoC 1: the corners swapped).
    // ACT_COLS: a second collector, whose writer runs on NoC 1, streams the odd chunks.
    const size_t collector = act_collector(p.cores, grid);
    const size_t collector2 = act_cols ? act_collector(p.cores, grid, true) : SIZE_MAX;
    const CoreCoord v0 = device->worker_core_from_logical_core(CoreCoord(0, 0));
    const CoreCoord v1 = device->worker_core_from_logical_core(CoreCoord(grid.x - 1, grid.y - 1));
    const uint32_t ncores = grid.x * grid.y;
    const std::array<std::array<uint32_t, 5>, 2> rects = {{{uint32_t(v1.x), uint32_t(v1.y), uint32_t(v0.x),
                                                            uint32_t(v0.y), ncores},
                                                           {uint32_t(v0.x), uint32_t(v0.y), uint32_t(v1.x),
                                                            uint32_t(v1.y), ncores}}};

    const std::map<std::string, std::string> lk_defines = {
        {"GGUF_LK_SPLIT", std::to_string(int(split))}, {"GGUF_LK_TABLE", std::to_string(lk_table)},
        {"GGUF_LK_PARTS", std::to_string(LK_PARTS)},
        {"GGUF_LK_TC", std::to_string(tc)}, {"GGUF_LK_T0", std::to_string(t0)}, {"GGUF_LK_T1", std::to_string(t1)},
        {"GGUF_LK_TOKEN", std::to_string(LK_TOKEN)}};
    const uint32_t lk_rec = mp.code_off + (lookup == 6 ? 0 : 128);
    std::vector<uint32_t> reader_ct = {P, code_bytes, f.scale_rows * 64u, c0_page, mp.soff, mp.spage, batch,
                                       mp.nraw, mp.nf16, mp.code_off, lookup};
    std::vector<uint32_t> writer_ct = {kt, chunk, act_sem, part_sem};
    TensorAccessorArgs(*t.x.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    if (a.addend) {
        TensorAccessorArgs(*t.addend->buffer()).append_to(writer_ct);
    }
    const uint32_t records = t.records.buffer()->address();
    const uint32_t table = t.table ? t.table->buffer()->address() : 0;
    const uint32_t sticks = t.sticks ? t.sticks->buffer()->address() : 0;
    if (t.sticks) {
        TensorAccessorArgs(*t.sticks->buffer()).append_to(reader_ct);
    }
    if (groups) {
        writer_ct.insert(writer_ct.end(), {free_sem, credit_sem});
        TensorAccessorArgs(*t.sticks->buffer()).append_to(writer_ct);
    }
    const std::map<std::string, std::string> group_defines = {
        {"GGUF_GROUPS", std::to_string(int(groups))}, {"GGUF_SHARED", std::to_string(int(a.shared))},
        {"GGUF_PMAX", std::to_string(parts)}, {"GGUF_RESIDENT", std::to_string(int(a.resident))},
        {"GGUF_STACKED", std::to_string(int(a.stacked))}, {"GGUF_DIAG", std::to_string(int(a.diag))},
        {"GGUF_GLU", std::to_string(a.glu)}};
    // Stacked: each core's runs of the slots' experts (the weight's own placement); the compute kernel's row block per
    // segment is its slot's.
    const uint32_t slot_tiles = a.plan->n / 32 / (a.glu ? 2 : 1);
    shared_variables_t shared;
    shared.cores = p.cores;
    for (const auto & segs : p.segments) {
        shared.segments.push_back(segs.size());
    }
    if (a.stacked) {
        shared.runs = stacked_runs(*a.plan, p, a.glu != 0);
        for (const auto & runs : shared.runs) {
            TT_FATAL(runs.size() <= MAX_RUNS, "gguf_linear_experts: {} DRAM runs on a core", runs.size());
        }
    }

    std::vector<CoreCoord> virt;
    for (const CoreCoord & c : p.cores) {
        virt.push_back(device->worker_core_from_logical_core(c));
    }
    std::vector<std::vector<uint32_t>> senders(p.cores.size());  // per finishing core: its partials' cores' x, y
    for (size_t i = 0; i < p.cores.size(); i++) {
        for (const gguf_segment & s : p.segments[i]) {
            if (s.role == 1) {
                senders[s.partner].insert(senders[s.partner].end(), {uint32_t(virt[i].x), uint32_t(virt[i].y)});
            }
        }
    }
    for (uint32_t reader_noc = 0; reader_noc < 2; reader_noc++) {
        std::vector<CoreCoord> sub;
        for (const CoreCoord & c : p.cores) {
            if (c.x % 2 == reader_noc) {
                sub.push_back(c);
            }
        }
        if (sub.empty()) {
            continue;
        }
        // one kernel pair for both parities, made at the first
        const bool dyn = dyn_noc(a.experts > 0 || a.stacked, p.k);
        std::map<std::string, std::string> reader_defines = lk_defines;
        const int rd_groups = groups ? (a.resident ? 2 : 1) : 0;
        reader_defines.insert({{"GGUF_LK_NC", std::to_string(nc)}, {"GGUF_RD_GROUPS", std::to_string(rd_groups)},
                               {"GGUF_RD_RUNS", a.stacked ? "2" : "0"}, {"GGUF_PREP_W", prep_w ? "1" : "0"},
                               {"GGUF_PREP_SPLIT", prep_w && p.prep_split && dense ? "1" : "0"},
                               {"GGUF_PREP_FAST", prep_fast ? "1" : "0"}, {"GGUF_RD_DEPTH", std::to_string(rd_depth)}, {"GGUF_RD_WIDE", wide ? "1" : "0"},
                               {"GGUF_RD_CODES", staged_codes ? "1" : "0"},
                               {"GGUF_RD_STICKS", t.sticks ? "1" : "0"}});
        std::map<std::string, std::string> writer_defines = lk_defines;
        writer_defines.insert(group_defines.begin(), group_defines.end());
        writer_defines.insert({{"GGUF_LK_NC", std::to_string(nc + tc + t0 + t1)},
                               {"GGUF_ADDEND", a.addend ? "1" : "0"},
                               {"GGUF_LK_P", std::to_string(P * LK_PARTS)},
                               {"GGUF_LK_PAGE", std::to_string(mp.bytes)},
                               {"GGUF_LK_REC", std::to_string(lk_rec)},
                               {"GGUF_LK_VARIANT", std::to_string(lookup ? lookup : 1)},
                               {"GGUF_ACT_PAGE", std::to_string(act_page)},
                               {"GGUF_PREP_W", prep_w ? "1" : "0"}, {"GGUF_PREP_RAW", std::to_string(mp.nraw)},
                               {"GGUF_PREP_F16", std::to_string(mp.nf16)}, {"GGUF_PREP_FAST", prep_fast ? "1" : "0"},
                               {"GGUF_ACT_COLS", collector2 == SIZE_MAX ? "1" : "2"},
                               {"GGUF_ACT_SEM2", std::to_string(act_sem2)}});
        if (!dyn || !shared.reader[1 - reader_noc]) {
            if (dyn) {
                reader_defines["GGUF_DYN_NOC"] = writer_defines["GGUF_DYN_NOC"] = "1";
            }
            const NOC noc = reader_noc ? NOC::NOC_1 : NOC::NOC_0, other = reader_noc ? NOC::NOC_0 : NOC::NOC_1;
            const NOC_MODE mode = dyn ? NOC_MODE::DM_DYNAMIC_NOC : NOC_MODE::DM_DEDICATED_NOC;
            const CoreRangeSet ranges = core_ranges(dyn ? p.cores : sub);
            const KernelHandle reader = CreateMetaliumKernel(program, "gguf_linear_reader", ranges, DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1, .noc = noc, .noc_mode = mode, .compile_args = reader_ct,
                .defines = reader_defines});
            const KernelHandle writer = CreateMetaliumKernel(program, "gguf_linear_writer", ranges, DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = other, .noc_mode = mode, .compile_args = writer_ct,
                .defines = writer_defines});
            shared.reader[reader_noc] = reader;
            shared.writer[reader_noc] = writer;
            if (dyn) {
                shared.reader[1 - reader_noc] = reader;
                shared.writer[1 - reader_noc] = writer;
            }
        }
        const KernelHandle reader = *shared.reader[reader_noc], writer = *shared.writer[reader_noc];
        for (size_t i = 0; i < p.cores.size(); i++) {
            if (p.cores[i].x % 2 != reader_noc) {
                continue;
            }
            std::vector<uint32_t> rd;
            if (a.stacked) {  // the runs and their slots, then the call's sticks and the bytes per expert page
                rd = {0, 0, p.items[i], table, uint32_t(shared.runs[i].size())};
                for (const auto & [bank, at, count, slot] : shared.runs[i]) {
                    rd.insert(rd.end(), {bank, records + at, count, slot});
                }
                rd.insert(rd.end(), {sticks, a.row, a.per_call, a.plan->page});
            } else {
                rd = {p.bank[i], records + p.offset[i], p.items[i], table};
            }
            if (groups) {  // the call's sticks, and the bytes from one expert's regions to the next
                rd.insert(rd.end(), {sticks, a.row, a.per_call, p.page});
            }
            if (a.resident) {  // per segment its groups
                rd.push_back(uint32_t(p.segments[i].size()));
                for (const gguf_segment & s : p.segments[i]) {
                    rd.push_back(s.k1 - s.k0);
                }
            }
            SetRuntimeArgs(program, reader, p.cores[i], rd);
            std::vector<uint32_t> args = {i == collector ? 1u : i == collector2 ? 2u : 0u,
                                          uint32_t(t.x.buffer()->address()), uint32_t(out.buffer()->address())};
            args.insert(args.end(), rects[reader_noc].begin(), rects[reader_noc].end());
            args.push_back(uint32_t(p.segments[i].size()));
            for (const gguf_segment & s : p.segments[i]) {
                if (s.role == 1) {  // the finishing core's partial slot and NoC coordinates
                    args.insert(args.end(), {s.slot, 1, uint32_t(virt[s.partner].x), uint32_t(virt[s.partner].y)});
                } else {  // the output page; role 3: the partials to wait for
                    args.insert(args.end(), {s.n, s.role, s.parts, 0});
                }
            }
            if (split) {  // the level table: a copy in every bank
                args.insert(args.end(), {table, a.stacked ? shared.runs[i].at(0)[0] : p.bank[i]});
            }
            if (groups) {
                args.insert(args.end(), {sticks, a.row, a.per_call, p.n / 32, uint32_t(virt[collector].x),
                                         uint32_t(virt[collector].y), uint32_t(p.cores.size() - 1)});
                args.insert(args.end(), senders[i].begin(), senders[i].end());
            }
            if (a.stacked) {  // N tiles a slot, slots
                args.insert(args.end(), {slot_tiles, a.per_call});
            }
            if (a.addend) {
                args.push_back(uint32_t(t.addend->buffer()->address()));
            }
            SetRuntimeArgs(program, writer, p.cores[i], args);
        }
    }

    const bool k4_pipe =
        sfpu_pack && unit == 1 && (p.type == GGML_TYPE_Q4_K || p.type == GGML_TYPE_Q5_K);
    std::map<std::string, std::string> compute_defines = lk_defines;
    compute_defines.insert(group_defines.begin(), group_defines.end());
    compute_defines.insert({{"GGUF_FMT", std::to_string(f.id)}, {"GGUF_ACT_CHUNK", std::to_string(chunk)},
                            {"GGUF_MROWS", std::to_string(mrows)}, {"GGUF_ACT_FACES", act_half ? "2" : "4"},
                            {"GGUF_PAGE_UNIT", std::to_string(unit)},
                            {"GGUF_SFPU_PACK", sfpu_pack ? "1" : "0"},
                            {"GGUF_K4_PIPE", k4_pipe ? "1" : "0"},
                            {"GGUF_K4_RAW", k4_raw ? "1" : "0"},
                            {"GGUF_ADDEND", a.addend ? "1" : "0"},
                            {"GGUF_PAGE_ENTRIES", std::to_string(mp.bytes / 128)},
                            {"GGUF_LK_NC", std::to_string(nc)},
                            {"GGUF_LK_PAGE", std::to_string(mp.bytes)}, {"GGUF_LK_REC", std::to_string(lk_rec)},
                            {"GGUF_LK_VARIANT", std::to_string(lookup ? lookup : 1)},
                            {"GGUF_LK_RVV", std::to_string(lk_rvv)}});
    const KernelHandle compute_kernel = CreateMetaliumKernel(program, "gguf_linear_compute", compute, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .dst_full_sync_en = true,
        .enable_trisc2_rvv = lk_rvv != 0, .compile_args = {uint32_t(f.G), uint32_t(f.cpp), kt},
        .defines = compute_defines});
    for (size_t i = 0; i < p.cores.size(); i++) {
        std::vector<uint32_t> args = {uint32_t(p.segments[i].size())};
        for (const gguf_segment & s : p.segments[i]) {  // role 3: the partials to add
            args.insert(args.end(), {s.role == 3 ? s.parts : s.k0 * f.G, s.k1 * f.G, s.role});
        }
        SetRuntimeArgs(program, compute_kernel, p.cores[i], args);
    }
    return {std::move(program), std::move(shared)};
}

void GgufLinearProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t & a,
                                                          const tensor_args_t & t, Tensor & out) {
    const shared_variables_t & s = cached.shared_variables;
    const uint32_t records = t.records.buffer()->address();
    const uint32_t table = t.table ? t.table->buffer()->address() : 0;
    const uint32_t sticks = t.sticks ? t.sticks->buffer()->address() : 0;
    for (size_t i = 0; i < s.cores.size(); i++) {
        const uint32_t parity = s.cores[i].x % 2;
        auto & rd = GetRuntimeArgs(cached.program, *s.reader[parity], s.cores[i]);
        rd[3] = table;
        if (a.stacked) {  // per run its address, then the sticks and the call
            for (size_t r = 0; r < s.runs[i].size(); r++) {
                rd[6 + 4 * r] = records + s.runs[i][r][1];
            }
            rd[5 + 4 * s.runs[i].size()] = sticks;
            rd[6 + 4 * s.runs[i].size()] = a.row;
        } else {
            rd[1] = records + a.plan->offset[i];
        }
        auto & wr = GetRuntimeArgs(cached.program, *s.writer[parity], s.cores[i]);
        wr[1] = t.x.buffer()->address();
        wr[2] = out.buffer()->address();
        const uint32_t after = 9 + 4 * s.segments[i];  // after the segment count and four words per segment
        if (t.table) {
            wr[after] = table;
        }
        if (a.addend) {  // one weight: the addend's address after the level table words
            wr[after + 2 * t.table.has_value()] = t.addend->buffer()->address();
        }
        if (a.experts && !a.stacked) {  // the sticks and the call, after the level table words
            rd[4] = wr[after + 2 * t.table.has_value()] = sticks;
            rd[5] = wr[after + 2 * t.table.has_value() + 1] = a.row;
        }
    }
}

// Prefill: each weight tile is decoded once into L1 and used for every row block (gguf_linear_rows_compute.cpp). The
// collector, core (0, 0), streams the activation through every compute core in chunks (gguf_linear_rows_writer.cpp);
// the compute cores are the rest of the grid, row-major. Either whole N tiles per core, in passes when they do not fit
// L1 together, or (K split) the decode op's even split of the items with an N tile cut between two cores at most,
// finished one row block later by the core holding its first groups. The records are the decode op's: each core reads
// its groups as runs (bank, offset, groups) of where the decode plan placed them.
struct GgufLinearRowsProgramFactory {
    struct shared_variables_t {
        KernelHandle act, reader, writer, compute;
        std::vector<CoreCoord> cores;                               // compute cores
        std::vector<CoreCoord> senders;                             // activation senders (collectors)
        std::vector<std::vector<std::array<uint32_t, 4>>> runs;     // per core: bank, offset, groups, 0 (runs_of)
        uint32_t table_arg;                                         // the writer's level table argument, compute cores
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t &, const tensor_args_t &, Tensor &);
    static void override_runtime_arguments(cached_program_t &, const operation_attributes_t &, const tensor_args_t &,
                                           Tensor &);
};

struct GgufLinearRowsDeviceOperation {
    using operation_attributes_t = ttggml::operation_attributes_t;
    using tensor_args_t = ttggml::tensor_args_t;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GgufLinearRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t &, const tensor_args_t &) {
        return GgufLinearRowsProgramFactory{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t & a, const tensor_args_t & t) {
        validate("gguf_linear_rows", a, t, t.x.padded_shape().volume() / a.k / 32);
        TT_FATAL(a.split || a.kblk || a.plan->rows_npass > 0,
                 "gguf_linear_rows: one decoded N tile of K = {} does not fit L1", a.k);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t & a, const tensor_args_t & t) {
        validate_on_program_cache_miss(a, t);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t & a, const tensor_args_t & t) {
        return TensorSpec(ttnn::Shape({1, 1, uint32_t(t.x.logical_shape().volume() / a.k), a.n}),
                          TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t & a, const tensor_args_t & t) {
        return create_device_tensor(compute_output_specs(a, t), t.x.device());
    }

    // The row count is a runtime argument: one program per type, shape, placement, K split and activation layout; the
    // K-blocked form's plan depends on the row count, so it is part of that program's key.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t & a, const tensor_args_t & t) {
        return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<GgufLinearRowsDeviceOperation>, a.type,
                                                          a.n, a.k, a.plan->placement, a.split, a.kblk,
                                                          a.kblk_rows, a.kpair, t.x.dtype(), t.x.memory_config());
    }

    // DRAM bytes: the weight's records once, x once per pass over the N tiles (one with the K split), the level table,
    // the output. The matmul: whole 32-row tiles over the compute cores (the grid less the collector).
    static perf_model_t create_op_performance_model(const operation_attributes_t & a, const tensor_args_t & t,
                                                    tensor_return_value_t & out) {
        const gguf_linear_plan & p = *a.plan;
        const CoreCoord grid = t.x.device()->compute_with_storage_grid_size();
        const uint32_t ncomp = grid.x * grid.y - 1;
        const uint64_t x = uint64_t(t.x.physical_volume()) * t.x.element_size() * (a.split || a.kblk ? 1 : p.rows_passes);
        const uint64_t rows = t.x.padded_shape().volume() / a.k;
        return perf_model(out, {gguf_records_size(p.type, a.n, a.k), x, table_bytes(p, ncomp)}, 2 * rows * a.k * a.n,
                          ncomp);
    }
};

GgufLinearRowsProgramFactory::cached_program_t GgufLinearRowsProgramFactory::create(const operation_attributes_t & a,
                                                                                  const tensor_args_t & t,
                                                                                  Tensor & out) {
    const gguf_linear_plan & p = *a.plan;
    const gguf_format & f = *gguf_format_of(p.type);
    Program program = CreateProgram();
    IDevice * device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const CoreRange full(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1));
    const uint32_t kt = p.k / 32, nt = p.n / 32, gpu = kt / f.G;
    uint32_t chunk = act_chunk(kt, ROWS_CHUNK);
    uint32_t ks = kt;  // K tiles each compute core streams
    const uint32_t gbytes = f.scale_rows * 64 + f.G / f.cpp * f.code_bytes;
    const uint32_t rows = t.x.padded_shape().volume() / p.k / 32, out_nt = nt;
    const uint32_t P = f.G / f.cpp, code_bytes = f.code_bytes, batch = P == 1 ? BATCH : 1;
    const merged_page mp = merged_page_of(f);
    const lookup lk = lookup_of(f.id);
    const uint32_t lookup = lk.variant, lk_table = lk.entries;
    const bool split = lookup != 0;
    const uint32_t lk_nc = lk.rows[0], lk_tc = split ? lk.rows[1] : 0, lk_t0 = split ? lk.rows[2] : 0;

    const held_t held = held_of(p, gbytes);

    // Per compute core: its runs, its first output N tile and outputs per row block, and the compute kernel's args.
    shared_variables_t shared;
    std::vector<uint32_t> n0s, outs;
    std::vector<std::vector<uint32_t>> compute_args, partners;
    uint32_t nl, npass = 1, passes = 1, resident = 0, partials = 0;
    const uint32_t ncomp = grid.x * grid.y - 1;
    std::optional<kblk_t> kb;
    std::vector<std::array<uint32_t, 3>> ranges;  // K-blocked: per core its first and end row block, and its range
    if (a.kblk) {
        TT_FATAL(device->arch() == tt::ARCH::BLACKHOLE, "gguf_linear_rows: the K-blocked form (packer L1 accumulation) is "
                 "Blackhole only");
        kb = kblk_of(p, rows, grid, a.kpair);
        TT_FATAL(kb.has_value() && (a.kpair || kb->chunk == chunk),
                 "gguf_linear_rows: no K-blocked plan for [{}, {}] at {} row blocks", p.n, p.k, rows);
        chunk = kb->chunk;
        ks = a.kpair ? kb->ks : kt;
        nl = kb->nl;
        resident = kb->nl * kb->kb;
        partials = kb->mc * kb->nl;
        for (size_t i = 0; i < kb->units.size(); i++) {
            const auto & [n0, count, g] = kb->units[i];
            const uint32_t half = a.kpair && i >= kb->units.size() / 2;  // K-paired: the core's K half
            const uint32_t g0 = half * gpu / 2, g1 = a.kpair ? g0 + gpu / 2 : gpu;
            std::vector<std::array<uint32_t, 4>> pieces;
            for (uint32_t n = n0; n < n0 + count; n++) {
                pieces.push_back({n, g0, g1, 0});
            }
            shared.runs.push_back(runs_of(held, pieces, gbytes));
            TT_FATAL(shared.runs.back().size() <= MAX_RUNS, "gguf_linear_rows: {} DRAM runs on a core",
                     shared.runs.back().size());
            n0s.push_back(n0);
            outs.push_back(count);
            const uint32_t m0 = g * rows / kb->mg, m1 = (g + 1) * rows / kb->mg;
            ranges.push_back({m0, m1, g});
            compute_args.push_back({count, rows, kb->mg, g, kb->mc, kb->kb, kb->nl * kb->kb, kb->mc * kb->nl});
            if (a.kpair) {
                compute_args.back().push_back(half);
            }
        }
    } else if (a.split) {
        std::vector<uint32_t> bounds;
        for (const auto & ss : plan_segments(nt, gpu, ncomp, 2, bounds)) {
            std::vector<std::array<uint32_t, 3>> slots;  // N tile, first and end K tile: head, wholes, tail
            std::vector<std::array<uint32_t, 4>> pieces;
            bool head = false, tail = false;
            for (const uint32_t role : {2u, 0u, 1u}) {
                for (const gguf_segment & s : ss) {
                    if (s.role == role) {
                        slots.push_back({s.n, s.k0 * f.G, s.k1 * f.G});
                        pieces.push_back({s.n, s.k0, s.k1, 0});
                        head |= role == 2;
                        tail |= role == 1;
                    }
                }
            }
            // phases: K ranges with the same (consecutive) slots active, their resident tiles K major
            std::vector<uint32_t> cuts = {0, kt};
            for (const auto & [n, k0, k1] : slots) {
                cuts.insert(cuts.end(), {k0, k1});
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            std::vector<uint32_t> phases;
            uint32_t base = 0, count = 0;
            for (size_t c = 0; c + 1 < cuts.size(); c++) {
                uint32_t first = UINT32_MAX, on = 0;
                for (uint32_t j = 0; j < slots.size(); j++) {
                    if (slots[j][1] <= cuts[c] && cuts[c + 1] <= slots[j][2]) {
                        TT_FATAL(first == UINT32_MAX || j == first + on, "gguf_linear_rows: slots not consecutive");
                        first = std::min(first, j);
                        on++;
                    }
                }
                if (on) {
                    phases.insert(phases.end(), {cuts[c], cuts[c + 1], first, on, base});
                    base += (cuts[c + 1] - cuts[c]) * on;
                    count++;
                }
            }
            const uint32_t n_out = slots.size() - tail;  // the whole tiles, then the head
            std::vector<uint32_t> args = {uint32_t(slots.size()), rows, head, tail};
            for (const auto & [n, k0, k1] : slots) {
                args.insert(args.end(), {k0, k1});
            }
            args.push_back(count);
            args.insert(args.end(), phases.begin(), phases.end());
            compute_args.push_back(args);
            shared.runs.push_back(runs_of(held, pieces, gbytes));
            TT_FATAL(shared.runs.back().size() <= MAX_RUNS, "gguf_linear_rows: {} DRAM runs on a core",
                     shared.runs.back().size());
            n0s.push_back(n_out ? slots[head && n_out > 1][0] : 0);  // the first whole N tile, else the head's
            outs.push_back(n_out);
            partners.push_back({head, tail});
            resident = std::max(resident, base);
        }
        nl = *std::max_element(outs.begin(), outs.end());
    } else {
        nl = p.rows_nl, npass = p.rows_npass, passes = p.rows_passes, resident = npass * kt;
        for (uint32_t n0 = 0; n0 < nt; n0 += nl) {
            std::vector<std::array<uint32_t, 4>> pieces;
            for (uint32_t n = n0; n < std::min(nt, n0 + nl); n++) {
                pieces.push_back({n, 0, gpu, 0});
            }
            shared.runs.push_back(runs_of(held, pieces, gbytes));
            TT_FATAL(shared.runs.back().size() <= MAX_RUNS, "gguf_linear_rows: {} DRAM runs on a core",
                     shared.runs.back().size());
            n0s.push_back(n0);
            outs.push_back(pieces.size());
            compute_args.push_back({uint32_t(pieces.size()), rows});
        }
    }
    // The senders' rectangles (blocks): the whole grid with one sender at its origin, or the K-paired blocks
    std::vector<std::array<uint32_t, 4>> blocks = {{0, 0, uint32_t(grid.x - 1), uint32_t(grid.y - 1)}};
    std::vector<uint32_t> block(shared.runs.size(), 0);  // per compute core
    if (a.kpair) {
        for (const auto & [x, y] : kb->cores) {
            shared.cores.emplace_back(x, y);
        }
        blocks = kb->blocks;
        block = kb->block;
    } else {
        for (uint32_t i = 1; i <= shared.runs.size(); i++) {
            shared.cores.emplace_back(i % grid.x, i / grid.x);
        }
    }
    // senders: every block's first core; a K-paired sender with N tiles is also a compute core (role 2 of the writer),
    // the others (shared.senders, sender_block) only stream
    std::vector<CoreCoord> all_senders;
    std::vector<uint32_t> sender_block, role(shared.cores.size(), 0);
    for (uint32_t b = 0; b < blocks.size(); b++) {
        const CoreCoord c(blocks[b][0], blocks[b][1]);
        all_senders.push_back(c);
        const auto at = std::find(shared.cores.begin(), shared.cores.end(), c);
        if (at == shared.cores.end()) {
            shared.senders.push_back(c);
            sender_block.push_back(b);
        } else {
            role[at - shared.cores.begin()] = 2;
        }
    }
    const CoreRangeSet compute = core_ranges(shared.cores);
    std::vector<CoreCoord> with_collector = shared.cores;
    with_collector.insert(with_collector.end(), shared.senders.begin(), shared.senders.end());
    const CoreRangeSet senders = core_ranges(all_senders);

    // The activation ring takes what the rest leaves (at least two chunks), at the same address on every core. It goes
    // first: tt-metal places a full-grid CB at the end it has recorded for the full grid, which misses a later CB of
    // the compute cores that starts below that end and runs past it, so a ring placed last can overlap it.
    const uint32_t out_tiles = a.kblk ? 4 : std::max(nl, 1u);
    uint32_t l1 = mp.bytes * 4 * P * batch + 2048 * 2 * out_tiles + 2048 * resident + 4096 * partials;
    l1 += (a.split ? 3 * 2 * 4096 : 0) + (a.kpair ? KPAIR_L1 : 0) + (P > 1 ? 3 * mp.spage : 0) +
          (code_bytes % 64 ? 2 * P * code_bytes : 0);
    l1 += (split ? 2 * 2 * 16 + 2 * lk_table : 0) + (lk_tc + lk_t0 || lk_table_in_l1(lk) ? 2 * lk_table + 64 : 0);
    TT_FATAL(l1 + 2 * 2048 * chunk <= ROWS_L1, "gguf_linear_rows: {} bytes of buffers leave no room for the activation",
             l1);
    const uint32_t ring = std::min({ROWS_RING, (ROWS_L1 - l1) / (2048 * chunk), a.split ? 7u : 8u});
    CreateCircularBuffer(program, full, cb_config(1, tt::DataFormat::Float16_b, 2048, ring * chunk));
    CreateCircularBuffer(program, compute, cb_config(0, tt::DataFormat::UInt32, mp.bytes, 4 * P * batch, mp.tile()));
    CreateCircularBuffer(program, compute, cb_config(16, tt::DataFormat::Float16_b, 2048, 2 * out_tiles));
    if (a.kblk) {  // fp32 partials of an M chunk, summed by the packer
        CreateCircularBuffer(program, compute, cb_config(25, tt::DataFormat::Float32, 4096, partials));
    }
    CreateCircularBuffer(program, compute, cb_config(24, tt::DataFormat::Float16_b, 2048, resident));  // decoded
    // fp32 partials: sent to the previous core (K-paired: the partner), received from the next (the partner), K split:
    // kept for the finish
    for (const uint8_t index : {17, 18, 20}) {
        if (a.split || (a.kpair && index != 20)) {
            CreateCircularBuffer(program, compute, cb_config(index, tt::DataFormat::Float32, 4096, 2));
        }
    }
    if (P > 1) {
        CreateCircularBuffer(program, compute, cb_config(2, tt::DataFormat::UInt32, mp.spage, 3));
    }
    if (code_bytes % 64) {
        CreateCircularBuffer(program, compute, cb_config(11, tt::DataFormat::UInt32, 2 * P * code_bytes, 1));
    }
    if (split) {
        CreateCircularBuffer(program, compute, cb_config(8, tt::DataFormat::UInt32, 16, 2));
        CreateCircularBuffer(program, compute, cb_config(9, tt::DataFormat::UInt32, 16, 2));
        CreateCircularBuffer(program, compute, cb_config(10, tt::DataFormat::UInt32, 2 * lk_table, 1));
    }
    if (lk_tc + lk_t0 || lk_table_in_l1(lk)) {
        CreateCircularBuffer(program, compute, cb_config(12, tt::DataFormat::UInt32, 2 * lk_table + 64, 1));
    }
    // Per ring slot a free count on the senders and a chunk count on every core; K split, K-paired: partials landed,
    // c_18 slots offered.
    std::vector<uint32_t> free_sems, slot_sems, part_sems;
    for (uint32_t s = 0; s < ring; s++) {
        free_sems.push_back(CreateSemaphore(program, senders, 0));
    }
    for (uint32_t s = 0; s < ring; s++) {
        slot_sems.push_back(CreateSemaphore(program, full, 0));
    }
    for (uint32_t s = 0; (a.split || a.kpair) && s < 2; s++) {
        part_sems.push_back(CreateSemaphore(program, compute, 0));
    }
    for (uint32_t s = 1; s < ring; s++) {
        TT_FATAL(free_sems[s] == free_sems[0] + s && slot_sems[s] == slot_sems[0] + s, "gguf_linear_rows: semaphores");
    }
    TT_FATAL(part_sems.empty() || part_sems[1] == part_sems[0] + 1, "gguf_linear_rows: semaphores");

    // per block: the multicast rectangle (NoC 0 start and end, cores in it), its compute cores, its sender
    std::vector<std::vector<uint32_t>> rects;
    std::vector<uint32_t> others(blocks.size(), 0);  // the compute cores that count slots free on the block's sender
    for (uint32_t i = 0; i < block.size(); i++) {
        others[block[i]] += role[i] == 0;
    }
    for (const auto & [x0, y0, x1, y1] : blocks) {
        const CoreCoord v0 = device->worker_core_from_logical_core(CoreCoord(x0, y0));
        const CoreCoord v1 = device->worker_core_from_logical_core(CoreCoord(x1, y1));
        rects.push_back({uint32_t(v0.x), uint32_t(v0.y), uint32_t(v1.x), uint32_t(v1.y), (x1 - x0 + 1) * (y1 - y0 + 1)});
    }
    const uint32_t lk_rec = mp.code_off + (lookup == 6 ? 0 : 128);
    const std::map<std::string, std::string> lk_defines = {
        {"GGUF_LK_SPLIT", std::to_string(int(split))}, {"GGUF_LK_TABLE", std::to_string(lk_table)},
        {"GGUF_LK_TC", std::to_string(lk_tc)}, {"GGUF_LK_T0", std::to_string(lk_t0)},
        {"GGUF_LK_TOKEN", std::to_string(LK_TOKEN)}, {"GGUF_LK_PAGE", std::to_string(mp.bytes)},
        {"GGUF_LK_REC", std::to_string(lk_rec)}, {"GGUF_LK_VARIANT", std::to_string(lookup ? lookup : 1)},
        {"GGUF_ROWS_SPLIT", std::to_string(int(a.split))}, {"GGUF_ROWS_KBLK", std::to_string(int(a.kblk))},
        {"GGUF_ROWS_KPAIR", std::to_string(int(a.kpair != 0))}};
    const uint32_t xa = t.x.buffer()->address(), oa = out.buffer()->address();
    const uint32_t records = t.records.buffer()->address();
    const uint32_t table = t.table ? t.table->buffer()->address() : 0;

    std::vector<uint32_t> act_ct = {ks, chunk, passes};
    TensorAccessorArgs(*t.x.buffer()).append_to(act_ct);
    if (!shared.senders.empty()) {
        shared.act = CreateMetaliumKernel(
            program, "gguf_linear_rows_act_reader", core_ranges(shared.senders),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_ct,
                               .defines = {{"GGUF_ROWS_KBLK", std::to_string(int(a.kblk))},
                                           {"GGUF_ROWS_KPAIR", std::to_string(int(a.kpair != 0))}}});
    }
    for (uint32_t s = 0; s < shared.senders.size(); s++) {
        std::vector<uint32_t> act_args = {xa, rows};
        if (a.kblk) {
            act_args.insert(act_args.end(), {kb->mg, kb->mc, kb->kb});
        }
        if (a.kpair) {  // the input's K tiles a row block, this sender's first (its half's)
            act_args.insert(act_args.end(), {kt, sender_block[s] / a.kpair * ks});
        }
        SetRuntimeArgs(program, shared.act, shared.senders[s], act_args);
    }

    std::map<std::string, std::string> reader_defines = lk_defines;
    reader_defines.insert({{"GGUF_RD_RUNS", "1"}, {"GGUF_LK_NC", std::to_string(lk_nc)},
                           {"GGUF_RD_KBLK", std::to_string(int(a.kblk))}});
    shared.reader = CreateMetaliumKernel(program, "gguf_linear_reader", compute, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1,
        .compile_args = {P, code_bytes, f.scale_rows * 64u, mp.bytes, mp.soff, mp.spage, batch, mp.nraw, mp.nf16,
                         mp.code_off, lookup},
        .defines = reader_defines});
    std::map<std::string, std::string> compute_defines = lk_defines;
    compute_defines.insert({{"GGUF_FMT", std::to_string(f.id)}, {"GGUF_LK_NC", std::to_string(lk_nc)}});
    std::vector<UnpackToDestMode> unpack_to_dest;
    if (a.kblk) {  // the partials go to DEST in fp32 (not through SrcA's TF32)
        unpack_to_dest.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        unpack_to_dest[tt::CBIndex::c_25] = UnpackToDestMode::UnpackToDestFp32;
        if (a.kpair) {
            unpack_to_dest[tt::CBIndex::c_18] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    shared.compute = CreateMetaliumKernel(program, "gguf_linear_rows_compute", compute, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .dst_full_sync_en = false,
        .unpack_to_dest_mode = unpack_to_dest,
        .compile_args = {uint32_t(f.G), uint32_t(f.cpp), ks, chunk, npass, passes}, .defines = compute_defines});
    std::vector<uint32_t> writer_ct = {ks, chunk, ring, free_sems[0], slot_sems[0], npass, passes};
    TensorAccessorArgs(*t.x.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    std::map<std::string, std::string> writer_defines = lk_defines;
    writer_defines.insert({{"GGUF_LK_NC", std::to_string(lk_nc + lk_tc + lk_t0)}, {"GGUF_LK_P", std::to_string(P)},
                           {"GGUF_ROWS_PART_SEM", std::to_string(part_sems.empty() ? 0 : part_sems[0])}});
    shared.writer = CreateMetaliumKernel(program, "gguf_linear_rows_writer", core_ranges(with_collector),
                                         DataMovementConfig{.processor = DataMovementProcessor::RISCV_0,
                                                            .noc = NOC::NOC_0, .compile_args = writer_ct,
                                                            .defines = writer_defines});
    const uint32_t cores = shared.cores.size();
    std::vector<uint32_t> args;
    for (uint32_t s = 0; s < shared.senders.size(); s++) {
        const CoreCoord v = device->worker_core_from_logical_core(shared.senders[s]);
        const uint32_t b = sender_block[s];
        args = {1, xa, oa};
        args.insert(args.end(), rects[b].begin(), rects[b].end());
        args.insert(args.end(), {others[b], uint32_t(v.x), uint32_t(v.y), rows, 0, 0, out_nt});
        args.insert(args.end(), a.split ? 6 : 0, 0);
        args.insert(args.end(), a.kblk ? 2 : 0, 0);
        args.insert(args.end(), a.kpair ? 3 : 0, 0);
        args.insert(args.end(), split ? 2 : 0, 0);
        SetRuntimeArgs(program, shared.writer, shared.senders[s], args);
    }
    shared.table_arg = 15 + 6 * a.split + 2 * a.kblk + 3 * (a.kpair != 0);
    for (uint32_t i = 0; i < cores; i++) {
        const CoreCoord c = shared.cores[i];
        const auto & runs = shared.runs[i];
        std::vector<uint32_t> rd = {runs[0][0], records + runs[0][1], 0, table, uint32_t(runs.size())};
        for (const auto & [bank, at, groups, slot] : runs) {
            rd.insert(rd.end(), {bank, records + at, groups});
            rd[2] += groups;
        }
        if (a.kblk) {  // the groups again for each M chunk of the core's range, in K-block order (gguf_linear_reader.cpp)
            const uint32_t chunks = (ranges[i][1] - ranges[i][0] + kb->mc - 1) / kb->mc;
            rd[2] *= chunks;
            rd.insert(rd.end(), {outs[i], kb->kb / f.G, ks / f.G});
        }
        SetRuntimeArgs(program, shared.reader, c, rd);
        SetRuntimeArgs(program, shared.compute, c, compute_args[i]);
        const CoreCoord v = device->worker_core_from_logical_core(all_senders[block[i]]);
        args = {role[i], xa, oa};
        args.insert(args.end(), rects[block[i]].begin(), rects[block[i]].end());
        args.insert(args.end(), {others[block[i]], uint32_t(v.x), uint32_t(v.y), rows, outs[i], n0s[i], out_nt});
        if (a.split) {  // head: the next core finishes nothing of ours, we finish its tail; tail: the previous core
            const bool head = partners[i][0], tail = partners[i][1];
            const CoreCoord next = device->worker_core_from_logical_core(shared.cores[head ? i + 1 : i]);
            const CoreCoord prev = device->worker_core_from_logical_core(shared.cores[tail ? i - 1 : i]);
            args.insert(args.end(), {uint32_t(head), uint32_t(next.x), uint32_t(next.y), uint32_t(tail),
                                     uint32_t(prev.x), uint32_t(prev.y)});
        }
        if (a.kblk) {  // the core's row blocks
            args.insert(args.end(), {ranges[i][0], ranges[i][1]});
        }
        if (a.kpair) {  // its K half, its partner (the other half's core with the same N tiles)
            const uint32_t half = i >= cores / 2;
            const CoreCoord partner = device->worker_core_from_logical_core(shared.cores[(i + cores / 2) % cores]);
            args.insert(args.end(), {half, uint32_t(partner.x), uint32_t(partner.y)});
        }
        if (split) {  // the level table: a copy in every bank
            args.insert(args.end(), {table, runs[0][0]});
        }
        if (role[i] == 2) {  // a sender that computes: its half's chunk order and first K tile (the activation reader's)
            args.insert(args.end(), {kb->mc, kb->kb, kt, uint32_t(i >= cores / 2) * ks});
        }
        SetRuntimeArgs(program, shared.writer, c, args);
    }
    return {std::move(program), std::move(shared)};
}

void GgufLinearRowsProgramFactory::override_runtime_arguments(cached_program_t & cached, const operation_attributes_t &,
                                                              const tensor_args_t & t, Tensor & out) {
    const shared_variables_t & s = cached.shared_variables;
    const uint32_t xa = t.x.buffer()->address(), oa = out.buffer()->address();
    const uint32_t rows = t.x.padded_shape().volume() / t.x.padded_shape()[-1] / 32;
    const uint32_t records = t.records.buffer()->address();
    const uint32_t table = t.table ? t.table->buffer()->address() : 0;
    for (const CoreCoord & sender : s.senders) {
        auto & act = GetRuntimeArgs(cached.program, s.act, sender);
        act[0] = xa;
        act[1] = rows;
        auto & col = GetRuntimeArgs(cached.program, s.writer, sender);
        col[1] = xa;
        col[2] = oa;
        col[11] = rows;
    }
    for (size_t i = 0; i < s.cores.size(); i++) {
        auto & rd = GetRuntimeArgs(cached.program, s.reader, s.cores[i]);
        rd[1] = records + s.runs[i][0][1];
        rd[3] = table;
        for (size_t r = 0; r < s.runs[i].size(); r++) {
            rd[5 + 3 * r + 1] = records + s.runs[i][r][1];
        }
        GetRuntimeArgs(cached.program, s.compute, s.cores[i])[1] = rows;
        auto & wr = GetRuntimeArgs(cached.program, s.writer, s.cores[i]);
        wr[1] = xa;
        wr[2] = oa;
        wr[11] = rows;
        if (t.table) {
            wr[s.table_arg] = table;
        }
    }
}

}  // namespace

bool gguf_linear_supports(ggml_type type, int64_t n, int64_t k) {
    return gguf_format_of(type) != nullptr && gguf_records_size(type, n, k) != 0;
}

uint64_t gguf_linear_l1_bytes(ggml_type type, int64_t k, uint32_t per_call, uint32_t rows) {
    const uint32_t held = per_call ? 2 : 1;  // experts: two groups' row blocks and partials
    const uint32_t act_page = per_call == 0 && matmul_rows(std::min(rows, 32u)) <= 16 ? 1024 : 2048;
    return decode_l1_bytes(*gguf_format_of(type), k / 32, held, held * MAX_PARTS, 1, per_call, act_page);
}

std::vector<std::vector<gguf_segment>> dense_segments(ggml_type type, uint32_t nt, uint32_t kt, CoreCoord grid, bool stack,
                                                      std::vector<uint32_t> & bounds, bool * light_applied = nullptr);

std::vector<uint32_t> gguf_linear_dense_items(ggml_type type, int64_t n, int64_t k, uint32_t grid_x, uint32_t grid_y,
                                              size_t * collector) {
    const CoreCoord grid(grid_x, grid_y);
    std::vector<uint32_t> bounds;
    const auto segs = dense_segments(type, uint32_t(n / 32), uint32_t(k / 32), grid, false, bounds);
    std::vector<uint32_t> items;
    std::vector<CoreCoord> cores;
    for (uint32_t i = 0; i < segs.size(); i++) {
        cores.emplace_back(i % grid.x, i / grid.x);
        items.push_back(bounds[i + 1] - bounds[i]);
    }
    *collector = act_collector(cores, grid);
    return items;
}

uint64_t gguf_linear_call_l1_bytes(const gguf_linear_weight & w, uint32_t rows) {
    const gguf_linear_plan & p = *w.plan;
    const gguf_format & f = *gguf_format_of(p.type);
    if (rows > 32 && ((p.rows_split && rows <= ROWS_SPLIT_MAX[lookup_of(f.id).variant != 0]) || p.rows_npass > 0 ||
                      kblk_of(p, (rows + 31) / 32, p.grid).has_value())) {  // L1: same either form
        return ROWS_L1;
    }
    const uint32_t act_page = matmul_rows(std::min(rows, 32u)) <= 16 ? 1024 : 2048;
    return decode_l1_bytes(f, p.k / 32, 1, plan_parts(p), 1, 0, act_page);
}

// A weight's segments over the grid (plan_segments), with the dense op's collector lightened where the writer prepares
// the scale blocks. `stack`: an expert stack, a GLU pair placement or the collector share off (an even split).
std::vector<std::vector<gguf_segment>> dense_segments(ggml_type type, uint32_t nt, uint32_t kt, CoreCoord grid, bool stack,
                                                      std::vector<uint32_t> & bounds, bool * light_applied) {
    const gguf_format & f = *gguf_format_of(type);
    const uint32_t gpu = kt / f.G;
    gguf_linear_plan p{type, nt * 32, kt * 32};
    p.segments = plan_segments(nt, gpu, grid.x * grid.y, MAX_PARTS + 1, bounds);
    if (!stack) {
        // The dense op's activation collector also answers its own writer's scale preparation while it streams the
        // activation, so with writer preparation its decode waits ~55 cycles a K tile of the activation (measured, q5_K,
        // p150b 12x10): it takes that many tiles fewer, COLLECTOR_KT_TILES a K tile.
        gguf_linear_plan even = p;
        for (uint32_t i = 0; i < even.segments.size(); i++) {
            even.cores.emplace_back(i % grid.x, i / grid.x);
            even.items.push_back(bounds[i + 1] - bounds[i]);
        }
        if (writer_prep(even, f, true) && even.cores.size() > 1) {
            const double tiles = double(nt) * kt / even.cores.size();
            const double share = std::clamp(1.0 - COLLECTOR_KT_TILES * kt / tiles, 0.05, 1.0);
            const auto light = [&](uint32_t c) {
                std::vector<CoreCoord> cores;
                for (uint32_t i = 0; i < c; i++) {
                    cores.emplace_back(i % grid.x, i / grid.x);
                }
                return uint32_t(act_collector(cores, grid));
            };
            p.segments = plan_segments(nt, gpu, grid.x * grid.y, MAX_PARTS + 1, bounds, light, share);
            if (light_applied != nullptr) {
                *light_applied = share < 1.0;
            }
        }
    }
    return p.segments;
}

gguf_linear_plan gguf_linear_make_plan(distributed::MeshDevice * device, ggml_type type, int64_t n, int64_t k,
                                       bool stack, bool glu_pairs, bool collector_share, bool prep_split) {
    TT_FATAL(gguf_linear_supports(type, n, k), "gguf_linear: no decoder for {} [{}, {}]", ggml_type_name(type), n, k);
    const gguf_format & f = *gguf_format_of(type);
    gguf_linear_plan p{type, uint32_t(n), uint32_t(k)};
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t nt = n / 32, kt = k / 32, gpu = kt / f.G, gbytes = f.scale_rows * 64 + f.G / f.cpp * f.code_bytes;
    p.grid = grid;
    std::vector<uint32_t> bounds;
    p.segments = dense_segments(type, nt, kt, grid, stack || glu_pairs || !collector_share, bounds, &p.collector_light);
    if (glu_pairs && nt % 2 == 0) {
        // A fused gate_up stack under the GLU epilogue: its N tiles placed in the order 0, nt / 2, 1, nt / 2 + 1, ..., so the
        // gate tile and the up tile of an output pair sit in neighbouring regions of one bank and a stacked GLU call's core
        // reads both near it (stacked_plan_of); every reader of the plan takes its segments' tiles as they are.
        for (auto & ss : p.segments) {
            for (gguf_segment & s : ss) {
                s.n = s.n % 2 == 0 ? s.n / 2 : nt / 2 + s.n / 2;
            }
        }
    }
    for (uint32_t i = 0; i < p.segments.size(); i++) {
        p.cores.emplace_back(i % grid.x, i / grid.x);
        p.items.push_back(bounds[i + 1] - bounds[i]);
    }
    // Each core takes the closest DRAM bank (Manhattan distance from the bank's adjacent worker) that still has room.
    const auto adjacent =
        device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0, distributed::MeshCoordinate(0, 0));
    p.banks = adjacent.size();
    for (uint32_t b = 0; b < p.banks; b++) {
        p.adjacent.push_back(adjacent.at(b));
    }
    TT_FATAL(p.banks == device->allocator()->get_num_banks(BufferType::DRAM), "gguf_linear: DRAM banks {} != {}",
             p.banks, device->allocator()->get_num_banks(BufferType::DRAM));
    const uint32_t room = (p.cores.size() + p.banks - 1) / p.banks;
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;  // distance, core, bank
    for (uint32_t i = 0; i < p.cores.size(); i++) {
        for (uint32_t b = 0; b < p.banks; b++) {
            const CoreCoord a = adjacent.at(b);
            pairs.emplace_back(std::abs(int(p.cores[i].x) - int(a.x)) + std::abs(int(p.cores[i].y) - int(a.y)), i, b);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    // A bank's regions one after another, each the core's groups, 64-byte aligned (a DRAM read's source)
    p.bank.assign(p.cores.size(), UINT32_MAX);
    p.offset.assign(p.cores.size(), 0);
    std::vector<uint32_t> used(p.banks, 0), bytes(p.banks, 0);
    for (const auto & [d, i, b] : pairs) {
        if (p.bank[i] == UINT32_MAX && used[b] < room) {
            p.bank[i] = b;
            p.offset[i] = bytes[b];
            used[b]++;
            bytes[b] += round_up(p.items[i] * gbytes, 64);
        }
    }
    if (stack && stack_near(type)) {
        // An expert stack: the cores in bank order (row-major within a bank), so a stacked call's run of items sits in
        // one or two banks and its core can be near them (stacked_plan_of).
        std::vector<uint32_t> order(p.cores.size());
        for (uint32_t i = 0; i < order.size(); i++) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return p.bank[a] < p.bank[b]; });
        std::vector<CoreCoord> cores;
        std::vector<uint32_t> bank;
        for (const uint32_t i : order) {
            cores.push_back(p.cores[i]);
            bank.push_back(p.bank[i]);
        }
        p.cores = cores;
        p.bank = bank;
        bytes.assign(p.banks, 0);
        for (uint32_t i = 0; i < p.cores.size(); i++) {
            p.offset[i] = bytes[p.bank[i]];
            bytes[p.bank[i]] += round_up(p.items[i] * gbytes, 64);
        }
    }
    p.page = *std::max_element(bytes.begin(), bytes.end());

    // Prefill over the grid less the collector: whole N tiles, as many per pass as fit L1 beside two activation
    // chunks; the K split when no core takes more than four N tiles (half-sync DEST of fp32 tiles).
    const uint32_t ncomp = grid.x * grid.y - 1, P = f.G / f.cpp;
    const merged_page mp = merged_page_of(f);
    const lookup lk = lookup_of(f.id);
    p.rows_nl = (nt + ncomp - 1) / ncomp;
    int64_t l1 = int64_t(ROWS_L1) - mp.bytes * 4 * P * (P == 1 ? BATCH : 1);
    l1 -= (P > 1 ? 3 * mp.spage : 0) + (f.code_bytes % 64 ? 2 * P * f.code_bytes : 0);
    l1 -= (lk.variant ? 2 * 2 * 16 + 4 * lk.entries + 64 : 0) + 2 * 2048 * act_chunk(kt, ROWS_CHUNK);
    const int64_t whole = l1 - 2048 * 2 * p.rows_nl;
    p.rows_npass = whole < 0 ? 0 : std::min<int64_t>({p.rows_nl, whole / (2048 * kt), 4});
    p.rows_passes = p.rows_npass ? (p.rows_nl + p.rows_npass - 1) / p.rows_npass : 0;
    // K split: each core holds its items' decoded tiles, up to four N tiles' outputs and the fp32 partials
    uint32_t most = 0;
    p.rows_split = true;
    for (const auto & ss : plan_segments(nt, gpu, ncomp, 2, bounds)) {
        p.rows_split &= std::count_if(ss.begin(), ss.end(), [](const gguf_segment & s) { return s.role != 3; }) <= 4;
    }
    for (size_t i = 0; i + 1 < bounds.size(); i++) {
        most = std::max(most, bounds[i + 1] - bounds[i]);
    }
    p.rows_split &= l1 - 2048 * 2 * 4 - 3 * 2 * 4096 - int64_t(2048) * most * f.G >= 0;
    p.prep_split = prep_split && !stack && writer_prep(p, f, true);
    p.placement = ttsl::hash::hash_objects_with_default_seed(p.cores, p.bank, p.offset, p.items, p.segments, p.page,
                                                             p.prep_split);
    return p;
}

size_t gguf_linear_device_bytes(distributed::MeshDevice * device, ggml_type type, int64_t n, int64_t k,
                                int64_t experts, bool collector_share) {
    const gguf_linear_plan p = gguf_linear_make_plan(device, type, n, k, experts > 1, false, collector_share);
    return size_t(experts) * p.banks * p.page + size_t(p.banks) * gguf_level_table(type).size() * 2;
}

namespace {

// GGML_METALIUM_GGUF_UPLOAD_HASH=1: one line per uploaded shard with a hash of its packed words (the bytes sent to the
// device), to compare uploads between builds.
void upload_hash_print(const char * label, ggml_type type, int64_t n, int64_t k, int64_t experts, size_t shard,
                       const uint32_t * words, size_t count) {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_GGUF_UPLOAD_HASH");
    if (!on) {
        return;
    }
    uint64_t h = 0x243F6A8885A308D3ull ^ count;
    size_t i = 0;
    for (; i + 2 <= count; i += 2) {
        h = (h ^ (uint64_t(words[i]) | uint64_t(words[i + 1]) << 32)) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    if (i < count) {
        h = (h ^ words[i]) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: gguf upload '{}' {} [{}, {}] x{} shard {}: {} words hash {:016x}", label ? label : "",
                 ggml_type_name(type), k, n, experts, shard, count, h);
}

}  // namespace

namespace {

TensorSpec row_major(uint32_t rows, uint32_t columns) {
    return TensorSpec(ttnn::Shape({1, 1, rows, columns}),
                      TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
}

// The host records of each shard, placed as plan p puts them in its chip's DRAM banks.
std::vector<Tensor> pack_records(const gguf_linear_plan & p, ggml_type type, const std::vector<const void *> & shards,
                                 int64_t n, int64_t k, int64_t experts, const char * label, unsigned threads) {
    const gguf_format & f = *gguf_format_of(type);
    const size_t gbytes = f.scale_rows * 64 + f.G / f.cpp * f.code_bytes;
    const size_t weight_bytes = ggml_row_size(type, k) * n;
    const uint32_t rows = uint32_t(experts) * p.banks;
    const size_t cores = p.cores.size(), words = size_t(rows) * p.page / 4;
    // Each core's items in its compute order, in its region of its bank's page: row e * banks + bank of an interleaved
    // buffer lands in that bank, expert e's page `page` bytes after expert e - 1's. A region runs to the next larger
    // offset in its bank (or the page end) and is zero past its items; of cores at one offset (all but one without
    // items) the one with the most items zeroes it. Bank bytes before the first region are zero.
    std::vector<size_t> held(cores, 0);
    for (size_t i = 0; i < cores; i++) {
        for (const gguf_segment & s : p.segments[i]) {
            held[i] += size_t(s.k1 - s.k0) * gbytes;
        }
    }
    std::vector<uint32_t> region_end(cores, p.page), bank_first(p.banks, p.page);
    std::vector<bool> zeroes(cores, true);
    for (size_t i = 0; i < cores; i++) {
        bank_first[p.bank[i]] = std::min(bank_first[p.bank[i]], p.offset[i]);
        for (size_t j = 0; j < cores; j++) {
            if (j == i || p.bank[j] != p.bank[i]) {
                continue;
            }
            if (p.offset[j] > p.offset[i]) {
                region_end[i] = std::min(region_end[i], p.offset[j]);
            } else if (p.offset[j] == p.offset[i] && std::make_pair(held[j], j) > std::make_pair(held[i], i)) {
                zeroes[i] = false;
            }
        }
        TT_FATAL(p.offset[i] + held[i] <= region_end[i], "gguf_linear: core {}'s items overrun its region", i);
    }
    for (size_t i = 0; i < cores; i++) {
        TT_FATAL(zeroes[i] || held[i] == 0, "gguf_linear: cores share the region at bank {} offset {}", p.bank[i],
                 p.offset[i]);
    }
    std::vector<std::shared_ptr<uint32_t[]>> buffers;
    for (size_t c = 0; c < shards.size(); c++) {
        buffers.emplace_back(new uint32_t[words]);
        for (uint32_t row = 0; row < rows; row++) {
            std::memset(reinterpret_cast<uint8_t *>(buffers[c].get()) + size_t(row) * p.page, 0, bank_first[row % p.banks]);
        }
    }
    // the cores of every expert of every shard pack their segments straight into place, spread over the threads
    const size_t tasks = shards.size() * size_t(experts) * cores;
    const auto fill = [&](size_t first, size_t last) {
        for (size_t t = first; t < last; t++) {
            const size_t c = t / (size_t(experts) * cores), e = t / cores % size_t(experts), i = t % cores;
            uint8_t * const row = reinterpret_cast<uint8_t *>(buffers[c].get()) + (e * p.banks + p.bank[i]) * p.page;
            const uint8_t * blocks = static_cast<const uint8_t *>(shards[c]) + e * weight_bytes;
            uint8_t * at = row + p.offset[i];
            for (const gguf_segment & s : p.segments[i]) {
                if (s.k1 > s.k0) {
                    gguf_pack_groups(type, blocks, n, k, s.n, s.k0, s.k1, at);
                    at += size_t(s.k1 - s.k0) * gbytes;
                }
            }
            if (zeroes[i]) {
                std::memset(at, 0, size_t(row + region_end[i] - at));
            }
        }
    };
    const size_t workers = std::clamp<size_t>(threads, 1, tasks);
    if (workers == 1) {
        fill(0, tasks);
    } else {
        std::vector<std::thread> pool;
        for (size_t w = 0; w < workers; w++) {
            pool.emplace_back(fill, tasks * w / workers, tasks * (w + 1) / workers);
        }
        for (std::thread & worker : pool) {
            worker.join();
        }
    }
    std::vector<Tensor> hosts;
    for (size_t c = 0; c < shards.size(); c++) {
        uint32_t * data = buffers[c].get();
        upload_hash_print(label, type, n, k, experts, c, data, words);
        hosts.emplace_back(HostBuffer(ttsl::Span<uint32_t>(data, words), MemoryPin(std::shared_ptr<void>(buffers[c], data))),
                           row_major(rows, p.page / 4));
    }
    return hosts;
}

// one chip's shard each: every chip's plan is the same, so its records sit at the same address on each
Tensor host_records(distributed::MeshDevice * device, const std::vector<Tensor> & hosts) {
    return hosts.size() == 1 ? hosts[0] : ttnn::distributed::from_host_shards(hosts, device->shape(), 2);
}

}  // namespace

gguf_linear_weight gguf_linear_upload(distributed::MeshDevice * device, ggml_type type,
                                      const std::vector<const void *> & shards, int64_t n, int64_t k, int64_t experts,
                                      const char * label, unsigned threads, bool collector_share, bool prep_split) {
    TT_FATAL(shards.size() == 1 || shards.size() == device->shape().mesh_size(),
             "gguf_linear: {} shards on a mesh of {} chips", shards.size(), device->shape().mesh_size());
    auto plan = std::make_shared<const gguf_linear_plan>(
        gguf_linear_make_plan(device, type, n, k, experts > 1, gguf_linear_glu_pairs(label, n, experts), collector_share,
                              prep_split));
    const gguf_linear_plan & p = *plan;
    gguf_linear_weight w{plan, host_records(device, pack_records(p, type, shards, n, k, experts, label, threads)).to_device(device),
                         std::nullopt, uint32_t(experts)};
    const std::vector<uint16_t> levels = gguf_level_table(type);
    if (!levels.empty()) {  // row b of [banks, entries / 2] lands in bank b at the same address
        std::vector<uint32_t> rows(size_t(p.banks) * levels.size() / 2);
        for (uint32_t b = 0; b < p.banks; b++) {
            std::memcpy(rows.data() + size_t(b) * levels.size() / 2, levels.data(), levels.size() * 2);
        }
        w.table = Tensor::from_vector(std::move(rows), row_major(p.banks, levels.size() / 2), device);
    }
    return w;
}

void gguf_linear_write(const gguf_linear_weight & w, const std::vector<const void *> & shards, int64_t n, int64_t k,
                       int64_t experts, const char * label, unsigned threads) {
    const gguf_linear_plan & p = *w.plan;
    distributed::MeshDevice * device = w.records.device();
    TT_FATAL(p.n == n && p.k == k && w.experts == experts, "gguf_linear: a write of [{}, {}] x{} into records of [{}, {}] x{}",
             k, n, experts, p.k, p.n, w.experts);
    TT_FATAL(shards.size() == 1 || shards.size() == device->shape().mesh_size(),
             "gguf_linear: {} shards on a mesh of {} chips", shards.size(), device->shape().mesh_size());
    Tensor records = w.records;
    ttnn::copy_to_device(host_records(device, pack_records(p, p.type, shards, n, k, experts, label, threads)), records);
}

size_t gguf_linear_record_bytes(ggml_type type) {
    const gguf_format & f = *gguf_format_of(type);
    return f.scale_rows * 64 + f.G / f.cpp * f.code_bytes;
}

std::vector<gguf_record_at> gguf_linear_record_map(const gguf_linear_plan & p) {
    const size_t gbytes = gguf_linear_record_bytes(p.type), groups = p.k / 32 / gguf_format_of(p.type)->G;
    std::vector<gguf_record_at> records;
    std::vector<uint8_t> seen(p.n / 32 * groups, 0);
    for (size_t i = 0; i < p.cores.size(); i++) {
        size_t at = size_t(p.bank[i]) * p.page + p.offset[i];
        for (const gguf_segment & s : p.segments[i]) {
            for (uint32_t g = s.k0; g < s.k1; g++, at += gbytes) {
                seen[size_t(s.n) * groups + g]++;
                records.push_back({at, s.n, g});
            }
        }
    }
    TT_FATAL(std::all_of(seen.begin(), seen.end(), [](uint8_t c) { return c == 1; }),
             "gguf_linear: the placement does not hold each item once");
    return records;
}

gguf_linear_weight gguf_linear_upload_words(distributed::MeshDevice * device, std::shared_ptr<const gguf_linear_plan> plan,
                                            uint32_t experts, std::vector<uint32_t> words) {
    const gguf_linear_plan & p = *plan;
    TT_FATAL(gguf_level_table(p.type).empty() && words.size() == size_t(experts) * p.banks * p.page / 4,
             "gguf_linear: {} words of {} records for {} experts", words.size(), ggml_type_name(p.type), experts);
    const Tensor host(HostBuffer(std::move(words)), row_major(experts * p.banks, p.page / 4));
    return gguf_linear_weight{std::move(plan), host.to_device(device), std::nullopt, experts};
}

std::vector<uint8_t> gguf_linear_unplace(const gguf_linear_plan & p, uint32_t experts, const std::vector<uint32_t> & words) {
    const gguf_format & f = *gguf_format_of(p.type);
    TT_FATAL(gguf_unpack_refusal(p.type) == nullptr, "gguf_linear: no readback for {}: {}", ggml_type_name(p.type),
             gguf_unpack_refusal(p.type));
    TT_FATAL(words.size() == size_t(experts) * p.banks * p.page / 4, "gguf_linear: {} words read back, expected {}",
             words.size(), size_t(experts) * p.banks * p.page / 4);
    const size_t gbytes = f.scale_rows * 64 + f.G / f.cpp * f.code_bytes, groups = p.k / 32 / f.G;
    const size_t weight_bytes = ggml_row_size(p.type, p.k) * p.n;
    const uint8_t * bytes = reinterpret_cast<const uint8_t *>(words.data());
    std::vector<uint8_t> records(weight_bytes), out(size_t(experts) * weight_bytes);
    for (uint32_t e = 0; e < experts; e++) {
        std::vector<uint8_t> seen(p.n / 32 * groups, 0);
        for (size_t i = 0; i < p.cores.size(); i++) {
            const uint8_t * at = bytes + (size_t(e) * p.banks + p.bank[i]) * p.page + p.offset[i];
            for (const gguf_segment & s : p.segments[i]) {
                for (uint32_t g = s.k0; g < s.k1; g++, at += gbytes) {
                    const size_t item = size_t(s.n) * groups + g;
                    seen[item]++;
                    std::memcpy(records.data() + item * gbytes, at, gbytes);
                }
            }
        }
        TT_FATAL(std::all_of(seen.begin(), seen.end(), [](uint8_t c) { return c == 1; }),
                 "gguf_linear: the placement does not hold each item once");
        // N tiles unpack apart: split them over a few threads
        const size_t tiles = p.n / 32, workers = std::clamp<size_t>(std::thread::hardware_concurrency() / 4, 1, std::min<size_t>(tiles, 8));
        const size_t tile_bytes = weight_bytes / tiles;
        std::vector<std::thread> pool;
        for (size_t w = 0; w < workers; w++) {
            const size_t first = tiles * w / workers, last = tiles * (w + 1) / workers;
            pool.emplace_back([&, first, last] {
                gguf_unpack(p.type, records.data() + first * tile_bytes, int64_t(32 * (last - first)), p.k,
                            out.data() + e * weight_bytes + first * tile_bytes);
            });
        }
        for (std::thread & worker : pool) {
            worker.join();
        }
    }
    return out;
}

gguf_linear_weight gguf_linear_upload(distributed::MeshDevice * device, ggml_type type, const void * blocks, int64_t n,
                                      int64_t k, int64_t experts, bool collector_share, bool prep_split) {
    return gguf_linear_upload(device, type, std::vector<const void *>{blocks}, n, k, experts, nullptr, 1, collector_share,
                              prep_split);
}

ttnn::Tensor gguf_linear(const ttnn::Tensor & x, const gguf_linear_weight & w) {
    const gguf_linear_plan & p = *w.plan;
    return ttnn::device_operation::detail::launch<GgufLinearDeviceOperation>(
        operation_attributes_t{&p, int(p.type), p.n, p.k, false},
        tensor_args_t{x, w.records, w.table, std::nullopt, std::nullopt});
}

ttnn::Tensor gguf_linear(const ttnn::Tensor & x, const gguf_linear_weight & w, const ttnn::Tensor & addend) {
    const gguf_linear_plan & p = *w.plan;
    operation_attributes_t a{&p, int(p.type), p.n, p.k, false};
    a.addend = true;
    return ttnn::device_operation::detail::launch<GgufLinearDeviceOperation>(
        a, tensor_args_t{x, w.records, w.table, std::nullopt, addend});
}

ttnn::Tensor gguf_linear_experts(const ttnn::Tensor & x, const ttnn::Tensor & sticks, uint32_t call,
                                 const gguf_linear_weight & w, uint64_t l1_budget) {
    const gguf_linear_plan & p = *w.plan;
    const uint32_t per_call = sticks.padded_shape()[-1], kt = p.k / 32;
    const bool shared = x.padded_shape().volume() == uint64_t(32) * p.k && per_call > 1;
    const uint64_t resident_bytes = decode_l1_bytes(*gguf_format_of(p.type), kt, shared ? 1 : per_call,
                                                    per_call * plan_parts(p), per_call, per_call);
    return ttnn::device_operation::detail::launch<GgufLinearDeviceOperation>(
        operation_attributes_t{&p, int(p.type), p.n, p.k, false, w.experts, per_call, call, shared,
                               resident_bytes <= l1_budget},
        tensor_args_t{x, w.records, w.table, sticks, std::nullopt});
}

ttnn::Tensor gguf_linear_experts_token(const ttnn::Tensor & x, const ttnn::Tensor & sticks,
                                       const gguf_linear_weight & w, uint64_t l1_budget) {
    const gguf_linear_plan & p = *w.plan;
    const uint32_t slots = sticks.padded_shape()[-1], rows = x.logical_shape().volume() / p.k;
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    bool stacked = slots > 1 && decode_l1_bytes(*gguf_format_of(p.type), p.k / 32, 1, MAX_PARTS, 1, slots) <= l1_budget;
    if (stacked) {
        for (const auto & r : stacked_runs(p, stacked_plan_of(p, slots, grid))) {
            stacked &= r.size() <= MAX_RUNS;
        }
    }
    if (stacked) {
        return ttnn::device_operation::detail::launch<GgufLinearDeviceOperation>(
            operation_attributes_t{&p, int(p.type), p.n, p.k, false, w.experts, slots, 0, true, false, true,
                                   rows == slots},
            tensor_args_t{x, w.records, w.table, sticks, std::nullopt});
    }
    // a row block per slot (its row, or the one row every slot reads), and the slots' rows back together
    const ttnn::Tensor blocks = rows == 1 ? x : ttnn::reshape(x, ttnn::Shape({1, slots, 1, p.k}));
    return ttnn::reshape(gguf_linear_experts(blocks, sticks, 0, w, l1_budget), ttnn::Shape({1, 1, slots, p.n}));
}

bool gguf_linear_glu_supports(int64_t n) {
    return n > 0 && n % 64 == 0;
}

bool gguf_linear_glu_pairs(const char * label, int64_t n, int64_t experts) {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_GGUF_GLU", true);  // as the gguf_glu lowering (compiler.cpp)
    const std::string_view name = label != nullptr ? label : "", suffix = "ffn_gate_up_exps.weight";
    return on && experts > 1 && gguf_linear_glu_supports(n) && name.size() >= suffix.size() &&
           name.substr(name.size() - suffix.size()) == suffix;
}

namespace {

// The stacked GLU call of `slots` slots of w (sticks: none for one weight), or nullopt where its buffers do not fit
// `l1_budget` or a core would read more runs than the reader holds.
std::optional<ttnn::Tensor> stacked_glu(const ttnn::Tensor & x, const std::optional<ttnn::Tensor> & sticks, uint32_t slots,
                                        const gguf_linear_weight & w, gguf_glu act, uint64_t l1_budget) {
    const gguf_linear_plan & p = *w.plan;
    if (act == gguf_glu::none || !gguf_linear_glu_supports(p.n)) {
        return std::nullopt;
    }
    const uint32_t rows = x.logical_shape().volume() / p.k;
    if (rows != 1 && rows != slots) {
        return std::nullopt;
    }
    // c_18 a pair a partial, c_20 a pair, and c_17's second tile
    const uint64_t bytes = decode_l1_bytes(*gguf_format_of(p.type), p.k / 32, 1, 2 * GLU_PARTS, 2, sticks ? slots : 0) + 4096;
    if (bytes > l1_budget) {
        return std::nullopt;
    }
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    for (const auto & r : stacked_runs(p, stacked_plan_of(p, slots, grid, true), true)) {
        if (r.size() > MAX_RUNS) {
            return std::nullopt;
        }
    }
    // as gguf_linear_experts_token's stacked call: x's one row block every slot reads (shared)
    operation_attributes_t a{&p, int(p.type), p.n, p.k, false, sticks ? w.experts : 0, slots, 0, true, false, true,
                             rows == slots && slots > 1};
    a.glu = static_cast<uint32_t>(act);
    return ttnn::device_operation::detail::launch<GgufLinearDeviceOperation>(
        a, tensor_args_t{x, w.records, w.table, sticks, std::nullopt});
}

}  // namespace

std::optional<ttnn::Tensor> gguf_linear_experts_token_glu(const ttnn::Tensor & x, const ttnn::Tensor & sticks,
                                                          const gguf_linear_weight & w, gguf_glu act, uint64_t l1_budget) {
    return stacked_glu(x, sticks, sticks.padded_shape()[-1], w, act, l1_budget);
}

std::optional<ttnn::Tensor> gguf_linear_glu(const ttnn::Tensor & x, const gguf_linear_weight & w, gguf_glu act,
                                            uint64_t l1_budget) {
    if (w.experts != 1) {
        return std::nullopt;
    }
    return stacked_glu(x, std::nullopt, 1, w, act, l1_budget);
}

std::optional<gguf_rows_kblk> gguf_linear_rows_kblk_plan(ggml_type type, uint32_t n, uint32_t k, uint32_t rows,
                                                         uint32_t gx, uint32_t gy, uint32_t kpair) {
    if (!gguf_linear_supports(type, n, k)) {
        return std::nullopt;
    }
    gguf_linear_plan p{type, n, k};
    return kblk_of(p, rows, CoreCoord(gx, gy), kpair);
}

namespace {

// The K-blocked form where the N-pass form has no plan (one decoded N tile does not fit L1: it would run the decode op per
// row block) or K is long (>= 256 tiles: the N-pass form decodes all of K up front); measured slower than the N-pass form
// at shorter K (11-19), so not there unless a test forces it.
bool rows_kblk(const ttnn::Tensor & x, const gguf_linear_plan & p, bool split, std::optional<bool> form) {
    return !split && form.value_or(p.rows_npass == 0 || p.k / 32 >= KBLK_MIN_KT) &&
           x.device()->arch() == tt::ARCH::BLACKHOLE &&
           kblk_of(p, (x.logical_shape().volume() / p.k + 31) / 32, x.device()->compute_with_storage_grid_size()).has_value();
}

bool rows_split(const ttnn::Tensor & x, const gguf_linear_plan & p) {
    return p.rows_split &&
           x.logical_shape().volume() / p.k <= ROWS_SPLIT_MAX[lookup_of(gguf_format_of(p.type)->id).variant != 0];
}

}  // namespace

uint32_t gguf_linear_rows_senders(const ttnn::Tensor & x, const gguf_linear_weight & w, uint32_t want,
                                  std::optional<bool> form, std::string * why) {
    const gguf_linear_plan & p = *w.plan;
    if (want == 0 || !rows_kblk(x, p, rows_split(x, p), form)) {
        return 0;
    }
    const uint32_t row_blocks = (x.logical_shape().volume() / p.k + 31) / 32;
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    if (want == 1) {
        // two blocks a half where no core then takes more N tiles than with one and no sender computes (a computing
        // sender's own reads slow its block's stream: Qwen3.8 ffn_down on 11x10 744 µs vs 715 with one block a half)
        const auto one = kblk_of(p, row_blocks, grid, 1, why), two = kblk_of(p, row_blocks, grid, 2);
        const bool two_streams_only = two && std::none_of(two->cores.begin(), two->cores.end(), [&](const auto & c) {
            return std::any_of(two->blocks.begin(), two->blocks.end(),
                               [&](const auto & r) { return c[0] == r[0] && c[1] == r[1]; });
        });
        return two_streams_only && (!one || two->nl <= one->nl) ? 4 : one ? 2 : 0;
    }
    TT_FATAL(want % 2 == 0, "gguf_linear_rows: K-paired senders {} not even", want);
    return kblk_of(p, row_blocks, grid, want / 2, why) ? want : 0;
}

ttnn::Tensor gguf_linear_rows(const ttnn::Tensor & x, const gguf_linear_weight & w, std::optional<bool> form,
                              uint32_t senders) {
    const gguf_linear_plan & p = *w.plan;
    const uint32_t m = x.logical_shape().volume() / p.k;
    const bool split = rows_split(x, p);
    const uint32_t row_blocks = (m + 31) / 32;
    const bool kblk = rows_kblk(x, p, split, form);
    if (split || kblk || p.rows_npass > 0) {
        operation_attributes_t a{&p, int(p.type), p.n, p.k, split};
        a.kblk = kblk;
        a.kblk_rows = kblk ? row_blocks : 0;
        a.kpair = gguf_linear_rows_senders(x, w, senders, form) / 2;
        return ttnn::device_operation::detail::launch<GgufLinearRowsDeviceOperation>(
            a, tensor_args_t{x, w.records, w.table, std::nullopt, std::nullopt});
    }
    // One decoded N tile of this K does not fit L1: the decode op per row block (each decodes the whole weight), of 16
    // rows where a 32-row block's activation does not fit the device's L1 budget.
    const IDevice & device = *x.device();
    const uint64_t budget =
        device.l1_size_per_core() - device.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint32_t block = gguf_linear_call_l1_bytes(w, 32) <= budget ? 32 : 16;
    std::vector<ttnn::Tensor> blocks;
    for (uint32_t r = 0; r < m; r += block) {
        const std::array<uint32_t, 4> begin = {0, 0, r, 0}, end = {1, 1, std::min(m, r + block), p.k}, step = {1, 1, 1, 1};
        blocks.push_back(gguf_linear(ttnn::slice(x, begin, end, step), w));
    }
    return blocks.size() == 1 ? blocks[0] : ttnn::concat(blocks, 2);
}

}  // namespace ttggml
