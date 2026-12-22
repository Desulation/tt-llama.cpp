// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "policy-attention.hpp"

// Where the per-pass "[trace eager / capture / recapture / replay]" stats lines go: straight to stderr under
// GGML_METALIUM_TRACE_STATS, since a host's log callback may keep only errors (llama-bench's does, and the admission
// runner's warm_replay rows parse these lines from it); the logger at DEBUG otherwise.
inline bool ggml_metalium_trace_stats_to_stderr(bool trace_stats)
{
    return trace_stats;
}

// GGML_METALIUM_TRACE_VERIFY with GGML_METALIUM_TRACE_VERIFY_EVERY=N: a key's replay is checked against an eager rerun of the
// same pass on its first replay and every Nth after (`replay` counts from 1); N <= 1 checks every replay.
inline bool ggml_metalium_trace_verify_due(uint64_t replay, uint64_t every)
{
    return every <= 1 || replay % every == 1;
}

// Where the diagnostics under GGML_METALIUM_PRINT_REJECTED_OPS go (REJECT / PROBE lines, refusal reasons, "path <p> taken",
// the admission's non-admitted paths): straight to stderr under the switch, read by the admission runner's census and KL rows
// from llama-completion, llama-bench and llama-perplexity alike; the logger at DEBUG otherwise.
inline bool ggml_metalium_diagnostics_to_stderr(bool print_rejected_ops)
{
    return print_rejected_ops;
}

// --- Trace state retention ---------------------------------------------------------------------------
// The trace machinery keeps one state per graph content: eager on the first pass, captured on the second, replayed from
// the third. Warm-up states (not captured yet) are retired least recently used beyond a budget. A decode step with CPU
// fallbacks or a host KV cache is many splits, each its own graph, so the budget must cover the whole step or every
// state is retired before its second pass and nothing captures: it rises to the working set a returning graph needed
// (the pool at its retirement plus the graphs that arrived since) plus the floor, and never falls. Retirement records
// older than GGML_METALIUM_TRACE_STEP_PASSES_MAX passes are forgotten. A step captures as a whole in graph order: a
// state captures only after a pass since the budget last rose, else splits that survived the old budget would capture
// before the ones that came back.
constexpr size_t GGML_METALIUM_TRACE_WARMUP_STATES_FLOOR = 256;
constexpr uint64_t GGML_METALIUM_TRACE_STEP_PASSES_MAX = 16384;

inline size_t ggml_metalium_trace_warmup_budget(size_t current, size_t working_set) {
    if (working_set == 0) {
        return current;
    }
    const size_t covered = std::min(working_set, static_cast<size_t>(GGML_METALIUM_TRACE_STEP_PASSES_MAX));
    return std::max(current, covered + GGML_METALIUM_TRACE_WARMUP_STATES_FLOOR);
}

struct ggml_metalium_trace_warmup_retention {
    struct record {
        uint64_t last_used;   ///< pass serial of the graph's last sighting
        uint64_t arrivals;    ///< graphs that had arrived without a state when it was retired
        size_t pool;          ///< warm-up states the pool held then
        bool warmup;          ///< a warm-up state retired from a full pool; false: a captured trace evicted
    };
    size_t budget = GGML_METALIUM_TRACE_WARMUP_STATES_FLOOR;
    uint64_t budget_serial = 0;                      ///< pass serial the budget last rose at
    uint64_t arrivals = 0;                           ///< graphs that arrived without a state, each taking a warm-up slot
    std::unordered_map<uint64_t, record> evicted;    ///< graph key -> its retirement

    bool settled(uint64_t previous_pass) const {
        return previous_pass >= budget_serial;
    }

    // `warmup` false: a captured trace was evicted, so its return says nothing of the warm-up pool and is not learned
    // from; the record only tells it from a new graph. It still takes a warm-up slot and counts as an arrival.
    void retired(uint64_t key, uint64_t last_used, uint64_t pass_serial, bool warmup = true) {
        evicted[key] = record{last_used, arrivals, budget, warmup};
        if (evicted.size() > 2 * GGML_METALIUM_TRACE_STEP_PASSES_MAX) {
            const uint64_t horizon =
                pass_serial > GGML_METALIUM_TRACE_STEP_PASSES_MAX ? pass_serial - GGML_METALIUM_TRACE_STEP_PASSES_MAX : 0;
            for (auto it = evicted.begin(); it != evicted.end();) {
                it = it->second.last_used < horizon ? evicted.erase(it) : std::next(it);
            }
        }
    }

    // A graph without a state arrives at pass `pass_serial`: if it was retired before, the budget covers its working
    // set. Returns that working set, 0 for a graph never seen or whose record was forgotten.
    size_t arrived(uint64_t key, uint64_t pass_serial) {
        arrivals++;   // every arrival takes a warm-up slot, whatever its record says
        const auto it = evicted.find(key);
        if (it == evicted.end()) {
            return 0;
        }
        const record at_retirement = it->second;
        evicted.erase(it);
        if (!at_retirement.warmup || pass_serial - at_retirement.last_used > GGML_METALIUM_TRACE_STEP_PASSES_MAX) {
            return 0;
        }
        const size_t working_set = at_retirement.pool + static_cast<size_t>(arrivals - at_retirement.arrivals);
        const size_t raised = ggml_metalium_trace_warmup_budget(budget, working_set);
        if (raised > budget) {
            budget = raised;
            budget_serial = pass_serial;
        }
        return working_set;
    }
};

// --- Program cache bound -------------------------------------------------------------------------------
// tt-metal's program cache (one per mesh, shared by every backend on it) evicts nothing, so a server meeting new shapes
// loses that memory for good. The backend measures the kernel binaries before a pass that follows new entries and
// flushes the cache past the bound (GGML_METALIUM_PROGRAM_CACHE_MAX_BYTES, default 1/256 of the device's DRAM, 0 none),
// releasing every trace and warm-up state on the mesh first. A flush waits GGML_METALIUM_PROGRAM_CACHE_FLUSH_PASSES
// passes after the last one, but never past GGML_METALIUM_PROGRAM_CACHE_CEILING times the bound.
constexpr uint64_t GGML_METALIUM_PROGRAM_CACHE_DRAM_SHARE = 256;
constexpr uint64_t GGML_METALIUM_PROGRAM_CACHE_FLUSH_PASSES = 4096;
constexpr uint64_t GGML_METALIUM_PROGRAM_CACHE_CEILING = 2;

struct ggml_metalium_program_cache_bound {
    uint64_t max_bytes = 0;   ///< 0: no bound
    uint64_t min_flush_passes = GGML_METALIUM_PROGRAM_CACHE_FLUSH_PASSES;
    uint64_t passes = 0;      ///< graph passes on the mesh
    uint64_t flushed_at = 0;  ///< `passes` at the last flush
    uint64_t flushes = 0;

    bool flush_before_pass(uint64_t bytes) {
        passes++;
        if (max_bytes == 0 || bytes <= max_bytes) {
            return false;
        }
        const bool waiting = flushes > 0 && passes - flushed_at < min_flush_passes;
        if (waiting && bytes / GGML_METALIUM_PROGRAM_CACHE_CEILING <= max_bytes) {
            return false;
        }
        flushes++;
        flushed_at = passes;
        return true;
    }
};

// --- Trace intermediate reservation -------------------------------------------------------------------
// A captured trace bakes the address of every DRAM buffer its ops allocated during capture, including composite-op
// temporaries and results the release schedule frees after their last reader. tt-metal does not reserve the ranges such
// a buffer freed, so a buffer allocated after the capture and alive at a replay is overwritten. The backend reserves
// those ranges for the trace's life with placeholder buffers the trace state owns; this is the plan that places them.
// No public API places a buffer at an address, so the plan leans on the allocator (FreeListOpt, SearchPolicy::FIRST)
// putting a bottom-up request at the start of the lowest-address free block that fits, and checks every landing. First
// the whole requests, largest block first, each of exactly its block's size: every free block with a hazardous byte,
// plus the hazard-free blocks a later request could land in (decoys). Then every block that is not one hazardous run is
// split, highest address first: its placeholder is released and its hazardous runs and gaps requested ascending, so
// each lands at its own range. Gaps, decoys and tails are free again afterwards; what stays is exactly the hazardous
// bytes of the free blocks. Hazards are read off the allocator's events and the free blocks off the allocator after the
// capture.
struct ggml_metalium_dram_range {
    uint64_t begin;   ///< per-bank address, inclusive
    uint64_t end;     ///< exclusive
    uint64_t size() const { return end - begin; }
    bool intersects(const ggml_metalium_dram_range & other) const { return begin < other.end && other.begin < end; }
    bool operator==(const ggml_metalium_dram_range & other) const { return begin == other.begin && end == other.end; }
};

inline std::vector<ggml_metalium_dram_range> ggml_metalium_dram_ranges_merge(std::vector<ggml_metalium_dram_range> ranges) {
    std::sort(ranges.begin(), ranges.end(),
              [](const ggml_metalium_dram_range & a, const ggml_metalium_dram_range & b) { return a.begin < b.begin; });
    std::vector<ggml_metalium_dram_range> merged;
    for (const ggml_metalium_dram_range & r : ranges) {
        if (r.size() == 0) {
            continue;
        }
        if (!merged.empty() && r.begin <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, r.end);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

inline std::vector<ggml_metalium_dram_range> ggml_metalium_dram_free_ranges(
        std::vector<ggml_metalium_dram_range> allocated, uint64_t base, uint64_t end) {
    std::vector<ggml_metalium_dram_range> free;
    if (base >= end) {
        return free;
    }
    uint64_t cursor = base;
    for (const ggml_metalium_dram_range & a : ggml_metalium_dram_ranges_merge(std::move(allocated))) {
        if (a.begin >= end) {
            break;
        }
        if (a.end <= cursor) {
            continue;
        }
        if (a.begin > cursor) {
            free.push_back({cursor, a.begin});
        }
        cursor = a.end;
        if (cursor >= end) {
            return free;
        }
    }
    free.push_back({cursor, end});
    return free;
}

inline uint64_t ggml_metalium_dram_ranges_bytes(const std::vector<ggml_metalium_dram_range> & ranges) {
    uint64_t bytes = 0;
    for (const ggml_metalium_dram_range & r : ranges) {
        bytes += r.size();
    }
    return bytes;
}

struct ggml_metalium_trace_plug {
    ggml_metalium_dram_range block;
    uint64_t bytes;
    bool operator==(const ggml_metalium_trace_plug & other) const { return block == other.block && bytes == other.bytes; }
};

// One split request: `range` of `block`, made after the block's whole placeholder is released, ascending within the
// block, so under lowest-address first fit each lands at range.begin. `keep`: a hazardous run, held for the trace's
// life; else the gap before the next run, a decoy released after the plan. Bytes above a block's last run are never
// requested.
struct ggml_metalium_trace_split {
    ggml_metalium_dram_range block;
    ggml_metalium_dram_range range;
    bool keep;
    bool operator==(const ggml_metalium_trace_split & other) const { return block == other.block && range == other.range && keep == other.keep; }
};

// The requests in order: `whole` first, largest block first (every free block with a hazardous byte, and every decoy);
// then `split`, block by block from the highest down, each block's requests ascending. A placeholder stays for the
// trace's life when it holds a hazardous byte; the others are decoys, released once every request is placed.
struct ggml_metalium_trace_reserve_plan {
    std::vector<ggml_metalium_trace_plug> whole;
    std::vector<ggml_metalium_trace_split> split;
    uint64_t floor = 0;   ///< the smallest request; a free block below it cannot take one and is left alone
    uint64_t top = 0;     ///< the end of the highest hazardous block; no free block at or above it is requested
    bool empty() const { return whole.empty(); }
};

inline std::vector<ggml_metalium_dram_range> ggml_metalium_trace_hazard_runs(
        const ggml_metalium_dram_range & block, const std::vector<ggml_metalium_dram_range> & hazards) {
    std::vector<ggml_metalium_dram_range> runs;
    for (const ggml_metalium_dram_range & h : hazards) {
        if (block.intersects(h)) {
            runs.push_back({std::max(h.begin, block.begin), std::min(h.end, block.end)});
        }
    }
    return ggml_metalium_dram_ranges_merge(std::move(runs));
}

inline uint64_t ggml_metalium_trace_reserve_bound(
        const std::vector<ggml_metalium_dram_range> & free, const std::vector<ggml_metalium_dram_range> & hazards) {
    uint64_t bytes = 0;
    for (const ggml_metalium_dram_range & block : free) {
        for (const ggml_metalium_dram_range & run : ggml_metalium_trace_hazard_runs(block, hazards)) {
            bytes += run.size();
        }
    }
    return bytes;
}

inline ggml_metalium_trace_reserve_plan ggml_metalium_trace_plan_reserve(
        std::vector<ggml_metalium_dram_range> free, const std::vector<ggml_metalium_dram_range> & hazards) {
    ggml_metalium_trace_reserve_plan plan;
    std::sort(free.begin(), free.end(),
              [](const ggml_metalium_dram_range & a, const ggml_metalium_dram_range & b) { return a.begin < b.begin; });
    std::vector<std::pair<ggml_metalium_dram_range, std::vector<ggml_metalium_dram_range>>> partial;   // block, runs; highest first
    std::vector<ggml_metalium_dram_range> requested;
    uint64_t need = UINT64_MAX;
    for (auto it = free.rbegin(); it != free.rend(); ++it) {
        const ggml_metalium_dram_range & block = *it;
        std::vector<ggml_metalium_dram_range> runs = ggml_metalium_trace_hazard_runs(block, hazards);
        if (runs.empty()) {
            if (block.size() >= need) {
                requested.push_back(block);   // a decoy: a request made above it could land here
            }
            continue;
        }
        if (need == UINT64_MAX) {
            plan.top = block.end;   // the highest hazardous block: nothing above it is requested
        }
        requested.push_back(block);
        uint64_t smallest = block.size();
        if (runs.size() != 1 || !(runs.front() == block)) {
            uint64_t cursor = block.begin;
            for (const ggml_metalium_dram_range & run : runs) {
                if (run.begin > cursor) {
                    smallest = std::min(smallest, run.begin - cursor);
                }
                smallest = std::min(smallest, run.size());
                cursor = run.end;
            }
            partial.emplace_back(block, std::move(runs));
        }
        need = std::min(need, smallest);
    }
    if (requested.empty()) {
        return plan;   // nothing the capture freed is free now
    }
    plan.floor = need;
    for (const auto & [block, runs] : partial) {
        uint64_t cursor = block.begin;
        for (const ggml_metalium_dram_range & run : runs) {
            if (run.begin > cursor) {
                plan.split.push_back({block, {cursor, run.begin}, false});
            }
            plan.split.push_back({block, run, true});
            cursor = run.end;
        }
    }
    std::sort(requested.begin(), requested.end(), [](const ggml_metalium_dram_range & a, const ggml_metalium_dram_range & b) {
        return a.size() != b.size() ? a.size() > b.size() : a.begin < b.begin;
    });
    for (const ggml_metalium_dram_range & block : requested) {
        plan.whole.push_back({block, block.size()});
    }
    return plan;
}

// --- Eager allocation failure while traces are retained -----------------------------------------------------
// A retained trace holds DRAM for its life (command buffer, outputs the release schedule unbound, ranges its capture
// allocated and freed). On a nearly full device those holdings fragment the free DRAM, and tt-metal's allocator ends
// the process when an eager op asks for a block larger than the largest free one. The running graph wins over a
// retained trace (a cache of a command stream that can be captured again): an allocation refused in an eager pass, or
// in a capture pass before it is abandoned, evicts retained traces, least recently used first, until the request fits
// the largest free block, then retries once. The request is read off the allocator's std::runtime_error, `Out of
// Memory: Not enough space to allocate <size> B <DRAM|L1|TRACE> buffer across <n> banks, where each bank needs to store
// <per bank> B, but bank size is <b> B (allocated: <a> B, free: <f> B, largest free block: <l> B)`, and the room off
// its statistics, re-read after every eviction. Only DRAM bank manager refusals are recovered (a trace holds no L1; a
// TRACE refusal is served from the same statistics); `... after considering dependencies ...` parses false and is
// fatal, as no sub-devices are opened. A capture pass judges the room after its undo freed the pass's own results,
// which the retry allocates again, so its fit is `per_bank` plus that footprint (`reserve`); an eager node or host
// transfer has a reserve of 0.

enum class ggml_metalium_dram_request_kind { dram, trace };

constexpr std::string_view GGML_METALIUM_ALLOC_GUARD_PREFIX = "Metalium allocation guard: ";

struct ggml_metalium_dram_request {
    ggml_metalium_dram_request_kind kind = ggml_metalium_dram_request_kind::dram;
    uint64_t bytes = 0;                ///< device-wide
    uint64_t per_bank = 0;             ///< per bank: the contiguous block the request needs in every bank
    uint32_t banks = 0;
    uint64_t free_per_bank = 0;        ///< as the message printed them; 0 when absent
    uint64_t largest_free_block = 0;
    bool guarded = false;              ///< the allocation guard's refusal ("Allocation guard", below): the allocator was not asked
};

inline bool ggml_metalium_parse_dram_out_of_memory(std::string_view what, ggml_metalium_dram_request & request) {
    static constexpr std::string_view head = "Out of Memory: Not enough space to allocate ";
    const size_t at = what.find(head);
    if (at == std::string_view::npos) {
        return false;
    }
    std::string_view rest = what.substr(at + head.size());
    auto number = [&](uint64_t & value) {
        const std::from_chars_result r = std::from_chars(rest.data(), rest.data() + rest.size(), value);
        if (r.ec != std::errc() || r.ptr == rest.data()) {
            return false;
        }
        rest.remove_prefix(static_cast<size_t>(r.ptr - rest.data()));
        return true;
    };
    auto literal = [&](std::string_view text) {
        if (rest.substr(0, text.size()) != text) {
            return false;
        }
        rest.remove_prefix(text.size());
        return true;
    };
    ggml_metalium_dram_request parsed;
    if (!number(parsed.bytes) || !literal(" B ")) {
        return false;
    }
    const size_t type_end = rest.find(' ');
    if (type_end == std::string_view::npos) {
        return false;
    }
    const std::string_view type = rest.substr(0, type_end);
    if (type == "DRAM") {
        parsed.kind = ggml_metalium_dram_request_kind::dram;
    } else if (type == "TRACE") {
        parsed.kind = ggml_metalium_dram_request_kind::trace;
    } else {
        return false;
    }
    rest.remove_prefix(type_end);
    uint64_t banks = 0;
    if (!literal(" buffer across ") || !number(banks) || !literal(" banks, where each bank needs to store ") || !number(parsed.per_bank)
        || !literal(" B") || banks == 0 || banks > UINT32_MAX || parsed.per_bank == 0) {
        return false;
    }
    parsed.banks = static_cast<uint32_t>(banks);
    constexpr std::string_view guard = GGML_METALIUM_ALLOC_GUARD_PREFIX;
    parsed.guarded = at >= guard.size() && what.substr(at - guard.size(), guard.size()) == guard;
    static constexpr std::string_view free_head = "free: ";
    static constexpr std::string_view largest_head = "largest free block: ";
    if (const size_t f = rest.find(free_head); f != std::string_view::npos) {
        std::string_view tail = rest.substr(f + free_head.size());
        std::from_chars(tail.data(), tail.data() + tail.size(), parsed.free_per_bank);
    }
    if (const size_t l = rest.find(largest_head); l != std::string_view::npos) {
        std::string_view tail = rest.substr(l + largest_head.size());
        std::from_chars(tail.data(), tail.data() + tail.size(), parsed.largest_free_block);
    }
    request = parsed;
    return true;
}

// Whether an eager pass that holds `held` L1 results to its end gives them back when an op fails with `what`. Not on a DRAM
// refusal: L1 makes no room there, and the eviction recovery takes it.
inline bool ggml_metalium_warmup_l1_gives_back(std::string_view what, size_t held) {
    ggml_metalium_dram_request request;
    return held != 0 && !ggml_metalium_parse_dram_out_of_memory(what, request);
}

// Trace command buffer below a DRAM high water mark. With trace_region_size 0 a capture's mark is the highest end, per
// bank, of every DRAM buffer allocated or freed between begin_mesh_trace and end_mesh_trace (buffers allocated before
// included); MeshTrace::populate_mesh_buffer places the command buffer top-down and refuses it below the capture's own
// mark or any live trace's mark on the mesh. The mark is a max address, not a range, so the refusal is conservative.
// Only DRAM given back above the mark before the capture begins makes room; a buffer freed inside the window raises the
// mark to its own end. Recovery: metalium_trace_dispatch::recover_trace_overlap.
struct ggml_metalium_trace_overlap {
    uint64_t address = 0;   ///< the refused command buffer's address, per bank
    uint64_t mark = 0;      ///< the mark it is under, as tt-metal printed it: the live traces' highest, or the capture's own (the higher of its two)
    bool live = false;      ///< a live trace's mark; false: the capture's own
};

// A capture pass that loads a program the program cache does not hold (`Cannot load new binaries during trace
// capture.`): an op took another program under capture than in the key's eager pass (e.g. a fused K/V pair placed
// otherwise on the mesh takes the per-token writer). The pass runs eagerly, which compiles it, and the key captures
// again at most this many times; then it runs eagerly for good.
inline constexpr uint32_t ggml_metalium_trace_program_miss_retries = 2;

inline bool ggml_metalium_is_trace_program_miss(std::string_view what) {
    return what.find("Cannot load new binaries during trace capture") != std::string_view::npos;
}

inline bool ggml_metalium_parse_trace_overlap(std::string_view what, ggml_metalium_trace_overlap & overlap) {
    static constexpr std::string_view head = "Trace buffer at address ";
    struct form {
        std::string_view text;     ///< between the address and the first mark
        std::string_view second;   ///< between the first mark and the second; empty: one mark
        bool live;
    };
    static constexpr form forms[] = {
        { " overlaps with DRAM activity captured by another live trace (maximum live trace high water mark: ", {}, true },
        { " overlaps with DRAM activity during trace capture. Allocation high water mark: ", ", Deletion high water mark: ", false },
        { " overlaps with buffers allocated during trace capture (allocation high water mark: ", {}, false },
        { " overlaps with buffers deallocated during trace capture (deletion high water mark: ", {}, false },
    };
    for (size_t at = what.find(head); at != std::string_view::npos; at = what.find(head, at + head.size())) {
        std::string_view rest = what.substr(at + head.size());
        auto number = [&](uint64_t & value) {
            const std::from_chars_result r = std::from_chars(rest.data(), rest.data() + rest.size(), value);
            if (r.ec != std::errc() || r.ptr == rest.data()) {
                return false;
            }
            rest.remove_prefix(static_cast<size_t>(r.ptr - rest.data()));
            return true;
        };
        auto literal = [&](std::string_view text) {
            if (rest.substr(0, text.size()) != text) {
                return false;
            }
            rest.remove_prefix(text.size());
            return true;
        };
        ggml_metalium_trace_overlap parsed;
        if (!number(parsed.address)) {
            continue;
        }
        const std::string_view after_address = rest;
        for (const form & f : forms) {
            rest = after_address;
            uint64_t second = 0;
            if (!literal(f.text) || !number(parsed.mark) || (!f.second.empty() && (!literal(f.second) || !number(second)))) {
                continue;
            }
            parsed.mark = std::max(parsed.mark, second);
            parsed.live = f.live;
            if (parsed.mark <= parsed.address) {
                break;
            }
            overlap = parsed;
            return true;
        }
    }
    return false;
}

inline bool ggml_metalium_dram_room_above(const std::vector<ggml_metalium_dram_range> & free, uint64_t mark, uint64_t bytes) {
    return bytes != 0 && std::any_of(free.begin(), free.end(),
                                     [&](const ggml_metalium_dram_range & r) { return r.size() >= bytes && r.end - bytes >= mark; });
}

struct ggml_metalium_trace_eviction_candidate {
    uint64_t key;
    uint64_t last_used;
    std::vector<ggml_metalium_dram_range> holds;
    bool live = false;   ///< replayed since the graph in flight's previous pass (ggml_metalium_trace_retained_is_live): the last resort
};

// The keys to evict, least recently used first (equal passes by key, so the plan is deterministic): the first plan
// under which the request and its reserve fit the largest free block. `fits` false: every candidate is listed and the
// request alone still does not fit.
struct ggml_metalium_trace_eviction_plan {
    std::vector<uint64_t> victims;
    bool fits = false;
    uint64_t largest_before = 0;   ///< per bank, before any eviction
    uint64_t largest_after = 0;    ///< per bank, after the evictions listed
};

inline uint64_t ggml_metalium_dram_largest_range(const std::vector<ggml_metalium_dram_range> & ranges) {
    uint64_t largest = 0;
    for (const ggml_metalium_dram_range & r : ranges) {
        largest = std::max(largest, r.size());
    }
    return largest;
}

template <typename Trace>
inline bool ggml_metalium_trace_lru_before(const Trace & a, const Trace & b) {
    return a.last_used != b.last_used ? a.last_used < b.last_used : a.key < b.key;
}

template <typename Iterator>
inline Iterator ggml_metalium_trace_lru_candidate(Iterator begin, Iterator end) {
    Iterator victim = end;
    for (Iterator it = begin; it != end; ++it) {
        if (victim == end || (it->live != victim->live ? !it->live : ggml_metalium_trace_lru_before(*it, *victim))) {
            victim = it;
        }
    }
    return victim;
}

// Which retained traces to evict so a request of `per_bank` bytes in every bank fits the largest free block with
// `reserve` bytes per bank to spare (what the retried pass allocates again before it asks; 0 when nothing was undone):
// stale candidates first, then live ones, each least recently used first, their holdings merged into the free ranges,
// until it fits or none is left. `fits` reports the request alone: the retry is worth a run when it fits, whether or
// not the reserve was met.
inline ggml_metalium_trace_eviction_plan ggml_metalium_trace_plan_evictions(
        std::vector<ggml_metalium_dram_range> free, uint64_t per_bank, uint64_t reserve,
        std::vector<ggml_metalium_trace_eviction_candidate> retained) {
    ggml_metalium_trace_eviction_plan plan;
    free = ggml_metalium_dram_ranges_merge(std::move(free));
    plan.largest_before = plan.largest_after = ggml_metalium_dram_largest_range(free);
    while (plan.largest_after < per_bank + reserve) {
        auto victim = ggml_metalium_trace_lru_candidate(retained.begin(), retained.end());
        if (victim == retained.end()) {
            break;
        }
        free.insert(free.end(), victim->holds.begin(), victim->holds.end());
        free = ggml_metalium_dram_ranges_merge(std::move(free));
        plan.victims.push_back(victim->key);
        retained.erase(victim);
        plan.largest_after = ggml_metalium_dram_largest_range(free);
    }
    plan.fits = plan.largest_after >= per_bank;
    return plan;
}

// The first of `nodes` that writes in place (a computed node with view_src) into a persistent storage root (outside the
// compute buffers) other than by a cache row write (`row_write`), or nullptr. A failed pass's cache row writes land on
// cells llama_decode removes from the memory (seq_rm) and are written again before any reader; nothing undoes the
// in-place K-shift RoPE (llama applies the shift again over the layers rotated before the fault) or a recurrent store's
// write-back.
template <typename Persistent, typename RowWrite>
inline const ggml_tensor * ggml_metalium_unrolled_write(const ggml_tensor * const * nodes, int n_nodes,
                                                        const Persistent & persistent, const RowWrite & row_write) {
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (!ggml_metalium_node_computes(node) || node->view_src == nullptr) {
            continue;
        }
        const ggml_tensor * root = node->view_src;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (persistent(root) && !row_write(node)) {
            return node;
        }
    }
    return nullptr;
}

// Names the refusal: the allocator's, or the guard's. The words keep "Out of Memory", which log scrapers match.
inline const char * ggml_metalium_dram_refusal_words(const ggml_metalium_dram_request & request) {
    return request.guarded ? "Out of Memory predicted by the allocation guard (the allocator was not asked) for" : "the allocator refused";
}

// The status graph_compute returns for a fault that left its node loop. A capture pass never ends there (its faults are
// undone); an eager node's DRAM refusal reaches it after the eviction recovery printed its line:
// GGML_STATUS_ALLOC_FAILED, which llama_decode returns as -2 after removing the ubatch's positions from the memory. A
// step that also wrote a cache or recurrent store in place fails the same way; its line names that write, which the
// removal does not undo, so the caller clears the sequence. nullopt for any other fault: rethrown.
inline std::optional<ggml_status> ggml_metalium_node_loop_fault_status(std::string_view what) {
    ggml_metalium_dram_request request;
    if (!ggml_metalium_parse_dram_out_of_memory(what, request)) {
        return std::nullopt;
    }
    return GGML_STATUS_ALLOC_FAILED;
}

// ggml-alloc resets every compute buffer on every graph allocation: the buffer object and every address in it stay,
// only the extras go and init_tensor makes them again. A captured trace bakes no address such a reset frees (the state
// owns its outputs, input anchors, reserved ranges and constant rows), so a compute buffer's reset keeps the traces
// reading it; a reset of a buffer with any other usage releases them as a freed buffer does; a trace whose capture left
// a live buffer its state does not own (unowned_outputs) goes with the reset. A reallocated buffer is freed, and
// free_buffer releases every trace that read it.
inline bool ggml_metalium_trace_survives_buffer_reset(enum ggml_backend_buffer_usage usage, uint32_t unowned_outputs) {
    return usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE && unowned_outputs == 0;
}

// A replay hit's check of one buffer the trace reads: a moved generation is a reset since the capture, accepted when
// the reset keeps the buffer's addresses (`reset_in_place`), a stale trace otherwise.
inline bool ggml_metalium_trace_buffer_current(uint64_t captured_generation, uint64_t generation, bool reset_in_place) {
    return captured_generation == generation || reset_in_place;
}

// --- Trace capture planning ---------------------------------------------------------------------------
// A capture pass allocates every result of the graph afresh and the trace keeps them for its life, so what it needs
// beyond the eager pass is planned and made room for before the pass begins. Free DRAM at capture time is only a
// snapshot: a capture can still run out mid-pass and is abandoned (metalium_trace_dispatch::abandon_capture).
// The unit that must fit is the step, not one split: CPU fallbacks or a host KV cache make one compute many splits,
// each its own trace replayed once per step. Evicting a live one (`last_used > previous_pass`) for another split's
// capture is a rotation, not room, so only stale traces are evicted, least recently used first.
// The footprint is the held results, plus the pass's temporaries and the reservation over them (a prediction, checked
// by measurement after the capture), plus the command buffer (ggml_metalium_trace_command_bytes_estimate); the largest
// single allocation must fit the largest free block.
// Retained traces count against GGML_METALIUM_TRACE_MAX_BYTES, so a step over the bound is released whole and its
// members tombstoned (ggml_metalium_trace_step_tombstone_for) until the bound changes or a counted key goes: a step
// captures whole or not at all.

constexpr uint64_t GGML_METALIUM_TRACE_COMMAND_BYTES_PER_NODE_DEFAULT = 32 * 1024;

// The command buffer a capture is expected to write: every enqueued program writes dispatch commands, and a node's
// lowering issues from none (a view) to several per row. `programs`: the device programs the latest eager pass enqueued
// (0 when none was counted). With both program counts, the mean per program times the programs; otherwise the mean per
// node (the default before the first capture) times the nodes, or the programs where more were counted.
inline uint64_t ggml_metalium_trace_command_bytes_estimate(uint64_t nodes, uint64_t captured_bytes, uint64_t captured_nodes,
                                                           uint64_t programs = 0, uint64_t captured_programs = 0) {
    if (programs != 0 && captured_programs != 0) {
        return programs * ((captured_bytes + captured_programs - 1) / captured_programs);
    }
    const uint64_t per_node = captured_nodes == 0
        ? GGML_METALIUM_TRACE_COMMAND_BYTES_PER_NODE_DEFAULT
        : (captured_bytes + captured_nodes - 1) / captured_nodes;
    return std::max(nodes, programs) * per_node;
}

struct ggml_metalium_trace_capture_footprint {
    uint64_t planned;   ///< bytes the capture pass needs free when it begins
    uint64_t largest;   ///< the largest single allocation of the pass
};

// `held_bytes`: this graph's results a capture holds (released by a later split or read outside the graph).
// `largest_result_bytes`: the floor of the temporaries term. `temporaries_bytes`: the merged ranges the graph's eager
// pass allocated and freed, the prediction of what the capture's reservation keeps (`largest_temporary_bytes`: the
// largest single buffer).
inline ggml_metalium_trace_capture_footprint ggml_metalium_trace_capture_footprint_for(
        uint64_t held_bytes, uint64_t largest_result_bytes, uint64_t command_bytes, uint64_t temporaries_bytes = 0,
        uint64_t largest_temporary_bytes = 0) {
    return { held_bytes + largest_result_bytes + std::max(largest_result_bytes, temporaries_bytes) + command_bytes,
             std::max({ largest_result_bytes, largest_temporary_bytes, command_bytes }) };
}

inline uint64_t ggml_metalium_trace_capture_held_bytes(uint64_t held_bytes, uint64_t held_inside_bytes,
                                                       uint64_t released_held_bytes) {
    const uint64_t inside = std::min(held_inside_bytes, held_bytes);
    return held_bytes - inside + std::max(inside, released_held_bytes);
}

struct ggml_metalium_trace_retained_buffer {
    uint64_t address;   ///< the buffer's identity: the same address in two traces is one buffer
    uint64_t bytes;
    uint32_t owners;    ///< references alive to it, wherever they are
    uint32_t held;      ///< of them, this trace's own
};

struct ggml_metalium_trace_retained {
    uint64_t key;
    uint64_t last_used;   ///< pass serial of its latest pass; the least recent goes first
    uint64_t bytes;       ///< its command buffer and its reservation, freed by its eviction whatever else it holds
    std::vector<ggml_metalium_trace_retained_buffer> buffers;   ///< the released outputs it holds

    ggml_metalium_trace_retained(uint64_t key, uint64_t last_used, uint64_t bytes,
                                 std::vector<ggml_metalium_trace_retained_buffer> buffers = {})
        : key(key), last_used(last_used), bytes(bytes), buffers(std::move(buffers)) {}
};

// A split as the trace byte bound sees it: its command buffer and reservation, measured for a captured trace, planned
// otherwise. `member`: of the planned graph's step (live in the window when the compute is not known). `tombstoned`:
// holds a standing tombstone, charges nothing. `replayed`: replayed at least once since capture (a trace captured this
// step has not, and a step measured over the bound releases it).
struct ggml_metalium_trace_step_split {
    uint64_t key;
    uint64_t last_used;       ///< pass serial of its latest pass
    bool captured;
    uint64_t command_bytes;   ///< measured (captured) or planned
    uint64_t reserved_bytes;  ///< measured (captured) or planned
    bool replayed = false;    ///< captured: replayed since its capture
    bool member = true;       ///< of the planned graph's step
    bool tombstoned = false;  ///< holds a standing tombstone
};

struct ggml_metalium_trace_step_footprint {
    uint64_t total = 0;      ///< measured + predicted
    uint64_t command = 0;
    uint64_t reserved = 0;
    size_t splits = 0;       ///< the splits counted, the planned one included
    uint64_t measured = 0;   ///< the live retained traces at their measured bytes, the planned split's when captured
    uint64_t predicted = 0;  ///< the step's members not captured at their planned bytes, the planned split's otherwise
};

// What the trace byte bound holds once the step is captured: the live retained traces (seen since the planned graph's
// previous pass) of any step at their measured bytes, the step's members not captured yet at their planned ones, and
// the planned split at `planned_command` + `planned_reserved` (measured when `planned_captured`). Another step's
// uncaptured split and a tombstoned key are not charged.
inline ggml_metalium_trace_step_footprint ggml_metalium_trace_step_bytes(
        const std::vector<ggml_metalium_trace_step_split> & splits, uint64_t previous_pass,
        uint64_t planned_command, uint64_t planned_reserved, bool planned_captured = false) {
    ggml_metalium_trace_step_footprint step;
    const auto add = [&step](uint64_t command, uint64_t reserved, bool measured) {
        step.command += command;
        step.reserved += reserved;
        step.total += command + reserved;
        (measured ? step.measured : step.predicted) += command + reserved;
        step.splits++;
    };
    add(planned_command, planned_reserved, planned_captured);
    for (const ggml_metalium_trace_step_split & split : splits) {
        if (split.last_used <= previous_pass || split.tombstoned) {
            continue;
        }
        if (split.captured) {
            add(split.command_bytes, split.reserved_bytes, true);
        } else if (split.member) {
            add(split.command_bytes, split.reserved_bytes, false);
        }
    }
    return step;
}

constexpr const char * GGML_METALIUM_TRACE_REFUSAL_STEP_BOUND = "the step's traces would exceed the trace byte bound";
constexpr const char * GGML_METALIUM_TRACE_REFUSAL_BLOCK = "its largest allocation does not fit the largest free block";
constexpr const char * GGML_METALIUM_TRACE_REFUSAL_STEP_MEASURED = "its step was measured over the trace byte bound";

// A step measured over the trace byte bound. `keys`: every key the crossing counted (the step's members and the
// established traces of other steps retained live beside it); `release`: traces that go (members captured this step and
// never replayed); `refuse`: members tombstoned, all pointing at one record. `known` accumulates keys over crossings.
// `lifted` is set by the first key that finds the record lifted; every other key drops the record at its next plan: one
// lift per record.
struct ggml_metalium_trace_step_tombstone {
    uint64_t bound = 0;                   ///< GGML_METALIUM_TRACE_MAX_BYTES the step was measured over
    uint64_t measured = 0;                ///< the live retained traces at their measured bytes, the crossing capture included
    uint64_t predicted = 0;               ///< the planned figures of the members not captured (for the record: not judged)
    size_t splits = 0;                    ///< the members of the step counted, the planned one included
    std::unordered_set<uint64_t> keys;    ///< every key counted at the crossing
    std::unordered_set<uint64_t> known;   ///< the keys of this record and of the step's earlier ones
    std::vector<uint64_t> release;        ///< captured this step, never replayed: released
    std::vector<uint64_t> refuse;         ///< tombstoned: eager while the tombstone holds
    bool lifted = false;                  ///< the bound or a counted key changed: the step plans again
};

// The step at a crossing: a stale split and a tombstoned key are not counted; a live captured trace of another step is
// counted and kept; a member is released when captured this step and never replayed, kept when it replayed before the
// step, and tombstoned unless it is such an established trace.
inline ggml_metalium_trace_step_tombstone ggml_metalium_trace_step_tombstone_for(
        const std::vector<ggml_metalium_trace_step_split> & splits, uint64_t previous_pass, uint64_t bound,
        uint64_t key, uint64_t command, uint64_t reserved, bool captured) {
    ggml_metalium_trace_step_tombstone tomb;
    tomb.bound = bound;
    tomb.splits = 1;
    tomb.keys.insert(key);
    tomb.refuse.push_back(key);
    if (captured) {
        tomb.measured += command + reserved;
        tomb.release.push_back(key);
    } else {
        tomb.predicted += command + reserved;
    }
    for (const ggml_metalium_trace_step_split & split : splits) {
        if (split.last_used <= previous_pass || split.tombstoned) {
            continue;   // stale, or holding a tombstone: not counted, not of this judgement
        }
        if (split.captured) {
            tomb.measured += split.command_bytes + split.reserved_bytes;
            tomb.keys.insert(split.key);   // retained live: counted whatever its step
        }
        if (!split.member) {
            continue;   // another step's: an established trace stays, a split not captured is its own step's to judge
        }
        tomb.splits++;
        tomb.keys.insert(split.key);
        if (split.captured) {
            if (!split.replayed) {
                tomb.release.push_back(split.key);
                tomb.refuse.push_back(split.key);
            }
        } else {
            tomb.predicted += split.command_bytes + split.reserved_bytes;
            tomb.refuse.push_back(split.key);
        }
    }
    std::sort(tomb.release.begin(), tomb.release.end());
    std::sort(tomb.refuse.begin(), tomb.refuse.end());
    tomb.known = tomb.keys;
    return tomb;
}

// Holds while the bound is the one the step was measured over and every key the record counted is still there. A key
// gone lifts it (the step shrank or the working set beside it changed); a key joining never does, it can only add to
// what the crossing found over the bound.
inline bool ggml_metalium_trace_tombstone_holds(
        const ggml_metalium_trace_step_tombstone & tomb, uint64_t bound,
        const std::vector<ggml_metalium_trace_step_split> & splits, uint64_t previous_pass, uint64_t key) {
    if (bound != tomb.bound) {
        return false;
    }
    std::unordered_map<uint64_t, const ggml_metalium_trace_step_split *> by_key;
    for (const ggml_metalium_trace_step_split & split : splits) {
        by_key.emplace(split.key, &split);
    }
    for (const uint64_t counted : tomb.keys) {
        if (counted == key) {
            continue;
        }
        const auto it = by_key.find(counted);
        if (it == by_key.end()) {
            return false;
        }
        const ggml_metalium_trace_step_split & split = *it->second;
        if (!(split.member || (split.captured && split.last_used > previous_pass))) {
            return false;
        }
    }
    return true;
}

inline bool ggml_metalium_trace_step_has_prefix(
        const std::vector<ggml_metalium_trace_step_split> & splits, uint64_t previous_pass) {
    for (const ggml_metalium_trace_step_split & split : splits) {
        if (split.last_used > previous_pass && split.member && !split.tombstoned && split.captured && !split.replayed) {
            return true;
        }
    }
    return false;
}

inline bool ggml_metalium_trace_step_crosses_at_plan(bool prefix, const ggml_metalium_trace_step_footprint & step, uint64_t bound) {
    return prefix && step.measured > bound;
}

struct ggml_metalium_trace_capture_decision {
    enum class outcome { capture, evict_then_capture, refuse };
    outcome what;
    std::vector<uint64_t> evict;   ///< evict_then_capture: the keys to evict, least recently used first
    uint64_t short_bytes;          ///< planned bytes and the room kept free over the free DRAM before any eviction; 0 when it fits
    uint64_t freed_bytes;          ///< evict_then_capture: what evicting them frees by this accounting
    const char * reason;           ///< refuse: why; nullptr otherwise
};

inline bool ggml_metalium_trace_retained_is_live(uint64_t last_used, uint64_t previous_pass) {
    return last_used > previous_pass;
}

// `previous_pass`: the planned graph's previous pass serial; `retained`: every captured trace but its own;
// `step_bytes`: what the step's traces would hold under `trace_bound` (0 and no bound: not judged); `kept_free`: what
// the capture leaves free, so a retained trace never takes the room planned for the next step under the schedule.
inline ggml_metalium_trace_capture_decision ggml_metalium_trace_capture_plan(
        uint64_t planned_bytes, uint64_t largest_alloc, uint64_t free_bytes, uint64_t largest_free_block,
        uint64_t previous_pass, std::vector<ggml_metalium_trace_retained> retained,
        uint64_t step_bytes = 0, uint64_t trace_bound = UINT64_MAX, uint64_t kept_free = 0) {
    using outcome = ggml_metalium_trace_capture_decision::outcome;
    const uint64_t needed = planned_bytes > UINT64_MAX - kept_free ? UINT64_MAX : planned_bytes + kept_free;
    const uint64_t short_bytes = needed > free_bytes ? needed - free_bytes : 0;
    if (step_bytes > trace_bound) {
        return { outcome::refuse, {}, short_bytes, 0, GGML_METALIUM_TRACE_REFUSAL_STEP_BOUND };
    }
    if (largest_alloc > largest_free_block) {
        return { outcome::refuse, {}, short_bytes, 0, GGML_METALIUM_TRACE_REFUSAL_BLOCK };
    }
    if (short_bytes == 0) {
        return { outcome::capture, {}, 0, 0, nullptr };
    }
    if (retained.empty()) {
        return { outcome::refuse, {}, short_bytes, 0, "no retained trace to evict" };
    }
    std::vector<ggml_metalium_trace_retained> stale;
    for (ggml_metalium_trace_retained & trace : retained) {
        if (!ggml_metalium_trace_retained_is_live(trace.last_used, previous_pass)) {
            stale.push_back(std::move(trace));
        }
    }
    if (stale.empty()) {
        return { outcome::refuse, {}, short_bytes, 0, "every retained trace was replayed this step" };
    }
    std::sort(stale.begin(), stale.end(), ggml_metalium_trace_lru_before<ggml_metalium_trace_retained>);
    ggml_metalium_trace_capture_decision decision{ outcome::evict_then_capture, {}, short_bytes, 0, nullptr };
    std::unordered_map<uint64_t, uint32_t> references;   // buffer address -> references the traces evicted so far hold
    for (const ggml_metalium_trace_retained & trace : stale) {
        if (decision.freed_bytes >= short_bytes) {
            break;
        }
        uint64_t frees = trace.bytes;
        for (const ggml_metalium_trace_retained_buffer & buffer : trace.buffers) {
            if (references[buffer.address] + buffer.held == buffer.owners) {
                frees += buffer.bytes;
            }
        }
        if (frees == 0) {
            continue;   // its eviction would make no room
        }
        for (const ggml_metalium_trace_retained_buffer & buffer : trace.buffers) {
            references[buffer.address] += buffer.held;
        }
        decision.evict.push_back(trace.key);
        decision.freed_bytes += frees;
    }
    if (decision.freed_bytes < short_bytes) {
        return { outcome::refuse, {}, short_bytes, 0, "evicting every stale retained trace would not make the room" };
    }
    return decision;
}

// --- Trace command buffer slot --------------------------------------------------------------------------------
// end_trace_capture places the command buffer after tt-metal has stopped tracking the window's DRAM marks, top-down,
// and refuses it below the capture's own mark or any live trace's. The slot takes that place before the capture begins:
// a placeholder P = [p, p + U) at the top of the highest free block that holds U (the bound on the command buffer per
// bank) and a fence over every free block above p, so nothing the window allocates or frees lies at or above p. A seat
// is valid when p is at or above every live trace's mark and the free blocks under p hold the pass's own allocations;
// else retained traces are evicted before begin, the highest mark first, and with nothing to evict the pass runs
// eagerly. tt-metal asks its graph hook before its allocator places the command buffer: the slot is freed there when
// the block it frees into then puts the buffer (S per bank) at or above every mark, and with the fences up the buffer
// lands at p + U - S. The fences go after the close. A slot that cannot be handed back stays held and tt-metal decides.

// The DRAM bank manager's free list as FreeListOpt keeps it under SearchPolicy::FIRST, per bank: a request is rounded
// up to the alignment, which is also the least allocation, and placed at the start of the lowest-address free block
// that holds it (bottom-up) or at the end of the highest one (top-down); a freed range merges with the free blocks next
// to it.
struct ggml_metalium_dram_free_list {
    std::vector<ggml_metalium_dram_range> blocks;   ///< free, ascending, merged
    uint64_t alignment = 1;

    std::optional<uint64_t> allocate(uint64_t bytes, bool bottom_up) {
        const uint64_t size = (std::max(bytes, alignment) + alignment - 1) / alignment * alignment;
        auto fits = [size](const ggml_metalium_dram_range & block) { return block.size() >= size; };
        auto block = blocks.end();
        if (bottom_up) {
            block = std::find_if(blocks.begin(), blocks.end(), fits);
        } else if (const auto top = std::find_if(blocks.rbegin(), blocks.rend(), fits); top != blocks.rend()) {
            block = std::prev(top.base());
        }
        if (block == blocks.end()) {
            return std::nullopt;
        }
        const uint64_t address = bottom_up ? block->begin : block->end - size;
        if (bottom_up) {
            block->begin += size;
        } else {
            block->end -= size;
        }
        if (block->size() == 0) {
            blocks.erase(block);
        }
        return address;
    }

    void release(const ggml_metalium_dram_range & range) {
        blocks.push_back(range);
        blocks = ggml_metalium_dram_ranges_merge(std::move(blocks));
    }
};

constexpr uint64_t GGML_METALIUM_TRACE_COMMAND_PAGE_BYTES = 8192;

struct ggml_metalium_trace_command_history {
    uint64_t own = 0;           ///< the key's last command buffer, kept while the key's state lives
    uint64_t family = 0;        ///< the largest captured on the mesh by a graph of the same node and program counts
    uint64_t per_program = 0;   ///< the largest command bytes per program of any capture
};

// U, the slot of a capture of a graph of `nodes` nodes whose eager pass enqueued `programs` programs, per bank: the
// first of the history that is known, else the largest per-program figure over its programs, else the prior per node
// (per program where more were counted), spread over `banks` as the buffer's pages are.
inline uint64_t ggml_metalium_trace_slot_bytes(const ggml_metalium_trace_command_history & history, uint64_t nodes,
                                               uint64_t programs, uint64_t banks) {
    uint64_t bytes = history.own != 0 ? history.own : history.family;
    if (bytes == 0) {
        bytes = history.per_program != 0 && programs != 0 ? history.per_program * programs
                                                          : std::max(nodes, programs) * GGML_METALIUM_TRACE_COMMAND_BYTES_PER_NODE_DEFAULT;
    }
    constexpr uint64_t page = GGML_METALIUM_TRACE_COMMAND_PAGE_BYTES;
    const uint64_t per_bank = banks == 0 ? bytes : (bytes + banks - 1) / banks;
    return (per_bank + page - 1) / page * page + page;
}

enum class ggml_metalium_trace_slot_obstacle {
    none,
    no_block,      ///< no free block holds the slot
    under_mark,    ///< the slot lies under a live trace's mark
    short_below,   ///< the free blocks under the slot do not hold the pass
};

constexpr const char * ggml_metalium_trace_slot_obstacle_text(ggml_metalium_trace_slot_obstacle obstacle) {
    switch (obstacle) {
        case ggml_metalium_trace_slot_obstacle::no_block: return "no free block holds its command buffer slot";
        case ggml_metalium_trace_slot_obstacle::under_mark: return "its command buffer slot lies under a live trace's DRAM high water mark";
        case ggml_metalium_trace_slot_obstacle::short_below: return "the free DRAM under its command buffer slot does not hold the pass";
        case ggml_metalium_trace_slot_obstacle::none: break;
    }
    return "";
}

struct ggml_metalium_trace_slot_seat {
    ggml_metalium_dram_range slot{0, 0};             ///< P: the top U of the highest free block that holds U
    std::vector<ggml_metalium_dram_range> fences;   ///< every free block above P, highest first, each fenced whole
    uint64_t free_below = 0;                         ///< per bank, the free bytes under P
    uint64_t largest_below = 0;                      ///< per bank, the largest free block under P
    ggml_metalium_trace_slot_obstacle obstacle = ggml_metalium_trace_slot_obstacle::no_block;
};

// `live_mark`: the highest mark of the live traces on the mesh; `pass_bytes`, `pass_largest`: per bank, what the pass
// allocates beside its command buffer and its largest single allocation. The fences are listed whatever the obstacle,
// placed highest first, each landing in its own block. The free DRAM under the slot is judged by total and largest
// block, not allocation by allocation, so a window can still run out of room under a valid seat; a `pass_largest` of
// the refused request makes that seat invalid.
inline ggml_metalium_trace_slot_seat ggml_metalium_trace_slot_seat_for(std::vector<ggml_metalium_dram_range> free,
                                                                       uint64_t slot_bytes, uint64_t live_mark,
                                                                       uint64_t pass_bytes, uint64_t pass_largest) {
    ggml_metalium_trace_slot_seat seat;
    free = ggml_metalium_dram_ranges_merge(std::move(free));
    const auto block = std::find_if(free.rbegin(), free.rend(),
                                    [slot_bytes](const ggml_metalium_dram_range & r) { return slot_bytes != 0 && r.size() >= slot_bytes; });
    if (block == free.rend()) {
        return seat;
    }
    seat.slot = { block->end - slot_bytes, block->end };
    for (auto above = free.rbegin(); above != block; ++above) {
        seat.fences.push_back(*above);
    }
    for (auto below = block; below != free.rend(); ++below) {
        const uint64_t bytes = std::min(below->end, seat.slot.begin) - below->begin;
        seat.free_below += bytes;
        seat.largest_below = std::max(seat.largest_below, bytes);
    }
    seat.obstacle = seat.slot.begin < live_mark ? ggml_metalium_trace_slot_obstacle::under_mark
                  : seat.free_below < pass_bytes || seat.largest_below < pass_largest ? ggml_metalium_trace_slot_obstacle::short_below
                  : ggml_metalium_trace_slot_obstacle::none;
    return seat;
}

struct ggml_metalium_trace_slot_candidate {
    uint64_t key;
    uint64_t mark;
    size_t owner;
    uint64_t last_used;
};

template <typename Iterator>
inline Iterator ggml_metalium_trace_slot_victim(Iterator begin, Iterator end) {
    Iterator victim = end;
    for (Iterator it = begin; it != end; ++it) {
        if (victim == end || std::make_tuple(victim->mark, it->owner, it->last_used, it->key) <
                                 std::make_tuple(it->mark, victim->owner, victim->last_used, victim->key)) {
            victim = it;
        }
    }
    return victim;
}

struct ggml_metalium_trace_slot_hand_back {
    bool release = false;
    uint64_t landing = 0;
};

// `free`: the free blocks with the slot held; `command_bytes`: S per bank; `mark`: the highest of the live traces'
// marks and the window's own. The slot is freed when the highest free block that then holds S is the one the slot frees
// into and puts the buffer at or above `mark`; else it stays.
inline ggml_metalium_trace_slot_hand_back ggml_metalium_trace_slot_hand_back_for(std::vector<ggml_metalium_dram_range> free,
                                                                               const ggml_metalium_dram_range & slot,
                                                                               uint64_t command_bytes, uint64_t mark) {
    ggml_metalium_dram_free_list held{ ggml_metalium_dram_ranges_merge(free) };
    ggml_metalium_dram_free_list freed{ std::move(free) };
    freed.release(slot);
    const ggml_metalium_dram_range into = *std::find_if(freed.blocks.begin(), freed.blocks.end(),
        [&slot](const ggml_metalium_dram_range & r) { return r.begin <= slot.begin && slot.end <= r.end; });
    const std::optional<uint64_t> landing = freed.allocate(command_bytes, /*bottom_up*/ false);
    if (landing.has_value() && *landing >= mark && *landing >= into.begin && *landing + command_bytes <= into.end) {
        return { true, *landing };
    }
    return { false, held.allocate(command_bytes, /*bottom_up*/ false).value_or(0) };
}

// --- Trace reservation prediction -------------------------------------------------------------------------------
// The reservation a capture keeps is predicted from a key's eager pass by replaying its allocation log, in order,
// through the allocator's model (ggml_metalium_dram_free_list) from the free blocks at the time of the log. Twice. As
// the pass ran: every modelled address must be the logged one; that is the evidence the model is the allocator for this
// pass, and a log it does not reproduce is no prediction (the key keeps the merged ranges of its eager passes). As the
// next pass, a capture, runs it: from the as-ran end state, each node that rebinds its result frees the previous
// pass's, so a free of a buffer allocated before this pass at node n stands for the free of this pass's result of node
// n of the same footprint; a pass whose every result is matched by exactly one candidate is steady, otherwise the
// merged ranges stand. Frees inside a release scope are not made (a capture holds every result the eager pass released
// there); the command buffer slot is seated on the start state when the capture runs with one, and at the close the
// command buffer lands as the hand-back puts it. The reservation is then the hazardous bytes of the end state's free
// blocks. Figures are per bank (the caller scales by the bank count).
struct ggml_metalium_trace_alloc_event {
    bool allocate = false;                ///< an allocation, else a free
    uint64_t id = 0;                      ///< the buffer across the pass: an allocation and its free share it
    ggml_metalium_dram_range range{0, 0}; ///< the logged footprint (per bank): where the allocator put it
    bool bottom_up = true;                ///< the side the allocation was placed from
    bool held = false;                    ///< a free inside a release scope: a capture holds the buffer instead
    uint32_t node = UINT32_MAX;           ///< the graph node the dispatch ran when the event came (UINT32_MAX: none)
};

struct ggml_metalium_trace_capture_model {
    uint64_t slot_bytes = 0;      ///< U per bank
    uint64_t live_mark = 0;       ///< the highest mark of the live traces on the mesh
    uint64_t command_bytes = 0;   ///< S per bank: the command buffer the close places
};

struct ggml_metalium_trace_reserve_prediction {
    bool reproduced = false;                ///< the replay as the pass ran placed every allocation where the log says
    size_t mismatch = SIZE_MAX;             ///< the first allocation it placed elsewhere (or could not place), an event index
    uint64_t modelled = 0;                  ///< where the model put that allocation (0: no free block held it)
    bool steady = false;                    ///< every result the pass left bound is one a node of the next pass rebinds, unambiguously
    size_t unmatched = 0;                   ///< the results that are not (a pass that is not steady)
    bool tie = false;                       ///< a rebind two results of its node could stand for (a pass that is not steady)
    bool capture_placed = false;            ///< the modelled capture placed every allocation and its command buffer
    uint64_t hazard_bytes = 0;              ///< per bank: the merged ranges the modelled capture allocated and freed
    uint64_t reserve_bytes = 0;             ///< per bank: what its reservation keeps (the prediction)
    uint64_t eager_hazard_bytes = 0;        ///< per bank: the merged ranges the eager pass allocated and freed (the old figure)
};

inline bool ggml_metalium_dram_free_list_take(ggml_metalium_dram_free_list & list, const ggml_metalium_dram_range & range) {
    const auto block = std::find_if(list.blocks.begin(), list.blocks.end(), [&range](const ggml_metalium_dram_range & b) {
        return b.begin <= range.begin && range.end <= b.end;
    });
    if (block == list.blocks.end() || range.size() == 0) {
        return false;
    }
    const ggml_metalium_dram_range before{block->begin, range.begin}, after{range.end, block->end};
    const auto at = list.blocks.erase(block);
    std::vector<ggml_metalium_dram_range> parts;
    if (before.size() != 0) parts.push_back(before);
    if (after.size() != 0) parts.push_back(after);
    list.blocks.insert(at, parts.begin(), parts.end());
    return true;
}

// Whether a key runs one more eager pass before its capture: a deferral, never a refusal. Its first eager pass logged
// for the prediction left none (not steady, or not reproduced by the model) and the capture plan would not take it now
// at the merged ranges (`judge_merged`, read-only, asked only for such a key; a decision that captures only by evicting
// defers as a refusal does). Never a third pass. A key holding a tombstone record never waits.
template <typename JudgeMerged>
inline bool ggml_metalium_trace_capture_waits_for_steady_pass(bool tombstone, bool predicted, uint32_t logged_passes,
                                                              JudgeMerged && judge_merged)
{
    return !tombstone && !predicted && logged_passes == 1 &&
        judge_merged().what != ggml_metalium_trace_capture_decision::outcome::capture;
}

// `capture_start`: the free blocks the capture starts from, the allocator's live free list at capture time (null: the
// eager pass's end state as modelled). Between the two passes the allocator can move what is free (an input's upload, a
// buffer placed and freed outside the graph) without changing the total.
inline ggml_metalium_trace_reserve_prediction ggml_metalium_trace_predict_reserve(
        const std::vector<ggml_metalium_dram_range> & free_at_start, uint64_t alignment,
        const std::vector<ggml_metalium_trace_alloc_event> & events, const ggml_metalium_trace_capture_model & capture,
        const std::vector<ggml_metalium_dram_range> * capture_start = nullptr) {
    ggml_metalium_trace_reserve_prediction prediction;
    ggml_metalium_dram_free_list ran{ggml_metalium_dram_ranges_merge(free_at_start), std::max<uint64_t>(alignment, 1)};
    std::vector<ggml_metalium_dram_range> eager_freed;
    std::unordered_map<uint64_t, size_t> live;   // id -> its allocation's event index, for the pass's buffers alive now
    for (size_t i = 0; i < events.size(); ++i) {
        const ggml_metalium_trace_alloc_event & e = events[i];
        if (e.allocate) {
            const std::optional<uint64_t> address = ran.allocate(e.range.size(), e.bottom_up);
            if (!address.has_value() || *address != e.range.begin) {
                prediction.mismatch = i;
                prediction.modelled = address.value_or(0);
                return prediction;
            }
            live[e.id] = i;
        } else {
            ran.release(e.range);
            const auto it = live.find(e.id);
            if (it != live.end()) {
                if (!e.held) eager_freed.push_back(e.range);
                live.erase(it);
            }
        }
    }
    prediction.reproduced = true;
    prediction.eager_hazard_bytes = ggml_metalium_dram_ranges_bytes(ggml_metalium_dram_ranges_merge(eager_freed));

    // The next pass's rebinds: a free of a buffer allocated before this pass, at node n and outside a release scope,
    // stands for the free of this pass's result of node n of the same footprint (the first in allocation order not
    // yet matched). The pass is steady when every result it leaves bound is matched.
    std::vector<size_t> results;   // event indices of the results, in allocation order
    for (const auto & [id, at] : live) results.push_back(at);
    std::sort(results.begin(), results.end());
    std::vector<bool> matched(results.size(), false);
    std::unordered_map<size_t, size_t> stands_for;   // a pre-pass free's event index -> the result's event index
    {
        std::unordered_set<uint64_t> in_pass;
        for (size_t i = 0; i < events.size(); ++i) {
            const ggml_metalium_trace_alloc_event & e = events[i];
            if (e.allocate) {
                in_pass.insert(e.id);
                continue;
            }
            if (in_pass.count(e.id) != 0 || e.held || e.node == UINT32_MAX) {
                continue;
            }
            size_t candidates = 0, first = results.size();
            for (size_t r = 0; r < results.size(); ++r) {
                const ggml_metalium_trace_alloc_event & result = events[results[r]];
                if (!matched[r] && result.node == e.node && result.range.size() == e.range.size()) {
                    if (candidates++ == 0) first = r;
                }
            }
            if (candidates > 1) {
                prediction.tie = true;   // two results of the node fit the free: which one rebinds is not in the log
            }
            if (candidates != 0) {
                matched[first] = true;
                stands_for[i] = results[first];
            }
        }
    }
    prediction.unmatched = static_cast<size_t>(std::count(matched.begin(), matched.end(), false));
    prediction.steady = prediction.unmatched == 0 && !prediction.tie;
    if (!prediction.steady) {
        return prediction;
    }

    ggml_metalium_dram_free_list model{capture_start != nullptr ? ggml_metalium_dram_ranges_merge(*capture_start) : ran.blocks,
                                       ran.alignment};
    ggml_metalium_trace_slot_seat seat;
    if (capture.slot_bytes != 0) {
        seat = ggml_metalium_trace_slot_seat_for(model.blocks, capture.slot_bytes, capture.live_mark, 0, 0);
        if (seat.slot.size() != 0) {
            for (const ggml_metalium_dram_range & fence : seat.fences) ggml_metalium_dram_free_list_take(model, fence);
            ggml_metalium_dram_free_list_take(model, seat.slot);
        }
    }
    std::unordered_map<uint64_t, ggml_metalium_dram_range> placed;   // id -> where the modelled capture put it
    std::vector<ggml_metalium_dram_range> freed;
    uint64_t mark = 0;   // the window's own: the highest end of every buffer it allocates or frees
    for (size_t i = 0; i < events.size(); ++i) {
        const ggml_metalium_trace_alloc_event & e = events[i];
        if (e.allocate) {
            const std::optional<uint64_t> address = model.allocate(e.range.size(), e.bottom_up);
            if (!address.has_value()) {
                return prediction;   // the capture would not place it: no prediction of a reservation
            }
            const ggml_metalium_dram_range at{*address, *address + e.range.size()};
            placed[e.id] = at;
            mark = std::max(mark, at.end);
            continue;
        }
        if (e.held) {
            placed.erase(e.id);   // held by the capture: stays allocated where it is
            continue;
        }
        const auto it = placed.find(e.id);
        if (it != placed.end()) {
            freed.push_back(it->second);
            mark = std::max(mark, it->second.end);
            model.release(it->second);
            placed.erase(it);
            continue;
        }
        const auto rebind = stands_for.find(i);
        const ggml_metalium_dram_range range = rebind != stands_for.end() ? events[rebind->second].range : e.range;
        mark = std::max(mark, range.end);
        if (rebind != stands_for.end()) model.release(range);
    }
    if (capture.command_bytes != 0) {
        if (seat.slot.size() != 0) {
            const ggml_metalium_trace_slot_hand_back hand_back =
                ggml_metalium_trace_slot_hand_back_for(model.blocks, seat.slot, capture.command_bytes, std::max(capture.live_mark, mark));
            if (hand_back.release) {
                model.release(seat.slot);
            }
            if (!model.allocate(capture.command_bytes, /*bottom_up*/ false).has_value()) {
                return prediction;
            }
            if (!hand_back.release) {
                model.release(seat.slot);
            }
        } else if (!model.allocate(capture.command_bytes, /*bottom_up*/ false).has_value()) {
            return prediction;
        }
    } else if (seat.slot.size() != 0) {
        model.release(seat.slot);
    }
    for (const ggml_metalium_dram_range & fence : seat.fences) {
        if (seat.slot.size() != 0) model.release(fence);
    }
    const std::vector<ggml_metalium_dram_range> hazards = ggml_metalium_dram_ranges_merge(freed);
    prediction.capture_placed = true;
    prediction.hazard_bytes = ggml_metalium_dram_ranges_bytes(hazards);
    prediction.reserve_bytes = ggml_metalium_trace_reserve_bound(model.blocks, hazards);
    return prediction;
}

// --- Allocation guard ---------------------------------------------------------------------------------------------
// tt-metal logs its TT_FATAL before it throws, so a DRAM refusal the backend recovers from still prints the line; the
// guard decides the refusal before the allocator is asked. Exact only while tt-metal asks the thread's graph hook
// before its allocator places a buffer, and DRAM and TRACE refuse a request exactly when no free block holds its need
// (FreeListOpt, no dependent ranges); recheck on a tt-metal bump.

constexpr uint64_t ggml_metalium_alloc_guard_need(uint64_t size_per_bank, uint64_t alignment) {
    const uint64_t unit = alignment == 0 ? 1 : alignment;
    return (std::max(size_per_bank, unit) + unit - 1) / unit * unit;
}

// The DRAM asked of the allocator so far, granted or not, as one hook window counts it; window 0: nobody counts.
struct ggml_metalium_dram_asked {
    uint64_t window = 0;
    uint64_t bytes = 0;
};

// The highest DRAM level of a graph over its start. A level is a walk over the allocator's blocks, so it is read only when
// the requests since the last read could have lifted it over the record; a free only lowers it.
struct ggml_metalium_dram_high_water {
    uint64_t graph_start = 0;   // allocated when the graph in flight began
    uint64_t in_graph = 0;      // the largest excess over graph_start seen in the graph in flight
    uint64_t peak = 0;          // the largest in_graph of any graph so far

    void begin(uint64_t now) {
        graph_start = now;
        in_graph = 0;
        read_at = {};
    }

    template<typename Read> void sample(const ggml_metalium_dram_asked & asked, Read && read) {
        if (asked.window != 0 && asked.window == read_at.window && level + (asked.bytes - read_at.bytes) <= graph_start + in_graph) return;
        level = read();
        read_at = asked;
        if (level > graph_start) {
            in_graph = std::max(in_graph, level - graph_start);
            peak = std::max(peak, in_graph);
        }
    }

private:
    uint64_t level = 0;                  // the last read
    ggml_metalium_dram_asked read_at;    // asked when it was read
};

// GGML_METALIUM_ORDERED_WRITES: a tensor write goes through the same in-order queue as the programs, so it lands after the
// graphs queued before it. Not so with several chips or queues, or with slow dispatch, which has no queue.
constexpr bool ggml_metalium_writes_ordered(bool requested, size_t chips, size_t queues, bool fast_dispatch) {
    return requested && chips == 1 && queues == 1 && fast_dispatch;
}

// The bytes one bank holds of an interleaved buffer of `pages` pages of `page_bytes` (tt-metal's
// calculate_bank_size_spread: the pages dealt round the banks, each page aligned), as the guard needs its block.
constexpr uint64_t ggml_metalium_interleaved_bank_need(uint64_t pages, uint64_t page_bytes, uint64_t banks, uint64_t alignment) {
    const uint64_t unit = alignment == 0 ? 1 : alignment;
    const uint64_t per_bank = pages == 0 || banks == 0 ? 0 : (1 + (pages - 1) / banks) * ((page_bytes + unit - 1) / unit * unit);
    return ggml_metalium_alloc_guard_need(per_bank, alignment);
}

// A whole readback's device route: a TILE result typecast to BFLOAT16 when block float (`tile_pages` pages of
// `tile_page_bytes`), then untilized to ROW_MAJOR (`rows` pages of `row_bytes`). Predicted refused when either block
// exceeds the largest free block of a bank (judged apart: the typecast's block is freed after the untilize); the
// readback then reads the tile pages instead rather than die in the allocator's TT_FATAL.
constexpr bool ggml_metalium_readback_untilize_refused(uint64_t rows, uint64_t row_bytes, uint64_t tile_pages, uint64_t tile_page_bytes,
                                                       uint64_t banks, uint64_t alignment, uint64_t largest_free_block) {
    return ggml_metalium_interleaved_bank_need(rows, row_bytes, banks, alignment) > largest_free_block ||
           (tile_pages != 0 && ggml_metalium_interleaved_bank_need(tile_pages, tile_page_bytes, banks, alignment) > largest_free_block);
}

inline std::string ggml_metalium_alloc_guard_text(uint64_t bytes, std::string_view type, uint64_t banks, uint64_t per_bank, uint64_t bank_size,
                                                  uint64_t allocated, uint64_t free, uint64_t largest) {
    return std::string(GGML_METALIUM_ALLOC_GUARD_PREFIX) + "Out of Memory: Not enough space to allocate " + std::to_string(bytes) + " B " +
        std::string(type) + " buffer across " + std::to_string(banks) + " banks, where each bank needs to store " + std::to_string(per_bank) +
        " B, but bank size is " + std::to_string(bank_size) + " B (allocated: " + std::to_string(allocated) + " B, free: " + std::to_string(free) +
        " B, largest free block: " + std::to_string(largest) + " B)";
}

// GGML_METALIUM_ROW_BUCKET (row-bucket-plan.hpp): unset follows the row_bucket verdict; why a graph runs at its own rows,
// nullptr when the bucket shadow may run. The planner's questions below mark nothing: the compute marks row_bucket and
// kv_bucket for a bucketed pass, row_bucket_warmup for its sweep.
inline const char * ggml_metalium_row_bucket_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::row_bucket, admission,
        "the row-bucket shadow is switched off (GGML_METALIUM_ROW_BUCKET=0)");
}

// GGML_METALIUM_KV_BUCKET (row-bucket-plan.hpp): unset follows the kv_bucket verdict; why a row-bucket shadow reads n_kv
// cells, nullptr when it may read whole steps of cells past them.
inline const char * ggml_metalium_kv_bucket_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::kv_bucket, admission,
        "the K/V cell bucket is switched off (GGML_METALIUM_KV_BUCKET=0)");
}

// GGML_METALIUM_ROW_BUCKET_WARMUP: unset follows the row_bucket_warmup verdict; why a runtime's first short graph runs only its
// own pass, nullptr when it may run at every first-turn bucket first.
inline const char * ggml_metalium_row_bucket_warmup_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::row_bucket_warmup, admission,
        "the row-bucket warm-up sweep is switched off (GGML_METALIUM_ROW_BUCKET_WARMUP=0)");
}
