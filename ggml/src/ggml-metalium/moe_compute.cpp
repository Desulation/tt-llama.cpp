// SPDX-License-Identifier: MIT

#include "moe_compute.hpp"

#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_LOCAL_OUTPUT

#include "ccl.hpp"
#include "config.hpp"
#include "ggml-metalium-internal.hpp"
#include "gguf_linear.hpp"
#include "moe-compute-pack.hpp"
#include "moe-gguf-records.hpp"
#include "moe_rows_wsum.hpp"
#include "placement-plan.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <mutex>

#include <fmt/format.h>
#include <tt-metalium/allocator.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operations/ccl/ccl_common.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/experimental/ccl/moe_compute/device/kernels/moe_ring_common.h>
#include <ttnn/operations/experimental/ccl/moe_compute/moe_compute.hpp>
#include <ttnn/operations/experimental/ccl/moe_compute/moe_compute_utils.hpp>
#include <ttnn/operations/experimental/ccl/moe_compute/device/moe_expert_rows.hpp>
#include <ttnn/operations/experimental/ccl/moe_compute/device/kernels/expert_rows/expert_rows_common.h>
#include <tt-metalium/hal.hpp>
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
#include <tt-metalium/experimental/gguf.hpp>
#include <ttnn/operations/experimental/ccl/moe_compute/device/moe_expert_rows_plan.hpp>
#endif

namespace {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;

constexpr size_t tile_words_of(ggml_metalium_store store)
{
    return ggml_metalium_store_tile_bytes(store) / sizeof(uint32_t);
}

DataType tile_dtype(ggml_metalium_store store)
{
    GGML_ASSERT(store == ggml_metalium_store::bfloat4_b || store == ggml_metalium_store::bfloat8_b);
    return store == ggml_metalium_store::bfloat8_b ? DataType::BFLOAT8_B : DataType::BFLOAT4_B;
}

// The op's combine grid height: tokens a call takes are 32 x this x the width it derives from H (at most 4).
constexpr uint32_t token_parallel_cores = 4;

ggml_tensor_extra_metalium * extra_of(const ggml_tensor * t)
{
    return t == nullptr ? nullptr : static_cast<ggml_tensor_extra_metalium *>(t->extra);
}

// The weight leaf a site reads as `stack`: the stack itself, or the leaf of a tensor-parallel shadow's bound view of
// the chip's shard (ggml_metalium_matmul_weight_leaf).
const ggml_tensor * leaf_of(const ggml_tensor * stack)
{
    const ggml_tensor * leaf = stack != nullptr ? ggml_metalium_matmul_weight_leaf(stack) : nullptr;
    return leaf != nullptr ? leaf : stack;
}

// The mesh's coordinates in row-major order, the order ttnn::distributed::from_host_shards takes shards in.
std::vector<std::array<uint32_t, 2>> chips_of(const ttnn::MeshDevice * mesh)
{
    std::vector<std::array<uint32_t, 2>> coords;
    for (const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh->shape())) {
        coords.push_back({coord[0], coord[1]});
    }
    return coords;
}

// One host tensor per chip on the mesh, in `config` (each chip's own contents of one mesh buffer).
ttnn::Tensor hosts_to_mesh(ttnn::MeshDevice * mesh, const std::vector<ttnn::Tensor> & hosts, const tt::tt_metal::MemoryConfig & config)
{
    return hosts.size() == 1 ? hosts.front().to_device(mesh, config)
                             : ttnn::distributed::from_host_shards(hosts, mesh->shape(), 0).to_device(mesh, config);
}

// The cluster axis of the op's local output: the mesh axis of one chip (axis 0 on a 1xN mesh).
uint32_t cluster_axis_of(const ttnn::MeshDevice * mesh)
{
    return mesh->shape()[0] == 1 ? 0u : 1u;
}

// The op's matmul ring: one core a live DRAM bank (moe_compute.cpp effective_matmul_ring_size).
uint32_t ring_of(const ttnn::IDevice * device)
{
    auto * d = const_cast<ttnn::IDevice *>(device);
    return static_cast<uint32_t>(d->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::RISCV_0_default).size());
}

// The largest divisor of H's tiles up to 4: the op's combine grid width.
uint32_t width_cores(uint32_t hidden)
{
    const uint32_t tiles = hidden / 32;
    for (uint32_t d = 4; d > 1; --d) {
        if (tiles % d == 0) {
            return d;
        }
    }
    return 1;
}

// The op's L1 per call, across every L1 bank: its expert activation table (output 1, one page of T rows of
// align((2 E + 1) x 4, 16) bytes) and its tilize output (2 x 32 rows of H BFLOAT16 a core). The expert rows path places
// its circular buffers below the lowest live L1 buffer (and below L1_SMALL); where they do not fit there, the op takes its
// ring program, which cannot write the one-chip local output into DRAM (it aborts: "Only L1 buffers can have an associated
// circular buffer"). A call takes at most the tokens that leave call_l1_reserve of the room below the lowest live L1 buffer
// now to the op's circular buffers (512 tokens at E 512, H 2560 left 80 KB and the program failed to place its buffers;
// 512 at E 256, H 2048 leaves 141 KB and runs; a 1x2 Qwen3-Next perplexity pass, E 512, aborted at 224 tokens a call where
// other L1 buffers lived below the bank's top).
constexpr uint32_t call_l1_reserve = 128u << 10;
// GGML_METALIUM_MOE_COMPUTE_CALL_TOKENS: the tokens a call takes at most (a multiple of 32), in place of the L1 rule's.
static const uint32_t g_call_tokens = [] {
    const int64_t n = ggml_metalium_env_int("GGML_METALIUM_MOE_COMPUTE_CALL_TOKENS", 0, 32, 1 << 20);
    if (n % 32 != 0) {
        GGML_ABORT("GGML_METALIUM_MOE_COMPUTE_CALL_TOKENS must be a positive multiple of 32, found %lld", (long long) n);
    }
    return static_cast<uint32_t>(n);
}();

std::atomic<uint64_t> g_layers_packed{0}, g_sites_one_token{0}, g_sites_tokens{0};

// GGML_METALIUM_MOE_ROWS_DIRECT (on by default, =0 turns it off): a one-chip call runs the op's expert rows program
// alone (ttnn::prim::moe_expert_rows, with the parameters the op itself selects) and the weighted sum reads its row buffer
// through the routing table; the op's placement program (its metadata outputs, which this backend drops, and the copy of
// every row into [k, T, H]) does not run. Same rows, same sums.
static const bool g_rows_direct = ggml_metalium_env_flag("GGML_METALIUM_MOE_ROWS_DIRECT", true);
std::atomic<uint64_t> g_rows_direct_calls{0};

// The DRAM growth (bytes a bank) of each layer claimed and not yet packed, by its down stack's leaf (no device object).
std::mutex g_growth_mutex;
std::unordered_map<const ggml_tensor *, std::pair<uint64_t, uint64_t>> g_pending_growth;   // growth, packed bytes
std::vector<const ggml_tensor *> g_packed_stacks;   // each packed layer's down stack (the test hook's give-back)

// A mesh's moe_compute DRAM budget, taken once at its first claim decision (the free DRAM and largest free block then, and
// the room the passes need), and each layer's decision against it in the order layers were first planned: sticky, so a
// layer is claimed in every plan or in none, whatever the device holds when a later plan is made.
struct claim_budget {
    bool taken = false;
    uint64_t free = 0, largest = 0, room = 0, block = 0;   // per DRAM bank
    uint64_t growth = 0, packed = 0;                         // what the admitted layers take
    std::unordered_map<const ggml_tensor *, bool> layers;   // by down stack leaf: admitted
    size_t admitted = 0, refused = 0;
};
std::unordered_map<const ttnn::MeshDevice *, claim_budget> g_claim_budgets;   // under g_growth_mutex

// The most tokens a call has built at, learned from a call the op refused to build (no device object: a count).
static std::atomic<uint32_t> g_learned_call_tokens{std::numeric_limits<uint32_t>::max()};

// The L1 bytes a core has below its lowest live buffer and above the allocator's base, as the op's expert rows path
// measures its circular-buffer room (moe_expert_rows_select.cpp cb_budget_of).
uint64_t l1_room(const ttnn::IDevice * device)
{
    auto * mesh = const_cast<ttnn::IDevice *>(device)->get_mesh_device().get();
    const uint64_t base = mesh->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint64_t top = std::min<uint64_t>(mesh->lowest_occupied_compute_l1_address().value_or(std::numeric_limits<uint64_t>::max()),
                                            ttnn::ccl::l1_small_floor_address(*mesh));
    return top > base ? top - base : 0;
}

// The tokens a call takes: at most the op's combine grid (32 x the width cores x token_parallel_cores) and the L1 rule
// above, a multiple of 32 (at least 32).
uint32_t tokens_per_call(const ttnn::IDevice * device, uint32_t hidden, uint32_t experts)
{
    const uint32_t grid = 32 * width_cores(hidden) * token_parallel_cores;
    if (g_call_tokens != 0) {
        return std::min(grid, g_call_tokens);
    }
    const uint64_t room = l1_room(device);
    const uint64_t row = ((2ull * experts + 1) * 4 + 15) / 16 * 16;
    const uint64_t fixed = 2ull * 32 * hidden * 2 + call_l1_reserve;
    const uint64_t fit = room > fixed ? (room - fixed) / row / 32 * 32 : 0;
    return static_cast<uint32_t>(std::max<uint64_t>(32, std::min<uint64_t>(grid, fit)));
}

// GGML_METALIUM_MOE_COMPUTE_EP: over a tensor-parallel split, whole experts a chip even where each chip's slice of every
// expert would hold the op's ring (an A/B of the two layouts).
static const bool g_force_ep = ggml_metalium_env_flag("GGML_METALIUM_MOE_COMPUTE_EP", false);

// How a site's experts sit in the op's packed weights on each chip. One chip: every expert. A tensor-parallel split over
// `chips`: each chip's slice of every expert (`share` tiles of ff, the op's intermediate size), or, where that slice is
// narrower than the op's ring (or GGML_METALIUM_MOE_COMPUTE_EP), whole experts: chip d the d-th run of E / chips experts,
// joined on the host from every chip's slices (`ep`; the op's intermediate size the whole ff).
struct expert_layout {
    uint32_t chips   = 1;
    bool ep          = false;
    uint32_t share   = 0;   // the split's ff tiles a chip (the site's ff); the whole ff on one chip
    uint32_t ff      = 0;   // the op's intermediate size, elements
    uint32_t experts = 0;   // experts a chip
};

expert_layout layout_of(const ttnn::IDevice * device, const ggml_metalium_moe_ffn & site)
{
    expert_layout layout;
    layout.share = static_cast<uint32_t>(site.ff / 32);
    layout.ff = static_cast<uint32_t>(site.ff);
    layout.experts = static_cast<uint32_t>(site.experts);
    if (site.collective == nullptr || site.sum.hidden <= 0) {
        return layout;
    }
    layout.chips = static_cast<uint32_t>(site.hidden / site.sum.hidden);
    const ggml_tensor * down = leaf_of(site.down.stack);
    // whole experts need an even split of ff (no padded share) and of E
    const bool whole = layout.chips > 1 && site.experts % layout.chips == 0 && down != nullptr && down->ne[0] == site.ff * layout.chips;
    if (whole && (layout.share < ring_of(device) || g_force_ep)) {
        layout.ep = true;
        layout.ff = static_cast<uint32_t>(site.ff) * layout.chips;
        layout.experts = static_cast<uint32_t>(site.experts) / layout.chips;
    }
    return layout;
}

ggml_metalium_moe_pack_plan plan_of(const ttnn::IDevice * device, const ggml_metalium_moe_ffn & site, const expert_layout & layout)
{
    const uint32_t ring = ring_of(device);
    ggml_metalium_moe_pack_shape shape;
    shape.hidden_tiles = static_cast<uint32_t>(site.hidden / 32);
    shape.ff_tiles = layout.ff / 32;
    shape.experts = layout.experts;
    shape.ring = ring;
    shape.banks = ring;
    shape.bias = site.all_biased;
    return ggml_metalium_moe_pack_plan_of(shape);
}

// Where tile (row, col) of expert `expert` (of every E) of a projection's packed weights lives in the stacks' chip
// shards: the chip, the stack (0 gate or gate_up, 1 up, 2 down) and the tile's index in that chip's [E, K, N] stack.
// `chip` is the chip whose packed weights hold the tile; `row` / `col` count the packed weights' tiles (the whole ff
// under ep, the chip's share otherwise).
struct shard_tile {
    uint32_t chip  = 0;
    size_t stack   = 0;
    size_t index   = 0;
};

shard_tile locate(const expert_layout & layout, bool fused, uint32_t ht, ggml_metalium_moe_pack_source source, uint32_t chip,
                  uint32_t expert, uint32_t row, uint32_t col)
{
    using src = ggml_metalium_moe_pack_source;
    const uint32_t st = layout.share, gate_width = fused ? 2 * st : st;
    // under ep the whole ff's tile q is tile q % share of chip q / share's slice
    const auto split = [&](uint32_t q) { return layout.ep ? std::pair<uint32_t, uint32_t>{q / st, q % st} : std::pair<uint32_t, uint32_t>{chip, q}; };
    shard_tile t;
    switch (source) {
        case src::gate: {
            const auto [c, lc] = split(col);
            t = {c, 0, (static_cast<size_t>(expert) * ht + row) * gate_width + lc};
            break;
        }
        case src::up: {
            const auto [c, lc] = split(col);
            t = fused ? shard_tile{c, 0, (static_cast<size_t>(expert) * ht + row) * gate_width + st + lc}
                      : shard_tile{c, 1, (static_cast<size_t>(expert) * ht + row) * st + lc};
            break;
        }
        case src::down: {
            const auto [c, lr] = split(row);
            t = {c, 2, (static_cast<size_t>(expert) * st + lr) * ht + col};
            break;
        }
        default: GGML_ABORT("metalium: a bias tile has no stack");
    }
    return t;
}

// The stacks a site packs: gate (or gate_up), up (null when fused), down; their bias leaves.
std::array<const ggml_tensor *, 3> stacks_of(const ggml_metalium_moe_ffn & site)
{
    return {leaf_of(site.gate.stack), site.fused ? nullptr : leaf_of(site.up.stack), leaf_of(site.down.stack)};
}

std::array<const ggml_tensor *, 3> biases_of(const ggml_metalium_moe_ffn & site)
{
    return {site.gate.bias, site.fused ? nullptr : site.up.bias, site.down.bias};
}

// The device tensor of a bias leaf, or null.
std::shared_ptr<ttnn::Tensor> bias_tensor_of(const ggml_tensor * bias)
{
    const ggml_tensor_extra_metalium * meta = extra_of(bias);
    return meta != nullptr ? meta->tensor : nullptr;
}

// Whether the layer's packed weights were made from the stacks and biases the site reads now (a dropped stack reads as
// null on both sides).
bool packed_current(const ggml_metalium_moe_ffn & site)
{
    const ggml_tensor_extra_metalium * down = extra_of(leaf_of(site.down.stack));
    if (down == nullptr || down->moe_compute == nullptr || down->moe_compute->w0_w1 == nullptr) {
        return false;
    }
    const auto stacks = stacks_of(site);
    const auto biases = biases_of(site);
    for (size_t i = 0; i < 3; ++i) {
        const ggml_tensor_extra_metalium * s = extra_of(stacks[i]);
        if (stacks[i] != nullptr && (s == nullptr || s->moe_compute != down->moe_compute || s->gguf != nullptr ||
                                     down->moe_compute->stacks[i] != stacks[i] || down->moe_compute->from[i].lock() != s->expert_stack)) {
            return false;
        }
        if (biases[i] != nullptr && down->moe_compute->from[3 + i].lock() != bias_tensor_of(biases[i])) {
            return false;
        }
    }
    return true;
}

// A stack's expert tiles on the chip at `coord` as the host words of its [1, E, K, N] device tensor of tiles (the chip's
// shard of a tensor-parallel split).
ttnn::Tensor stack_words(const ggml_tensor * stack, std::array<uint32_t, 2> coord)
{
    return metalium_device_shard(*extra_of(stack)->expert_stack, coord).cpu();
}

// The bias tiles of a [N, E] F32 leaf (or of columns [first, first + n) of it): per expert, n / 32 tiles whose row 0 is
// the bias of their 32 columns and whose other rows are zero, packed to BFLOAT4_B.
std::vector<uint32_t> bias_tiles(const ggml_tensor * bias, uint32_t experts, uint32_t first, uint32_t n)
{
    constexpr size_t tile_words = tile_words_of(ggml_metalium_store::bfloat4_b);
    std::vector<uint32_t> words;
    if (bias == nullptr) {
        return words;
    }
    ttnn::Tensor t = *realize_ggml_view(bias);
    if (t.dtype() != DataType::FLOAT32) {
        t = ttnn::typecast(t, DataType::FLOAT32);
    }
    const std::vector<float> values = t.to_vector<float>();
    const uint32_t width = static_cast<uint32_t>(bias->ne[0]);
    GGML_ASSERT(values.size() == static_cast<size_t>(width) * experts && first + n <= width);
    const uint32_t tiles = n / 32;
    words.assign(static_cast<size_t>(experts) * tiles * tile_words, 0u);
    std::vector<float> rows(static_cast<size_t>(32) * n, 0.0f);
    for (uint32_t e = 0; e < experts; ++e) {
        std::copy_n(values.data() + static_cast<size_t>(e) * width + first, n, rows.data());
        ggml_metalium_pack_block_float_tiles(rows.data(), 32, n, ggml_metalium_store::bfloat4_b, 0, 1,
                                             words.data() + static_cast<size_t>(e) * tiles * tile_words);
    }
    return words;
}

// The op's helpers agree with the plan this backend packs to (moe-compute-pack.hpp mirrors moe_ring_common.h).
void check_plan(ttnn::MeshDevice * mesh, const ggml_metalium_moe_pack_plan & plan, const ggml_metalium_moe_ffn & site,
                const expert_layout & layout, const ttnn::experimental::WeightMemoryConfigs & configs)
{
    const auto & s = plan.shape;
    GGML_ASSERT(moe_ring::tiles_per_txn_for_shape(s.hidden_tiles, s.ff_tiles, s.bias, s.ring) == plan.tiles_per_txn);
    GGML_ASSERT(moe_ring::w0_w1_bank_blocks_per_expert(plan.w0w1_k, s.ff_tiles, s.ring, s.banks, plan.tiles_per_txn) ==
                plan.bank_blocks);
    GGML_ASSERT(moe_ring::w2_core_blocks_per_expert(s.hidden_tiles, plan.w2_k, s.ring, plan.tiles_per_txn) * plan.block_h ==
                plan.w2_core_rows);
    const auto maps = ttnn::experimental::get_weight_core_shard_maps(mesh, static_cast<uint32_t>(site.hidden), layout.ff);
    GGML_ASSERT(maps.w0_w1_shard_map == plan.own_cols && maps.dram_core_range_set.num_cores() == s.banks);
    for (uint32_t c = 0; c < s.ring; ++c) {
        GGML_ASSERT(moe_ring::w2_shard_tiles(s.hidden_tiles, c, s.ff_tiles, s.ring) == plan.w2_cols[c]);
        GGML_ASSERT(moe_ring::w0_w1_stored_cols(s.ff_tiles, c, s.ring) == plan.stored_cols[c]);
    }
    const uint32_t w0w1_height = configs.w0_w1.shard_spec()->shape[0];
    const uint32_t w2_height = configs.w2.shard_spec()->shape[0];
    GGML_ASSERT(w0w1_height == s.experts * plan.bank_rows() * 32 &&
                "metalium: the moe_compute W0/W1 pack disagrees with the op's memory config");
    GGML_ASSERT(static_cast<uint64_t>(w2_height) * s.banks == static_cast<uint64_t>(s.ring) * s.experts * plan.w2_core_rows * 32 &&
                "metalium: the moe_compute W2 pack disagrees with the op's memory config");
}

using stack_records = std::array<std::optional<ggml_type>, 3>;   // gate (or gate_up), up, down

#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
namespace records_host = ttnn::experimental::prim::expert_rows_host;

DataType records_dtype(ggml_type type)
{
    GGML_ASSERT(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_0);
    return type == GGML_TYPE_Q4_K ? DataType::GGUF_Q4_K : DataType::GGUF_Q5_0;
}

std::optional<DataType> records_dtype(const std::optional<ggml_type> & type)
{
    return type ? std::optional<DataType>(records_dtype(*type)) : std::nullopt;
}

// Where the op reads the records of a layer's W0/W1 (`gate_up`) or W2.
ggml_metalium_moe_records_layout records_layout_of(const ggml_metalium_moe_pack_shape & shape, bool gate_up, ggml_type type)
{
    const auto from = gate_up ? records_host::gguf_w0_w1_layout(records_dtype(type), shape.hidden_tiles, shape.ff_tiles, shape.banks)
                              : records_host::gguf_w2_layout(records_dtype(type), shape.hidden_tiles, shape.ff_tiles, shape.banks);
    ggml_metalium_moe_records_layout layout;
    for (const auto & shard : records_host::shard_layouts(shape.hidden_tiles, shape.ff_tiles, false, shape.banks)) {
        layout.shards.push_back(gate_up ? std::array<uint32_t, 2>{shard.first_column, 2 * shard.columns}
                                        : std::array<uint32_t, 2>{shard.first_output_tile, shard.output_tiles});
    }
    layout.experts = shape.experts;
    layout.k_groups = from.k_groups;
    layout.record_bytes = from.record_bytes;
    layout.record_stride = from.record_stride;
    layout.slice_bytes = from.slice_bytes;
    layout.gate_up = gate_up;
    return layout;
}

tt::tt_metal::TensorSpec records_spec(ggml_type type, uint32_t k, uint32_t n)
{
    return {ttnn::Shape({k, n}), tt::tt_metal::TensorLayout(records_dtype(type), tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)};
}

// The words of a stack's records on the host, and where they sit (one chip).
struct host_records {
    ttnn::Tensor host;
    std::shared_ptr<const ttggml::gguf_linear_plan> plan;
    uint32_t experts = 0;

    ttsl::Span<const uint32_t> words() const { return tt::tt_metal::host_buffer::get_as<uint32_t>(host); }
    size_t expert_bytes() const { return size_t(plan->banks) * plan->page; }
};

host_records read_records(const ggml_tensor * stack)
{
    const ttggml::gguf_linear_weight & held = *extra_of(stack)->gguf;
    host_records records{held.records.cpu(), held.plan, held.experts};
    GGML_ASSERT(records.words().size() * sizeof(uint32_t) == records.experts * records.expert_bytes());
    return records;
}

// One host tensor an expert as from_gguf makes it from N tiles [first, first + tiles) of the stack. tt-metal's records of
// these types are this backend's, byte for byte (check_records), so they move whole.
std::vector<ttnn::Tensor> expert_records(const host_records & from, uint32_t first, uint32_t tiles)
{
    const ggml_type type = from.plan->type;
    const size_t bytes = ttggml::gguf_linear_record_bytes(type);
    const uint32_t per_page = tt::tt_metal::experimental::gguf_records_per_page(records_dtype(type), from.plan->k);
    const std::vector<ttggml::gguf_record_at> map = ttggml::gguf_linear_record_map(*from.plan);
    const size_t groups = map.size() / (from.plan->n / 32);
    const tt::tt_metal::TensorSpec spec = records_spec(type, from.plan->k, 32 * tiles);
    GGML_ASSERT(spec.compute_packed_buffer_size_bytes() == tiles * groups * bytes);
    const auto * words = reinterpret_cast<const uint8_t *>(from.words().data());
    std::vector<std::optional<ttnn::Tensor>> hosts(from.experts);
    metalium_host_parallel_each(from.experts, [&](size_t e) {
        std::vector<uint32_t> out(tiles * groups * bytes / sizeof(uint32_t));
        for (const ttggml::gguf_record_at & r : map) {
            if (r.n >= first && r.n < first + tiles) {
                std::memcpy(reinterpret_cast<uint8_t *>(out.data()) + ggml_metalium_moe_source_record(tiles, per_page, r.n - first, r.group) * bytes,
                            words + e * from.expert_bytes() + r.byte, bytes);
            }
        }
        hosts[e] = ttnn::Tensor(tt::tt_metal::HostTensor::from_buffer(tt::tt_metal::HostBuffer(std::move(out)), spec));
    });
    std::vector<ttnn::Tensor> out;
    for (auto & host : hosts) {
        out.push_back(std::move(*host));
    }
    return out;
}

// Whether tt-metal's from_gguf makes `expert`, N tiles [0, tiles) of the stack's first expert, of its GGUF bytes: once a
// type in a process, before a stack goes.
void check_records(const host_records & from, const ttnn::Tensor & expert, uint32_t tiles)
{
    static std::mutex mutex;
    static std::vector<ggml_type> checked;
    const ggml_type type = from.plan->type;
    std::lock_guard<std::mutex> lock(mutex);
    if (std::find(checked.begin(), checked.end(), type) != checked.end()) {
        return;
    }
    const auto words = from.words();
    const std::vector<uint8_t> blocks = ttggml::gguf_linear_unplace(*from.plan, 1,
        std::vector<uint32_t>(words.begin(), words.begin() + from.expert_bytes() / sizeof(uint32_t)));
    const auto want = tt::tt_metal::experimental::from_gguf(
        ttsl::Span<const std::byte>(reinterpret_cast<const std::byte *>(blocks.data()), ggml_row_size(type, from.plan->k) * 32 * tiles),
        records_spec(type, from.plan->k, 32 * tiles));
    const tt::tt_metal::HostBuffer a = tt::tt_metal::host_buffer::get_host_buffer(want);
    const tt::tt_metal::HostBuffer b = tt::tt_metal::host_buffer::get_host_buffer(expert.host_tensor());
    const auto va = a.view_bytes(), vb = b.view_bytes();
    if (va.size() != vb.size() || std::memcmp(va.data(), vb.data(), va.size()) != 0) {
        throw std::runtime_error(std::string("metalium: tt-metal's records of ") + ggml_type_name(type) +
                                 " are not this backend's: moe_compute cannot read the expert stacks");
    }
    checked.push_back(type);
}

// The stacks' record words of a layer's packed W0/W1 (`gate_up`) or W2, into the stacks that `words` has room for.
void unpack_records(const ggml_metalium_moe_compute_weights & weights, bool gate_up, std::array<std::vector<uint32_t>, 3> & words)
{
    const ggml_type type = *weights.records[gate_up ? 0 : 2];
    const ggml_metalium_moe_records_layout layout = records_layout_of(weights.shape, gate_up, type);
    const ttnn::Tensor host = (gate_up ? weights.w0_w1 : weights.w2)->cpu();
    const auto packed = tt::tt_metal::host_buffer::get_as<uint32_t>(host);
    GGML_ASSERT(packed.size() * sizeof(uint32_t) >= layout.shards.size() * layout.experts * size_t(layout.slice_bytes) &&
                layout.record_bytes == ttggml::gguf_linear_record_bytes(type));
    std::array<std::vector<size_t>, 3> at;   // by stack: the byte of (N tile, group) in an expert
    for (size_t i = 0; i < 3; ++i) {
        if (gate_up == (i != 2) && !words[i].empty()) {
            at[i].resize(size_t(weights.record_plans[i]->n / 32) * layout.k_groups);
            for (const ttggml::gguf_record_at & r : ttggml::gguf_linear_record_map(*weights.record_plans[i])) {
                at[i].at(size_t(r.n) * layout.k_groups + r.group) = r.byte;
            }
        }
    }
    ggml_metalium_moe_records_each(layout, [&](size_t from, uint32_t expert, bool up, uint32_t n_tile, uint32_t group) {
        const size_t stack = !gate_up ? 2 : up && !weights.fused ? 1 : 0;
        const uint32_t n = up && weights.fused ? weights.shape.ff_tiles + n_tile : n_tile;
        if (!words[stack].empty()) {
            const ttggml::gguf_linear_plan & plan = *weights.record_plans[stack];
            std::memcpy(reinterpret_cast<uint8_t *>(words[stack].data()) + size_t(expert) * plan.banks * plan.page + at[stack][size_t(n) * layout.k_groups + group],
                        reinterpret_cast<const uint8_t *>(packed.data()) + from, layout.record_bytes);
        }
    });
}
#endif

// The format of the tiles a site's stacks are packed as (its claim takes all in one, ggml_metalium_moe_compute_store_refusal);
// BFLOAT4_B beside GGUF records.
ggml_metalium_store tiles_of(const ggml_metalium_moe_ffn & site, const stack_records & records)
{
    return !records[0] && !records[2] && site.down_store == ggml_metalium_store::bfloat8_b ? ggml_metalium_store::bfloat8_b
                                                                                         : ggml_metalium_store::bfloat4_b;
}

// The bytes a chip of the packed W0/W1 and W2.
std::array<uint64_t, 2> packed_bytes_of(const ggml_metalium_moe_pack_plan & plan, const stack_records & records, ggml_metalium_store tiles)
{
    const uint64_t tile_bytes = ggml_metalium_store_tile_bytes(tiles);
    std::array<uint64_t, 2> bytes = {plan.w0w1_tiles() * tile_bytes, plan.w2_tiles() * tile_bytes};
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
    const uint64_t slices = uint64_t(plan.shape.banks) * plan.shape.experts;
    if (records[0]) {
        bytes[0] = slices * records_layout_of(plan.shape, true, *records[0]).slice_bytes;
    }
    if (records[2]) {
        bytes[1] = slices * records_layout_of(plan.shape, false, *records[2]).slice_bytes;
    }
#endif
    (void) records;
    return bytes;
}

// The packed weights of the site's layer from its stacks' tiles or GGUF records, on the host, uploaded into the op's
// DRAM-sharded layout.
void pack(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_ffn & site)
{
    if (ggml_metalium_trace_capturing()) {
        throw std::runtime_error("metalium: moe_compute's packed expert weights are built on an eager pass, not under capture");
    }
    // a stack that lives in older packed weights (one of the layer's stacks was uploaded again) first gets its tiles back
    for (const ggml_tensor * s : stacks_of(site)) {
        ggml_tensor_extra_metalium * meta = extra_of(s);
        if (ggml_metalium_stack_only_packed(meta)) {
            ggml_metalium_moe_compute_restore(meta);
        }
    }
    ttnn::MeshDevice * mesh = ctx->device->get_mesh_device().get();
    const expert_layout layout = layout_of(ctx->device, site);
    const ggml_metalium_moe_pack_plan plan = plan_of(ctx->device, site, layout);
    GGML_ASSERT(plan.shape.ring != 0);
    const auto configs = ttnn::experimental::get_weight_mem_configs(mesh, 1, plan.shape.experts, static_cast<uint32_t>(site.hidden),
                                                                    layout.ff, plan.shape.bias);
    check_plan(mesh, plan, site, layout, configs);

    const uint32_t ht = plan.shape.hidden_tiles, nt = plan.shape.ff_tiles, experts = plan.shape.experts;
    std::vector<uint32_t> gate_bias, up_bias, down_bias;
    if (plan.shape.bias) {
        GGML_ASSERT(mesh->num_devices() == 1 && "metalium: moe_compute packs expert biases on one chip only");
        gate_bias = bias_tiles(site.gate.bias, experts, 0, nt * 32);
        up_bias = site.fused ? bias_tiles(site.gate.bias, experts, nt * 32, nt * 32) : bias_tiles(site.up.bias, experts, 0, nt * 32);
        down_bias = bias_tiles(site.down.bias, experts, 0, ht * 32);
    }
    const auto stack_leaves = stacks_of(site);
    const std::vector<std::array<uint32_t, 2>> chips = chips_of(mesh);
    // the stacks held as GGUF records: their words, and one host tensor an expert in tt-metal's form
    stack_records records;
    for (size_t i = 0; i < 3; ++i) {
        records[i] = stack_leaves[i] != nullptr ? ggml_metalium_expert_records(stack_leaves[i]) : std::nullopt;
    }
    const bool gate_up_records = records[0].has_value(), down_records = records[2].has_value();
    const ggml_metalium_store tiles = tiles_of(site, records);
    const size_t tile_words = tile_words_of(tiles);
    GGML_ASSERT(!plan.shape.bias || tiles == ggml_metalium_store::bfloat4_b);   // bias tiles are BFLOAT4_B
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
    std::array<host_records, 3> record_hosts;
    std::vector<ttnn::Tensor> gate_hosts, up_hosts, down_hosts;
    if (gate_up_records || down_records) {
        GGML_ASSERT(chips.size() == 1 && !plan.shape.bias && down_records && (site.fused || records[0] == records[1]));
        for (size_t i = 0; i < 3; ++i) {
            if (records[i]) {
                record_hosts[i] = read_records(stack_leaves[i]);
            }
        }
        if (gate_up_records) {
            gate_hosts = expert_records(record_hosts[0], 0, nt);
            up_hosts = site.fused ? expert_records(record_hosts[0], nt, nt) : expert_records(record_hosts[1], 0, nt);
            check_records(record_hosts[0], gate_hosts[0], nt);
        }
        down_hosts = expert_records(record_hosts[2], 0, ht);
        check_records(record_hosts[2], down_hosts[0], ht);
    }
#else
    GGML_ASSERT(!gate_up_records && !down_records && "metalium: this build's moe_compute takes no GGUF records");
#endif
    // every chip's tiles of each stack on the host (its slice of every expert under a tensor-parallel split)
    std::vector<std::array<std::optional<ttnn::Tensor>, 3>> shard_hosts(chips.size());
    std::vector<std::array<ttsl::Span<const uint32_t>, 3>> shard_words(chips.size());
    const size_t stack_tiles[3] = {static_cast<size_t>(site.experts) * ht * layout.share * (site.fused ? 2 : 1),
                                   static_cast<size_t>(site.experts) * ht * layout.share,
                                   static_cast<size_t>(site.experts) * layout.share * ht};
    for (size_t c = 0; c < chips.size(); ++c) {
        for (size_t i = 0; i < 3; ++i) {
            if (stack_leaves[i] != nullptr && !records[i]) {
                GGML_ASSERT(extra_of(stack_leaves[i])->expert_stack->dtype() == tile_dtype(tiles));
                shard_hosts[c][i] = stack_words(stack_leaves[i], chips[c]);
                shard_words[c][i] = tt::tt_metal::host_buffer::get_as<uint32_t>(std::as_const(*shard_hosts[c][i]));
                GGML_ASSERT(shard_words[c][i].size() >= stack_tiles[i] * tile_words);
            }
        }
    }
    // each chip's packed weights: its slice of every expert, or its run of whole experts joined from every chip's slices
    std::vector<ttnn::Tensor> w0w1_hosts, w2_hosts;
    for (uint32_t c = 0; c < chips.size(); ++c) {
        using src = ggml_metalium_moe_pack_source;
        const uint32_t first_expert = layout.ep ? c * experts : 0;
        const auto place = [&](std::vector<uint32_t> & out, uint64_t page, const ggml_metalium_moe_pack_tile & t) {
            const uint32_t * from = nullptr;
            switch (t.source) {
                case src::zero:      return;
                case src::gate_bias: from = gate_bias.data() + (static_cast<size_t>(t.expert) * nt + t.col) * tile_words; break;
                case src::up_bias:   from = up_bias.data() + (static_cast<size_t>(t.expert) * nt + t.col) * tile_words; break;
                case src::down_bias: from = down_bias.data() + (static_cast<size_t>(t.expert) * ht + t.col) * tile_words; break;
                default: {
                    const shard_tile at = locate(layout, site.fused, ht, t.source, c, first_expert + t.expert, t.row, t.col);
                    from = shard_words[at.chip][at.stack].data() + at.index * tile_words;
                    break;
                }
            }
            std::memcpy(out.data() + page * tile_words, from, tile_words * sizeof(uint32_t));
        };
        const auto host = [&](std::vector<uint32_t> && words, const std::array<uint32_t, 6> & dims, const tt::tt_metal::MemoryConfig & config) {
            const tt::tt_metal::TensorSpec spec(ttnn::Shape({dims[0], dims[1], dims[2], dims[3], dims[4], dims[5]}),
                tt::tt_metal::TensorLayout(tile_dtype(tiles), tt::tt_metal::PageConfig(Layout::TILE), config));
            GGML_ASSERT(words.size() * sizeof(uint32_t) == spec.compute_packed_buffer_size_bytes());
            return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(words)), spec);
        };
        if (!gate_up_records) {
            std::vector<uint32_t> w0w1(plan.w0w1_tiles() * tile_words, 0u);
            ggml_metalium_moe_pack_w0w1_each(plan, [&](uint64_t page, const ggml_metalium_moe_pack_tile & t) { place(w0w1, page, t); });
            w0w1_hosts.push_back(host(std::move(w0w1), plan.w0w1_dims(), configs.w0_w1));
        }
        if (!down_records) {
            std::vector<uint32_t> w2(plan.w2_tiles() * tile_words, 0u);
            ggml_metalium_moe_pack_w2_each(plan, [&](uint64_t page, const ggml_metalium_moe_pack_tile & t) { place(w2, page, t); });
            w2_hosts.push_back(host(std::move(w2), plan.w2_dims(), configs.w2));
        }
    }
    shard_words.clear();
    auto weights = std::make_shared<ggml_metalium_moe_compute_weights>();
    if (ggml_metalium_env_flag("GGML_METALIUM_MOE_RESTORE_CHECK")) {
        weights->check_words.resize(chips.size());
        for (size_t c = 0; c < chips.size(); ++c) {
            for (size_t i = 0; i < 3; ++i) {
                if (shard_hosts[c][i]) {
                    const auto w = tt::tt_metal::host_buffer::get_as<uint32_t>(std::as_const(*shard_hosts[c][i]));
                    weights->check_words[c][i].assign(w.begin(), w.begin() + stack_tiles[i] * tile_words);
                }
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
                if (records[i]) {
                    const auto w = record_hosts[i].words();
                    weights->check_words[c][i].assign(w.begin(), w.end());
                }
#endif
            }
        }
    }
    std::array<std::shared_ptr<ttnn::Tensor>, 3> old_stacks;
    for (size_t i = 0; i < 3; ++i) {
        ggml_tensor_extra_metalium * meta = extra_of(stack_leaves[i]);
        if (meta != nullptr && meta->expert_stack != nullptr) {
            weights->topology[i] = meta->expert_stack->tensor_topology();
            old_stacks[i] = std::move(meta->expert_stack);
        }
        if (records[i]) {
            weights->record_plans[i] = meta->gguf->plan;
            meta->gguf.reset();
        }
    }
    // the stacks go before the packed weights are placed, so these take the stacks' room where nothing else holds it;
    // a placement that fails puts the stacks back from the host copies
    try {
        for (std::shared_ptr<ttnn::Tensor> & stack : old_stacks) {
            if (stack != nullptr && stack.use_count() == 1) {
                stack->deallocate(/*force=*/true);
            }
            stack.reset();
        }
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
        const uint32_t hidden = static_cast<uint32_t>(site.hidden);
        if (gate_up_records) {
            weights->w0_w1 = std::make_shared<ttnn::Tensor>(ttnn::experimental::prepare_w0_w1_gguf_tensor_for_moe_compute(
                mesh, gate_hosts, up_hosts, 1, experts, hidden, layout.ff));
        }
        if (down_records) {
            weights->w2 = std::make_shared<ttnn::Tensor>(ttnn::experimental::prepare_w2_gguf_tensor_for_moe_compute(
                mesh, down_hosts, 1, experts, hidden, layout.ff));
        }
#endif
        if (!gate_up_records) {
            weights->w0_w1 = std::make_shared<ttnn::Tensor>(hosts_to_mesh(mesh, w0w1_hosts, configs.w0_w1));
        }
        if (!down_records) {
            weights->w2 = std::make_shared<ttnn::Tensor>(hosts_to_mesh(mesh, w2_hosts, configs.w2));
        }
    } catch (...) {
        weights->w0_w1.reset();
        weights->w2.reset();
        for (size_t i = 0; i < 3; ++i) {
            if (stack_leaves[i] == nullptr) {
                continue;
            }
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
            if (records[i]) {
                const auto w = record_hosts[i].words();
                extra_of(stack_leaves[i])->gguf = std::make_shared<const ttggml::gguf_linear_weight>(ttggml::gguf_linear_upload_words(
                    mesh, record_hosts[i].plan, record_hosts[i].experts, std::vector<uint32_t>(w.begin(), w.end())));
                continue;
            }
#endif
            std::vector<ttnn::Tensor> hosts;
            for (auto & chip : shard_hosts) {
                hosts.push_back(*chip[i]);
            }
            ttnn::Tensor stack = hosts_to_mesh(mesh, hosts, ttnn::DRAM_MEMORY_CONFIG);
            if (weights->topology[i]) {
                stack.update_tensor_topology(*weights->topology[i]);
            }
            extra_of(stack_leaves[i])->expert_stack = std::make_shared<ttnn::Tensor>(std::move(stack));
        }
        std::lock_guard<std::mutex> lock(g_growth_mutex);
        g_pending_growth.erase(stack_leaves[2]);
        throw;
    }
    shard_hosts.clear();
    w0w1_hosts.clear();
    w2_hosts.clear();
    {
        std::lock_guard<std::mutex> lock(g_growth_mutex);
        g_packed_stacks.push_back(stack_leaves[2]);
    }
    // the stacks a captured trace may read are gone: those traces go before any replay
    for (const ggml_tensor * leaf : stack_leaves) {
        if (leaf != nullptr && leaf->buffer != nullptr) {
            g_metalium_moved_weight_buffers.push_back(static_cast<const ggml_backend_metalium_buffer_context *>(leaf->buffer->context));
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_growth_mutex);
        g_pending_growth.erase(stack_leaves[2]);
    }
    // the op's expert mapping, [devices, E], replicated: row d names the device holding each expert, d itself for every
    // expert where each chip holds a slice of every expert, expert / (E / chips) for whole experts a chip
    const uint32_t devices = static_cast<uint32_t>(mesh->num_devices()), all = static_cast<uint32_t>(site.experts);
    std::vector<uint16_t> mapping(static_cast<size_t>(devices) * all);
    for (uint32_t d = 0; d < devices; ++d) {
        for (uint32_t e = 0; e < all; ++e) {
            mapping[static_cast<size_t>(d) * all + e] = static_cast<uint16_t>(layout.ep ? e / experts : d);
        }
    }
    weights->mapping = std::make_shared<ttnn::Tensor>(ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(mapping)),
        ttnn::Shape({devices, all}), DataType::UINT16, Layout::ROW_MAJOR).to_device(mesh));
    if (const ggml_metalium_experts_stack * from_file = metalium_file_stack(stack_leaves[2]); from_file != nullptr && from_file->scales != nullptr) {
        for (const ggml_tensor * leaf : stack_leaves) {
            const ggml_metalium_experts_stack * other = metalium_file_stack(leaf);
            GGML_ASSERT(leaf == nullptr || (other != nullptr && other->scales == from_file->scales));   // one layer's stacks
        }
        weights->scales = std::make_shared<ttnn::Tensor>(ttnn::Tensor(
            tt::tt_metal::HostBuffer(std::vector<float>(from_file->scales, from_file->scales + 2 * from_file->experts)),
            ttnn::Shape({1, 1, 1, 2 * all}), DataType::FLOAT32, Layout::ROW_MAJOR).to_device(mesh, ttnn::DRAM_MEMORY_CONFIG));
    }
    weights->ep = layout.ep;
    weights->share_tiles = layout.share;
    weights->all_experts = all;
    const auto stacks = stacks_of(site);
    const auto biases = biases_of(site);
    for (size_t i = 0; i < 3; ++i) {
        if (biases[i] != nullptr) {
            weights->from[3 + i] = bias_tensor_of(biases[i]);
        }
    }
    weights->stacks = stacks;
    weights->records = records;
    weights->tiles = tiles;
    weights->shape = plan.shape;
    weights->fused = site.fused;
    // the packed weights hold every tile of the stacks, which go: the layer's expert weights take their DRAM once
    const uint64_t generation = ggml_metalium_next_store_generation();
    for (const ggml_tensor * s : stacks) {
        if (s != nullptr) {
            ggml_tensor_extra_metalium * meta = extra_of(s);
            meta->moe_compute = weights;
            meta->expert_stack.reset();
            // a trace whose eager pass began before this store reads the leaf through other programs: one more eager pass
            meta->store_generation = generation;
        }
    }
    g_layers_packed++;
    const std::string spread = layout.chips == 1 ? std::string()
        : layout.ep ? fmt::format(", {} whole experts on each of {} chips", experts, layout.chips)
                    : fmt::format(", ff {} a chip on each of {} chips", site.ff, layout.chips);
    const std::array<uint64_t, 2> packed_bytes = packed_bytes_of(plan, records, tiles);
    const auto store = [&](const std::optional<ggml_type> & type) {
        return !type ? ggml_metalium_store_name(tiles) : *type == GGML_TYPE_Q4_K ? "Q4_K" : "Q5_0";
    };
    metalium_log_once(fmt::format("moe_compute: the MoE layers of {} experts (H {}, ff {}{}{}) packed into the op's weights in "
                                  "place of their expert stacks, {} + {} MiB a layer a chip (W0/W1 {}, W2 {})", all, site.hidden,
                                  leaf_of(site.down.stack)->ne[0], plan.shape.bias ? ", biased" : "", spread,
                                  packed_bytes[0] >> 20, packed_bytes[1] >> 20, store(records[0]), store(records[2])));
}

ttnn::experimental::prim::detail::MoEActivationFunction activation_of(const ggml_metalium_moe_ffn & site)
{
    using act = ttnn::experimental::prim::detail::MoEActivationFunction;
    switch (*ggml_metalium_moe_compute_activation_of(site)) {
        case ggml_metalium_moe_compute_activation::swiglu: return act::SWIGLU;
        case ggml_metalium_moe_compute_activation::gelu:   return act::GELU;
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_SITU
        case ggml_metalium_moe_compute_activation::situ:   return act::SITU;
#else
        case ggml_metalium_moe_compute_activation::situ:
            GGML_ABORT("moe_compute: a SITU site was claimed by a build without the op's SITU activation");
#endif
        case ggml_metalium_moe_compute_activation::silu:   break;
    }
    return act::SILU;
}

// The site's ids as [1, 1, T, k] UINT16 ROW_MAJOR: the router program's copy of them in that form where it wrote one this
// pass, else the ids converted. The copy is taken from the router's leaf: it lives only as long as this call, like
// any other temporary of the pass (a buffer that outlived the pass would be one a captured trace does not own, and the
// trace would be dropped at the next compute buffer reset).
ttnn::Tensor ids_rows_of(const ggml_metalium_moe_ffn & site, uint32_t tokens, uint32_t k)
{
    const ttnn::Shape shape({1, 1, tokens, k});
    const ggml_tensor * source = site.ids->view_src != nullptr ? site.ids->view_src : site.ids;
    ggml_tensor_extra_metalium * meta = extra_of(source);
    if (meta != nullptr && meta->ids_rows_u16 != nullptr) {
        const std::shared_ptr<ttnn::Tensor> rows = std::move(meta->ids_rows_u16);
        const bool current = meta->tensor != nullptr && meta->ids_rows_u16_of.lock() == meta->tensor;
        meta->ids_rows_u16_of.reset();
        if (current && rows->logical_shape() == shape) {
            return *rows;
        }
    }
    ttnn::Tensor ids = *realize_ggml_view(site.ids);
    if (ids.logical_shape() != shape) {
        ids = ttnn::reshape(ids, shape);
    }
    if (ids.layout() != Layout::TILE) {
        ids = ttnn::to_layout(ids, Layout::TILE);
    }
    if (ids.dtype() != DataType::UINT16) {
        ids = ttnn::typecast(ids, DataType::UINT16);
    }
    return ttnn::to_layout(ids, Layout::ROW_MAJOR);
}

#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES
std::optional<ttnn::Tensor> scales_of(const ggml_metalium_moe_compute_weights & packed)
{
    return packed.scales != nullptr ? std::optional<ttnn::Tensor>(*packed.scales) : std::nullopt;
}
#endif

// The op's expert rows program for one call (moe_compute's own path choice and parameters, as its invoke builds them for
// a mesh axis of one chip), or nullopt where the op would take its ring program: [rows, routing table]. The ring program
// reads no GGUF records or BFLOAT8_B tiles and applies no scale factors: with any of them the op refuses such a call before
// anything runs, and `refused` takes its reason.
std::optional<std::vector<ttnn::Tensor>> expert_rows_direct(ttnn::MeshDevice * mesh, const ttnn::Tensor & x_rows, const ttnn::Tensor & id_rows,
                                                            const ttnn::Tensor & scores, const ggml_metalium_moe_compute_weights & packed,
                                                            const ttnn::Tensor & rows, uint32_t ff, bool biased, uint32_t cluster_axis,
                                                            ttnn::experimental::prim::detail::MoEActivationFunction activation,
                                                            tt::tt_metal::MathFidelity fidelity, bool fp32_dest,
                                                            const std::optional<float> & situ_beta,
                                                            const std::optional<float> & situ_linear_beta,
                                                            std::string & refused)
{
    namespace prim = ttnn::experimental::prim;
    const uint32_t hidden = x_rows.logical_shape()[-1];
    const uint32_t tokens = x_rows.logical_shape()[0] * x_rows.logical_shape()[1];
    const uint32_t k = id_rows.logical_shape()[-1];
    const uint32_t ring = static_cast<uint32_t>(
        mesh->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::RISCV_0_default).size());
    const uint32_t width = width_cores(hidden);
    prim::SelectiveReduceCombineParams combine{
        .hidden_size = hidden,
        .batch_size = 1,
        .seq_size = tokens,
        .select_experts_k = k,
        .num_links = 1,
        .axis = cluster_axis,
        .topology = tt::tt_fabric::Topology::Linear,
        .num_token_parallel_cores = token_parallel_cores,
        .num_data_parallel_cores = width,
        .worker_cores = ttnn::experimental::get_moe_combine_cores(mesh, token_parallel_cores, width, hidden),
        .mux_core_range_set = tt::tt_metal::CoreRangeSet{},
        .output_memory_config = rows.memory_config(),
        .optional_cross_device_semaphore = std::nullopt};
    const prim::MoEComputeParams args{
        .layer_id = 0,
        .output_height_shard_dim = token_parallel_cores,
        .intermediate_size = ff,
        .num_shared_experts_per_device = std::nullopt,
        .has_bias = biased,
        .num_token_parallel_cores = token_parallel_cores,
        .num_data_parallel_cores = width,
        .path = prim::MoEComputePath::SingleCluster,
        .bh_ring_size = ring,
        .combine_params = combine,
        .activation_type = activation,
        .activation_limit = std::nullopt,
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_SITU
        .situ_beta = situ_beta,
        .situ_linear_beta = situ_linear_beta,
#endif
        .math_fidelity = fidelity,
        .fp32_dest_acc_en = fp32_dest
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
        ,
        .w2_gguf_dtype = records_dtype(packed.records[2]),
        .w0_w1_gguf_dtype = records_dtype(packed.records[0])
#endif
    };
#ifndef GGML_METALIUM_HAVE_MOE_COMPUTE_SITU
    GGML_ASSERT(!situ_beta && !situ_linear_beta);
#endif
    const std::optional<ttnn::Tensor> output = rows;
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES
    const std::optional<ttnn::Tensor> expert_scales = scales_of(packed);
    const prim::MoEComputeInputs inputs{x_rows, id_rows, scores, *packed.mapping, *packed.w0_w1, *packed.w2, output, expert_scales};
#else
    const prim::MoEComputeInputs inputs{x_rows, id_rows, scores, *packed.mapping, *packed.w0_w1, *packed.w2, output};
#endif
    std::optional<prim::MoEExpertRowsParams> params;
    try {
        params = prim::select_moe_compute_expert_rows(args, inputs);
    } catch (const std::exception & e) {
        const bool ring_takes = !packed.records[2] && packed.scales == nullptr && packed.tiles == ggml_metalium_store::bfloat4_b;
        if (ring_takes || ggml_metalium_trace_capturing()) {
            throw;
        }
        refused = e.what();
    }
    if (!params) {
        return std::nullopt;
    }
    return ttnn::prim::moe_expert_rows(x_rows, id_rows, scores, *packed.mapping, *packed.w0_w1, *packed.w2, *params
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES
        , expert_scales
#endif
        );
}

ttnn::Tensor rows_slice(const ttnn::Tensor & t, uint32_t first, uint32_t count)
{
    const uint32_t width = t.logical_shape()[-1];
    return ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, 0, first, 0}, ttsl::SmallVector<uint32_t>{1, 1, first + count, width},
                       ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
}

} // namespace

const char * ggml_metalium_moe_compute_device_refusal(const ttnn::IDevice * device, const ggml_metalium_moe_ffn & site)
{
    if (device == nullptr) {
        return "moe_compute needs the device";
    }
    if (device->arch() != tt::ARCH::BLACKHOLE) {
        return "moe_compute's expert rows path runs on Blackhole (another chip would take the ring)";
    }
    const ttnn::MeshDevice * mesh = const_cast<ttnn::IDevice *>(device)->get_mesh_device().get();
    if (mesh->num_devices() != 1) {
        // the op's local output over a mesh axis of one chip: each chip runs its slice of every expert, the shadow's
        // collective sums the chips' partial sums
        if (site.collective == nullptr) {
            return "moe_compute runs on several chips only over a tensor-parallel split of every expert";
        }
        if (mesh->shape().dims() != 2 || std::min(mesh->shape()[0], mesh->shape()[1]) != 1) {
            return "moe_compute over a tensor-parallel split runs on a 1xN or Nx1 mesh";
        }
        if (site.has_bias) {
            return "a biased MoE layer over a tensor-parallel split keeps the per-op path (its down bias goes on one chip)";
        }
    }
    // the stacks as the site reads them (a shadow's views of the chips' shards under a tensor-parallel split)
    const std::array<const ggml_tensor *, 3> stacks = {site.gate.stack, site.fused ? nullptr : site.up.stack, site.down.stack};
    const int64_t widths[3] = {site.fused ? 2 * site.ff : site.ff, site.ff, site.hidden};
    const int64_t heights[3] = {site.hidden, site.hidden, site.ff};
    const bool packed = packed_current(site);
    // the stacks the claim takes as GGUF records (ggml_metalium_moe_compute_store_refusal)
    stack_records records;
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
    if (site.situ) {
        records = {site.gate_records, site.fused ? std::nullopt : site.up_records, site.down_records};
    }
    if (records[0] || records[1] || records[2]) {
        if (mesh->num_devices() != 1 || site.collective != nullptr || site.has_bias) {
            return "moe_compute reads expert stacks held as GGUF records on one chip and without expert biases";
        }
        const uint32_t ht = static_cast<uint32_t>(site.hidden / 32), nt = static_cast<uint32_t>(site.ff / 32);
        if ((records[0] && records_host::gguf_w0_w1_refusal(records_dtype(*records[0]), ht, nt, false)) ||
            (records[2] && records_host::gguf_w2_refusal(records_dtype(*records[2]), ht, nt, false))) {
            return "moe_compute does not take GGUF records of this shape";
        }
    }
#endif
    const ggml_metalium_store tiles = tiles_of(site, records);
    uint64_t stack_bytes = 0;
    for (size_t i = 0; i < 3; ++i) {
        const ggml_tensor * stack = stacks[i];
        if (stack == nullptr) {
            continue;
        }
        const ggml_tensor_extra_metalium * meta = extra_of(stack);
        const ggml_tensor * leaf = ggml_metalium_matmul_weight_leaf(stack);
        // a leaf whole on one chip, or a tensor-parallel shadow's bound view of the chip's shard of a split leaf
        const bool shard = leaf != nullptr && leaf != stack && meta != nullptr && meta->is_tp_split() && site.collective != nullptr;
        const bool whole = leaf == stack && meta != nullptr && !meta->is_tp_split() && site.collective == nullptr;
        if (!shard && !whole) {
            return "an expert stack is neither a whole leaf on one chip nor a chip's shard of a tensor-parallel split";
        }
        if (packed && meta->expert_stack == nullptr) {
            continue;   // its tiles or records live in the packed weights
        }
        if (records[i] && meta->gguf != nullptr) {
            const ttggml::gguf_linear_weight & held = *meta->gguf;
            if (held.plan->type != *records[i] || held.plan->n != widths[i] || held.plan->k != heights[i] || held.k_held != 0 ||
                held.experts != site.experts || metalium_gguf_readback_refusal(meta) != nullptr) {
                return "an expert stack's GGUF records are not the site's whole stack";
            }
            stack_bytes += uint64_t(held.experts) * held.plan->banks * held.plan->page;
            continue;
        }
        if (meta->gguf != nullptr || meta->expert_stack == nullptr) {
            return "an expert stack is not held in the sparse matmul's [E, K, N] tiles";
        }
        const ttnn::Tensor & held = *meta->expert_stack;
        if (held.dtype() != tile_dtype(tiles) || held.layout() != Layout::TILE ||
            held.logical_shape() != ttnn::Shape({1u, static_cast<uint32_t>(site.experts), static_cast<uint32_t>(heights[i]),
                                                 static_cast<uint32_t>(widths[i])})) {
            return "an expert stack is not held as [E, K, N] tiles of the site's shape and format";
        }
        stack_bytes += static_cast<uint64_t>(site.experts) * (heights[i] / 32) * (widths[i] / 32) * ggml_metalium_store_tile_bytes(tiles);
    }
    const ggml_metalium_moe_pack_plan plan = plan_of(device, site, layout_of(device, site));
    if (plan.shape.ring == 0) {
        return "the op's weight layout does not hold this shape (ff against the matmul ring)";
    }
    if (!packed) {
        // Per DRAM bank. A layer packs on its first claimed pass: its stacks go first and its packed weights take their
        // room and what the pack's padding adds (growth). Each layer is decided once, in the order it is first planned,
        // against the mesh's budget taken at its first decision (claim_budget): the admitted layers' growth must leave
        // the passes' room free. A decision made on the live free DRAM followed what the device held at each plan (traces,
        // other layers' packing, a stack given back), so a layer's path, and the logits, depended on the history.
        constexpr uint64_t room_floor = 256ull << 20;
        const uint64_t banks = plan.shape.banks;
        const std::array<uint64_t, 2> packed_bytes = packed_bytes_of(plan, records, tiles);
        const uint64_t packed_bank = (packed_bytes[0] + packed_bytes[1]) / banks;
        const uint64_t growth = packed_bank > stack_bytes / banks ? packed_bank - stack_bytes / banks : 0;
        static constexpr const char * refusal = "the packed expert weights would leave less free DRAM than the passes need";
        const ggml_tensor * key = leaf_of(site.down.stack);
        std::lock_guard<std::mutex> lock(g_growth_mutex);
        claim_budget & budget = g_claim_budgets[mesh];
        if (const auto known = budget.layers.find(key); known != budget.layers.end()) {
            return known->second ? nullptr : refusal;
        }
        if (!budget.taken) {
            // What the passes need stays free: the planned DRAM of the last pass a capture judged (its results and
            // temporaries) and its largest allocation in one block, else room_floor and 64 MiB a bank (a per-op MoE layer
            // of E 512 asked 33 MB) -- all as they stand at this first decision.
            const auto stats = device->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
            size_t planned = 0, largest = 0;
            ggml_metalium_last_pass_footprint(&planned, &largest);
            budget.free = stats.total_free_bytes;
            budget.largest = stats.largest_free_block_bytes;
            budget.room = planned > 0 ? std::max<uint64_t>(planned / banks, 64ull << 20) : room_floor;
            budget.block = std::max<uint64_t>((largest + banks - 1) / banks, 64ull << 20);
            budget.taken = true;
        }
        // the admitted layers' growth out of the free DRAM; a layer's packed weights placed where its stacks went (freed
        // first) and what the admitted layers' growth took out of the largest block, the pass's largest allocation beside
        const bool admit = budget.growth + growth + budget.room <= budget.free &&
                           budget.block + budget.growth + packed_bank <= budget.largest;
        budget.layers[key] = admit;
        ++(admit ? budget.admitted : budget.refused);
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium moe_compute claim: '{}' {} ({} admitted, {} refused; {:.1f} of {:.1f} MiB a bank free for growth)",
            key->name, admit ? "admitted" : "refused", budget.admitted, budget.refused,
            (budget.free - std::min(budget.free, budget.growth + budget.room)) / 1048576.0, budget.free / 1048576.0);
        if (!admit) {
            return refusal;
        }
        budget.growth += growth;
        budget.packed += packed_bank;
        g_pending_growth[key] = {growth, packed_bank};
    }
    return nullptr;
}

// GGML_METALIUM_TEST_MOE_SCALES_OOM_AT=N (test hook): the process's N-th call over stacks with scale factors or BFLOAT8_B tiles, and
// three after it, find no room in DRAM.
static void test_scales_oom()
{
    static const int64_t first = ggml_metalium_env_int("GGML_METALIUM_TEST_MOE_SCALES_OOM_AT", 0, 0, INT64_MAX);
    static int64_t calls = 0;
    if (first > 0 && ++calls >= first && calls < first + 4) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium test: call {} over stacks of the experts file is out of memory", calls);
        throw std::runtime_error("Out of Memory: Not enough space to allocate 1073741824 B DRAM buffer across 8 banks, where each bank needs to "
                                 "store 134217728 B, but bank size is only 4272341376 B (allocated: 4272341376 B, free: 0 B, largest free block: 0 B)");
    }
}

static ttnn::Tensor moe_compute_sum(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_ffn & site,
                                    const std::optional<ttnn::Tensor> & term, DataType dtype)
{
    if (!packed_current(site)) {
        pack(ctx, site);
    }
    (site.tokens == 1 ? g_sites_one_token : g_sites_tokens)++;
    const std::shared_ptr<ggml_metalium_moe_compute_weights> held = extra_of(leaf_of(site.down.stack))->moe_compute;
    ggml_metalium_moe_compute_weights & packed = *held;
    const bool eight = packed.tiles == ggml_metalium_store::bfloat8_b;
    if (packed.scales != nullptr || eight) {
        test_scales_oom();
    }
    ttnn::MeshDevice * mesh = ctx->device->get_mesh_device().get();
    const uint32_t tokens = static_cast<uint32_t>(site.tokens), k = static_cast<uint32_t>(site.k);
    // the op's intermediate size and experts a chip as packed (whole experts a chip: the whole ff, E / chips)
    const uint32_t hidden = static_cast<uint32_t>(site.hidden), ff = packed.shape.ff_tiles * 32;

    ttnn::Tensor x = ggml_metalium_token_rows_of(site.input, tokens, hidden);
    if (x.dtype() != DataType::BFLOAT16) {
        x = ttnn::typecast(x, DataType::BFLOAT16);
    }
    ttnn::Tensor ids = ids_rows_of(site, tokens, k);
    const ttnn::Tensor weights = ggml_metalium_moe_slot_coefficients(site.weights, nullptr);

    ttnn::DeviceComputeKernelConfig expert_config = make_matmul_compute_kernel_config(
        ctx->device, tile_dtype(packed.tiles), site.down.stack, false, GGML_PREC_DEFAULT);
    if (eight && expert_config.math_fidelity == tt::tt_metal::MathFidelity::LoFi) {
        expert_config.math_fidelity = tt::tt_metal::MathFidelity::HiFi2;   // LoFi drops bits of the weights and is no faster here
    }
    const auto activation = activation_of(site);
    // SITU's betas (MoEActivationFunction::SITU only)
    const std::optional<float> situ_beta = site.situ ? std::optional<float>(site.situ_beta) : std::nullopt;
    const std::optional<float> situ_linear_beta = site.situ ? std::optional<float>(site.situ_linear_beta) : std::nullopt;
    uint32_t per_call = std::min(tokens_per_call(ctx->device, hidden, packed.shape.experts), g_learned_call_tokens.load());
    const uint32_t cluster_axis = cluster_axis_of(mesh);
    // a tensor-parallel site: each chip sums its partial rows, and the shadow's collective reduces the sums
    std::optional<ggml_metalium_tp_node_params> collective;
    if (site.collective != nullptr) {
        collective = ggml_metalium_tp_node(site.collective);
        GGML_ASSERT(collective.has_value() && collective->call.op == ggml_metalium_ccl_op::reduce_scatter && !term);
        if (collective->call.partial_sum != ggml_metalium_partial_sum::bf16) {
            dtype = DataType::FLOAT32;
        }
    }
    // a call of `count` tokens the op refused while building (before anything ran): the tokens this and later calls take, or
    // false where there are no fewer to try
    const auto take_fewer = [&](uint32_t count, const std::string & why) {
        const std::optional<uint32_t> fewer = ggml_metalium_moe_smaller_call(count);
        if (!fewer) {
            return false;
        }
        per_call = *fewer;
        uint32_t learned = g_learned_call_tokens.load();
        while (per_call < learned && !g_learned_call_tokens.compare_exchange_weak(learned, per_call)) {
        }
        metalium_log_once(fmt::format("moe_compute: a call of {} tokens (E {} a chip, H {}) did not build ({}); calls take "
                                      "at most {} tokens from here", count, packed.shape.experts, hidden, why.substr(0, 120), per_call));
        return true;
    };
    std::vector<ttnn::Tensor> sums;
    for (uint32_t first = 0; first < tokens;) {
        const uint32_t count = std::min(per_call, tokens - first);
        const bool whole = count == tokens;
        const ttnn::Tensor xc = whole ? x : rows_slice(x, first, count);
        const ttnn::Tensor idc = whole ? ids : rows_slice(ids, first, count);
        const ttnn::Tensor x_rows = ttnn::reshape(ttnn::to_layout(xc, Layout::ROW_MAJOR), ttnn::Shape({1, count, hidden}));
        const ttnn::Tensor id_rows = ttnn::reshape(idc, ttnn::Shape({1, count, k}));
        // the scores only reach the op's metadata outputs, which are dropped below: their values do not matter
        const ttnn::Tensor scores = ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({1, count, k}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)), mesh);
        // a chip over whole experts writes the rows of its own experts only: the others are zero in its partial sum
        const ttnn::Tensor rows = packed.ep ? ttnn::assign(ggml_metalium_moe_zero_rows(ctx, k, count, hidden), ttnn::DRAM_MEMORY_CONFIG)
            : ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({k, count, hidden}),
                tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)), mesh);
        const ttnn::Tensor wc_direct = whole ? weights : rows_slice(weights, first, count);
        if (g_rows_direct && !packed.ep && mesh->num_devices() == 1) {
            std::string refused;
            std::optional<std::vector<ttnn::Tensor>> direct = expert_rows_direct(mesh, x_rows, id_rows, scores, packed, rows, ff,
                site.all_biased, cluster_axis, activation, expert_config.math_fidelity, expert_config.fp32_dest_acc_en, situ_beta,
                situ_linear_beta, refused);
            if (!refused.empty()) {
                if (!take_fewer(count, refused)) {
                    const char * with = packed.scales != nullptr ? "with scale factors" : eight ? "over BFLOAT8_B tiles" : "over GGUF records";
                    throw std::runtime_error(std::string("metalium: moe_compute ") + with + " does not take a call of " +
                                             std::to_string(count) + " tokens: " + refused);
                }
                continue;
            }
            if (direct) {
                const auto table = expert_rows::table_layout(count, k, packed.shape.experts, tt::tt_metal::hal::get_dram_alignment());
                std::optional<ttnn::Tensor> tc;
                if (term) {
                    tc = whole ? *term : rows_slice(*term, first, count);
                }
                sums.push_back(ttggml::moe_rows_wsum((*direct)[0], wc_direct, tc, dtype,
                                                     ttggml::moe_rows_routing{(*direct)[1], table.row_tokens, table.row_k}));
                g_rows_direct_calls++;
                metalium_log_once("moe_compute: the expert rows program runs alone and the weighted sum reads its row buffer "
                                  "through the routing table (GGML_METALIUM_MOE_ROWS_DIRECT)");
                first += count;
                continue;
            }
        }
        std::vector<ttnn::Tensor> outs;
        try {
            outs = ttnn::experimental::moe_compute(
                x_rows, id_rows, scores, *packed.mapping, *packed.w0_w1, *packed.w2,
                /*layer_id=*/0, token_parallel_cores, ff, site.all_biased, cluster_axis, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, rows, std::nullopt, activation, /*compute_only=*/false, std::nullopt, std::nullopt,
                expert_config.math_fidelity, expert_config.fp32_dest_acc_en
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_SITU
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
                , records_dtype(packed.records[2]), records_dtype(packed.records[0])
#endif
                , situ_beta, situ_linear_beta
#endif
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES
                , scales_of(packed)
#endif
                );
        } catch (const std::exception & e) {
            // the op's ring program, which it takes where the expert rows path's circular buffers do not fit beside the
            // call's L1 outputs, cannot write the local output and refuses while building (before anything runs): the
            // call again over half the tokens, the cap kept for later calls
            if (!take_fewer(count, e.what())) {
                throw;
            }
            continue;
        }
        // the op's L1 metadata outputs go at once: the expert rows path sizes its circular buffers below the lowest live
        // L1 buffer, so a call made while an earlier call's outputs live would build another program
        GGML_ASSERT(outs.size() == 6);
        for (size_t i = 0; i < 5; ++i) {
            outs[i].deallocate(/*force=*/true);
        }
        const ttnn::Tensor & wc = wc_direct;
        std::optional<ttnn::Tensor> tc;
        if (term) {
            tc = whole ? *term : rows_slice(*term, first, count);
        }
        sums.push_back(ttggml::moe_rows_wsum(outs[5], wc, tc, dtype));
        first += count;
    }
    ttnn::Tensor sum = sums.size() == 1 ? sums.front() : ttnn::concat(sums, 2);
    if (collective) {
        ggml_metalium_split_state state{};
        state[collective->call.axis] = ggml_metalium_axis_split{ggml_metalium_axis_split_kind::partial, -1};
        sum = metalium_ccl(sum, collective->call, state, ggml_metalium_trace_capturing());
    }
    return sum;
}

ttnn::Tensor ggml_metalium_moe_compute(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_ffn & site,
                                       const std::optional<ttnn::Tensor> & term, DataType dtype)
{
    // A layer with scale factors or BFLOAT8_B tiles has no second program (the op's ring takes neither), and the warm-up ignores a
    // failed pass: a failure before it has run ends the process. Once it has run, a failure (a chat out of memory) fails its graph as any other.
    static std::mutex mutex;
    static std::unordered_set<const ggml_tensor *> ran;
    const ggml_tensor * down = leaf_of(site.down.stack);
    const ggml_metalium_experts_stack * from_file = metalium_file_stack(down);
    const bool bound = from_file != nullptr && (from_file->scales != nullptr || from_file->store == ggml_metalium_store::bfloat8_b);
    const auto has_run = [&] {
        std::lock_guard<std::mutex> lock(mutex);
        return ran.count(down) != 0;
    };
    try {
        ttnn::Tensor sum = moe_compute_sum(ctx, site, term, dtype);
        if (bound && !has_run()) {
            std::lock_guard<std::mutex> lock(mutex);
            ran.insert(down);
        }
        return sum;
    } catch (const std::exception & e) {
        if (bound && !has_run()) {
            throw metalium_file_stack_error(down, e.what());
        }
        throw;
    }
}

ggml_metalium_moe_compute_census ggml_metalium_moe_compute_counts()
{
    return {g_layers_packed.load(), g_sites_one_token.load(), g_sites_tokens.load()};
}

size_t ggml_metalium_moe_compute_give_back_all()
{
    std::vector<const ggml_tensor *> packed;
    {
        std::lock_guard<std::mutex> lock(g_growth_mutex);
        packed.swap(g_packed_stacks);
    }
    size_t given = 0;
    for (const ggml_tensor * leaf : packed) {
        ggml_tensor_extra_metalium * meta = leaf != nullptr ? extra_of(leaf) : nullptr;
        if (meta != nullptr && meta->moe_compute != nullptr) {
            ggml_metalium_moe_compute_restore(meta);
            ++given;
        }
    }
    return given;
}

void ggml_metalium_moe_compute_restore(ggml_tensor_extra_metalium * meta)
{
    if (meta == nullptr || meta->moe_compute == nullptr) {
        return;
    }
    if (ggml_metalium_trace_capturing()) {
        throw std::runtime_error("metalium: an expert stack held in moe_compute's packed weights is given back on an eager pass");
    }
    const std::shared_ptr<ggml_metalium_moe_compute_weights> weights = meta->moe_compute;
    const size_t tile_words = tile_words_of(weights->tiles);
    const ggml_metalium_moe_pack_plan plan = ggml_metalium_moe_pack_plan_of(weights->shape);
    ttnn::MeshDevice * mesh = weights->w0_w1->device();
    const std::vector<std::array<uint32_t, 2>> chips = chips_of(mesh);
    expert_layout layout;
    layout.chips = static_cast<uint32_t>(chips.size());
    layout.ep = weights->ep;
    layout.share = weights->share_tiles;
    layout.ff = plan.shape.ff_tiles * 32;
    layout.experts = plan.shape.experts;
    const uint32_t ht = plan.shape.hidden_tiles, st = layout.share, all = weights->all_experts;
    // each stack's [1, E, K, N] shape a chip (its slice of every expert)
    const std::array<std::array<uint32_t, 2>, 3> dims = {{{ht, weights->fused ? 2 * st : st}, {ht, st}, {st, ht}}};
    std::array<bool, 3> dropped{};
    for (size_t i = 0; i < 3; ++i) {
        const ggml_tensor_extra_metalium * s = extra_of(weights->stacks[i]);
        dropped[i] = weights->stacks[i] != nullptr && ggml_metalium_stack_only_packed(s);
    }
    // every chip's slice of each dropped stack, from every chip's packed weights
    std::vector<std::array<std::vector<uint32_t>, 3>> words(chips.size());
    for (auto & chip : words) {
        for (size_t i = 0; i < 3; ++i) {
            if (dropped[i] && weights->records[i]) {
                const ttggml::gguf_linear_plan & held = *weights->record_plans[i];
                chip[i].assign(static_cast<size_t>(all) * held.banks * held.page / sizeof(uint32_t), 0u);
            } else if (dropped[i]) {
                chip[i].assign(static_cast<size_t>(all) * dims[i][0] * dims[i][1] * tile_words, 0u);
            }
        }
    }
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
    if (weights->records[0] && (dropped[0] || dropped[1])) {
        unpack_records(*weights, true, words[0]);
    }
    if (weights->records[2] && dropped[2]) {
        unpack_records(*weights, false, words[0]);
    }
#endif
    using src = ggml_metalium_moe_pack_source;
    for (uint32_t c = 0; c < chips.size(); ++c) {
        const uint32_t first_expert = layout.ep ? c * layout.experts : 0;
        const auto take = [&](const auto & packed) {
            return [&](uint64_t page, const ggml_metalium_moe_pack_tile & t) {
                if (t.source != src::gate && t.source != src::up && t.source != src::down) {
                    return;
                }
                const shard_tile at = locate(layout, weights->fused, ht, t.source, c, first_expert + t.expert, t.row, t.col);
                std::vector<uint32_t> & to = words[at.chip][at.stack];
                if (!to.empty()) {
                    std::memcpy(to.data() + at.index * tile_words, packed.data() + page * tile_words, tile_words * sizeof(uint32_t));
                }
            };
        };
        if (!weights->records[0]) {
            const ttnn::Tensor w0w1_host = metalium_device_shard(*weights->w0_w1, chips[c]).cpu();
            ggml_metalium_moe_pack_w0w1_each(plan, take(tt::tt_metal::host_buffer::get_as<uint32_t>(w0w1_host)));
        }
        if (!weights->records[2]) {
            const ttnn::Tensor w2_host = metalium_device_shard(*weights->w2, chips[c]).cpu();
            ggml_metalium_moe_pack_w2_each(plan, take(tt::tt_metal::host_buffer::get_as<uint32_t>(w2_host)));
        }
    }
    if (!weights->check_words.empty()) {
        for (size_t c = 0; c < words.size() && c < weights->check_words.size(); ++c) {
            for (size_t i = 0; i < 3; ++i) {
                const std::vector<uint32_t> & a = words[c][i], & b = weights->check_words[c][i];
                if (a.empty() || b.empty()) continue;
                size_t differ = 0, first = SIZE_MAX;
                for (size_t w = 0; w < std::min(a.size(), b.size()); ++w) {
                    if (a[w] != b[w]) { ++differ; first = std::min(first, w); }
                }
                metalium_log(GGML_LOG_LEVEL_INFO, "[moe restore check] '{}' chip {}: {} of {} words differ (sizes {} / {}), first at tile {}",
                    weights->stacks[i] != nullptr ? weights->stacks[i]->name : "-", c, differ, std::min(a.size(), b.size()), a.size(), b.size(),
                    first == SIZE_MAX ? -1 : static_cast<int64_t>(first / tile_words));
            }
        }
    }
    std::array<std::vector<ttnn::Tensor>, 3> hosts;
    for (size_t i = 0; i < 3; ++i) {
        for (auto & chip : words) {
            if (dropped[i] && !weights->records[i]) {
                const tt::tt_metal::TensorSpec spec(ttnn::Shape({1u, all, dims[i][0] * 32, dims[i][1] * 32}),
                    tt::tt_metal::TensorLayout(tile_dtype(weights->tiles), tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
                hosts[i].emplace_back(tt::tt_metal::HostBuffer(std::move(chip[i])), spec);
            }
        }
    }
    const uint64_t generation = ggml_metalium_next_store_generation();
    for (size_t i = 0; i < 3; ++i) {
        if (weights->stacks[i] == nullptr) {
            continue;
        }
        ggml_tensor_extra_metalium * s = extra_of(weights->stacks[i]);
        if (dropped[i] && weights->records[i]) {
            s->gguf = std::make_shared<const ttggml::gguf_linear_weight>(
                ttggml::gguf_linear_upload_words(mesh, weights->record_plans[i], all, std::move(words[0][i])));
        } else if (dropped[i]) {
            ttnn::Tensor stack = hosts_to_mesh(mesh, hosts[i], ttnn::DRAM_MEMORY_CONFIG);
            if (weights->topology[i]) {
                stack.update_tensor_topology(*weights->topology[i]);
            }
            s->expert_stack = std::make_shared<ttnn::Tensor>(std::move(stack));
        }
        s->moe_compute.reset();
        s->store_generation = generation;
        // the packed weights a captured trace may read go with the last stack's reference: those traces go before any replay
        if (weights->stacks[i]->buffer != nullptr) {
            g_metalium_moved_weight_buffers.push_back(
                static_cast<const ggml_backend_metalium_buffer_context *>(weights->stacks[i]->buffer->context));
        }
    }
    metalium_log_once("moe_compute: an expert stack read outside its MoE layer's moe_compute claim is given back from the "
                      "packed weights, which go");
}

#else

void ggml_metalium_moe_compute_restore(ggml_tensor_extra_metalium *) {}

size_t ggml_metalium_moe_compute_give_back_all() { return 0; }

ggml_metalium_moe_compute_census ggml_metalium_moe_compute_counts()
{
    return {};
}

const char * ggml_metalium_moe_compute_device_refusal(const ttnn::IDevice *, const ggml_metalium_moe_ffn &)
{
    return "this build's tt-metal moe_compute has no one-chip local output";
}

ttnn::Tensor ggml_metalium_moe_compute(ggml_backend_metalium_context *, const ggml_metalium_moe_ffn &, const std::optional<ttnn::Tensor> &,
                                       tt::tt_metal::DataType)
{
    GGML_ABORT("metalium: moe_compute is not in this build");
}

#endif
