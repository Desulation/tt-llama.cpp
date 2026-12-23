// SPDX-License-Identifier: MIT

#include "attn_step.hpp"

#include <algorithm>
#include <bit>
#include <vector>

#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include "tt-metalium/tt_backend_api_types.hpp"
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;
constexpr uint32_t q_heads = 24, kv_heads = 8, head_dim = 128, features = 16, max_w_rows = 2047;
constexpr uint32_t max_group = 16;      // the parts' rows of a group fill two tile rows
constexpr uint32_t batch_blocks = 2;    // blocks of 32 cells a compute step takes
constexpr uint32_t batches = 3;         // of them held at once
constexpr uint32_t window_blocks = 4;   // blocks whose distances and masks are read at once, a window for each K/V head held
constexpr uint32_t max_rects = 3;       // rows of cores a group lies on

struct cb_t {
    uint32_t index;
    uint32_t tiles;
    tt::DataFormat format;
    uint32_t bytes;    // a tile or page
    bool to_dest;      // FLOAT32 copied to DEST as it is; else a source register's 19 bits
};

std::vector<cb_t> circular_buffers(const attn_step_inputs& in) {
    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b;
    const tt::DataFormat gate = datatype_to_dataformat_converter(in.gate.dtype());
    const uint32_t f32_tile = tt::tile_size(f32), bf16_tile = tt::tile_size(bf16), gate_tile = tt::tile_size(gate);
    const uint32_t w_tile = tt::tile_size(datatype_to_dataformat_converter(in.w.dtype()));
    const uint32_t blocks = batch_blocks * batches;
    return {
        {0, 5, bf16, bf16_tile, false},                 // the group's q rows in 4 tiles, its r rows in the fifth
        {1, 4 * blocks, bf16, bf16_tile, false},        // K
        {2, 4 * blocks, bf16, bf16_tile, false},        // V
        {3, blocks, bf16, bf16_tile, false},            // w's rows by the cells' distances
        {4, blocks, bf16, bf16_tile, false},            // the cells' mask values in the heads' rows
        {5, 1, bf16, bf16_tile, false},                 // zeros
        {6, 1, bf16, bf16_tile, false},                 // ones down column 0
        {7, batches, tt::DataFormat::UInt32, 64, false},    // a batch's blocks and what they have
        {8, 4, gate, gate_tile, true},                  // the group's gate rows
        {9, 2, f32, f32_tile, true},                    // the parts' maxima, column 4 p + row for part p; the sink's in column 3
        {10, 10, f32, f32_tile, false},                 // the parts: rows 4 p .. 4 p + 2 of 4 V tiles and a sum tile
        // reader: the windows of distances and masks, two w tiles a block, the 64 B around each q and r face row
        {11, 1, bf16, kv_heads * window_blocks * 256 + batch_blocks * 2 * w_tile + 27 * 64 + 64, false},
        // writer: the parts' maxima, the gate rows, the sink logits, an output tile
        {12, 1, bf16, (max_group * 16 + 24 * 64 + 2 * 64 + 64) + gate_tile, false},
        {13, 1, bf16, 64, false},                       // pushed once the core's part is complete
        {14, batches, tt::DataFormat::UInt32, 64, false},   // reader to writer: a batch's blocks
        {16, batch_blocks, f32, f32_tile, true},        // scores
        {17, 1, f32, f32_tile, true},                   // the running maximum
        {18, 1, f32, f32_tile, true},                   // e^(old maximum - new)
        {19, batch_blocks, f32, f32_tile, false},       // e^(score - maximum)
        {20, 5, f32, f32_tile, true},                   // the running weighted V and sum
        {21, 2, f32, f32_tile, false},                  // the parts' weights
        {22, 4, gate, gate_tile, false},                // the group's gated heads
    };
}

uint64_t l1_bytes(const attn_step_inputs& in) {
    uint64_t bytes = 0;
    for (const cb_t& cb : circular_buffers(in)) {
        bytes += static_cast<uint64_t>(cb.tiles) * cb.bytes;
    }
    return bytes;
}

bool in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram();
}

bool tiles(const Tensor& t, const ttnn::Shape& shape) {
    return in_dram(t) && t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side && t.logical_shape() == shape;
}

bool floats(const Tensor& t, const ttnn::Shape& shape) {
    return tiles(t, shape) && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32);
}

uint32_t group_cores(const Tensor& t) {
    const CoreCoord grid = t.device()->compute_with_storage_grid_size();
    return std::min<uint32_t>(max_group, static_cast<uint32_t>(grid.x * grid.y) / kv_heads);
}

} // namespace

const char * attn_step_refusal(const attn_step_inputs& in, uint32_t n_kv, uint64_t l1_room) {
    if (!floats(in.q, ttnn::Shape({1, 1, q_heads, head_dim})) || !floats(in.r, ttnn::Shape({1, 1, q_heads, features})) ||
        !floats(in.t, ttnn::Shape({1, 1, 1, q_heads})) || !floats(in.gate, ttnn::Shape({1, 1, 1, q_heads * head_dim}))) {
        return "q, r, the sinks and the gate must be 24 heads' BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    const uint32_t w_rows = in.w.logical_shape()[-2];
    if (w_rows == 0 || w_rows > max_w_rows || !floats(in.w, ttnn::Shape({1, 1, w_rows, features}))) {
        return "w must be [1 to 2047, 16] BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    if (n_kv == 0 || n_kv % tile_side != 0 || !floats(in.mask, ttnn::Shape({1, 1, 1, n_kv}))) {
        return "the mask must be one row of n_kv BFLOAT16 or FLOAT32 values in 32 x 32 tiles, DRAM interleaved, n_kv a multiple of 32";
    }
    const ttnn::Shape row({1, 1, 1, n_kv});
    const bool one_page = in_dram(in.ids) && in.ids.layout() == Layout::ROW_MAJOR && in.ids.logical_shape() == row &&
        in.ids.buffer()->num_pages() == 1 && in.ids.buffer()->page_size() >= n_kv * 4;
    if ((!one_page && !tiles(in.ids, row)) || (in.ids.dtype() != DataType::INT32 && in.ids.dtype() != DataType::UINT32)) {
        return "the distances must be one row of n_kv INT32 or UINT32, a ROW_MAJOR page or 32 x 32 tiles, DRAM interleaved";
    }
    const uint32_t capacity = in.k.logical_shape()[-2];
    const ttnn::Shape cache({1, kv_heads, capacity, head_dim});
    if (!tiles(in.k, cache) || !tiles(in.v, cache) || in.k.dtype() != DataType::BFLOAT16 || in.v.dtype() != DataType::BFLOAT16 ||
        capacity < n_kv || capacity % tile_side != 0) {
        return "K and V must be [1, 8, n_kv or more, 128] BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    if (group_cores(in.q) == 0) {
        return "it needs a core for each of the 8 K/V heads";
    }
    if (l1_bytes(in) > l1_room) {
        return "its circular buffers do not fit below the live L1 buffers";
    }
    return nullptr;
}

namespace attn_step_device {

AttnStepDeviceOperation::program_factory_t AttnStepDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::AttnStepProgramFactory{};
}

void AttnStepDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = attn_step_refusal(t, a.n_kv, UINT64_MAX);
    TT_FATAL(refusal == nullptr, "attn_step: {}", refusal ? refusal : "");
}

void AttnStepDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

AttnStepDeviceOperation::spec_return_value_t AttnStepDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(ttnn::Shape({1, 1, 1, q_heads * head_dim}), TensorLayout(t.gate.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

AttnStepDeviceOperation::tensor_return_value_t AttnStepDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.q.device());
}

ttsl::hash::hash_t AttnStepDeviceOperation::compute_program_hash(const operation_attributes_t&, const tensor_args_t& t) {
    const CoreCoord grid = t.q.device()->compute_with_storage_grid_size();
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<AttnStepDeviceOperation>, q_heads, kv_heads, head_dim, features,
        t.q.dtype(), t.r.dtype(), t.t.dtype(), t.w.dtype(), t.ids.layout(), t.mask.dtype(), t.gate.dtype(), grid.x, grid.y);
}

namespace program {

namespace {

uint32_t address(const Tensor& t) { return static_cast<uint32_t>(t.buffer()->address()); }

std::vector<uint32_t> reader_args(const operation_attributes_t& a, const tensor_args_t& t) {
    return {address(t.q), address(t.r), address(t.w), address(t.ids), address(t.mask), address(t.k),
            static_cast<uint32_t>(t.w.logical_shape()[-2]), a.n_kv / tile_side, static_cast<uint32_t>(t.k.logical_shape()[-2]) / tile_side};
}

std::vector<uint32_t> writer_args(const tensor_args_t& t, const Tensor& output) { return {address(t.t), address(t.gate), address(output), address(t.v)}; }

std::vector<uint32_t> compute_args(const operation_attributes_t& a) { return {std::bit_cast<uint32_t>(a.scale)}; }

} // namespace

AttnStepProgramFactory::cached_program_t AttnStepProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = t.q.device();
    const uint32_t group = group_cores(t.q), n = group * kv_heads;
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n, device->compute_with_storage_grid_size(), true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n, true);

    // the same buffers on every core, so that a buffer has one address on all of them (the parts and their maxima are written there)
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const cb_t& cb : circular_buffers(t)) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(cb.tiles * cb.bytes, {{cb.index, cb.format}}).set_page_size(cb.index, cb.bytes));
        if (cb.to_dest && cb.format == tt::DataFormat::Float32) {
            unpack_to_dest[cb.index] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    const uint32_t parts_sem = CreateSemaphore(program, all_cores, 0), q_sem = CreateSemaphore(program, all_cores, 0);
    const uint32_t free_sem = CreateSemaphore(program, all_cores, 0), meta_sem = CreateSemaphore(program, all_cores, 0);
    for (uint32_t g = 1; g < kv_heads; ++g) {   // meta_sem + g
        const uint32_t id = CreateSemaphore(program, all_cores, 0);
        TT_FATAL(id == meta_sem + g, "attn_step: semaphore {} after {}", id, meta_sem);
    }

    std::vector<uint32_t> reader_accessors;
    for (const Tensor * x : {&t.q, &t.r, &t.w, &t.ids, &t.mask, &t.k}) {
        // the distances' ROW_MAJOR page grows with n_kv: its size stays out of the kernel
        (x == &t.ids ? RuntimePageSizeAccessorArgs(*x->buffer()) : TensorAccessorArgs(*x->buffer())).append_to(reader_accessors);
    }
    std::vector<uint32_t> writer_accessors;
    for (const Tensor * x : {&t.t, &t.gate, static_cast<const Tensor *>(&output), &t.v}) {
        TensorAccessorArgs(*x->buffer()).append_to(writer_accessors);
    }
    const auto elem = [](const Tensor& x) { return x.dtype() == DataType::FLOAT32 ? 4u : 2u; };

    KernelHandle reader = CreateMetaliumKernel(program, "attn_step_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"group", group}, {"groups", kv_heads}, {"batch", batch_blocks}, {"batches", batches}, {"window", window_blocks},
                               {"q_elem", elem(t.q)}, {"r_elem", elem(t.r)}, {"w_elem", elem(t.w)}, {"mask_elem", elem(t.mask)},
                               {"ids_tiles", t.ids.layout() == Layout::TILE ? 1u : 0u},
                               {"q_sem", q_sem}, {"meta_sem", meta_sem}, {"free_sem", free_sem}}});
    KernelHandle writer = CreateMetaliumKernel(program, "attn_step_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"group", group}, {"max_group", max_group}, {"batch", batch_blocks}, {"batches", batches}, {"t_elem", elem(t.t)}, {"gate_elem", elem(t.gate)},
                               {"parts_sem", parts_sem}}});
    KernelHandle compute = CreateMetaliumKernel(program, "attn_step_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"batch", batch_blocks}}});

    SetCommonRuntimeArgs(program, reader, reader_args(a, t));
    SetCommonRuntimeArgs(program, writer, writer_args(t, output));
    SetCommonRuntimeArgs(program, compute, compute_args(a));
    std::vector<CoreCoord> noc;
    for (const CoreCoord& core : cores) {
        noc.push_back(device->worker_core_from_logical_core(core));
    }
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t g = c / group, member = c % group;
        const CoreCoord merger = noc[g * group];
        std::vector<uint32_t> r{g, member};
        // the group's cores as rectangles, one a row of the grid (at most three), for its member 0
        for (uint32_t from = g * group; from < (g + 1) * group;) {
            uint32_t to = from + 1;
            while (to < (g + 1) * group && cores[to].y == cores[from].y) {
                ++to;
            }
            r.insert(r.end(), {static_cast<uint32_t>(noc[from].x), static_cast<uint32_t>(noc[from].y), static_cast<uint32_t>(noc[to - 1].x),
                               static_cast<uint32_t>(noc[to - 1].y), to - from - (from == g * group ? 1 : 0)});
            from = to;
        }
        TT_FATAL(r.size() <= 2 + max_rects * 5, "attn_step: a group over more than {} rows of cores", max_rects);
        r.resize(2 + max_rects * 5, 0);
        for (uint32_t p = 0; p < kv_heads; ++p) {
            r.insert(r.end(), {static_cast<uint32_t>(noc[p * group + member].x), static_cast<uint32_t>(noc[p * group + member].y)});
        }
        SetRuntimeArgs(program, reader, cores[c], r);
        SetRuntimeArgs(program, writer, cores[c], std::vector<uint32_t>{g, member, static_cast<uint32_t>(merger.x), static_cast<uint32_t>(merger.y)});
        SetRuntimeArgs(program, compute, cores[c], std::vector<uint32_t>{member});
    }
    return {std::move(program), shared_variables_t{reader, writer, compute}};
}

void AttnStepProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const auto set = [](auto& dst, const std::vector<uint32_t>& src) { std::copy(src.begin(), src.end(), &dst[0]); };
    set(GetCommonRuntimeArgs(program, vars.reader), reader_args(a, t));
    set(GetCommonRuntimeArgs(program, vars.writer), writer_args(t, output));
    set(GetCommonRuntimeArgs(program, vars.compute), compute_args(a));
}

} // namespace program

} // namespace attn_step_device

ttnn::Tensor attn_step(const attn_step_inputs& in, uint32_t n_kv, float scale) {
    return ttnn::device_operation::detail::launch<attn_step_device::AttnStepDeviceOperation>(
        attn_step_device::operation_attributes_t{n_kv, scale}, in);
}

} // namespace ttggml
