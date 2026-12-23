// SPDX-License-Identifier: MIT

#include "attn_inputs.hpp"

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
constexpr uint32_t q_heads = 24, kv_heads = 8, head_dim = 128, features = 16, channels = kv_heads * head_dim, kept = 3, taps = 4;
constexpr uint32_t store_rows = channels * kept / tile_side;   // of 32 values, for each of k and v

struct cb_t {
    uint32_t index;
    uint32_t tiles;
    tt::DataFormat format;
    uint32_t bytes;    // a tile or page
    bool to_dest;      // FLOAT32 copied to DEST as it is; else a source register's 19 bits
};

std::vector<cb_t> circular_buffers(const attn_inputs_operands& in) {
    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b;
    const uint32_t f32_tile = tt::tile_size(f32), bf16_tile = tt::tile_size(bf16);
    const auto tile_of = [](uint32_t index, const Tensor& t) {
        const tt::DataFormat format = datatype_to_dataformat_converter(t.dtype());
        return cb_t{index, 1, format, tt::tile_size(format), true};
    };
    return {
        tile_of(0, in.k),                             // the token: k in rows 0 .. 3, v in rows 4 .. 7
        {1, kept, f32, f32_tile, false},              // the saved tokens, 3 values a channel side by side
        {2, kept * kept, bf16, bf16_tile, false},     // the 0/1 tiles that pick a lag out of them
        {3, taps, f32, f32_tile, true},               // a tile a lag, rows as the token's
        tile_of(4, in.q),                             // head j of the core's 3 in rows 4 j .. 4 j + 3
        tile_of(5, in.scale_q),
        tile_of(6, in.r),                             // head j in row j
        tile_of(7, in.scale_r),
        {8, 1, tt::DataFormat::UInt32, 64, false},    // tau, k's and v's 4 dynamic taps, as FLOAT32 words
        {9, 1, bf16, 73 * 64, false},                 // reader: 70 face rows, the dynamic taps, tau
        {10, 1, bf16, 2 * 64 + 512, false},           // writer: the positions, a face of zeros
        {11, kept, bf16, bf16_tile, false},           // the saved tokens moved on, a tile a lag
        {16, 1, bf16, bf16_tile, false},              // K and V, rows as the token's
        {17, 1, bf16, bf16_tile, false},              // Q
        {18, 1, bf16, bf16_tile, false},              // R
        {19, kept, f32, f32_tile, false},             // the saved tokens moved on, as they came
    };
}

uint64_t l1_bytes(const attn_inputs_operands& in) {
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

// a core for each K/V head, each on a row of the grid of its own where it has 8
CoreRangeSet cores_of(const Tensor& t) {
    const CoreCoord grid = t.device()->compute_with_storage_grid_size();
    return grid.y >= kv_heads ? CoreRangeSet(CoreRange({0, 0}, {0, kv_heads - 1})) : num_cores_to_corerangeset(kv_heads, grid, true);
}

} // namespace

const char * attn_inputs_refusal(const attn_inputs_operands& in, const attn_inputs_params& p, uint64_t l1_room) {
    const ttnn::Shape row({1, 1, 1, channels});
    if (!floats(in.q, ttnn::Shape({1, 1, 1, q_heads * head_dim})) || !floats(in.k, row) || !floats(in.v, row) || in.k.dtype() != in.v.dtype() ||
        !floats(in.r, ttnn::Shape({1, 1, 1, q_heads * features}))) {
        return "q, k, v and r must be one row each of BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved, k and v of one type";
    }
    if (!floats(in.scale_q, ttnn::Shape({1, 1, q_heads, head_dim})) || !floats(in.scale_r, ttnn::Shape({1, 1, q_heads, features}))) {
        return "the scales must be 24 heads' BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    for (const Tensor * t : {&in.taps_k, &in.taps_v}) {
        if (!in_dram(*t) || t->layout() != Layout::ROW_MAJOR || t->dtype() != DataType::FLOAT32 ||
            t->logical_shape() != ttnn::Shape({1, 1, kv_heads, head_dim * taps})) {
            return "the taps must be the FLOAT32 copies in the program's order";
        }
    }
    const uint32_t rows = in.store.logical_shape()[-2];
    if (!tiles(in.store, ttnn::Shape({1, 1, rows, tile_side})) || in.store.dtype() != DataType::FLOAT32 || p.segment_k % tile_side != 0 ||
        p.segment_v % tile_side != 0 || p.segment_k / tile_side + store_rows > rows || p.segment_v / tile_side + store_rows > rows) {
        return "the store must be one row folded to FLOAT32 32 x 32 tiles, DRAM interleaved, that holds both segments";
    }
    const uint32_t capacity = in.cache_k.logical_shape()[-2];
    const ttnn::Shape cache({1, kv_heads, capacity, head_dim});
    if (!tiles(in.cache_k, cache) || !tiles(in.cache_v, cache) || in.cache_k.dtype() != DataType::BFLOAT16 ||
        in.cache_v.dtype() != DataType::BFLOAT16 || capacity % tile_side != 0) {
        return "the caches must be [1, 8, capacity, 128] BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    for (const Tensor * t : {&in.pos_k, &in.pos_v}) {
        if (!in_dram(*t) || t->layout() != Layout::ROW_MAJOR || t->dtype() != DataType::INT32 || t->logical_volume() != 1) {
            return "a position must be one INT32, ROW_MAJOR, DRAM interleaved";
        }
    }
    if (in.dyn_k.has_value() != in.dyn_v.has_value() || in.dyn_k.has_value() != in.tau.has_value()) {
        return "the dynamic taps of both convolutions and tau come together";
    }
    if (in.tau && (!floats(*in.dyn_k, ttnn::Shape({1, 1, 1, kv_heads * taps})) || !floats(*in.dyn_v, ttnn::Shape({1, 1, 1, kv_heads * taps})) ||
                   in.dyn_k->dtype() != in.dyn_v->dtype() || !floats(*in.tau, ttnn::Shape({1, 1, 1, 1})))) {
        return "the dynamic taps and tau must be BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    // the clip takes its epsilon as a small part of the threshold
    if (!(p.eps_v > 0.0f) || !(p.threshold > 0.0f) || !(p.threshold_r > 0.0f) || !(p.eps <= 1e-4f * p.threshold) || !(p.eps_r <= 1e-4f * p.threshold_r)) {
        return "the thresholds and V's epsilon must be above 0, the clips' epsilons far below their thresholds";
    }
    const CoreCoord grid = in.q.device()->compute_with_storage_grid_size();
    if (grid.x * grid.y < kv_heads) {
        return "it needs a core for each of the 8 K/V heads";
    }
    if (l1_bytes(in) > l1_room) {
        return "its circular buffers do not fit below the live L1 buffers";
    }
    return nullptr;
}

namespace attn_inputs_device {

AttnInputsDeviceOperation::program_factory_t AttnInputsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::AttnInputsProgramFactory{};
}

void AttnInputsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = attn_inputs_refusal(t, a, UINT64_MAX);
    TT_FATAL(refusal == nullptr, "attn_inputs: {}", refusal ? refusal : "");
}

void AttnInputsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

AttnInputsDeviceOperation::spec_return_value_t AttnInputsDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t&) {
    spec_return_value_t specs;
    for (uint32_t width : {head_dim, features}) {
        specs.push_back(TensorSpec(ttnn::Shape({1, 1, q_heads, width}),
                                   TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    }
    return specs;
}

AttnInputsDeviceOperation::tensor_return_value_t AttnInputsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.q.device()));
    }
    return out;
}

ttsl::hash::hash_t AttnInputsDeviceOperation::compute_program_hash(const operation_attributes_t&, const tensor_args_t& t) {
    const CoreCoord grid = t.q.device()->compute_with_storage_grid_size();
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<AttnInputsDeviceOperation>, t.q.dtype(), t.k.dtype(), t.r.dtype(),
        t.scale_q.dtype(), t.scale_r.dtype(), t.tau.has_value(), t.tau ? t.dyn_k->dtype() : DataType::BFLOAT16,
        t.tau ? t.tau->dtype() : DataType::BFLOAT16, grid.x, grid.y);
}

namespace program {

namespace {

uint32_t address(const Tensor& t) { return static_cast<uint32_t>(t.buffer()->address()); }

// a sliding layer has no dynamic taps and no tau: k stands in for them and is not read as them
std::vector<const Tensor *> reader_tensors(const tensor_args_t& t) {
    return {&t.k, &t.v, &t.q, &t.r, &t.scale_q, &t.scale_r, t.dyn_k ? &*t.dyn_k : &t.k, t.dyn_v ? &*t.dyn_v : &t.k, t.tau ? &*t.tau : &t.k};
}

std::vector<const Tensor *> writer_tensors(const tensor_args_t& t, const tensor_return_value_t& out) {
    return {&t.store, &t.taps_k, &t.taps_v, &t.cache_k, &t.cache_v, &t.pos_k, &t.pos_v, &out[0], &out[1]};
}

std::vector<uint32_t> addresses(const std::vector<const Tensor *>& tensors) {
    std::vector<uint32_t> out;
    for (const Tensor * t : tensors) {
        out.push_back(address(*t));
    }
    return out;
}

std::vector<uint32_t> accessors(const std::vector<const Tensor *>& tensors) {
    std::vector<uint32_t> out;
    for (const Tensor * t : tensors) {
        TensorAccessorArgs(*t->buffer()).append_to(out);
    }
    return out;
}

std::vector<uint32_t> writer_args(const operation_attributes_t& a, const tensor_args_t& t, const tensor_return_value_t& out) {
    std::vector<uint32_t> args = addresses(writer_tensors(t, out));
    args.insert(args.end(), {static_cast<uint32_t>(t.cache_k.logical_shape()[-2]) / tile_side, a.segment_k / tile_side, a.segment_v / tile_side});
    return args;
}

std::vector<uint32_t> compute_args(const operation_attributes_t& a) {
    std::vector<uint32_t> args;
    for (float x : {a.conv_scale, a.threshold, a.threshold_r, a.eps / a.threshold, a.eps_r / a.threshold_r, a.eps_v}) {
        args.push_back(std::bit_cast<uint32_t>(x));
    }
    return args;
}

} // namespace

AttnInputsProgramFactory::cached_program_t AttnInputsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const CoreRangeSet all_cores = cores_of(t.q);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, kv_heads, true);

    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const cb_t& cb : circular_buffers(t)) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(cb.tiles * cb.bytes, {{cb.index, cb.format}}).set_page_size(cb.index, cb.bytes));
        if (cb.to_dest && cb.format == tt::DataFormat::Float32) {
            unpack_to_dest[cb.index] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    const auto elem = [](const Tensor& x) { return x.dtype() == DataType::FLOAT32 ? 4u : 2u; };
    const uint32_t whole = t.tau.has_value() ? 1 : 0;

    KernelHandle reader = CreateMetaliumKernel(program, "attn_inputs_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = accessors(reader_tensors(t)),
        .named_compile_args = {{"x_elem", elem(t.k)}, {"q_elem", elem(t.q)}, {"r_elem", elem(t.r)}, {"scale_q_elem", elem(t.scale_q)},
                               {"scale_r_elem", elem(t.scale_r)}, {"dyn_elem", elem(t.dyn_k ? *t.dyn_k : t.k)},
                               {"tau_elem", elem(t.tau ? *t.tau : t.k)}, {"whole", whole}}});
    KernelHandle writer = CreateMetaliumKernel(program, "attn_inputs_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = accessors(writer_tensors(t, output))});
    KernelHandle compute = CreateMetaliumKernel(program, "attn_inputs_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"whole", whole}}});

    SetCommonRuntimeArgs(program, reader, addresses(reader_tensors(t)));
    SetCommonRuntimeArgs(program, writer, writer_args(a, t, output));
    SetCommonRuntimeArgs(program, compute, compute_args(a));
    for (uint32_t g = 0; g < kv_heads; ++g) {
        SetRuntimeArgs(program, reader, cores[g], std::vector<uint32_t>{g});
        SetRuntimeArgs(program, writer, cores[g], std::vector<uint32_t>{g});
    }
    return {std::move(program), shared_variables_t{reader, writer, compute}};
}

void AttnInputsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const auto set = [](auto& dst, const std::vector<uint32_t>& src) { std::copy(src.begin(), src.end(), &dst[0]); };
    set(GetCommonRuntimeArgs(program, vars.reader), addresses(reader_tensors(t)));
    set(GetCommonRuntimeArgs(program, vars.writer), writer_args(a, t, output));
    set(GetCommonRuntimeArgs(program, vars.compute), compute_args(a));
}

} // namespace program

} // namespace attn_inputs_device

std::vector<ttnn::Tensor> attn_inputs(const attn_inputs_operands& in, const attn_inputs_params& p) {
    return ttnn::device_operation::detail::launch<attn_inputs_device::AttnInputsDeviceOperation>(p, in);
}

} // namespace ttggml
