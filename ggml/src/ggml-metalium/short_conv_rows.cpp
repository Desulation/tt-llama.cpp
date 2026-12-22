// SPDX-License-Identifier: MIT

#include "short_conv_rows.hpp"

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
#include "ggml-metalium-internal.hpp"
#include "utils.hpp"

using namespace tt::tt_metal;

namespace ttggml {
using namespace ttnn;

namespace {

constexpr uint32_t tile_side = tt::constants::TILE_HEIGHT;

bool dram_tiles(const Tensor& t, DataType dtype) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.dtype() == dtype && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

// [1, 1, rows, cols]
bool matrix(const Tensor& t, uint32_t rows, uint32_t cols) {
    const ttnn::Shape s = t.logical_shape();
    return s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == cols;
}

} // namespace

const char * short_conv_rows_operand_refusal(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& dyn, const Tensor& store,
                                             uint32_t taps, uint32_t heads, uint32_t segment) {
    if (taps < 2 || taps > short_conv_rows_max_taps) {
        return "2 to 4 taps";
    }
    const uint32_t K = taps - 1, T = x.logical_shape()[-2], C = x.logical_shape()[-1];
    if (!dram_tiles(x, DataType::BFLOAT16) || !matrix(x, T, C) || T < K || C == 0 || C % tile_side != 0) {
        return "x must be [T, C] BFLOAT16 32 x 32 tiles, DRAM interleaved, T at least taps - 1, C a multiple of 32";
    }
    if (!dram_tiles(weight, DataType::BFLOAT16) || !matrix(weight, C, taps)) {
        return "the weight must be [C, taps] BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    if (dyn.has_value() != (heads != 0)) {
        return "per-token taps and their head count go together";
    }
    if (heads != 0 && (C % heads != 0 || (C / heads) % tile_side != 0 || taps * heads > short_conv_rows_max_dyn ||
                       !dram_tiles(*dyn, DataType::BFLOAT16) || !matrix(*dyn, T, taps * heads))) {
        return "the per-token taps must be [T, taps heads] BFLOAT16 32 x 32 tiles, DRAM interleaved, a head whole columns of 32 channels";
    }
    if (!dram_tiles(store, DataType::FLOAT32) || !matrix(store, store.logical_shape()[-2], tile_side) || segment % (tile_side * K) != 0 ||
        static_cast<uint64_t>(segment) + static_cast<uint64_t>(K) * C > static_cast<uint64_t>(store.logical_shape()[-2]) * tile_side) {
        return "the store must be a one-row FLOAT32 row fold holding the segment, which starts at a multiple of 32 (taps - 1)";
    }
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    if (C / tile_side > short_conv_rows_max_columns_per_core * static_cast<uint32_t>(grid.x * grid.y)) {
        return "more than 8 columns of 32 channels a core";
    }
    return nullptr;
}

namespace short_conv_rows_device {

ShortConvRowsDeviceOperation::program_factory_t ShortConvRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::ShortConvRowsProgramFactory{};
}

void ShortConvRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = short_conv_rows_operand_refusal(t.x, t.weight, t.dyn, t.store, a.taps, a.heads, a.segment);
    TT_FATAL(refusal == nullptr, "short_conv_rows: {}", refusal ? refusal : "");
}

void ShortConvRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

ShortConvRowsDeviceOperation::spec_return_value_t ShortConvRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return TensorSpec(t.x.logical_shape(), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

ShortConvRowsDeviceOperation::tensor_return_value_t ShortConvRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

// T, scale, segment and every address are runtime arguments; every operand's dtype and layout is fixed (validate)
ttsl::hash::hash_t ShortConvRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<ShortConvRowsDeviceOperation>, a.taps, a.heads,
        t.x.logical_shape()[-1]);
}

namespace program {

namespace {

uint32_t address(const Tensor& t) { return static_cast<uint32_t>(t.buffer()->address()); }

uint32_t tile_rows_of(const tensor_args_t& t) { return (t.x.logical_shape()[-2] + tile_side - 1) / tile_side; }

// 0 x, 1 weight, 2 store, 3 dyn (0 without heads), 4 T, 5 segment, 6 the core's first column, 7 the column step
std::vector<uint32_t> reader_args(const operation_attributes_t& a, const tensor_args_t& t, uint32_t m, uint32_t n) {
    return {address(t.x), address(t.weight), address(t.store), t.dyn ? address(*t.dyn) : 0u,
            static_cast<uint32_t>(t.x.logical_shape()[-2]), a.segment, m, n};
}

// 0 the core's columns, 1 tile rows, 2 scale (FP32 bits)
std::vector<uint32_t> compute_args(const operation_attributes_t& a, const tensor_args_t& t, uint32_t m, uint32_t n) {
    const uint32_t cols = t.x.logical_shape()[-1] / tile_side;
    return {(cols - 1 - m) / n + 1, tile_rows_of(t), std::bit_cast<uint32_t>(a.scale)};
}

// 0 the output, 1 tile rows, 2 the core's first column, 3 the column step
std::vector<uint32_t> writer_args(const tensor_args_t& t, const Tensor& output, uint32_t m, uint32_t n) {
    return {address(output), tile_rows_of(t), m, n};
}

} // namespace

ShortConvRowsProgramFactory::cached_program_t ShortConvRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const uint32_t cols = t.x.logical_shape()[-1] / tile_side;
    const CoreCoord grid = t.x.device()->compute_with_storage_grid_size();
    const uint32_t n = std::min(cols, static_cast<uint32_t>(grid.x * grid.y));
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n, true);

    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b;
    const uint32_t f32_bytes = tt::tile_size(f32), bf16_bytes = tt::tile_size(bf16);
    auto make_cb = [&](uint32_t index, uint32_t tiles, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    make_cb(0, 2 * a.taps, bf16, bf16_bytes);       // per output tile x shifted by K .. 0 tokens
    make_cb(1, 2, bf16, bf16_bytes);                // a column's taps, tap k in row k
    if (a.heads != 0) {
        make_cb(2, 2 * a.taps, bf16, bf16_bytes);   // per output tile the per-token taps in the windows' order, column 0
    }
    make_cb(3, 5, bf16, bf16_bytes);                // reader: the tile above, this tile, the weight tile, two dyn tiles
    make_cb(4, 1, f32, f32_bytes);                  // reader: the column's K fold rows
    make_cb(16, 2, f32, f32_bytes);

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.weight.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.store.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*(t.dyn ? *t.dyn : t.x).buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "short_conv_rows_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"taps", a.taps}, {"heads", a.heads}, {"cols", cols}}});
    KernelHandle writer = CreateMetaliumKernel(program, "short_conv_rows_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"cols", cols}}});
    KernelHandle compute = CreateMetaliumKernel(program, "short_conv_rows_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .dst_full_sync_en = true, .math_approx_mode = false,
        .named_compile_args = {{"taps", a.taps}, {"dyn", a.heads != 0 ? 1u : 0u}}});

    for (uint32_t m = 0; m < n; ++m) {
        SetRuntimeArgs(program, reader, cores[m], reader_args(a, t, m, n));
        SetRuntimeArgs(program, compute, cores[m], compute_args(a, t, m, n));
        SetRuntimeArgs(program, writer, cores[m], writer_args(t, output, m, n));
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, cores}};
}

void ShortConvRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const uint32_t n = static_cast<uint32_t>(vars.cores.size());
    auto set = [](auto& dst, const std::vector<uint32_t>& src) { std::copy(src.begin(), src.end(), &dst[0]); };
    for (uint32_t m = 0; m < n; ++m) {
        const CoreCoord& core = vars.cores[m];
        set(GetRuntimeArgs(program, vars.reader, core), reader_args(a, t, m, n));
        set(GetRuntimeArgs(program, vars.compute, core), compute_args(a, t, m, n));
        set(GetRuntimeArgs(program, vars.writer, core), writer_args(t, output, m, n));
    }
}

} // namespace program

} // namespace short_conv_rows_device

ttnn::Tensor short_conv_rows(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& dyn, const Tensor& store,
                             uint32_t taps, uint32_t heads, uint32_t segment, float scale) {
    return ttnn::device_operation::detail::launch<short_conv_rows_device::ShortConvRowsDeviceOperation>(
        short_conv_rows_device::operation_attributes_t{taps, heads, segment, scale},
        short_conv_rows_device::tensor_args_t{x, weight, dyn, store});
}

} // namespace ttggml
