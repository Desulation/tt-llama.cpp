// SPDX-License-Identifier: MIT

#include "qkvr_rows.hpp"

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

// [1, 1, rows, cols] in tiles the kernels read
bool float_matrix(const Tensor& t, uint32_t rows, uint32_t cols) {
    if (t.storage_type() != StorageType::DEVICE || t.buffer() == nullptr || t.is_sharded() || !t.buffer()->is_dram() ||
        t.layout() != Layout::TILE || (t.dtype() != DataType::BFLOAT16 && t.dtype() != DataType::FLOAT32) ||
        t.tensor_spec().tile().get_height() != tile_side || t.tensor_spec().tile().get_width() != tile_side) {
        return false;
    }
    const ttnn::Shape s = t.logical_shape();
    return s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == cols;
}

} // namespace

const char * qkvr_rows_operand_refusal(const Tensor& x, const std::optional<Tensor>& scale, const std::optional<Tensor>& tau, uint32_t heads) {
    const uint32_t T = x.logical_shape()[-2], width = x.logical_shape()[-1];
    if (heads == 0 || heads > tile_side || T == 0 || width == 0 || width % heads != 0 || !float_matrix(x, T, width)) {
        return "x must be [T, H D] BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved, H at most 32";
    }
    const uint32_t D = width / heads;
    if (D != 16 && (D % tile_side != 0 || D > 1024)) {
        return "heads of 16 or of a multiple of 32 up to 1024 values";
    }
    if (scale.has_value() && !float_matrix(*scale, heads, D)) {
        return "the scale must be [H, D] BFLOAT16 or FLOAT32 32 x 32 tiles, DRAM interleaved";
    }
    if (tau.has_value() && !float_matrix(*tau, 1, T)) {
        return "tau must be one row of T BFLOAT16 or FLOAT32 values in 32 x 32 tiles, DRAM interleaved";
    }
    return nullptr;
}

namespace qkvr_rows_device {

QkvrRowsDeviceOperation::program_factory_t QkvrRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::QkvrRowsProgramFactory{};
}

void QkvrRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = qkvr_rows_operand_refusal(t.x, t.scale, t.tau, a.heads);
    TT_FATAL(refusal == nullptr, "qkvr_rows: {}", refusal ? refusal : "");
}

void QkvrRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

QkvrRowsDeviceOperation::spec_return_value_t QkvrRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t T = t.x.logical_shape()[-2], D = t.x.logical_shape()[-1] / a.heads;
    const ttnn::Shape shape = D % tile_side == 0 ? ttnn::Shape({1, a.heads, T, D}) : ttnn::Shape({1, T, a.heads, D});
    return TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

QkvrRowsDeviceOperation::tensor_return_value_t QkvrRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.x.device());
}

ttsl::hash::hash_t QkvrRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    const auto held = [](const std::optional<Tensor>& o) { return o.has_value() ? static_cast<uint32_t>(o->dtype()) + 1 : 0u; };
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<QkvrRowsDeviceOperation>, a.heads, a.norm,
        t.x.logical_shape()[-1], t.x.dtype(), held(t.scale), held(t.tau));
}

namespace program {

namespace {

uint32_t address(const std::optional<Tensor>& t) { return t.has_value() ? static_cast<uint32_t>(t->buffer()->address()) : 0u; }

// the addresses of x, the scale and tau, T
std::vector<uint32_t> reader_args(const tensor_args_t& t) {
    return {address(t.x), address(t.scale), address(t.tau), static_cast<uint32_t>(t.x.logical_shape()[-2])};
}

// eps, the threshold (the norm's 1 / D) and the gain, FP32 bits
std::vector<uint32_t> compute_args(const operation_attributes_t& a, const tensor_args_t& t) {
    const float mean = static_cast<float>(a.heads) / static_cast<float>(t.x.logical_shape()[-1]);
    return {std::bit_cast<uint32_t>(a.eps), std::bit_cast<uint32_t>(a.norm ? mean : a.threshold), std::bit_cast<uint32_t>(a.gain)};
}

std::vector<uint32_t> writer_args(const Tensor& output) { return {address(output)}; }

// The run of units [first, first + count) of core i of n.
std::pair<uint32_t, uint32_t> run_of(const operation_attributes_t& a, const tensor_args_t& t, uint32_t i, uint32_t n) {
    const uint32_t T = t.x.logical_shape()[-2], D = t.x.logical_shape()[-1] / a.heads;
    const uint32_t units = D % tile_side == 0 ? a.heads * ((T + tile_side - 1) / tile_side) : T;
    return {units / n * i + std::min(i, units % n), units / n + (i < units % n ? 1 : 0)};
}

} // namespace

QkvrRowsProgramFactory::cached_program_t QkvrRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    const uint32_t H = a.heads, D = t.x.logical_shape()[-1] / H, cols = std::max(D / tile_side, 1u);
    // the whole grid: T sets how many cores have work, and is not in the hash
    const CoreCoord grid = t.x.device()->compute_with_storage_grid_size();
    const uint32_t n = static_cast<uint32_t>(grid.x * grid.y);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n, true);

    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b;
    const tt::DataFormat x_format = datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat s_format = t.scale.has_value() ? datatype_to_dataformat_converter(t.scale->dtype()) : bf16;
    const tt::DataFormat t_format = t.tau.has_value() ? datatype_to_dataformat_converter(t.tau->dtype()) : bf16;
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    auto make_cb = [&](uint32_t index, uint32_t tiles, tt::DataFormat f) {
        const uint32_t bytes = tt::tile_size(f);
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
        unpack_to_dest[index] = f == f32 ? UnpackToDestMode::UnpackToDestFp32 : UnpackToDestMode::Default;
    };
    make_cb(0, 2 * cols, x_format);       // a unit's x tiles
    if (t.scale.has_value()) {
        make_cb(1, 2 * cols, s_format);   // the unit's scale: the head's values in row 0, or the [H, D] plane, held
    }
    make_cb(2, 1, f32);                   // the factor, column 0
    if (t.tau.has_value()) {
        make_cb(5, 2, f32);               // the unit's tau, column 0
    }
    make_cb(16, 2 * cols, bf16);
    // reader: the scale's tiles, a 64 B block a head of x, tau's face row pair, 64 B aligned
    const uint32_t scratch = cols * tt::tile_size(s_format) + (H + 3) * 64;
    CreateCircularBuffer(program, all_cores, CircularBufferConfig(scratch, {{3, bf16}}).set_page_size(3, scratch));

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*(t.scale ? *t.scale : t.x).buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*(t.tau ? *t.tau : t.x).buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "qkvr_rows_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"H", H}, {"D", D}, {"scaled", t.scale ? 1u : 0u}, {"has_tau", t.tau ? 1u : 0u},
                               {"x_elem", x_format == f32 ? 4u : 2u}, {"s_elem", s_format == f32 ? 4u : 2u},
                               {"t_elem", t_format == f32 ? 4u : 2u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "qkvr_rows_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"cols", cols}}});
    KernelHandle compute = CreateMetaliumKernel(program, "qkvr_rows_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false,
        .named_compile_args = {{"cols", cols}, {"scaled", !t.scale ? 0u : D % tile_side == 0 ? 1u : 2u}, {"norm", a.norm ? 1u : 0u},
                               {"has_tau", t.tau ? 1u : 0u}}});

    SetCommonRuntimeArgs(program, reader, reader_args(t));
    SetCommonRuntimeArgs(program, writer, writer_args(output));
    SetCommonRuntimeArgs(program, compute, compute_args(a, t));
    for (uint32_t i = 0; i < n; ++i) {
        const auto [first, count] = run_of(a, t, i, n);
        for (const KernelHandle kernel : {reader, writer, compute}) {
            SetRuntimeArgs(program, kernel, cores[i], std::vector<uint32_t>{first, count});
        }
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, cores, t.x.logical_shape()[-2]}};
}

void QkvrRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    auto& vars = cached_program.shared_variables;
    auto set = [](auto& dst, const std::vector<uint32_t>& src) { std::copy(src.begin(), src.end(), &dst[0]); };
    set(GetCommonRuntimeArgs(program, vars.reader), reader_args(t));
    set(GetCommonRuntimeArgs(program, vars.writer), writer_args(output));
    set(GetCommonRuntimeArgs(program, vars.compute), compute_args(a, t));
    const uint32_t tokens = t.x.logical_shape()[-2], n = static_cast<uint32_t>(vars.cores.size());
    if (tokens == vars.tokens) {
        return;
    }
    vars.tokens = tokens;
    for (uint32_t i = 0; i < n; ++i) {
        const auto [first, count] = run_of(a, t, i, n);
        for (const KernelHandle kernel : {vars.reader, vars.writer, vars.compute}) {
            set(GetRuntimeArgs(program, kernel, vars.cores[i]), {first, count});
        }
    }
}

} // namespace program

} // namespace qkvr_rows_device

ttnn::Tensor qkvr_rows(const Tensor& x, const std::optional<Tensor>& scale, const std::optional<Tensor>& tau, uint32_t heads, bool norm,
                       float eps, float threshold, float gain) {
    return ttnn::device_operation::detail::launch<qkvr_rows_device::QkvrRowsDeviceOperation>(
        qkvr_rows_device::operation_attributes_t{heads, norm, eps, threshold, gain}, qkvr_rows_device::tensor_args_t{x, scale, tau});
}

} // namespace ttggml
