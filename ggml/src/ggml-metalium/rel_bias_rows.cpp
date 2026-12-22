// SPDX-License-Identifier: MIT

#include "rel_bias_rows.hpp"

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

bool in_dram(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram();
}

bool f32_or_bf16(DataType d) { return d == DataType::FLOAT32 || d == DataType::BFLOAT16; }

bool float_tiles(const Tensor& t) {
    return in_dram(t) && t.layout() == Layout::TILE && f32_or_bf16(t.dtype()) &&
        t.tensor_spec().tile().get_height() == tile_side && t.tensor_spec().tile().get_width() == tile_side;
}

} // namespace

const char * rel_bias_rows_operand_refusal(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids,
                                           const Tensor& mask) {
    if (!float_tiles(w) || !float_tiles(r) || !float_tiles(sinks) || !float_tiles(mask)) {
        return "w, r, the sinks and the mask must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    if (!in_dram(ids) || ids.layout() != Layout::ROW_MAJOR || (ids.dtype() != DataType::INT32 && ids.dtype() != DataType::UINT32)) {
        return "the ids must be INT32 or UINT32, ROW_MAJOR, DRAM interleaved";
    }
    const ttnn::Shape ws = w.logical_shape(), rs = r.logical_shape(), is = ids.logical_shape();
    if (ws.rank() != 4 || rs.rank() != 4 || is.rank() != 4 || ws[0] != 1 || ws[1] != 1 || rs[0] != 1 || rs[3] != ws[3]) {
        return "w must be [1, 1, Pw, K] and r [1, T, H, K]";
    }
    const uint32_t Pw = ws[2], K = ws[3], T = rs[1], H = rs[2], n = is[3];
    if (Pw < 1 || Pw > rel_bias_rows_max_distances || K < 1 || K > rel_bias_rows_max_features || H < 1 ||
        H > rel_bias_rows_max_heads || T < 2 || n < 1 || n % tile_side != 0) {
        return "Pw must be 1 to 2047, K 1 to 31, H 1 to 32, T at least 2 and n a multiple of 32";
    }
    if (is != ttnn::Shape({1, 1, T, n}) || mask.logical_shape() != is || sinks.logical_shape() != ttnn::Shape({1, 1, T, H})) {
        return "the sinks must be [1, 1, T, H], the ids and the mask [1, 1, T, n]";
    }
    if (ids.buffer()->num_pages() != T || ids.buffer()->page_size() != n * 4) {
        return "the ids must have a page a row";
    }
    return nullptr;
}

namespace rel_bias_rows_device {

RelBiasRowsDeviceOperation::program_factory_t RelBiasRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::RelBiasRowsProgramFactory{};
}

void RelBiasRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = rel_bias_rows_operand_refusal(t.w, t.r, t.sinks, t.ids, t.mask);
    TT_FATAL(refusal == nullptr && f32_or_bf16(a.out_dtype), "rel_bias_rows: {}",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32");
}

void RelBiasRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

RelBiasRowsDeviceOperation::spec_return_value_t RelBiasRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const ttnn::Shape is = t.ids.logical_shape();
    return TensorSpec(ttnn::Shape({1, t.r.logical_shape()[2], is[2], is[3]}),
                      TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

RelBiasRowsDeviceOperation::tensor_return_value_t RelBiasRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(a, t), t.w.device());
}

// T, n, the ids' page size, the work split and every address are runtime arguments: one program per (H, K, Pw, dtypes)
ttsl::hash::hash_t RelBiasRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    const ttnn::Shape ws = t.w.logical_shape();
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<RelBiasRowsDeviceOperation>, a.out_dtype,
        t.w.dtype(), t.r.dtype(), t.sinks.dtype(), t.mask.dtype(), t.r.logical_shape()[2], ws[3], ws[2]);
}

namespace program {

namespace {

struct run_t {
    uint32_t T, n, first, last;   // the core's blocks [first, last) in token-major order
};

run_t run_of(const tensor_args_t& t, uint32_t core, uint32_t cores) {
    const ttnn::Shape is = t.ids.logical_shape();
    const uint64_t blocks = static_cast<uint64_t>((is[2] + tile_side - 1) / tile_side) * (is[3] / tile_side);
    return {is[2], is[3], static_cast<uint32_t>(core * blocks / cores), static_cast<uint32_t>((core + 1) * blocks / cores)};
}

// 0 w, 1 r, 2 sinks, 3 ids, 4 mask, 5 the ids' page size, 6 T, 7 n, 8 first, 9 last
std::vector<uint32_t> reader_args(const tensor_args_t& t, const run_t& b) {
    return {static_cast<uint32_t>(t.w.buffer()->address()), static_cast<uint32_t>(t.r.buffer()->address()),
            static_cast<uint32_t>(t.sinks.buffer()->address()), static_cast<uint32_t>(t.ids.buffer()->address()),
            static_cast<uint32_t>(t.mask.buffer()->address()), static_cast<uint32_t>(t.ids.buffer()->aligned_page_size()),
            b.T, b.n, b.first, b.last};
}

// 0 T, 1 n, 2 first, 3 last
std::vector<uint32_t> compute_args(const run_t& b) { return {b.T, b.n, b.first, b.last}; }

// 0 the output, 1 T, 2 n, 3 first, 4 last
std::vector<uint32_t> writer_args(const Tensor& out, const run_t& b) {
    return {static_cast<uint32_t>(out.buffer()->address()), b.T, b.n, b.first, b.last};
}

} // namespace

RelBiasRowsProgramFactory::cached_program_t RelBiasRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = t.w.device();
    const uint32_t H = t.r.logical_shape()[2], Pw = t.w.logical_shape()[2], K = t.w.logical_shape()[3];
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = static_cast<uint32_t>(grid.x * grid.y);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(num_cores, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, num_cores, true);

    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b,
                         w_format = datatype_to_dataformat_converter(t.w.dtype()),
                         r_format = datatype_to_dataformat_converter(t.r.dtype()),
                         s_format = datatype_to_dataformat_converter(t.sinks.dtype()),
                         m_format = datatype_to_dataformat_converter(t.mask.dtype()),
                         o_format = datatype_to_dataformat_converter(a.out_dtype);
    auto make_cb = [&](uint32_t index, uint32_t pages, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(pages * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    // 0 the gathered rows of w, a tile a token; 1 a token block's r tiles with the sinks' column; 2 the block's mask;
    // 3 the products, a tile a token; 4 the products regrouped, a tile a head; 16 out. Reader scratch: 5 w's rows (64 B
    // each) and the zero row, 6 w's tiles as read, 7 the block's ids (128 B a token), 8 the sinks' tile
    make_cb(0, 8, bf16, tt::tile_size(bf16));
    make_cb(1, tile_side, r_format, tt::tile_size(r_format));
    make_cb(2, 2, m_format, tt::tile_size(m_format));
    make_cb(3, 4, o_format, tt::tile_size(o_format));
    make_cb(4, H, o_format, tt::tile_size(o_format));
    make_cb(5, 1, bf16, (Pw + 1) * 64);
    make_cb(6, 4, w_format, tt::tile_size(w_format));
    make_cb(7, 1, tt::DataFormat::UInt32, tile_side * tile_side * 4);
    make_cb(8, 1, s_format, tt::tile_size(s_format));
    make_cb(16, 4, o_format, tt::tile_size(o_format));
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (m_format == f32) {
        unpack_to_dest[2] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (o_format == f32) {
        unpack_to_dest[4] = UnpackToDestMode::UnpackToDestFp32;
    }

    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.w.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.r.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.sinks.buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.mask.buffer()).append_to(reader_accessors);
    RuntimePageSizeAccessorArgs(*t.ids.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output.buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "rel_bias_rows_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"H", H}, {"K", K}, {"Pw", Pw}, {"w_bf16", w_format == bf16 ? 1u : 0u},
                               {"r_bf16", r_format == bf16 ? 1u : 0u}, {"s_bf16", s_format == bf16 ? 1u : 0u},
                               {"m_bf16", m_format == bf16 ? 1u : 0u}}});
    KernelHandle writer = CreateMetaliumKernel(program, "rel_bias_rows_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"H", H}, {"o_bf16", o_format == bf16 ? 1u : 0u}}});
    KernelHandle compute = CreateMetaliumKernel(program, "rel_bias_rows_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"H", H}}});

    for (uint32_t c = 0; c < num_cores; ++c) {
        const run_t b = run_of(t, c, num_cores);
        SetRuntimeArgs(program, reader, cores[c], reader_args(t, b));
        SetRuntimeArgs(program, compute, cores[c], compute_args(b));
        SetRuntimeArgs(program, writer, cores[c], writer_args(output, b));
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, cores}};
}

void RelBiasRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const uint32_t num_cores = static_cast<uint32_t>(vars.cores.size());
    auto set = [](auto& dst, const std::vector<uint32_t>& src) {
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = src[i];
        }
    };
    for (uint32_t c = 0; c < num_cores; ++c) {
        const run_t b = run_of(t, c, num_cores);
        set(GetRuntimeArgs(program, vars.reader, vars.cores[c]), reader_args(t, b));
        set(GetRuntimeArgs(program, vars.compute, vars.cores[c]), compute_args(b));
        set(GetRuntimeArgs(program, vars.writer, vars.cores[c]), writer_args(output, b));
    }
}

} // namespace program

} // namespace rel_bias_rows_device

ttnn::Tensor rel_bias_rows(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                           DataType out_dtype) {
    return ttnn::device_operation::detail::launch<rel_bias_rows_device::RelBiasRowsDeviceOperation>(
        rel_bias_rows_device::operation_attributes_t{out_dtype},
        rel_bias_rows_device::tensor_args_t{w, r, sinks, ids, mask});
}

} // namespace ttggml
