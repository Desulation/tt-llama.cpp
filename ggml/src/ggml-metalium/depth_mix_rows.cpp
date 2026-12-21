// SPDX-License-Identifier: MIT

#include "depth_mix_rows.hpp"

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

bool dram_tiles(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr && !t.is_sharded() && t.buffer()->is_dram() &&
        t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == tile_side &&
        t.tensor_spec().tile().get_width() == tile_side;
}

bool f32_or_bf16(DataType d) { return d == DataType::FLOAT32 || d == DataType::BFLOAT16; }

// [.., rows, cols] with every outer dim 1
bool matrix(const ttnn::Shape& s) {
    if (s.rank() < 2) {
        return false;
    }
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return false;
        }
    }
    return true;
}

} // namespace

const char * depth_mix_rows_operand_refusal(const std::vector<Tensor>& states, const Tensor& q) {
    if (states.size() < 2 || states.size() > depth_mix_rows_max_states) {
        return "2 to 16 states";
    }
    const ttnn::Shape s0 = states[0].logical_shape();
    if (!matrix(s0) || s0[-2] < 1 || s0[-1] % tile_side != 0 || s0[-1] == 0 || s0[-1] > depth_mix_rows_max_width) {
        return "the states must be [T, W], W a multiple of 32 up to 4096";
    }
    for (const Tensor& s : states) {
        if (!dram_tiles(s) || !f32_or_bf16(s.dtype())) {
            return "every state must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
        }
        const ttnn::Shape shape = s.logical_shape();
        if (!matrix(shape) || shape[-2] != s0[-2] || shape[-1] != s0[-1]) {
            return "every state must be [T, W] like the first";
        }
    }
    if (!dram_tiles(q) || !f32_or_bf16(q.dtype())) {
        return "the queries must be FLOAT32 or BFLOAT16 32 x 32 tiles, DRAM interleaved";
    }
    const ttnn::Shape qs = q.logical_shape();
    if (!matrix(qs) || qs[-1] != s0[-1] || qs[-2] < 1 || qs[-2] > depth_mix_rows_max_queries) {
        return "the queries must be [nq, W], nq from 1 to 32";
    }
    return nullptr;
}

namespace depth_mix_rows_device {

DepthMixRowsDeviceOperation::program_factory_t DepthMixRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return program::DepthMixRowsProgramFactory{};
}

void DepthMixRowsDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    const char * refusal = depth_mix_rows_operand_refusal(t.states, t.q);
    TT_FATAL(refusal == nullptr && f32_or_bf16(a.out_dtype), "depth_mix_rows: {}",
             refusal ? refusal : "the output must be BFLOAT16 or FLOAT32");
}

void DepthMixRowsDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
    validate_on_program_cache_miss(a, t);
}

DepthMixRowsDeviceOperation::spec_return_value_t DepthMixRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const ttnn::Shape s0 = t.states[0].logical_shape();
    const TensorSpec spec(ttnn::Shape({1, 1, s0[-2], s0[-1]}),
                          TensorLayout(a.out_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return spec_return_value_t(t.q.logical_shape()[-2], spec);
}

DepthMixRowsDeviceOperation::tensor_return_value_t DepthMixRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t out;
    for (const TensorSpec& spec : compute_output_specs(a, t)) {
        out.push_back(create_device_tensor(spec, t.q.device()));
    }
    return out;
}

// T, scale, eps and every address are runtime arguments: one program per (W, k, nq, dtypes)
ttsl::hash::hash_t DepthMixRowsDeviceOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t& t) {
    uint32_t bf16_mask = 0;
    for (size_t i = 0; i < t.states.size(); ++i) {
        bf16_mask |= t.states[i].dtype() == DataType::BFLOAT16 ? 1u << i : 0u;
    }
    return ttsl::hash::hash_objects_with_default_seed(ttsl::hash::type_hash<DepthMixRowsDeviceOperation>, a.out_dtype,
        t.q.dtype(), t.q.logical_shape()[-1], static_cast<uint32_t>(t.states.size()), t.q.logical_shape()[-2], bf16_mask);
}

namespace program {

namespace {

// the largest divisor of the W / 32 tile columns at most 8: pass 1 reads a state's tiles in batches of this many
uint32_t batch_of(uint32_t wt) {
    uint32_t b = 1;
    for (uint32_t d = 1; d <= 8 && d <= wt; ++d) {
        if (wt % d == 0) {
            b = d;
        }
    }
    return b;
}

uint32_t tokens_of(const tensor_args_t& t) { return t.states[0].logical_shape()[-2]; }

uint32_t blocks_of(uint32_t m, uint32_t n, uint32_t T) {
    const uint32_t nb = (T + tile_side - 1) / tile_side;
    return m < nb ? (nb - 1 - m) / n + 1 : 0;
}

// reader: 0 q, 1 T, 2 m, 3 n, 4 .. 4 + k the states
std::vector<uint32_t> reader_args(const tensor_args_t& t, uint32_t m, uint32_t n) {
    std::vector<uint32_t> r = {static_cast<uint32_t>(t.q.buffer()->address()), tokens_of(t), m, n};
    for (const Tensor& s : t.states) {
        r.push_back(static_cast<uint32_t>(s.buffer()->address()));
    }
    return r;
}

// compute: scale, eps, 1 / W (FP32 bits), the core's block count
std::vector<uint32_t> compute_args(const operation_attributes_t& a, const tensor_args_t& t, uint32_t m, uint32_t n) {
    return {std::bit_cast<uint32_t>(a.scale), std::bit_cast<uint32_t>(a.eps),
            std::bit_cast<uint32_t>(1.0f / static_cast<float>(t.q.logical_shape()[-1])), blocks_of(m, n, tokens_of(t))};
}

// writer: 0 T, 1 m, 2 n, 3 .. 3 + nq the outputs
std::vector<uint32_t> writer_args(const tensor_args_t& t, const tensor_return_value_t& out, uint32_t m, uint32_t n) {
    std::vector<uint32_t> w = {tokens_of(t), m, n};
    for (const Tensor& o : out) {
        w.push_back(static_cast<uint32_t>(o.buffer()->address()));
    }
    return w;
}

} // namespace

DepthMixRowsProgramFactory::cached_program_t DepthMixRowsProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    Program program = CreateProgram();
    IDevice* device = t.q.device();
    const uint32_t k = static_cast<uint32_t>(t.states.size()), nq = t.q.logical_shape()[-2];
    const uint32_t wt = t.q.logical_shape()[-1] / tile_side;
    const uint32_t jg = std::min(nq, std::max(1u, depth_mix_rows_diag_tiles / k));
    const uint32_t batch = batch_of(wt);
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t n = std::min(depth_mix_rows_max_cores, static_cast<uint32_t>(grid.x * grid.y));
    const CoreRangeSet all_cores = num_cores_to_corerangeset(n, grid, true);
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, n, true);

    uint32_t bf16_mask = 0, n16 = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (t.states[i].dtype() == DataType::BFLOAT16) {
            bf16_mask |= 1u << i;
            ++n16;
        }
    }
    const uint32_t n32 = k - n16;
    const tt::DataFormat f32 = tt::DataFormat::Float32, bf16 = tt::DataFormat::Float16_b,
                         q_format = datatype_to_dataformat_converter(t.q.dtype()),
                         o_format = datatype_to_dataformat_converter(a.out_dtype);
    const uint32_t s32_bytes = tt::tile_size(f32), s16_bytes = tt::tile_size(bf16), q_bytes = tt::tile_size(q_format),
                   o_bytes = tt::tile_size(o_format), f_bytes = s32_bytes;
    auto make_cb = [&](uint32_t index, uint32_t tiles, tt::DataFormat f, uint32_t bytes) {
        CreateCircularBuffer(program, all_cores, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
    };
    // 0 and 1 the FLOAT32 and BFLOAT16 states in pass 1 (batches of `batch` tiles), 2 and 3 in pass 2 (one tile of each
    // state of that dtype per tile column), 4 q (held), 5 identity (unpacked to DEST), 6 ones (matmul), 7 Sel_j (ones in
    // row j, matmul), 8 D (DEST), 9 G o I (matmul), 10 R per state (DEST), 11 Z per state (DEST), 12 1 / sum E (DEST),
    // 13 C per state (matmul), 14 the group's diag(C_i[:, j]) tiles (matmul), 16 out
    if (n32 != 0) {
        make_cb(0, 2 * batch, f32, s32_bytes);
        make_cb(2, 2 * n32, f32, s32_bytes);
    }
    if (n16 != 0) {
        make_cb(1, 2 * batch, bf16, s16_bytes);
        make_cb(3, 2 * n16, bf16, s16_bytes);
    }
    make_cb(4, wt, q_format, q_bytes);
    for (uint32_t index : {5u, 6u, 8u, 9u, 12u}) {
        make_cb(index, 1, f32, f_bytes);
    }
    make_cb(7, 2, f32, f_bytes);
    for (uint32_t index : {10u, 11u, 13u}) {
        make_cb(index, k, f32, f_bytes);
    }
    make_cb(14, k * jg, f32, f_bytes);
    make_cb(16, 2, o_format, o_bytes);
    std::vector<UnpackToDestMode> unpack_to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t index : {5u, 8u, 10u, 11u, 12u}) {
        unpack_to_dest[index] = UnpackToDestMode::UnpackToDestFp32;
    }

    // every state is DRAM interleaved: the first state's accessor args serve all of them, each with its own page size
    std::vector<uint32_t> reader_accessors;
    TensorAccessorArgs(*t.states[0].buffer()).append_to(reader_accessors);
    TensorAccessorArgs(*t.q.buffer()).append_to(reader_accessors);
    std::vector<uint32_t> writer_accessors;
    TensorAccessorArgs(*output[0].buffer()).append_to(writer_accessors);

    KernelHandle reader = CreateMetaliumKernel(program, "depth_mix_rows_reader", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_accessors,
        .named_compile_args = {{"k", k}, {"nq", nq}, {"wt", wt}, {"jg", jg}, {"batch", batch}, {"bf16_mask", bf16_mask},
                               {"s32_bytes", s32_bytes}, {"s16_bytes", s16_bytes}, {"q_bytes", q_bytes}}});
    KernelHandle writer = CreateMetaliumKernel(program, "depth_mix_rows_writer", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_accessors,
        .named_compile_args = {{"nq", nq}, {"wt", wt}, {"jg", jg}, {"o_bytes", o_bytes}}});
    KernelHandle compute = CreateMetaliumKernel(program, "depth_mix_rows_compute", all_cores, ComputeConfig{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack_to_dest,
        .math_approx_mode = false, .named_compile_args = {{"k", k}, {"nq", nq}, {"wt", wt}, {"jg", jg},
                                                          {"batch", batch}, {"bf16_mask", bf16_mask}}});

    for (uint32_t m = 0; m < n; ++m) {
        SetRuntimeArgs(program, reader, cores[m], reader_args(t, m, n));
        SetRuntimeArgs(program, compute, cores[m], compute_args(a, t, m, n));
        SetRuntimeArgs(program, writer, cores[m], writer_args(t, output, m, n));
    }
    return {std::move(program), shared_variables_t{reader, writer, compute, cores}};
}

void DepthMixRowsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& output) {
    auto& program = cached_program.program;
    const auto& vars = cached_program.shared_variables;
    const uint32_t n = static_cast<uint32_t>(vars.cores.size());
    for (uint32_t m = 0; m < n; ++m) {
        const CoreCoord& core = vars.cores[m];
        auto set = [](auto& dst, const std::vector<uint32_t>& src) {
            for (size_t i = 0; i < src.size(); ++i) {
                dst[i] = src[i];
            }
        };
        set(GetRuntimeArgs(program, vars.reader, core), reader_args(t, m, n));
        set(GetRuntimeArgs(program, vars.compute, core), compute_args(a, t, m, n));
        set(GetRuntimeArgs(program, vars.writer, core), writer_args(t, output, m, n));
    }
}

} // namespace program

} // namespace depth_mix_rows_device

std::vector<ttnn::Tensor> depth_mix_rows(const std::vector<Tensor>& states, const Tensor& q, float scale, float eps,
                                         DataType out_dtype) {
    return ttnn::device_operation::detail::launch<depth_mix_rows_device::DepthMixRowsDeviceOperation>(
        depth_mix_rows_device::operation_attributes_t{scale, eps, out_dtype},
        depth_mix_rows_device::tensor_args_t{states, q});
}

} // namespace ttggml
