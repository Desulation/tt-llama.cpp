// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The per-head attention mask of a relative-position bias over a prompt chunk (rel-bias-mask.hpp) as one program, the
// counterpart of rel_bias_mask for T >= 2 tokens:
//   out[0, h, t, j] = sum_k w[ids[t, j], k] r[t, h, k] - sinks[t, h] + mask[t, j], the sum 0 where ids[t, j] >= Pw
// A block is 32 tokens by 32 cells and gives one output tile a head. Each core takes a contiguous run of blocks in
// token-major order. Per token the reader gathers the cells' rows of w into a tile and the compute takes r w^T (rows heads,
// columns cells), the sinks being one more column of the product; the writer regroups the 32 products' rows into a tile a
// head (rows tokens), and the compute adds the mask. T, n, the ids' page size, the run and every address are runtime
// arguments: one program per (H, K, Pw, dtypes).
namespace ttggml {
using namespace ttnn;

// K leaves a tile column for the sinks
inline constexpr uint32_t rel_bias_rows_max_heads = 32, rel_bias_rows_max_features = 31, rel_bias_rows_max_distances = 2047;

namespace rel_bias_rows_device {

struct operation_attributes_t {
    tt::tt_metal::DataType out_dtype;
};

struct tensor_args_t {
    const Tensor& w;                 // [1, 1, Pw, K]
    const Tensor& r;                 // [1, T, H, K]
    const Tensor& sinks;             // [1, 1, T, H]
    const Tensor& ids;               // [1, 1, T, n]
    const Tensor& mask;              // [1, 1, T, n]
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

namespace program {

struct RelBiasRowsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::KernelHandle compute;
        std::vector<tt::tt_metal::CoreCoord> cores;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct RelBiasRowsDeviceOperation {
    using operation_attributes_t = rel_bias_rows_device::operation_attributes_t;
    using tensor_args_t          = rel_bias_rows_device::tensor_args_t;
    using spec_return_value_t    = rel_bias_rows_device::spec_return_value_t;
    using tensor_return_value_t  = rel_bias_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::RelBiasRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace rel_bias_rows_device

// Why the operands are not ones rel_bias_rows takes, or nullptr. w, r, sinks and mask are FLOAT32 or BFLOAT16 32 x 32 tiles,
// ids INT32 or UINT32 ROW_MAJOR with a row a page, all DRAM interleaved; T >= 2, n a multiple of 32.
const char * rel_bias_rows_operand_refusal(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids,
                                           const Tensor& mask);

// [1, H, T, n] tiles in out_dtype (FLOAT32 or BFLOAT16), DRAM interleaved. Rows past T of the last tile row are 0.
ttnn::Tensor rel_bias_rows(const Tensor& w, const Tensor& r, const Tensor& sinks, const Tensor& ids, const Tensor& mask,
                           tt::tt_metal::DataType out_dtype);

} // namespace ttggml
