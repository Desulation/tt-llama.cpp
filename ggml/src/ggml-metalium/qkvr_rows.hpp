// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// One of Inkling 2's attention inputs Q, K, V or R over a prompt chunk as one program (qkvr-rows.hpp; the prompt-chunk counterpart of
// head_clip). x [1, 1, T, H D] holds the H heads of D values of a token side by side. Per head and token:
//   clip: x' = x [* scale[h]],  out = x' min(1, threshold / (sqrt(sum_d x'^2) + eps)) [tau[t]] gain
//   norm: out = x / sqrt(mean_d x^2 + eps) gain
// The unit of work is a tile row of one-head rows, D / 32 tiles (one for D = 16):
//   D a multiple of 32: the tokens 32 r .. 32 r + 31 of head h, out [1, H, T, D] (x's tiles in another page order)
//   D = 16: the H heads of token t, out [1, T, H, D]
// T, the addresses, eps, threshold and gain are runtime arguments: one program per (H, D, kind, dtypes).
namespace ttggml {
using namespace ttnn;

namespace qkvr_rows_device {

struct operation_attributes_t {
    uint32_t heads;
    bool norm;
    float eps;
    float threshold;
    float gain;
};

struct tensor_args_t {
    const Tensor& x;
    std::optional<Tensor> scale;
    std::optional<Tensor> tau;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct QkvrRowsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::KernelHandle compute;
        std::vector<tt::tt_metal::CoreCoord> cores;
        uint32_t tokens;   // the cores' runs of units are set for
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct QkvrRowsDeviceOperation {
    using operation_attributes_t = qkvr_rows_device::operation_attributes_t;
    using tensor_args_t          = qkvr_rows_device::tensor_args_t;
    using spec_return_value_t    = qkvr_rows_device::spec_return_value_t;
    using tensor_return_value_t  = qkvr_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::QkvrRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace qkvr_rows_device

// Why the operands are not ones qkvr_rows takes, or nullptr. x [1, 1, T, H D], scale [1, 1, H, D] and tau [1, 1, 1, T]: BFLOAT16 or
// FLOAT32 32 x 32 tiles, DRAM interleaved.
const char * qkvr_rows_operand_refusal(const Tensor& x, const std::optional<Tensor>& scale, const std::optional<Tensor>& tau, uint32_t heads);

// BFLOAT16 tiles in DRAM, zero outside the heads' values: [1, H, T, D] for D a multiple of 32, [1, T, H, D] for D = 16.
ttnn::Tensor qkvr_rows(const Tensor& x, const std::optional<Tensor>& scale, const std::optional<Tensor>& tau, uint32_t heads, bool norm,
                       float eps, float threshold, float gain);

} // namespace ttggml
