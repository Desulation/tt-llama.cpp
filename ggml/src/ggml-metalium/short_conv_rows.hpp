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

// Inkling 2's short convolution over a prompt chunk as one program (inkling2.cpp convolve; the prompt-chunk counterpart of
// ssm_conv_step). For channel c and token t, K = taps - 1, x[c, -K .. -1] the saved tokens, h(c) = c / (C / heads):
//   out[c, t] = scale (x[c, t] + sum_lag x[c, t - lag] (weight[K - lag, c] + dyn[lag + taps h(c), t])),  dyn 0 without heads
//   saved'[c, k] = x[c, T - K + k]
// The saved tokens are K C values of a one-row store's row fold from element `segment` (k fastest), read and written in place.
// A core owns whole columns of 32 channels over all T tokens (columns m, m + n, ...): the core that overwrites a column's
// saved tokens is the one that read them. T, scale, segment and every address are runtime arguments: one program per
// (C, taps, heads).
namespace ttggml {
using namespace ttnn;

inline constexpr uint32_t short_conv_rows_max_taps = 4;             // with per-token taps 8 products, the FP32 tiles of DST
inline constexpr uint32_t short_conv_rows_max_columns_per_core = 8;
inline constexpr uint32_t short_conv_rows_max_dyn = 256;            // taps x heads

namespace short_conv_rows_device {

struct operation_attributes_t {
    uint32_t taps;
    uint32_t heads;     // 0: no per-token taps
    uint32_t segment;
    float scale;
};

struct tensor_args_t {
    const Tensor& x;
    const Tensor& weight;
    std::optional<Tensor> dyn;
    const Tensor& store;
};

using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct ShortConvRowsProgramFactory {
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

struct ShortConvRowsDeviceOperation {
    using operation_attributes_t = short_conv_rows_device::operation_attributes_t;
    using tensor_args_t          = short_conv_rows_device::tensor_args_t;
    using spec_return_value_t    = short_conv_rows_device::spec_return_value_t;
    using tensor_return_value_t  = short_conv_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::ShortConvRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace short_conv_rows_device

// Why the operands are not ones short_conv_rows takes, or nullptr. x [1, 1, T, C], weight [1, 1, C, taps] (tap fastest) and dyn
// [1, 1, T, taps heads] are BFLOAT16, the store the state's row fold [1, 1, width / 32, 32] FLOAT32; all 32 x 32 tiles, DRAM interleaved.
const char * short_conv_rows_operand_refusal(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& dyn, const Tensor& store,
                                             uint32_t taps, uint32_t heads, uint32_t segment);

// The [1, 1, T, C] result, FLOAT32 tiles in DRAM; the store holds the new saved tokens.
ttnn::Tensor short_conv_rows(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& dyn, const Tensor& store,
                             uint32_t taps, uint32_t heads, uint32_t segment, float scale);

} // namespace ttggml
