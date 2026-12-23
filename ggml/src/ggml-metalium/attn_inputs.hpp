// SPDX-License-Identifier: MIT

#pragma once

#include "attn-inputs.hpp"
#include "ggml-metalium-internal.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

// The inputs of one written token's attention as one program (attn-inputs.hpp), from the raw products to Q, R, the two cache rows and the saved tokens,
// all in FLOAT32 up to the one rounding of each stored value. Channel c of 1024 in head h of 128, w its taps, s a scale:
//   y[c] = (x[c] + sum_{lag 0..3} X[c, lag] (w[3 - lag, c] [+ dyn[4 h + lag]])) conv_scale     X[c, 0] = x[c], X[c, lag] the token `lag` back
//   K = y_k min(1, threshold / (|y_k| + eps)),  V = y_v / sqrt(mean(y_v^2) + eps_v)            a head of 128
//   Q = q s_q min(1, threshold / (|q s_q| + eps)) [tau],  R the same with s_r, threshold_r and heads of 16
// The saved tokens of a channel become (saved 1, saved 2, x), x in BFLOAT16. Core g of 8 does K/V head g and the query heads 3 g .. 3 g + 2. The
// positions, the capacity, the addresses and all scalars are runtime arguments: one program for the sliding and one for the whole-context layers.
namespace ttggml {
using namespace ttnn;

// 32 x 32 tiles in DRAM, interleaved, unless said otherwise
struct attn_inputs_operands {
    const Tensor& q;            // [1, 1, 1, 3072] BFLOAT16 | FLOAT32
    const Tensor& k;            // [1, 1, 1, 1024] BFLOAT16 | FLOAT32
    const Tensor& v;            // as k
    const Tensor& r;            // [1, 1, 1, 384] BFLOAT16 | FLOAT32
    const Tensor& scale_q;      // [1, 1, 24, 128] BFLOAT16 | FLOAT32
    const Tensor& scale_r;      // [1, 1, 24, 16] BFLOAT16 | FLOAT32
    const Tensor& taps_k;       // [1, 1, 8, 512] FLOAT32 ROW_MAJOR, page h: w[3 - lag, 128 h + 32 d + c] at 128 lag + 64 (c / 16) + 16 d + c % 16
    const Tensor& taps_v;       // as taps_k
    const Tensor& store;        // [1, 1, rows, 32] FLOAT32, the row fold of the saved tokens; read and written in place
    const Tensor& cache_k;      // [1, 8, capacity, 128] BFLOAT16, written in place
    const Tensor& cache_v;      // as cache_k
    const Tensor& pos_k;        // one INT32, ROW_MAJOR: the row K is written to
    const Tensor& pos_v;
    std::optional<Tensor> dyn_k, dyn_v;   // [1, 1, 1, 32] BFLOAT16 | FLOAT32
    std::optional<Tensor> tau;            // [1, 1, 1, 1] BFLOAT16 | FLOAT32; with the dynamic taps or not at all
};

struct attn_inputs_params {
    float conv_scale, threshold, threshold_r, eps, eps_v, eps_r;
    uint32_t segment_k, segment_v;   // where the saved tokens of k and v start in the store's row, in values
};

namespace attn_inputs_device {

using operation_attributes_t = attn_inputs_params;
using tensor_args_t          = attn_inputs_operands;
using spec_return_value_t    = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t  = std::vector<Tensor>;

namespace program {

struct AttnInputsProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader;
        tt::tt_metal::KernelHandle writer;
        tt::tt_metal::KernelHandle compute;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static void override_runtime_arguments(
        cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

} // namespace program

struct AttnInputsDeviceOperation {
    using operation_attributes_t = attn_inputs_device::operation_attributes_t;
    using tensor_args_t          = attn_inputs_device::tensor_args_t;
    using spec_return_value_t    = attn_inputs_device::spec_return_value_t;
    using tensor_return_value_t  = attn_inputs_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::AttnInputsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace attn_inputs_device

// Why the operands are not ones attn_inputs takes, or nullptr; also where `l1_room` bytes a core do not hold its circular buffers.
const char * attn_inputs_refusal(const attn_inputs_operands& in, const attn_inputs_params& p, uint64_t l1_room);

// Q [1, 1, 24, 128] and R [1, 1, 24, 16], BFLOAT16 tiles in DRAM, zero outside the heads' values. Nothing after the launch can fail.
std::vector<ttnn::Tensor> attn_inputs(const attn_inputs_operands& in, const attn_inputs_params& p);

} // namespace ttggml

// A site of the attn_inputs fusion bound for one pass (compiler.cpp AttnInputsLowering)
struct ggml_metalium_attn_inputs_bound {
    ggml_metalium_attn_inputs_site site;
    ggml_metalium_ssm_conv_step_operands conv_k, conv_v;
    ggml_tensor * cpy_k = nullptr, * cpy_v = nullptr;     // the writes of the saved tokens
    std::shared_ptr<uint32_t> done;                       // the separate steps finished in this pass
};

// attn_inputs_run.cpp
void ggml_metalium_attn_inputs_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_inputs_bound & bound);
