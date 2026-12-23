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

// One token's attention with a relative-position bias, a zero sink and an output gate as one program (attn-step.hpp), K and V read in place.
// Query head h of 24, K/V head h / 3, cells j of [0, n_kv):
//   s[h, j] = scale (q[h] . k[j]) + r[h] . w[ids[j]] + mask[j]           no bias where ids[j] is past w's rows
//   out[h]  = sigmoid(gate[h]) sum_j e^s[h, j] v[j] / (e^t[h] + sum_j e^s[h, j])
// A K/V head is a group of up to 16 cores; core i takes the blocks of 32 cells i, i + 16, ..., skips those whose cells are all masked and keeps a
// running maximum, sum and weighted V. The group's first core merges the parts. n_kv, the capacity, w's rows, the scale and the addresses are
// runtime arguments: one program per element types and layouts.
namespace ttggml {
using namespace ttnn;

// 32 x 32 tiles in DRAM, interleaved, unless said otherwise
struct attn_step_inputs {
    const Tensor& q;      // [1, 1, 24, 128] BFLOAT16 | FLOAT32
    const Tensor& r;      // [1, 1, 24, 16]  BFLOAT16 | FLOAT32
    const Tensor& t;      // [1, 1, 1, 24]   BFLOAT16 | FLOAT32
    const Tensor& w;      // [1, 1, Pw, 16]  BFLOAT16 | FLOAT32, Pw at most 2047
    const Tensor& ids;    // [1, 1, 1, n_kv] INT32 | UINT32, ROW_MAJOR or TILE
    const Tensor& mask;   // [1, 1, 1, n_kv] BFLOAT16 | FLOAT32
    const Tensor& k;      // [1, 8, capacity, 128] BFLOAT16, capacity >= n_kv
    const Tensor& v;      // as k
    const Tensor& gate;   // [1, 1, 1, 3072] BFLOAT16 | FLOAT32
};

namespace attn_step_device {

struct operation_attributes_t {
    uint32_t n_kv;
    float scale;
};

using tensor_args_t         = attn_step_inputs;
using spec_return_value_t   = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

namespace program {

struct AttnStepProgramFactory {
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

struct AttnStepDeviceOperation {
    using operation_attributes_t = attn_step_device::operation_attributes_t;
    using tensor_args_t          = attn_step_device::tensor_args_t;
    using spec_return_value_t    = attn_step_device::spec_return_value_t;
    using tensor_return_value_t  = attn_step_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::AttnStepProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace attn_step_device

// Why the operands are not ones attn_step takes, or nullptr; also where `l1_room` bytes a core do not hold its circular buffers.
const char * attn_step_refusal(const attn_step_inputs& in, uint32_t n_kv, uint64_t l1_room);

// [1, 1, 1, 3072] tiles in DRAM of the gate's element type, zero past row 0.
ttnn::Tensor attn_step(const attn_step_inputs& in, uint32_t n_kv, float scale);

} // namespace ttggml

struct ggml_backend_metalium_context;
struct ggml_metalium_attn_step_site;

// attn_step_run.cpp
void ggml_metalium_attn_step_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_step_site & site);
