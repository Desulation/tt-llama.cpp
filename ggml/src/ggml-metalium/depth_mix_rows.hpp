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

// A depth mix over a prompt chunk as one program (the prompt-chunk counterpart of depth_mix): k states x [1, 1, T, W]
// (each FLOAT32 or BFLOAT16), nq queries q [1, 1, nq, W], out nq x [1, 1, T, W], per token t:
//   r_i = 1 / sqrt(s_i[t].s_i[t] / W + eps), p_ji = softmax_i(scale r_i s_i[t].q_j), out_j[t] = sum_i p_ji r_i s_i[t]
// Tokens are the tile rows: each core takes whole 32-token blocks (blocks m, m + n, ... of a fixed set of n cores), so a
// block never needs another core. Per block a first pass over the W / 32 tile columns of every state gathers
// D_i = S_i Q^T and G_i = S_i S_i^T; the softmax coefficients follow on whole tiles; a second pass writes every output tile
// as sum_i diag(C_i[:, j]) S_i. T and every address are runtime arguments: one program per (W, k, nq, dtypes).
namespace ttggml {
using namespace ttnn;

inline constexpr uint32_t depth_mix_rows_max_cores = 64;   // the core set: the first min(64, grid) cores
inline constexpr uint32_t depth_mix_rows_diag_tiles = 64;  // the coefficient tiles pass 2 holds at once
inline constexpr uint32_t depth_mix_rows_max_states = 16, depth_mix_rows_max_queries = 32,
                          depth_mix_rows_max_width = 4096;

namespace depth_mix_rows_device {

struct operation_attributes_t {
    float scale;
    float eps;
    tt::tt_metal::DataType out_dtype;
};

struct tensor_args_t {
    std::vector<Tensor> states;      // k [1, 1, T, W] in row order
    const Tensor& q;                 // [1, 1, nq, W]
};

using spec_return_value_t   = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<Tensor>;

namespace program {

struct DepthMixRowsProgramFactory {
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

struct DepthMixRowsDeviceOperation {
    using operation_attributes_t = depth_mix_rows_device::operation_attributes_t;
    using tensor_args_t          = depth_mix_rows_device::tensor_args_t;
    using spec_return_value_t    = depth_mix_rows_device::spec_return_value_t;
    using tensor_return_value_t  = depth_mix_rows_device::tensor_return_value_t;
    using program_factory_t      = std::variant<program::DepthMixRowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

} // namespace depth_mix_rows_device

// Why the states (k [1, 1, T, W]) and queries ([1, 1, nq, W]) are not ones depth_mix_rows takes, or nullptr.
const char * depth_mix_rows_operand_refusal(const std::vector<Tensor>& states, const Tensor& q);

// One [1, 1, T, W] tensor per query.
std::vector<ttnn::Tensor> depth_mix_rows(const std::vector<Tensor>& states, const Tensor& q, float scale, float eps,
                                         tt::tt_metal::DataType out_dtype);

} // namespace ttggml
