// SPDX-License-Identifier: MIT

#pragma once

// The routed MoE FFN of a layer (moe-ffn.hpp ggml_metalium_moe_ffn) as ttnn::experimental::moe_compute calls on one chip
// (its SingleCluster path: a cluster axis of extent 1 writes the k rows of every token, [k, T, H]) and the weighted sum
// of the rows by the router weights. The expert weights are packed once into the op's layout from the BFLOAT4_B expert
// stacks (moe-compute-pack.hpp), tile for tile, or from their GGUF records (moe-gguf-records.hpp), bit for bit, in place of
// the stacks, and shared by the stacks' leaves. Over a tensor-parallel split on a 1xN mesh (a site read through its shadow's
// reduce_scatter, ggml_metalium_moe_ffn::collective) each chip packs its own slice of every expert and runs the op over it
// (the mapping names every expert on every chip), sums its partial rows with the router weights, and the split's collective
// reduces the chips' sums.

#include "moe-ffn.hpp"

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include <optional>

struct ggml_backend_metalium_context;
struct ggml_tensor_extra_metalium;

// Why this device does not run a matched FFN as moe_compute, or nullptr: the chip (Blackhole; one chip, or a 1xN mesh
// under a tensor-parallel split without expert biases), the stacks' device form (BFLOAT4_B expert stacks or, on one chip,
// GGUF records of the site's shapes, held whole on one chip or as each chip's shard of the split, or their current packed
// weights), the op's layout of the shape, and the DRAM the packed weights take beside the stacks while they are built.
const char * ggml_metalium_moe_compute_device_refusal(const ttnn::IDevice * device, const ggml_metalium_moe_ffn & site);

// The site's weighted slot sum plus `term` where given ([1, 1, T, H] TILE), [1, 1, T, H] in `dtype`: the packed weights
// (built here on an eager pass where they are missing or older than a stack), the op over at most the op's token count a
// call, the k rows of each token summed with the router weights and the term in FLOAT32 (moe_rows_wsum.hpp), one rounding.
ttnn::Tensor ggml_metalium_moe_compute(ggml_backend_metalium_context * ctx, const ggml_metalium_moe_ffn & site,
                                       const std::optional<ttnn::Tensor> & term, tt::tt_metal::DataType dtype);

// An expert stack that lives only in its layer's packed weights back in its [1, E, K, N] form or GGUF records, with the layer's
// other dropped stacks, on an eager pass (under capture it throws, and the capture is redone eagerly); the packed weights
// go. Nothing where the leaf holds no packed weights.
void ggml_metalium_moe_compute_restore(ggml_tensor_extra_metalium * meta);

// Test hook: every packed layer's stacks given back (ggml_metalium_moe_compute_restore), as a read outside the claim would;
// the number of layers given back.
size_t ggml_metalium_moe_compute_give_back_all();

// moe_compute's counts in this process (the census line at a backend's release): the MoE layers packed (each layer's
// first claimed pass), and the op's calls lowered by the tokens of their site (one token, more), eager and captured
// passes only (a replay runs the captured calls again without lowering them).
struct ggml_metalium_moe_compute_census {
    uint64_t layers_packed = 0;
    uint64_t sites_one_token = 0;
    uint64_t sites_tokens = 0;
};
ggml_metalium_moe_compute_census ggml_metalium_moe_compute_counts();
