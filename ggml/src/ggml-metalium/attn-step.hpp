// SPDX-License-Identifier: MIT

#pragma once

// One token's attention with a relative-position bias, attention sinks and an output gate (Inkling 2), recognised by op structure and shapes:
//   root = MUL(RESHAPE(fa), SIGMOID(gate))                                     heads-gate.hpp
//   fa   = FLASH_ATTN_EXT(q, k, v, CAST(ADD(bias - t, mask)), sinks = FILL(0))
//   bias = w r gathered by the cells' distances                                rel-bias-mask.hpp, the table's product folded
// The attn_step path (attn_step.hpp) writes the root in one program that reads the K/V caches in place; every node from the table's product
// to the SIGMOID becomes inert, the sinks' FILL aside. Depends on ggml only.

#include "heads-gate.hpp"
#include "rel-bias-mask.hpp"

#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_attn_step_site {
    ggml_metalium_heads_gate_site gate;      // gate.root is the fusion's root
    ggml_metalium_rel_bias_mask_site mask;   // table_mm, fold_w, fold_r, cast and fa set
    std::vector<ggml_tensor *> kill;         // read once, inside
    std::vector<ggml_tensor *> internal;     // the mask's cast: ggml lists a cast as its own source
};

inline constexpr int64_t ggml_metalium_attn_step_heads = 24, ggml_metalium_attn_step_kv_heads = 8, ggml_metalium_attn_step_head_dim = 128,
                         ggml_metalium_attn_step_features = 16, ggml_metalium_attn_step_max_distances = 2047;

// `uses(t)`: the readers of t in the whole graph; `readers_of(t)`: the readers themselves.
inline std::optional<ggml_metalium_attn_step_site> ggml_metalium_match_attn_step(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses,
        const std::function<const std::vector<ggml_tensor *> *(const ggml_tensor *)> & readers_of)
{
    const auto inner = [&](const ggml_tensor * t) { return uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0; };
    const std::optional<ggml_metalium_heads_gate_site> gate = ggml_metalium_match_heads_gate(root, uses);
    if (!gate) {
        return std::nullopt;
    }
    ggml_tensor * fa = gate->heads;
    if (fa->op != GGML_OP_FLASH_ATTN_EXT || !inner(fa) || !inner(gate->view)) {
        return std::nullopt;
    }
    const auto shape = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c) {
        return t != nullptr && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1;
    };
    const ggml_tensor * q = fa->src[0];
    const ggml_tensor * k = fa->src[1];
    const ggml_tensor * sinks = fa->src[4];
    const int64_t n_kv = k->ne[1];
    if (!shape(q, ggml_metalium_attn_step_head_dim, 1, ggml_metalium_attn_step_heads) || !ggml_metalium_rel_bias_permuted(q, 0, 2, 1, 3) ||
        !shape(k, ggml_metalium_attn_step_head_dim, n_kv, ggml_metalium_attn_step_kv_heads) || !ggml_are_same_shape(k, fa->src[2]) ||
        !(ggml_get_op_params_f32(fa, 0) > 0.0f) || ggml_get_op_params_f32(fa, 1) != 0.0f || ggml_get_op_params_f32(fa, 2) != 0.0f ||
        sinks == nullptr || sinks->op != GGML_OP_FILL || ggml_get_op_params_f32(sinks, 0) != 0.0f || fa->src[5] != nullptr) {
        return std::nullopt;
    }
    ggml_tensor * cast = fa->src[3];
    if (cast == nullptr || cast->op != GGML_OP_CPY) {
        return std::nullopt;
    }
    std::optional<ggml_metalium_rel_bias_mask_site> mask = ggml_metalium_match_rel_bias_mask(cast->src[0], uses, readers_of);
    if (!mask || mask->fa != fa || mask->picks != n_kv || !ggml_metalium_rel_bias_fold(*mask, uses) ||
        mask->fold_w->ne[0] != ggml_metalium_attn_step_features || mask->fold_w->ne[1] > ggml_metalium_attn_step_max_distances) {
        return std::nullopt;
    }
    ggml_metalium_attn_step_site site;
    site.gate = *gate;
    site.kill = mask->kill;
    site.kill.insert(site.kill.end(), { mask->table_mm, mask->root, fa, gate->view, gate->sigmoid });
    site.internal = { mask->cast };
    site.mask = std::move(*mask);
    return site;
}
