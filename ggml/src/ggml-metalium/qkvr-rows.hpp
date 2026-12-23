// SPDX-License-Identifier: MIT

#pragma once

// Inkling 2's attention inputs over a chunk of T >= 2 tokens of one sequence (inkling2.cpp), the prompt-chunk counterpart of
// head-clip.hpp, over flat rows [H D, T] split by a RESHAPE to the heads [D, H, T]:
//   q, k, r   x' = MUL(heads, scale [D, H]) | heads
//             n = SCALE(SQRT(SUM_ROWS(SQR(x'))), 1, eps),  clip = MUL(x', CLAMP(DIV(FILL(n, threshold), n), 0, 1))
//             root = clip | MUL(clip, tau), tau a RESHAPE to [1, 1, T] of a row [T]
//   v         root = RMS_NORM(heads, eps)
// The qkvr_rows program (qkvr_rows.hpp) makes the root from the flat rows. Depends on ggml only.

#include "ggml-impl.h"

#include <cmath>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_qkvr_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * flat = nullptr;    // [H D, T]
    ggml_tensor * scale = nullptr;   // [D, H] or null
    ggml_tensor * tau = nullptr;     // the row [T], or null
    bool norm = false;               // v
    float eps = 0.0f;
    float threshold = 0.0f;
    std::vector<ggml_tensor *> kill;       // read once, inside
    std::vector<ggml_tensor *> internal;   // read several times, all inside
};

// the flat rows [H D, T] under the RESHAPE to `heads` [D, H, T], or null
inline ggml_tensor * ggml_metalium_qkvr_flat(const ggml_tensor * heads)
{
    ggml_tensor * flat = heads != nullptr && heads->op == GGML_OP_RESHAPE ? heads->src[0] : nullptr;
    return flat != nullptr && flat->type == GGML_TYPE_F32 && ggml_is_contiguous(flat) && flat->ne[0] == heads->ne[0] * heads->ne[1] &&
        flat->ne[1] == heads->ne[2] && flat->ne[2] == 1 && flat->ne[3] == 1 ? flat : nullptr;
}

// The clip, or MUL(clip, tau).
inline std::optional<ggml_metalium_qkvr_site> ggml_metalium_match_qkvr_clip(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto f32 = [](const ggml_tensor * t, ggml_op op) { return t != nullptr && t->type == GGML_TYPE_F32 && t->op == op; };
    const auto inner = [&](const ggml_tensor * t, ggml_op op, int readers) {
        return f32(t, op) && uses(t) == readers && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && t->view_src == nullptr;
    };
    // the model's sizes: heads of 128 (q, k) or 16 (r), 24 or 8 of them
    if (!f32(root, GGML_OP_MUL) || root->ne[2] < 2 || root->ne[3] != 1 || (root->ne[0] != 128 && root->ne[0] != 16) ||
        (root->ne[1] != 8 && root->ne[1] != 24)) {
        return std::nullopt;
    }
    const int64_t D = root->ne[0], H = root->ne[1], T = root->ne[2];
    ggml_metalium_qkvr_site site;
    site.root = root;
    ggml_tensor * clip = root;
    const ggml_tensor * tau = root->src[1];
    if (f32(tau, GGML_OP_RESHAPE) && tau->ne[0] == 1 && tau->ne[1] == 1 && tau->ne[2] == T && ggml_are_same_shape(root->src[0], root)) {
        site.tau = tau->src[0];
        clip = root->src[0];
        if (site.tau == nullptr || site.tau->type != GGML_TYPE_F32 || site.tau->ne[0] != T || ggml_nelements(site.tau) != T ||
            !ggml_is_contiguous(site.tau) || !inner(clip, GGML_OP_MUL, 1)) {
            return std::nullopt;
        }
        site.kill.push_back(clip);
    }
    ggml_tensor * x = clip->src[0];
    ggml_tensor * clamp = clip->src[1];
    if (x == nullptr || !ggml_are_same_shape(x, root) || !inner(clamp, GGML_OP_CLAMP, 1) || ggml_get_op_params_f32(clamp, 0) != 0.0f ||
        ggml_get_op_params_f32(clamp, 1) != 1.0f) {
        return std::nullopt;
    }
    ggml_tensor * div = clamp->src[0];
    ggml_tensor * fill = inner(div, GGML_OP_DIV, 1) ? div->src[0] : nullptr;
    ggml_tensor * n = fill != nullptr ? div->src[1] : nullptr;
    if (!inner(fill, GGML_OP_FILL, 1) || fill->src[0] != n || !inner(n, GGML_OP_SCALE, 2) || ggml_get_op_params_f32(n, 0) != 1.0f) {
        return std::nullopt;
    }
    ggml_tensor * sq = n->src[0];
    ggml_tensor * sum = inner(sq, GGML_OP_SQRT, 1) ? sq->src[0] : nullptr;
    ggml_tensor * sqr = inner(sum, GGML_OP_SUM_ROWS, 1) ? sum->src[0] : nullptr;
    if (!inner(sqr, GGML_OP_SQR, 1) || sqr->src[0] != x) {
        return std::nullopt;
    }
    site.eps = ggml_get_op_params_f32(n, 1);
    site.threshold = ggml_get_op_params_f32(fill, 0);
    if (!(site.threshold > 0.0f) || !std::isfinite(site.threshold) || !(site.eps >= 0.0f)) {
        return std::nullopt;
    }
    site.kill.insert(site.kill.end(), { sqr, sum, sq, fill, div, clamp });
    site.internal.push_back(n);
    if (x->op == GGML_OP_MUL) {
        site.scale = x->src[1];
        if (!inner(x, GGML_OP_MUL, 2) || site.scale == nullptr || site.scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(site.scale) ||
            site.scale->ne[0] != D || site.scale->ne[1] != H || ggml_nelements(site.scale) != D * H) {
            return std::nullopt;
        }
        site.internal.push_back(x);
        x = x->src[0];
    }
    site.flat = x != nullptr && ggml_are_same_shape(x, root) ? ggml_metalium_qkvr_flat(x) : nullptr;
    return site.flat != nullptr ? std::optional(std::move(site)) : std::nullopt;
}

// V's norm. Heads of 128 alone: at 256 the one-token form went wrong on another model (head-clip.hpp).
inline std::optional<ggml_metalium_qkvr_site> ggml_metalium_match_qkvr_norm(ggml_tensor * root)
{
    if (root == nullptr || root->op != GGML_OP_RMS_NORM || root->type != GGML_TYPE_F32 || root->ne[0] != 128 ||
        (root->ne[1] != 8 && root->ne[1] != 24) || root->ne[2] < 2 || root->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_metalium_qkvr_site site;
    site.root = root;
    site.flat = ggml_metalium_qkvr_flat(root->src[0]);
    site.norm = true;
    site.eps = ggml_get_op_params_f32(root, 0);
    return site.flat != nullptr && site.eps >= 0.0f ? std::optional(std::move(site)) : std::nullopt;
}
