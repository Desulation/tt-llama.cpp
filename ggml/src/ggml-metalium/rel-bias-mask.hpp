// SPDX-License-Identifier: MIT

#pragma once

// The per-head attention mask of a relative-position bias at one token (Inkling 2's build_attn with kq_b), recognised by op
// structure and shapes:
//   t     = SUB(table [P, H], RESHAPE(sinks [H], [1, H]))              table[p, h]: the bias of distance p for head h
//   kq_b  = CONT(PERMUTE(RESHAPE(GET_ROWS(CONT(PERMUTE(t, 1, 0, 2, 3)), ids [n]), [H, n, 1, 1]), 2, 0, 1, 3))
//   root  = ADD(kq_b, mask [n, 1, 1, 1])                               [n, 1, H, 1]
//   root[j, 0, h] = table[ids[j], h] - sinks[h] + mask[j]
// The two permutes cancel: the gather is a column gather of the head-major table. The rel_bias_mask path
// (rel_bias_mask.hpp) writes the root in one program; every node from t to kq_b becomes inert. Depends on ggml only.

#include "ggml-impl.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_rel_bias_mask_site {
    ggml_tensor * root  = nullptr;
    ggml_tensor * table = nullptr;   // [P, H] F32
    ggml_tensor * sinks = nullptr;   // H F32 values, contiguous
    ggml_tensor * ids   = nullptr;   // [n] I32
    ggml_tensor * mask  = nullptr;   // [n] F32
    // the root's one reader, a cast to the F16 flash attention takes (the root's run writes its result: a root write), and
    // that attention
    ggml_tensor * cast  = nullptr;
    ggml_tensor * fa    = nullptr;
    // the table's product folded in (ggml_metalium_rel_bias_fold): table = MUL_MAT(PAD(w) | w, r), read by t alone; the
    // MUL_MAT is then killed, the PAD left (a kept weight)
    ggml_tensor * table_mm = nullptr;
    ggml_tensor * fold_w = nullptr;   // [K, Pw] F32
    ggml_tensor * fold_r = nullptr;   // [K, H] F32
    int64_t heads     = 0;
    int64_t positions = 0;           // P
    int64_t picks     = 0;           // n
    std::vector<ggml_tensor *> kill;
};

inline bool ggml_metalium_rel_bias_permuted(const ggml_tensor * t, int a0, int a1, int a2, int a3)
{
    if (t == nullptr || t->op != GGML_OP_PERMUTE) {
        return false;
    }
    const int32_t * axes = (const int32_t *) t->op_params;
    return axes[0] == a0 && axes[1] == a1 && axes[2] == a2 && axes[3] == a3;
}

// `uses(t)`: the readers of t in the whole graph; `readers_of(t)`, where given, the readers themselves (the cast and the
// attention are taken only with it).
inline std::optional<ggml_metalium_rel_bias_mask_site> ggml_metalium_match_rel_bias_mask(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses,
        const std::function<const std::vector<ggml_tensor *> *(const ggml_tensor *)> & readers_of = {})
{
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto inner = [&](const ggml_tensor * t) {
        return t != nullptr && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    // Inkling 2's shape, one the op test runs at one token: 24 heads
    if (root == nullptr || root->op != GGML_OP_ADD || !f32(root) || root->ne[1] != 1 || root->ne[3] != 1 ||
        root->ne[2] != 24 || !ggml_is_contiguous(root)) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_metalium_rel_bias_mask_site site;
        ggml_tensor * kq_b = root->src[order];
        ggml_tensor * mask = root->src[1 - order];
        if (kq_b == nullptr || kq_b->op != GGML_OP_CONT || !inner(kq_b) || !ggml_are_same_shape(kq_b, root) ||
            !f32(mask) || mask->ne[0] != root->ne[0] || ggml_nelements(mask) != root->ne[0] || !ggml_is_contiguous(mask)) {
            continue;
        }
        ggml_tensor * perm = kq_b->src[0];
        ggml_tensor * shaped = perm != nullptr ? perm->src[0] : nullptr;
        ggml_tensor * gather = shaped != nullptr ? shaped->src[0] : nullptr;
        if (!ggml_metalium_rel_bias_permuted(perm, 2, 0, 1, 3) || !inner(perm) || shaped == nullptr ||
            shaped->op != GGML_OP_RESHAPE || !inner(shaped) || gather == nullptr || gather->op != GGML_OP_GET_ROWS ||
            !inner(gather) || !f32(gather)) {
            continue;
        }
        ggml_tensor * rows = gather->src[0];
        ggml_tensor * ids = gather->src[1];
        ggml_tensor * rperm = rows != nullptr ? rows->src[0] : nullptr;
        ggml_tensor * t = rperm != nullptr ? rperm->src[0] : nullptr;
        if (rows == nullptr || rows->op != GGML_OP_CONT || !inner(rows) || !ggml_metalium_rel_bias_permuted(rperm, 1, 0, 2, 3) ||
            !inner(rperm) || t == nullptr || t->op != GGML_OP_SUB || !inner(t) || !f32(t) || ids == nullptr ||
            ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)) {
            continue;
        }
        const int64_t P = t->ne[0], H = t->ne[1], n = root->ne[0];
        if (t->ne[2] != 1 || t->ne[3] != 1 || root->ne[2] != H || gather->ne[0] != H || gather->ne[1] != n ||
            ggml_nelements(ids) != n || ids->ne[0] != n) {
            continue;
        }
        ggml_tensor * table = t->src[0];
        ggml_tensor * sinks_shaped = t->src[1];
        if (!f32(table) || !ggml_is_contiguous(table) || table->ne[0] != P || table->ne[1] != H || ggml_nelements(table) != P * H ||
            sinks_shaped == nullptr || !f32(sinks_shaped) || sinks_shaped->ne[0] != 1 || sinks_shaped->ne[1] != H ||
            ggml_nelements(sinks_shaped) != H) {
            continue;
        }
        // the sinks: the RESHAPE's source where only t reads the RESHAPE, else the [1, H] tensor itself
        ggml_tensor * sinks = sinks_shaped;
        if (sinks_shaped->op == GGML_OP_RESHAPE && inner(sinks_shaped) && f32(sinks_shaped->src[0]) &&
            ggml_is_contiguous(sinks_shaped->src[0]) && sinks_shaped->src[0]->ne[0] == H) {
            sinks = sinks_shaped->src[0];
            site.kill.push_back(sinks_shaped);
        }
        if (sinks->ne[0] != H || !ggml_is_contiguous(sinks)) {
            continue;
        }
        site.root = root;
        site.table = table;
        site.sinks = sinks;
        site.ids = ids;
        site.mask = mask;
        site.heads = H;
        site.positions = P;
        site.picks = n;
        site.kill.insert(site.kill.end(), { t, rperm, rows, gather, shaped, perm, kq_b });
        // build_attn's cast of the mask to F16 for flash attention, read by that attention alone
        // (ggml_cast's CPY lists itself as its src[1]: that self-read is not a reader)
        const auto sole = [&](const ggml_tensor * x) -> ggml_tensor * {
            const std::vector<ggml_tensor *> * r = readers_of ? readers_of(x) : nullptr;
            if (r == nullptr || (x->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return nullptr;
            }
            ggml_tensor * only = nullptr;
            int self = 0;
            for (ggml_tensor * reader : *r) {
                if (reader == x) {
                    self++;
                } else if (only != nullptr) {
                    return nullptr;
                } else {
                    only = reader;
                }
            }
            return only != nullptr && uses(x) == 1 + self ? only : nullptr;
        };
        ggml_tensor * cast = sole(root);
        ggml_tensor * fa = cast != nullptr ? sole(cast) : nullptr;
        if (cast != nullptr && cast->op == GGML_OP_CPY && cast->src[0] == root && cast->view_src == nullptr &&
            (cast->type == GGML_TYPE_F16 || cast->type == GGML_TYPE_F32) && ggml_are_same_shape(cast, root) &&
            fa != nullptr && fa->op == GGML_OP_FLASH_ATTN_EXT && fa->src[3] == cast) {
            site.cast = cast;
            site.fa = fa;
        }
        return site;
    }
    return std::nullopt;
}

// The table of a matched site as a product to fold: table = MUL_MAT(a, r) [P, H] read by the site alone, a = w [K, Pw] or
// its end padding along the rows (PAD(w, 0, P - Pw)), r [K, H], K at most 32. Fills the site's fold fields; false otherwise.
inline bool ggml_metalium_rel_bias_fold(ggml_metalium_rel_bias_mask_site & site,
                                        const std::function<int(const ggml_tensor *)> & uses)
{
    ggml_tensor * mm = site.table;
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || uses(mm) != 1 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    ggml_tensor * a = mm->src[0];
    ggml_tensor * r = mm->src[1];
    ggml_tensor * w = a;
    if (a != nullptr && a->op == GGML_OP_PAD) {
        const int32_t * pads = (const int32_t *) a->op_params;
        bool end_rows = true;
        for (int i = 0; i < 8; ++i) {
            end_rows = end_rows && (i == 3 || pads[i] == 0);
        }
        if (!end_rows) {
            return false;
        }
        w = a->src[0];
    }
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    if (!f32(w) || !f32(r) || !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || w->ne[2] != 1 || w->ne[3] != 1 ||
        r->ne[2] != 1 || r->ne[3] != 1 || w->ne[0] != r->ne[0] || w->ne[0] > 32 || r->ne[1] != site.heads ||
        w->ne[1] > site.positions || a->ne[1] != site.positions) {
        return false;
    }
    site.table_mm = mm;
    site.fold_w = w;
    site.fold_r = r;
    return true;
}

// The same mask over a prompt chunk (T >= 2 tokens, one stream), the table's product included:
//   table = MUL_MAT(PAD(w [K, Pw], one or more zero rows) | w, r [K, H, T])     [P, H, T]
//   t     = SUB(table, RESHAPE(sinks [H, T], [1, H, T]))
//   kq_b  = CONT(PERMUTE(RESHAPE(GET_ROWS(CONT(PERMUTE(t, 1, 0, 2, 3)), ids [n, T]), [H, n, T, 1]), 2, 0, 1, 3))
//   root  = ADD(kq_b, mask [n, T, 1, 1])                                        [n, T, H, 1]
//   root[j, t, h] = sum_k w[k, ids[j, t]] r[k, h, t] - sinks[h, t] + mask[j, t], the sum 0 where ids[j, t] >= Pw
// The rel_bias_rows path (rel_bias_rows.hpp) writes the root in one program; every node from the product to kq_b becomes
// inert. The PAD, a kept weight, does not.
inline constexpr int64_t ggml_metalium_rel_bias_rows_max_heads = 32, ggml_metalium_rel_bias_rows_max_features = 31,
                         ggml_metalium_rel_bias_rows_max_distances = 2047;

struct ggml_metalium_rel_bias_rows_site {
    ggml_tensor * root   = nullptr;
    ggml_tensor * w      = nullptr;   // [K, Pw] F32
    ggml_tensor * r      = nullptr;   // [K, H, T] F32
    ggml_tensor * sinks  = nullptr;   // [H, T] F32
    ggml_tensor * ids    = nullptr;   // [n, T] I32
    ggml_tensor * mask   = nullptr;   // [n, T] F32
    ggml_tensor * padded = nullptr;   // the product's src0: the PAD of w, or w
    std::vector<ggml_tensor *> kill;
};

// `uses(t)`: the readers of t in the whole graph.
inline std::optional<ggml_metalium_rel_bias_rows_site> ggml_metalium_match_rel_bias_rows(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto shape = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c) {
        return t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1;
    };
    const auto operand = [](const ggml_tensor * t, ggml_type type) {
        return t != nullptr && t->type == type && ggml_is_contiguous(t);
    };
    // a node of the chain: op, read once, no graph output
    const auto inner = [&](const ggml_tensor * t, ggml_op op) {
        return t != nullptr && t->op == op && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    if (root == nullptr || root->op != GGML_OP_ADD || !operand(root, GGML_TYPE_F32) || root->ne[1] < 2 || root->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t n = root->ne[0], T = root->ne[1], H = root->ne[2];
    if (n % 32 != 0 || H > ggml_metalium_rel_bias_rows_max_heads) {
        return std::nullopt;
    }
    for (int order = 0; order < 2; ++order) {
        ggml_tensor * kq_b = root->src[order];
        ggml_tensor * mask = root->src[1 - order];
        if (!inner(kq_b, GGML_OP_CONT) || !shape(kq_b, n, T, H) || !operand(mask, GGML_TYPE_F32) || !shape(mask, n, T, 1)) {
            continue;
        }
        ggml_tensor * perm = kq_b->src[0];
        if (!inner(perm, GGML_OP_PERMUTE) || !ggml_metalium_rel_bias_permuted(perm, 2, 0, 1, 3)) {
            continue;
        }
        ggml_tensor * shaped = perm->src[0];
        if (!inner(shaped, GGML_OP_RESHAPE) || !shape(shaped, H, n, T)) {
            continue;
        }
        ggml_tensor * gather = shaped->src[0];
        if (!inner(gather, GGML_OP_GET_ROWS) || !shape(gather, H, n, T) || gather->type != GGML_TYPE_F32) {
            continue;
        }
        ggml_tensor * rows = gather->src[0];
        ggml_tensor * ids = gather->src[1];
        if (!inner(rows, GGML_OP_CONT) || !operand(ids, GGML_TYPE_I32) || !shape(ids, n, T, 1)) {
            continue;
        }
        ggml_tensor * rperm = rows->src[0];
        if (!inner(rperm, GGML_OP_PERMUTE) || !ggml_metalium_rel_bias_permuted(rperm, 1, 0, 2, 3)) {
            continue;
        }
        ggml_tensor * t = rperm->src[0];
        if (!inner(t, GGML_OP_SUB) || t->type != GGML_TYPE_F32) {
            continue;
        }
        ggml_tensor * mm = t->src[0];
        ggml_tensor * sinks_shaped = t->src[1];
        if (!inner(mm, GGML_OP_MUL_MAT) || mm->type != GGML_TYPE_F32 || !inner(sinks_shaped, GGML_OP_RESHAPE) ||
            !shape(sinks_shaped, 1, H, T)) {
            continue;
        }
        ggml_tensor * sinks = sinks_shaped->src[0];
        ggml_tensor * padded = mm->src[0];
        ggml_tensor * r = mm->src[1];
        if (!operand(sinks, GGML_TYPE_F32) || !shape(sinks, H, T, 1) || padded == nullptr || !operand(r, GGML_TYPE_F32) ||
            !shape(mm, padded->ne[1], H, T)) {
            continue;
        }
        ggml_tensor * w = padded;
        if (padded->op == GGML_OP_PAD) {
            const int32_t * pads = (const int32_t *) padded->op_params;   // before, after a dimension; then circular
            bool end_rows = true;
            for (int i = 0; i < 9; ++i) {
                end_rows = end_rows && (i == 3 || pads[i] == 0);
            }
            if (!end_rows) {
                continue;
            }
            w = padded->src[0];
        }
        if (!operand(w, GGML_TYPE_F32) || !shape(w, w->ne[0], w->ne[1], 1) || !shape(r, w->ne[0], H, T) ||
            w->ne[0] > ggml_metalium_rel_bias_rows_max_features || w->ne[1] > ggml_metalium_rel_bias_rows_max_distances) {
            continue;
        }
        ggml_metalium_rel_bias_rows_site site;
        site.root = root;
        site.w = w;
        site.r = r;
        site.sinks = sinks;
        site.ids = ids;
        site.mask = mask;
        site.padded = padded;
        site.kill = { mm, sinks_shaped, t, rperm, rows, gather, shaped, perm, kq_b };
        return site;
    }
    return std::nullopt;
}
