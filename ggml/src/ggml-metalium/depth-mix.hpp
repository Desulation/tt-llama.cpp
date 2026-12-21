// SPDX-License-Identifier: MIT

#pragma once

// Inkling 2's depth mix at one token (inkling2.cpp mix), recognised by op structure and shapes:
//   n = RMS_NORM(x, eps), out = MUL_MAT(CONT(TRANSPOSE(n)), SOFT_MAX(MUL_MAT(n, [REPEAT](q)), scale))
// x [W, k] (k states), q [W, nq] a weight leaf, out [W, nq]: the depth_mix program (depth_mix.hpp) writes out.
// x is the CONCAT chain of the states, CONCAT(RESHAPE(s_0), CONCAT(RESHAPE(s_1), ... RESHAPE(s_k-1))) along ggml dim 1:
// ggml_metalium_depth_mix_states() gives the states in row order when every CONCAT and RESHAPE of the chain is read
// once (by the next link or the mix's norm), so the depth_mix program can read the states in place (depth_mix.hpp).
// Depends on ggml only.

#include "ggml-impl.h"

#include <cstring>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_depth_mix_site {
    ggml_tensor * root = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * q = nullptr;
    float eps = 0.0f;
    float scale = 1.0f;
    std::vector<ggml_tensor *> kill;       // read once, inside
    std::vector<ggml_tensor *> internal;   // read only inside (n: twice)
};

// uses(t): the graph's use count of t; readers(t): the nodes that read t
inline std::optional<ggml_metalium_depth_mix_site> ggml_metalium_match_depth_mix(
        ggml_tensor * node, const std::function<int(const ggml_tensor *)> & uses,
        const std::function<int(const ggml_tensor *)> & readers)
{
    const auto is_private = [&](const ggml_tensor * t) {
        return t != nullptr && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    const auto float_type = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; };
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    ggml_tensor * cont = node->src[0];
    ggml_tensor * sm = node->src[1];
    if (cont == nullptr || cont->op != GGML_OP_CONT || !is_private(cont) || sm == nullptr || sm->op != GGML_OP_SOFT_MAX ||
        !is_private(sm) || sm->src[1] != nullptr || sm->src[2] != nullptr) {
        return std::nullopt;
    }
    ggml_tensor * tr = cont->src[0];
    ggml_tensor * sc = sm->src[0];
    if (tr == nullptr || tr->op != GGML_OP_TRANSPOSE || sc == nullptr || sc->op != GGML_OP_MUL_MAT || !is_private(sc)) {
        return std::nullopt;
    }
    ggml_tensor * n = tr->src[0];
    if (n == nullptr || n->op != GGML_OP_RMS_NORM || sc->src[0] != n || readers(n) != 2 ||
        (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || readers(tr) != 1) {
        return std::nullopt;
    }
    ggml_tensor * rep = sc->src[1];
    ggml_tensor * q = rep;
    if (rep != nullptr && rep->op == GGML_OP_REPEAT) {
        if (!is_private(rep)) {
            return std::nullopt;
        }
        q = rep->src[0];
    } else {
        rep = nullptr;
    }
    ggml_tensor * x = n->src[0];
    float params[2];
    std::memcpy(params, sm->op_params, sizeof(params));
    const int64_t W = n->ne[0], k = n->ne[1], nq = node->ne[1];
    if (q == nullptr || x == nullptr || q->op != GGML_OP_NONE || params[1] != 0.0f || !float_type(x->type) ||
        n->ne[2] != 1 || n->ne[3] != 1 || k < 2 || k > 32 || nq < 1 || nq > 32 || W % 32 != 0 ||
        q->ne[0] != W || q->ne[1] != nq || q->ne[2] != 1 || q->ne[3] != 1 || node->ne[0] != W || node->ne[2] != 1 ||
        node->ne[3] != 1 || sc->ne[0] != k || sc->ne[1] != nq || sc->ne[2] != 1) {
        return std::nullopt;
    }
    ggml_metalium_depth_mix_site site;
    site.root = node;
    site.x = x;
    site.q = q;
    std::memcpy(&site.eps, n->op_params, sizeof(float));
    site.scale = params[0];
    site.kill = {cont, sm, sc};
    if (rep != nullptr) {
        site.kill.push_back(rep);
    }
    site.internal = {n, tr};
    return site;
}

// The chain x of a depth mix as its states in row order (each a one-row [W] tensor, the RESHAPE's source), and the chain's
// CONCAT and RESHAPE nodes (every one read once, inside); empty when x is not such a chain of 2 to `max_states` one-row
// states of width W.
struct ggml_metalium_depth_mix_states {
    std::vector<ggml_tensor *> states;
    std::vector<ggml_tensor *> chain;
};

inline ggml_metalium_depth_mix_states ggml_metalium_match_depth_mix_states(
        ggml_tensor * x, int64_t W, size_t max_states, const std::function<int(const ggml_tensor *)> & uses)
{
    const auto inner = [&](const ggml_tensor * t) {
        return t != nullptr && uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    // RESHAPE(s) of one row [W, 1, 1]: s, else null
    const auto one_row = [&](ggml_tensor * t) -> ggml_tensor * {
        if (!inner(t) || t->op != GGML_OP_RESHAPE || t->ne[0] != W || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) {
            return nullptr;
        }
        ggml_tensor * s = t->src[0];
        return s != nullptr && ggml_nelements(s) == W && s->ne[0] == W && ggml_is_contiguous(s) ? s : nullptr;
    };
    ggml_metalium_depth_mix_states r;
    ggml_tensor * node = x;
    while (node != nullptr && node->op == GGML_OP_CONCAT) {
        int32_t dim = 0;
        std::memcpy(&dim, node->op_params, sizeof(dim));
        ggml_tensor * s = one_row(node->src[0]);
        if (!inner(node) || dim != 1 || s == nullptr || node->ne[0] != W || node->ne[2] != 1 || node->ne[3] != 1) {
            return {};
        }
        r.chain.push_back(node);
        r.chain.push_back(node->src[0]);
        r.states.push_back(s);
        node = node->src[1];
    }
    ggml_tensor * last = r.chain.empty() ? nullptr : one_row(node);
    if (last == nullptr || r.states.size() + 1 > max_states) {
        return {};
    }
    r.chain.push_back(node);
    r.states.push_back(last);
    return r;
}

// The depth mix over a prompt chunk (T >= 2 tokens), with its readers: the depth_mix_rows program (depth_mix_rows.hpp).
//   x = CONCAT(RESHAPE(s_0, [W, 1, T]), CONCAT(RESHAPE(s_1, [W, 1, T]), ... RESHAPE(s_k-1, [W, 1, T]))) along dim 1
//   n = RMS_NORM(x, eps), out = MUL_MAT(CONT(TRANSPOSE(n)), SOFT_MAX(MUL_MAT(n, REPEAT(q, [W, nq, T])), scale))
// x [W, k, T], q [W, nq] a leaf, out [W, nq, T], each s_i a contiguous [W, T]. Every reader of out is either
// RESHAPE(out, [W, T]) (nq 1) or CONT(VIEW(out, [W, T], rows j * nb[1], stride nb[2])) for a query j: the program writes
// each query's [T, W] rows, never the padded [W, nq, T] result.
inline constexpr int64_t ggml_metalium_depth_mix_rows_max_states = 16, ggml_metalium_depth_mix_rows_max_queries = 32,
                         ggml_metalium_depth_mix_rows_max_width = 4096;

struct ggml_metalium_depth_mix_rows_site {
    ggml_tensor * root = nullptr;                           // the output MUL_MAT [W, nq, T]
    ggml_tensor * q = nullptr;                              // [W, nq] leaf
    std::vector<ggml_tensor *> states;                      // k [W, T] sources in row order
    float eps = 0.0f;
    float scale = 1.0f;
    std::vector<ggml_tensor *> kill;                        // private: the op chain, the CONCAT chain, the readers' VIEWs
    std::vector<ggml_tensor *> internal;                    // the RMS_NORM (read twice) and its TRANSPOSE
    std::vector<ggml_tensor *> reshapes;                    // RESHAPE(root, [W, T]) readers
    std::vector<std::pair<ggml_tensor *, int64_t>> conts;   // CONT(VIEW(root, row j)) readers and their j
};

// uses(t): the graph's use count of t; readers_of(t): the nodes of the split that read t (null when none)
inline std::optional<ggml_metalium_depth_mix_rows_site> ggml_metalium_match_depth_mix_rows(
        ggml_tensor * node, const std::function<int(const ggml_tensor *)> & uses,
        const std::function<const std::vector<ggml_tensor *> *(const ggml_tensor *)> & readers_of)
{
    const auto no_output = [](const ggml_tensor * t) { return (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0; };
    const auto is_private = [&](const ggml_tensor * t) { return t != nullptr && uses(t) == 1 && no_output(t); };
    const auto float_type = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; };
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || !no_output(node) ||
        node->ne[3] != 1 || node->ne[2] < 2) {
        return std::nullopt;
    }
    const int64_t W = node->ne[0], nq = node->ne[1], T = node->ne[2];
    ggml_tensor * cont = node->src[0];
    ggml_tensor * sm = node->src[1];
    if (cont == nullptr || cont->op != GGML_OP_CONT || !is_private(cont) || sm == nullptr || sm->op != GGML_OP_SOFT_MAX ||
        !is_private(sm) || sm->src[1] != nullptr || sm->src[2] != nullptr) {
        return std::nullopt;
    }
    ggml_tensor * tr = cont->src[0];
    ggml_tensor * sc = sm->src[0];
    if (tr == nullptr || tr->op != GGML_OP_TRANSPOSE || uses(tr) != 1 || sc == nullptr || sc->op != GGML_OP_MUL_MAT ||
        !is_private(sc)) {
        return std::nullopt;
    }
    ggml_tensor * n = tr->src[0];
    if (n == nullptr || n->op != GGML_OP_RMS_NORM || sc->src[0] != n || uses(n) != 2 || !no_output(n) || n->ne[0] != W ||
        n->ne[2] != T || n->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t k = n->ne[1];
    ggml_tensor * rep = sc->src[1];
    if (sc->ne[0] != k || sc->ne[1] != nq || sc->ne[2] != T || sc->ne[3] != 1 || rep == nullptr ||
        rep->op != GGML_OP_REPEAT || !is_private(rep) || rep->ne[0] != W || rep->ne[1] != nq || rep->ne[2] != T ||
        rep->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * q = rep->src[0];
    if (q == nullptr || q->op != GGML_OP_NONE || !float_type(q->type) || q->ne[0] != W || q->ne[1] != nq ||
        q->ne[2] != 1 || q->ne[3] != 1) {
        return std::nullopt;
    }
    float params[2];
    std::memcpy(params, sm->op_params, sizeof(params));
    if (params[1] != 0.0f || k < 2 || k > ggml_metalium_depth_mix_rows_max_states || nq < 1 ||
        nq > ggml_metalium_depth_mix_rows_max_queries || W % 32 != 0 || W > ggml_metalium_depth_mix_rows_max_width) {
        return std::nullopt;
    }

    ggml_metalium_depth_mix_rows_site site;
    site.root = node;
    site.q = q;
    std::memcpy(&site.eps, n->op_params, sizeof(float));
    site.scale = params[0];
    site.kill = {cont, sm, sc, rep};
    site.internal = {n, tr};

    // the chain: RESHAPE(s, [W, 1, T]) of a contiguous [W, T] s, else null
    const auto rows_of = [&](ggml_tensor * t) -> ggml_tensor * {
        if (!is_private(t) || t->op != GGML_OP_RESHAPE || t->ne[0] != W || t->ne[1] != 1 || t->ne[2] != T ||
            t->ne[3] != 1) {
            return nullptr;
        }
        ggml_tensor * s = t->src[0];
        return s != nullptr && float_type(s->type) && s->ne[0] == W && s->ne[1] == T && s->ne[2] == 1 && s->ne[3] == 1 &&
            ggml_is_contiguous(s) ? s : nullptr;
    };
    ggml_tensor * x = n->src[0];
    while (x != nullptr && x->op == GGML_OP_CONCAT) {
        int32_t dim = 0;
        std::memcpy(&dim, x->op_params, sizeof(dim));
        ggml_tensor * s = rows_of(x->src[0]);
        if (!is_private(x) || dim != 1 || s == nullptr || x->ne[0] != W || x->ne[2] != T || x->ne[3] != 1) {
            return std::nullopt;
        }
        site.kill.push_back(x);
        site.kill.push_back(x->src[0]);
        site.states.push_back(s);
        x = x->src[1];
    }
    ggml_tensor * last = rows_of(x);
    if (last == nullptr) {
        return std::nullopt;
    }
    site.kill.push_back(x);
    site.states.push_back(last);
    if (static_cast<int64_t>(site.states.size()) != k) {
        return std::nullopt;
    }

    // the readers, every one of them in this split
    const std::vector<ggml_tensor *> * readers = readers_of(node);
    if (readers == nullptr || readers->empty() || static_cast<int>(readers->size()) != uses(node)) {
        return std::nullopt;
    }
    for (ggml_tensor * r : *readers) {
        if (r->op == GGML_OP_RESHAPE && nq == 1 && r->ne[0] == W && r->ne[1] == T && r->ne[2] == 1 && r->ne[3] == 1) {
            site.reshapes.push_back(r);
            continue;
        }
        if (r->op != GGML_OP_VIEW || !is_private(r) || r->view_src != node || r->type != node->type || r->ne[0] != W ||
            r->ne[1] != T || r->ne[2] != 1 || r->ne[3] != 1 || r->nb[0] != node->nb[0] || r->nb[1] != node->nb[2] ||
            r->view_offs % node->nb[1] != 0 || static_cast<int64_t>(r->view_offs / node->nb[1]) >= nq) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * view_readers = readers_of(r);
        ggml_tensor * c = view_readers != nullptr && view_readers->size() == 1 ? (*view_readers)[0] : nullptr;
        if (c == nullptr || c->op != GGML_OP_CONT || c->src[0] != r || !float_type(c->type) || c->ne[0] != W ||
            c->ne[1] != T || c->ne[2] != 1 || c->ne[3] != 1) {
            return std::nullopt;
        }
        site.kill.push_back(r);
        site.conts.emplace_back(c, static_cast<int64_t>(r->view_offs / node->nb[1]));
    }
    return site;
}
