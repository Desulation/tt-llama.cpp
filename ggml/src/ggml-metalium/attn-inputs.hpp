// SPDX-License-Identifier: MIT

#pragma once

// The inputs of one written token's attention with their cache and state writes (Inkling 2, inkling2.cpp build_layer), recognised by op structure
// and shapes from the last node of R:
//   root = clip(r scale_r) [* tau]            24 heads of 16, read through the relative-position mask by the attention fa
//   q    = clip(q scale_q) [* tau]            24 heads of 128, read by fa
//   k    = clip(conv(k)), v = rms_norm(conv(v))      8 heads of 128, each read by its SET_ROWS into the cache that fa reads
// The convolutions with their saved tokens are matched by compiler.cpp (AttnInputsLowering). The attn_inputs path writes q, the root, both cache
// rows and the saved tokens at the root's place; every other node becomes inert. Depends on ggml only.

#include "head-clip.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

struct ggml_metalium_attn_inputs_row {               // K or V
    ggml_tensor * conv = nullptr;                    // the convolution's SCALE [1024]
    ggml_tensor * set_rows = nullptr;                // the cache write, read by nothing
    std::vector<ggml_tensor *> kill, internal;       // from the RESHAPE over conv to the write's VIEW
};

struct ggml_metalium_attn_inputs_site {
    ggml_tensor * root = nullptr;                    // R's last node
    ggml_tensor * q = nullptr;                       // Q's last node, written by the root
    ggml_metalium_head_clip_site clip_q, clip_k, clip_r;   // without tau
    ggml_metalium_head_norm_site norm_v;
    ggml_tensor * tau = nullptr;                     // whole-context layers: q and root are MUL(clip, tau)
    ggml_metalium_attn_inputs_row k, v;
    const ggml_tensor * fa = nullptr;                // the attention
};

using ggml_metalium_attn_inputs_readers = std::function<const std::vector<ggml_tensor *> *(const ggml_tensor *)>;
using ggml_metalium_attn_inputs_order = std::function<int(const ggml_tensor *)>;   // a node's place in the split, or -1

// Whether `t` is there before the root runs: a leaf, or a node ahead of it.
inline bool ggml_metalium_attn_inputs_before(const ggml_tensor * t, const ggml_tensor * root, const ggml_metalium_attn_inputs_order & order)
{
    while (t != nullptr && t->op != GGML_OP_NONE && order(t) < 0 && t->view_src != nullptr) {
        t = t->src[0];
    }
    return t != nullptr && (t->op == GGML_OP_NONE || (order(t) >= 0 && order(t) < order(root)));
}

// Whether `write`, a write into `leaf` in place, may wait for the root: no other node between the two reads or writes the leaf, `also` aside.
inline bool ggml_metalium_attn_inputs_write_waits(const ggml_tensor * leaf, const ggml_tensor * write, const ggml_tensor * also, const ggml_tensor * root,
                                                  const ggml_metalium_attn_inputs_readers & readers_of, const ggml_metalium_attn_inputs_order & order)
{
    std::vector<const ggml_tensor *> aliases = { leaf };
    for (size_t i = 0; i < aliases.size(); ++i) {
        const std::vector<ggml_tensor *> * readers = readers_of(aliases[i]);
        for (const ggml_tensor * r : readers != nullptr ? *readers : std::vector<ggml_tensor *>{}) {
            if (r->op == GGML_OP_VIEW || r->op == GGML_OP_RESHAPE || r->op == GGML_OP_PERMUTE || r->op == GGML_OP_TRANSPOSE) {
                if (std::find(aliases.begin(), aliases.end(), r) == aliases.end()) {
                    aliases.push_back(r);
                }
            } else if (r != write && r != also && order(r) > order(write) && order(r) < order(root)) {
                return false;
            }
        }
    }
    return true;
}

// `uses(t)`: the readers of t in the whole graph; `readers_of(t)`: those in this split.
inline std::optional<ggml_metalium_attn_inputs_site> ggml_metalium_match_attn_inputs(
        ggml_tensor * root, const std::function<int(const ggml_tensor *)> & uses, const ggml_metalium_attn_inputs_readers & readers_of,
        const ggml_metalium_attn_inputs_order & order)
{
    constexpr int64_t heads = 24, kv_heads = 8, head_dim = 128, features = 16;
    const auto inner = [&](const ggml_tensor * t) { return uses(t) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0; };
    // a clip of `h` heads of `d`, scaled value by value or not at all, times a one-value tensor or not
    const auto clip = [&](ggml_tensor * node, int64_t d, int64_t h, bool scaled, ggml_tensor ** tau) -> std::optional<ggml_metalium_head_clip_site> {
        if (node == nullptr || node->op != GGML_OP_MUL || node->ne[0] != d || node->ne[1] != h || ggml_nelements(node) != d*h) {
            return std::nullopt;
        }
        *tau = nullptr;
        std::optional<ggml_metalium_head_clip_site> site = ggml_metalium_match_head_clip(node, uses);
        if (!site && ggml_metalium_head_clip_tau_operand(node->src[1]) && node->src[0] != nullptr && inner(node->src[0])) {
            *tau = node->src[1];
            site = ggml_metalium_match_head_clip(node->src[0], uses);
        }
        return site && (scaled ? site->scale != nullptr && site->scale_plane : site->scale == nullptr) ? site : std::nullopt;
    };

    ggml_metalium_attn_inputs_site site;
    site.root = root;
    std::optional<ggml_metalium_head_clip_site> r = clip(root, features, heads, true, &site.tau);
    if (!r) {
        return std::nullopt;
    }
    site.clip_r = std::move(*r);

    // forward to the attention that reads R through its mask
    const ggml_tensor * at = root;
    for (int step = 0; step < 12 && site.fa == nullptr; ++step) {
        const std::vector<ggml_tensor *> * readers = readers_of(at);
        const ggml_tensor * next = nullptr;
        if (readers == nullptr || static_cast<int>(readers->size()) != uses(at)) {
            return std::nullopt;
        }
        for (const ggml_tensor * t : *readers) {
            if (t == at) {   // ggml lists a cast as its own source
                continue;
            }
            if (next != nullptr) {
                return std::nullopt;
            }
            next = t;
        }
        if (next == nullptr || (step == 0 && next->op == GGML_OP_MUL)) {   // times tau: that node is R's last
            return std::nullopt;
        }
        if (next->op == GGML_OP_FLASH_ATTN_EXT) {
            if (next->src[3] != at) {
                return std::nullopt;
            }
            site.fa = next;
        }
        at = next;
    }
    if (site.fa == nullptr) {
        return std::nullopt;
    }

    ggml_tensor * permute = site.fa->src[0];
    ggml_tensor * view = permute != nullptr && permute->op == GGML_OP_PERMUTE && inner(permute) ? permute->src[0] : nullptr;
    if (view != nullptr && view->op == GGML_OP_VIEW && inner(view) && view->view_offs == 0) {
        view = view->src[0];
    }
    ggml_tensor * tau = nullptr;
    std::optional<ggml_metalium_head_clip_site> q = view != nullptr && inner(view) ? clip(view, head_dim, heads, true, &tau) : std::nullopt;
    if (!q || tau != site.tau || ggml_nelements(permute) != head_dim*heads) {
        return std::nullopt;
    }
    site.q = view;
    site.clip_q = std::move(*q);

    // a cache's one write between the attention and here, back to the convolution
    const auto row = [&](const ggml_tensor * cells, bool norm, ggml_metalium_attn_inputs_row & out) {
        const ggml_tensor * leaf = cells;
        while (leaf != nullptr && leaf->view_src != nullptr) {
            leaf = leaf->view_src;
        }
        if (leaf == nullptr || leaf->op != GGML_OP_NONE) {
            return false;
        }
        std::vector<const ggml_tensor *> aliases = { leaf };
        for (size_t i = 0; i < aliases.size(); ++i) {
            const std::vector<ggml_tensor *> * readers = readers_of(aliases[i]);
            for (ggml_tensor * t : readers != nullptr ? *readers : std::vector<ggml_tensor *>{}) {
                if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) {
                    aliases.push_back(t);
                } else if (t->op == GGML_OP_SET_ROWS && t->src[2] == aliases[i]) {
                    if (out.set_rows != nullptr) {
                        return false;
                    }
                    out.set_rows = t;
                }
            }
        }
        if (out.set_rows == nullptr || uses(out.set_rows) != 0 || (out.set_rows->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_nelements(out.set_rows->src[1]) != 1 || out.set_rows->src[1]->view_src != nullptr || out.set_rows->src[1]->op != GGML_OP_NONE) {
            return false;
        }
        ggml_tensor * rows = out.set_rows->src[0];
        if (rows->op != GGML_OP_VIEW || rows->view_offs != 0 || !inner(rows) || ggml_nelements(rows) != head_dim*kv_heads) {
            return false;
        }
        ggml_tensor * made = rows->src[0];
        if (made == nullptr || !inner(made) || made->ne[0] != head_dim || made->ne[1] != kv_heads || ggml_nelements(made) != head_dim*kv_heads) {
            return false;
        }
        ggml_tensor * heads_of = nullptr;
        if (norm) {
            std::optional<ggml_metalium_head_norm_site> v = ggml_metalium_match_head_norm(made);
            if (!v || !inner(v->cur)) {
                return false;
            }
            heads_of = v->cur;
            out.kill = { v->cur, made, rows };
            site.norm_v = *v;
        } else {
            ggml_tensor * none = nullptr;
            std::optional<ggml_metalium_head_clip_site> k = clip(made, head_dim, kv_heads, false, &none);
            if (!k || none != nullptr || k->cur->op != GGML_OP_RESHAPE || uses(k->cur) != 2) {
                return false;
            }
            heads_of = k->cur;
            out.kill = k->kill;
            out.kill.insert(out.kill.end(), { made, rows });
            out.internal = k->internal;
            out.internal.push_back(k->cur);
            site.clip_k = std::move(*k);
        }
        out.conv = heads_of->src[0];
        return out.conv != nullptr && out.conv->op == GGML_OP_SCALE && out.conv->ne[0] == head_dim*kv_heads && inner(out.conv) &&
            ggml_metalium_attn_inputs_write_waits(leaf, out.set_rows, nullptr, root, readers_of, order);
    };
    if (!row(site.fa->src[1], false, site.k) || !row(site.fa->src[2], true, site.v) || site.k.set_rows == site.v.set_rows ||
        site.clip_k.threshold != site.clip_q.threshold) {
        return std::nullopt;
    }

    std::vector<const ggml_tensor *> taken = { site.q, site.k.conv, site.v.conv, site.k.set_rows, site.v.set_rows, site.clip_q.cur, site.clip_r.cur,
                                               site.clip_q.scale, site.clip_r.scale };
    if (site.tau != nullptr) {
        taken.insert(taken.end(), { site.tau, site.clip_q.root, site.clip_r.root });
    }
    for (const std::vector<ggml_tensor *> * nodes : { &site.k.kill, &site.k.internal, &site.v.kill, &site.clip_q.kill, &site.clip_q.internal,
                                                      &site.clip_r.kill, &site.clip_r.internal }) {
        taken.insert(taken.end(), nodes->begin(), nodes->end());
    }
    if (order(root) < 0 || !std::all_of(taken.begin(), taken.end(), [&](const ggml_tensor * t) { return ggml_metalium_attn_inputs_before(t, root, order); })) {
        return std::nullopt;
    }
    return site;
}
