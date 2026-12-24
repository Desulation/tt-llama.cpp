// SPDX-License-Identifier: MIT

#include "compiler.hpp"
#include "eltwise_chain.hpp"
#include "kv_quant.hpp"
#include "ggml-metalium-internal.hpp"
#include "gguf_linear.hpp"
#include "embedding.hpp"
#include "moe-decode-bias.hpp"
#include "moe-ffn.hpp"
#include "moe_compute.hpp"
#include "moe-router.hpp"
#include "moe-situ.hpp"
#include "rel-bias-mask.hpp"
#include "moe_situ.hpp"
#include "rel_bias_mask.hpp"
#include "head-clip.hpp"
#include "head_clip.hpp"
#include "norm-concat.hpp"
#include "ctrl-tail.hpp"
#include "heads-gate.hpp"
#include "heads_gate.hpp"
#include "attn-step.hpp"
#include "attn_step.hpp"
#include "attn-inputs.hpp"
#include "attn_inputs.hpp"
#include "mm_probe.hpp"
#include "ctrl_tail.hpp"
#include "depth_mix.hpp"
#include "depth_mix_rows.hpp"
#include "rel_bias_rows.hpp"
#include "short_conv_rows.hpp"
#include "qkvr-rows.hpp"
#include "qkvr_rows.hpp"
#include "depth-mix.hpp"
#include "norm_concat.hpp"
#include "ctrl_gate.hpp"
#include "placement-plan.hpp"
#include "topk_moe.hpp"
#include "moe_slot_combine.hpp"
#include "kv-cache-plan.hpp"
#include "kv-cache.hpp"
#include "ggml.h"
#include "ggml-impl.h"

#include <chrono>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef GGML_METALIUM_HAVE_TTPRM
#include "ttprm.hpp"
#endif

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/clone/clone.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary_composite_op.hpp>
#include <ttnn/operations/eltwise/unary/common/unary_op_types.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/tensor.hpp>

struct FusionFacts {
    const std::unordered_map<const ggml_tensor *, int> * uses = nullptr;
    const ggml_metalium_admission * admission = nullptr;   // the device's resolved state; null refuses every gated fusion
    // The nodes of this split that read each tensor (a view reads its source), for a pattern that reaches a sink from its
    // root (a recurrent store's write-back CPY, read by nothing).
    const std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> * split_readers = nullptr;
    // The device's moe_compute check (moe_compute.hpp); null or empty refuses every moe_compute site.
    const ggml_metalium_moe_compute_device_check * moe_compute_device = nullptr;
    // At bind: the MUL_MAT_IDs the cached plan made hand their rows in pair order. The device check reads DRAM state that
    // moves between passes, so a bind takes the plan's rows instead of asking it again.
    const std::unordered_set<const ggml_tensor *> * planned_slot_rows = nullptr;
    // Each node's place in this split, for a pattern whose root does the work of nodes no edge leads to from it.
    const std::unordered_map<const ggml_tensor *, int> * order = nullptr;

    const char * moe_compute_device_refusal(const ggml_metalium_moe_ffn & site) const {
        return moe_compute_device != nullptr && *moe_compute_device ? (*moe_compute_device)(site)
                                                                     : "no device check for moe_compute in this compiler";
    }

    const std::vector<ggml_tensor *> * readers_of(const ggml_tensor * node) const {
        if (split_readers == nullptr) {
            return nullptr;
        }
        auto it = split_readers->find(node);
        return it != split_readers->end() ? &it->second : nullptr;
    }

    int readers(const ggml_tensor * node) const {
        if (uses == nullptr) {
            return 0;
        }
        auto it = uses->find(node);
        return it != uses->end() ? it->second : 0;
    }

    bool is_private(const ggml_tensor * node) const {
        if (node == nullptr || uses == nullptr) {
            return false;
        }
        auto it = uses->find(node);
        return it != uses->end() && it->second == 1 &&
               (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    }
};

// The nodes a fusion root subsumes: `kill_requests` must be private (one reader, the fusion); `internal_kill_requests`
// are nodes whose readers the lowering itself checked are all inside the fusion; `sink_kill_requests` are nodes no node
// reads whose effect the root performs (a store's write-back CPY).
struct FusionCandidate {
    std::vector<ggml_tensor *> kill_requests;
    std::vector<ggml_tensor *> internal_kill_requests;
    std::vector<ggml_tensor *> sink_kill_requests;
    // MUL_MAT_IDs that keep their place and hand the root their rows in pair order (moe_combine_rows): private to the
    // fusion like a kill request, but run.
    std::vector<ggml_tensor *> slot_rows_requests;
    // MUL_MAT_IDs that keep their place and hand the root their products in the groups' order (moe_glu_groups): read by
    // nothing outside the fusion (the lowering checked their readers), but run.
    std::vector<ggml_tensor *> group_rows_requests;
    // One-token MUL_MAT_IDs and ADD_IDs that keep their place and hand the root their products in slab form
    // (moe_slab_decode): read by nothing outside the fusion (the lowering checked their readers), but run.
    std::vector<ggml_tensor *> expert_slab_requests;
    // (MUL_MAT_ID, ADD_ID) pairs of the slot_rows / group_rows requests whose ADD_ID the root reads (moe_groups_bias): the
    // ADD_ID keeps its place and runs, private to the fusion.
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> bias_requests;
    // Folded nodes whose results the root's lowering writes (topk_moe's weights): skipped like a kill request, read
    // after the root like any result; the release schedule and the reorder read them, not through them.
    std::vector<ggml_tensor *> root_writes;
    // What the root's lowering reads that no node it folds leads to: the release schedule holds them to the root.
    std::vector<ggml_tensor *> root_reads;
    // Chains several fusions read past (each would kill a chain it alone read): once every fusion is planned, a chain's
    // nodes are made inert in order while each node's readers all are (inert already or earlier in the chain), the graph's
    // use count all inside it and no output flag; the first node that is still read keeps it and the rest. A node with no
    // reader (a sink) dies only after the nodes before it.
    std::vector<std::vector<ggml_tensor *>> shared_kill_chains;
};

// Readers of every tensor of the graph as it was built. The scheduler hands a backend a split as a view that keeps the
// whole graph's hash set and use counts, and a node this split produces may be read by a later split on this or another
// backend; counted over the split alone it would look private and a fusion would kill it. The use counts are the readers
// of the whole graph; a graph without them (a hand-built graph) is counted over its hash set, else over its nodes.
static std::unordered_map<const ggml_tensor *, int> metalium_graph_uses(const ggml_cgraph * cgraph) {
    std::unordered_map<const ggml_tensor *, int> uses;
    const ggml_hash_set & set = cgraph->visited_hash_set;
    if (set.keys != nullptr && set.used != nullptr && set.size > 0) {
        for (size_t i = 0; i < set.size; i++) {
            if (!ggml_bitset_get(set.used, i)) {
                continue;
            }
            const ggml_tensor * t = set.keys[i];
            if (cgraph->use_counts != nullptr) {
                uses[t] = cgraph->use_counts[i];
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (t->src[s] != nullptr) {
                    uses[t->src[s]]++;
                }
            }
        }
        return uses;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (cgraph->nodes[i]->src[s] != nullptr) {
                uses[cgraph->nodes[i]->src[s]]++;
            }
        }
    }
    return uses;
}

// The readers of every tensor among this split's nodes.
static std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> metalium_graph_readers(const ggml_cgraph * cgraph) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> readers;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (cgraph->nodes[i]->src[s] != nullptr) {
                readers[cgraph->nodes[i]->src[s]].push_back(cgraph->nodes[i]);
            }
        }
    }
    return readers;
}

// The nodes of the split that use `leaf`: its readers and, through every view of it, theirs.
static std::vector<const ggml_tensor *> metalium_leaf_uses(const ggml_tensor * leaf, const FusionFacts & facts) {
    std::vector<const ggml_tensor *> uses;
    std::vector<const ggml_tensor *> pending{leaf};
    std::unordered_set<const ggml_tensor *> seen{leaf};
    while (!pending.empty()) {
        const ggml_tensor * tensor = pending.back();
        pending.pop_back();
        const std::vector<ggml_tensor *> * readers = facts.readers_of(tensor);
        for (size_t i = 0; readers != nullptr && i < readers->size(); i++) {
            const ggml_tensor * reader = (*readers)[i];
            if (seen.insert(reader).second) {
                uses.push_back(reader);
                if (reader->view_src != nullptr) {
                    pending.push_back(reader);
                }
            }
        }
    }
    return uses;
}

// One lowering: a single-node lowering (matchesNode / lowerNode) or a fusion (matchFusion / bindFusion / lowerFusion).
// Lowerings are shared by every backend of a device, so the sites a fusion binds for a graph and the messages it printed
// live in the calling compiler's MetaliumFusionSites, not in the lowering.
class MetaliumLowering {
public:
    virtual ~MetaliumLowering() = default;

    virtual std::string_view name() const = 0;
    virtual bool matchesNode(const ggml_tensor * node) const = 0;
    virtual void lowerNode(ggml_backend_metalium_context * ctx, ggml_tensor * node) const = 0;
    virtual bool isFusion() const { return false; }
    virtual std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                       MetaliumFusionSites & sites) const {
        GGML_UNUSED(node);
        GGML_UNUSED(facts);
        GGML_UNUSED(sites);
        return std::nullopt;
    }
    virtual bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
        GGML_UNUSED(node);
        GGML_UNUSED(facts);
        GGML_UNUSED(sites);
        return false;
    }
    virtual bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                             MetaliumFusionSites & sites) const {
        GGML_UNUSED(ctx);
        GGML_UNUSED(node);
        GGML_UNUSED(sites);
        return false;
    }
};

// GET_ROWS over a weight table (the token embedding): the rows are gathered from the table's canonical tile layout,
// the one the output matmul reads when the table is tied, so the table has one device copy and no second layout
// (embedding.cpp). Admission is ggml_metalium_row_gather_refusal (compute-policy.hpp) at the table's store
// (ggml_metalium_tensor_store); the L1 bound on the index vector is applied in supports_op, where the device is known.
class EmbeddingGetRowsLowering final : public MetaliumLowering {
public:
    std::string_view name() const override { return "embedding_get_rows"; }

    bool matchesNode(const ggml_tensor * node) const override {
        return node->op == GGML_OP_GET_ROWS && node->src[0] != nullptr &&
            ggml_metalium_row_gather_refusal(node, ggml_metalium_tensor_store(node->src[0])) == nullptr;
    }

    void lowerNode(ggml_backend_metalium_context * ctx, ggml_tensor * dst) const override {
        GGML_UNUSED(ctx);
        GGML_METALIUM_OP_SANITY_CHECK(dst);
        GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

        // a window is gathered from its leaf's own tiles (ggml_metalium_row_gather_window_refusal)
        const ggml_tensor * source = dst->src[0];
        const ggml_tensor * leaf = source->view_src != nullptr ? source->view_src : source;
        const uint32_t first_row = (uint32_t) (source->view_offs / leaf->nb[1]);
        const uint32_t first_column = (uint32_t) (source->view_offs % leaf->nb[1] / ggml_type_size(leaf->type));
        auto table = realize_ggml_view(leaf);
        auto index = realize_ggml_view(dst->src[1]);
        // an uploaded I32 index is ROW_MAJOR UINT32; one produced on the device as tiles is untilized here
        if (index->layout() != ttnn::ROW_MAJOR_LAYOUT) {
            index = std::make_shared<ttnn::Tensor>(ttnn::untilize(*index));
        }
        // the program reads the ids as one [1, 1, 1, n] vector
        const uint32_t ids = (uint32_t) ggml_nelements(dst->src[1]);
        if (index->logical_shape() != ttnn::Shape({1, 1, 1, ids})) {
            index = std::make_shared<ttnn::Tensor>(ttnn::reshape(*index, ttnn::Shape({1, 1, 1, ids})));
        }
        auto * dst_meta = (ggml_tensor_extra_metalium *)dst->extra;
        ggml_metalium_store_tensor(dst_meta, ttggml::EmbeddingRowGather::invoke(*table, *index, (uint32_t) dst->ne[0], first_row, first_column));
    }
};

namespace {

enum class PatternKind {
    Any,
    Op,
    AnyOrder,
};

struct PatternNode;

class Pat {
public:
    Pat() = default;

    Pat of(std::initializer_list<Pat> children) const;
    Pat of(Pat a) const;
    Pat of(Pat a, Pat b) const;
    template <typename Site>
    Pat bind(ggml_tensor * Site::* member) const {
        return bind_erased([member](void * site, ggml_tensor * node) {
            static_cast<Site *>(site)->*member = node;
        });
    }
    template <typename Site>
    Pat guard(bool (*pred)(const Site &)) const {
        return guard_erased([pred](const void * site) {
            return pred(*static_cast<const Site *>(site));
        });
    }
    template <typename Site>
    Pat collect_ttprm_view(ggml_tensor * Site::* param, bool Site::* request) const {
        return bind_erased([param, request](void * site, ggml_tensor * node) {
            Site * s = static_cast<Site *>(site);
            s->*param = node;
            s->*request = true;
        });
    }
    Pat kill() const;
    Pat note(const char * text) const;
    bool valid() const;
    const PatternNode * get() const;

private:
    explicit Pat(std::shared_ptr<PatternNode> node) : node_(std::move(node)) {}

    Pat bind_erased(std::function<void(void *, ggml_tensor *)> binder) const;
    Pat guard_erased(std::function<bool(const void *)> pred) const;

    std::shared_ptr<PatternNode> node_;

    friend Pat any();
    friend Pat op(int op);
    friend Pat op(std::initializer_list<int> ops);
    friend Pat any_order(int op);
};

struct PatternNode {
    PatternKind kind = PatternKind::Any;
    int         op   = GGML_OP_NONE;
    std::vector<int> ops;
    const char * note = nullptr; // diagnostics only
    bool kill_node = false;
    std::vector<Pat> children;
    std::vector<std::function<void(void *, ggml_tensor *)>> binders;
    std::vector<std::function<bool(const void *)>> guards;
};

Pat Pat::of(std::initializer_list<Pat> children) const {
    GGML_ASSERT(node_ != nullptr);
    GGML_ASSERT(node_->children.empty());
    auto copy = std::make_shared<PatternNode>(*node_);
    copy->children.assign(children.begin(), children.end());
    return Pat(copy);
}

Pat Pat::of(Pat a) const {
    return of({ a });
}

Pat Pat::of(Pat a, Pat b) const {
    return of({ a, b });
}

Pat Pat::bind_erased(std::function<void(void *, ggml_tensor *)> binder) const {
    GGML_ASSERT(node_ != nullptr);
    auto copy = std::make_shared<PatternNode>(*node_);
    copy->binders.push_back(std::move(binder));
    return Pat(copy);
}

Pat Pat::guard_erased(std::function<bool(const void *)> pred) const {
    GGML_ASSERT(node_ != nullptr);
    auto copy = std::make_shared<PatternNode>(*node_);
    copy->guards.push_back(std::move(pred));
    return Pat(copy);
}

Pat Pat::kill() const {
    GGML_ASSERT(node_ != nullptr);
    auto copy = std::make_shared<PatternNode>(*node_);
    copy->kill_node = true;
    return Pat(copy);
}

Pat Pat::note(const char * text) const {
    GGML_ASSERT(node_ != nullptr);
    auto copy = std::make_shared<PatternNode>(*node_);
    copy->note = text;
    return Pat(copy);
}

bool Pat::valid() const {
    return node_ != nullptr;
}

const PatternNode * Pat::get() const {
    return node_.get();
}

struct GraphMatch {
    std::vector<std::pair<const PatternNode *, ggml_tensor *>> captures;
    std::vector<ggml_tensor *> kill_requests;

    ggml_tensor * operator[](const Pat & pat) const {
        const PatternNode * key = pat.get();
        for (const auto & it : captures) {
            if (it.first == key) {
                return it.second;
            }
        }
        return nullptr;
    }

    bool bind(const Pat & pat, ggml_tensor * node) {
        const PatternNode * key = pat.get();
        if (key == nullptr) {
            return true;
        }
        for (const auto & it : captures) {
            if (it.first == key) {
                return it.second == node;
            }
        }
        captures.push_back({ key, node });
        return true;
    }

    void request_kill(ggml_tensor * node) {
        kill_requests.push_back(node);
    }
};

Pat any() {
    auto n = std::make_shared<PatternNode>();
    n->kind = PatternKind::Any;
    return Pat(n);
}

Pat op(int op) {
    auto n = std::make_shared<PatternNode>();
    n->kind = PatternKind::Op;
    n->op = op;
    n->ops.push_back(op);
    return Pat(n);
}

Pat op(std::initializer_list<int> ops) {
    GGML_ASSERT(ops.size() > 0);
    auto n = std::make_shared<PatternNode>();
    n->kind = PatternKind::Op;
    n->op = *ops.begin();
    n->ops.assign(ops.begin(), ops.end());
    return Pat(n);
}

Pat any_order(int op) {
    auto n = std::make_shared<PatternNode>();
    n->kind = PatternKind::AnyOrder;
    n->op = op;
    n->ops.push_back(op);
    return Pat(n);
}

template <typename Site>
static bool match_recursive(ggml_tensor * node, const Pat & pat, GraphMatch & m, Site & site) {
    if (node == nullptr || !pat.valid()) {
        return false;
    }

    const PatternNode & p = *pat.get();
    if (p.kind != PatternKind::Any &&
        std::find(p.ops.begin(), p.ops.end(), node->op) == p.ops.end()) {
        return false;
    }

    if (!m.bind(pat, node)) {
        return false;
    }
    for (const auto & binder : p.binders) {
        binder(&site, node);
    }
    if (p.kind == PatternKind::Any) {
        for (const auto & guard : p.guards) {
            if (!guard(&site)) {
                return false;
            }
        }
        if (p.kill_node) {
            m.request_kill(node);
        }
        return true;
    }

    if (p.kind == PatternKind::Op) {
        for (size_t i = 0; i < p.children.size(); ++i) {
            if (i >= GGML_MAX_SRC || !p.children[i].valid()) {
                return false;
            }
            if (!match_recursive(node->src[i], p.children[i], m, site)) {
                return false;
            }
        }
    } else if (p.kind == PatternKind::AnyOrder) {
        if (p.children.size() != 2 || !p.children[0].valid() || !p.children[1].valid()) {
            return false;
        }
        GraphMatch try1 = m;
        Site site1 = site;
        if (match_recursive(node->src[0], p.children[0], try1, site1) &&
            match_recursive(node->src[1], p.children[1], try1, site1)) {
            m = std::move(try1);
            site = std::move(site1);
        } else {
            GraphMatch try2 = m;
            Site site2 = site;
            if (match_recursive(node->src[1], p.children[0], try2, site2) &&
                match_recursive(node->src[0], p.children[1], try2, site2)) {
                m = std::move(try2);
                site = std::move(site2);
            } else {
                return false;
            }
        }
    }
    for (const auto & guard : p.guards) {
        if (!guard(&site)) {
            return false;
        }
    }
    if (p.kill_node) {
        m.request_kill(node);
    }
    return true;
}

template <typename Site>
struct PatternMatch {
    Site site;
    std::vector<ggml_tensor *> kill_requests;
};

template <typename Site>
std::optional<PatternMatch<Site>> match_site(const Pat & pattern, ggml_tensor * root) {
    PatternMatch<Site> out;
    GraphMatch gm;
    if (!match_recursive(root, pattern, gm, out.site)) {
        return std::nullopt;
    }
    out.kill_requests = std::move(gm.kill_requests);
    return out;
}

const char * ggml_unary_act_string(const ggml_tensor * u) {
    if (u == nullptr || u->op != GGML_OP_UNARY) {
        return nullptr;
    }
    switch (ggml_get_unary_op(u)) {
        case GGML_UNARY_OP_SIGMOID: return "sigmoid";
        case GGML_UNARY_OP_RELU:    return "relu";
        case GGML_UNARY_OP_GELU:    return "gelu_tanh";
        case GGML_UNARY_OP_SILU:    return "silu";
        case GGML_UNARY_OP_TANH:    return "tanh";
        default:                    return nullptr;
    }
}

bool is_linear_bias(const ggml_tensor * bias, const ggml_tensor * matmul) {
    // ttnn::linear takes a per-output-channel bias vector broadcast over rows, not a full matrix.
    return bias != nullptr && matmul != nullptr &&
           bias->ne[0] == matmul->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1;
}

struct HeadOperand {
    ggml_tensor * target = nullptr; // tensor to realize_ggml_view
    int64_t       row0   = 0;       // first live token row to slice (flat producers)
    bool          flat   = false;   // true: target is flat [n_embd, *], gather rows [row0,row0+nt) -> head;
                                     // false: target is already the head tensor, present its full grid
};

// n_embd = head_size*head_count. Absorb a flat->head relayout: a reshape-of-flat, or a contiguous
// full-width row sub-view (the wkv-output view_1d ln_x feeds). Anything else realizes as-is.
inline HeadOperand resolve_head_producer(ggml_tensor * node, int64_t n_embd) {
    HeadOperand op;
    if (node == nullptr) {
        return op;
    }
    if (node->op == GGML_OP_RESHAPE && node->src[0] != nullptr &&
        node->src[0]->ne[0] == n_embd && ggml_is_contiguous(node->src[0])) {
        op.target = node->src[0]; // realize the flat producer, never the head reshape
        op.flat   = true;
        return op;
    }
    if (node->view_src != nullptr && node->view_src->ne[0] == n_embd && ggml_is_contiguous(node) &&
        (node->view_offs % (n_embd * ggml_type_size(node->type))) == 0) {
        op.target = node->view_src;
        op.row0   = node->view_offs / (n_embd * ggml_type_size(node->type));
        op.flat   = true;
        return op;
    }
    op.target = node; // already head-shaped (or unabsorbable): realize directly
    return op;
}

// A flat [n_embd, nt] -> per-head [head_size, head_count, nt] reshape we can absorb as a producer-View.
inline bool is_flat_head_reshape(const ggml_tensor * node, int64_t n_embd, int64_t nt) {
    return node != nullptr && node->op == GGML_OP_RESHAPE && node->src[0] != nullptr &&
           node->src[0]->ne[0] == n_embd && node->src[0]->ne[1] == nt && ggml_is_contiguous(node->src[0]);
}

inline bool is_elemwise_op(const ggml_tensor * n) {
    return n != nullptr && (n->op == GGML_OP_MUL || n->op == GGML_OP_ADD || n->op == GGML_OP_SUB);
}

struct GridLeaf {
    ggml_tensor * target = nullptr;          // tensor to realize_ggml_view
    int64_t       row0   = 0;                // Flat: first live token row to slice
    enum How { Flat, Head, Bcast } how = Head;
    // Flat : realize a flat [n_embd, *] producer, gather rows [row0,row0+nt) -> [hc*nt, hs]
    // Head : already the [head_size, head_count, nt] head tensor -> present its full grid
    // Bcast: a per-(head,lane) [n_embd] / [hs,hc] operand (no token dim) -> [hc, hs] broadcast over nt
};

// Classify how a realize-boundary leaf presents on the [hc*nt, hs] head grid. Reuses resolve_head_producer
// for the flat<->head relayout absorb, then adds the group-broadcast case (weight/bias/r_k).
inline GridLeaf classify_grid_leaf(ggml_tensor * node, int64_t hs, int64_t hc) {
    const int64_t n_embd = hs * hc;
    GridLeaf g;
    HeadOperand op = resolve_head_producer(node, n_embd);
    if (op.flat) {
        g.target = op.target; g.row0 = op.row0; g.how = GridLeaf::Flat;
        return g;
    }
    // Group-broadcast operand: exactly n_embd elements and no token dim ([n_embd] or [hs,hc]) -> [hc,hs].
    if (node != nullptr && ggml_nelements(node) == n_embd && node->ne[2] <= 1 && node->ne[3] <= 1 &&
        (node->ne[1] == 1 || (node->ne[0] == hs && node->ne[1] == hc))) {
        g.target = node; g.how = GridLeaf::Bcast;
        return g;
    }
    if (node != nullptr && node->ne[0] == n_embd) { // flat [n_embd, nt] producer reached directly
        g.target = node; g.how = GridLeaf::Flat;
        return g;
    }
    g.target = node; g.how = GridLeaf::Head; // already head-shaped (or unabsorbable): realize as-is
    return g;
}

struct ViewChain {
    enum Kind { Leaf, Reshape, Binary, Norm } kind = Leaf;
    ggml_tensor *             node = nullptr; // the ggml node this represents
    GridLeaf                  leaf;           // Leaf: how to present the realized producer
    int                       op   = 0;       // Binary: ggml_op (MUL/ADD/SUB)
    float                     eps  = 0.0f;    // Norm
    std::vector<ViewChain>    in;             // children (Binary: 2, Reshape/Norm: 1)
    std::vector<ggml_tensor*> absorbed;       // nodes this subtree makes inert (collected bottom-up)
};

// head_shaped/flat_shaped: the two endpoints of an absorbable relayout on the head grid.
inline bool vc_head_shaped(const ggml_tensor * n, int64_t hs, int64_t hc, int64_t nt) {
    return n != nullptr && n->ne[0] == hs && n->ne[1] == hc && n->ne[2] == nt && n->ne[3] == 1;
}
inline bool vc_flat_shaped(const ggml_tensor * n, int64_t n_embd, int64_t nt) {
    return n != nullptr && n->ne[0] == n_embd && n->ne[1] == nt && n->ne[2] == 1 && n->ne[3] == 1;
}

// Recursively lower `node` into a head-grid view-chain. `is_private(n)` gates absorption: a shared or
// output node can't be privately deleted, so it becomes a Leaf (realize boundary). Always succeeds -- the
// base case realizes the node and views its result.
inline ViewChain analyze_view_chain(ggml_tensor * node, int64_t hs, int64_t hc, int64_t nt,
                                    const std::function<bool(const ggml_tensor *)> & is_private,
                                    bool is_root = true) {
    const int64_t n_embd = hs * hc;
    ViewChain vc;
    vc.node = node;
    auto make_leaf = [&]() -> ViewChain {
        vc.kind = ViewChain::Leaf;
        vc.leaf = classify_grid_leaf(node, hs, hc);
        if (!is_root && is_private(node) && vc.leaf.target != node) {
            vc.absorbed.push_back(node);
        }
        return vc;
    };
    auto recurse = [&](ggml_tensor * child) {
        return analyze_view_chain(child, hs, hc, nt, is_private, /*is_root=*/false);
    };
    auto absorb_children = [&]() {
        vc.absorbed.push_back(node);
        for (const ViewChain & c : vc.in) {
            for (ggml_tensor * a : c.absorbed) {
                vc.absorbed.push_back(a);
            }
        }
    };
    if (node == nullptr) {
        return make_leaf();
    }
    // A shared/output node is a realize boundary even if expressible -- EXCEPT the root, which is the node
    // being computed (privacy only governs whether a PARENT may absorb a child).
    if (!is_root && !is_private(node)) {
        return make_leaf();
    }
    // Absorb a pure flat<->head reshape whose child is itself head-grid-expressible (e.g. the head->flat
    // reshape sitting between a NORM and the affine). It is identity on the head grid -> pass the child
    // through. (A reshape OFF a flat leaf is the upstream case, handled at the Leaf by resolve_head_producer.)
    if (node->op == GGML_OP_RESHAPE && node->src[0] != nullptr) {
        ggml_tensor * child = node->src[0];
        const bool flat_head_pair =
            (vc_head_shaped(node, hs, hc, nt) && vc_flat_shaped(child, n_embd, nt)) ||
            (vc_flat_shaped(node, n_embd, nt) && vc_head_shaped(child, hs, hc, nt));
        if (flat_head_pair && is_private(child)) {
            ViewChain inner = recurse(child);
            if (inner.kind != ViewChain::Leaf) { // only absorb when the child is genuinely a head op
                vc.kind = ViewChain::Reshape;
                vc.in.push_back(std::move(inner));
                absorb_children();
                return vc;
            }
        }
    }
    // Absorb a per-head NORM: NORM(reshape_head(x)) reducing over head_size.
    if (node->op == GGML_OP_NORM && node->src[0] != nullptr && node->src[0]->op == GGML_OP_RESHAPE) {
        ggml_tensor * rh = node->src[0];
        ggml_tensor * x  = rh->src[0];
        if (x != nullptr && node->ne[0] == hs && node->ne[1] == hc && node->ne[2] == nt &&
            node->ne[3] == 1 && ggml_nelements(x) == n_embd * nt && is_private(rh)) {
            vc.kind = ViewChain::Norm;
            memcpy(&vc.eps, node->op_params, sizeof(float));
            vc.in.push_back(recurse(x));
            vc.absorbed.push_back(node);
            vc.absorbed.push_back(rh);
            for (ggml_tensor * a : vc.in[0].absorbed) {
                vc.absorbed.push_back(a);
            }
            return vc;
        }
    }
    // Absorb elementwise MUL/ADD/SUB on the head grid (operands resolve recursively; a Bcast operand such
    // as a per-channel weight is fine -- ttprm broadcasts it over the token groups).
    if (is_elemwise_op(node) && node->src[0] != nullptr && node->src[1] != nullptr) {
        vc.kind = ViewChain::Binary;
        vc.op   = node->op;
        vc.in.push_back(recurse(node->src[0]));
        vc.in.push_back(recurse(node->src[1]));
        absorb_children();
        return vc;
    }
    return make_leaf();
}

} // namespace

class FusionLoweringBase : public MetaliumLowering {
public:
    bool matchesNode(const ggml_tensor * node) const override {
        GGML_UNUSED(node);
        return false;
    }

    void lowerNode(ggml_backend_metalium_context * ctx, ggml_tensor * node) const override {
        GGML_UNUSED(ctx);
        GGML_UNUSED(node);
        GGML_ABORT("fusion lowering called as a single-node lowering");
    }

    bool isFusion() const override {
        return true;
    }
};

// Fusing a linear interpolation idiom into ttnn::lerp.
//   ADD(MUL([REPEAT](SUB(x_prev, cur)), weight), cur)
//
// Only the repeat form used by token-shift can use the ttprm path.
class LerpLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * cur    = nullptr;
        ggml_tensor * x_prev = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * sub    = nullptr;
        ggml_tensor * mul    = nullptr;
        ggml_tensor * repeat = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "lerp"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Fusing matmul plus vector bias into ttnn::linear.
//   ADD(MUL_MAT(weight, input), bias)
//
// Bias must be a per-output-channel vector.
class LinearLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * input  = nullptr;
        ggml_tensor * bias   = nullptr;
        ggml_tensor * matmul = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "linear"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing norm, scale, and bias into affine norm.
//   ADD(MUL(NORM(x) or RMS_NORM(x), weight), bias)
//
// Weight and bias must be per-channel vectors; bias must be a parameter.
class NormAffineLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * norm   = nullptr;
        ggml_tensor * x      = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * bias   = nullptr;
        bool          is_rms = false;
        ggml_tensor * mul    = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "norm_affine"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing a norm and its per-channel weight into the norm's weight argument.
//   MUL(NORM(x) or RMS_NORM(x), weight)
//
// Registered after NormAffineLowering, so a norm site that also has a bias keeps the three-node fusion.
class NormWeightLowering final : public FusionLoweringBase {
public:
    using Site = NormAffineLowering::Site;

    std::string_view name() const override { return "norm_weight"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * mul, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing a one-row post-norm residual add into the norm: the residual is the norm's bias row.
//   ADD(MUL(RMS_NORM(x), weight), residual)
//
// One token only; the residual is computed (a parameter bias is NormAffineLowering's). The ADD's result is the next
// residual, so nothing else is kept. Behind the norm_residual path (GGML_METALIUM_NORM_RESIDUAL).
class NormResidualLowering final : public FusionLoweringBase {
public:
    using Site = NormAffineLowering::Site;

    std::string_view name() const override { return "norm_residual"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    static bool shape(const Site & site);
};

// Fusing a scalar SCALE of an RMS norm into the norm's weight: the norm's weight is c * w, or c alone.
//   MUL(SCALE(RMS_NORM(x), c), w)   or   SCALE(MUL(RMS_NORM(x), w), c)   or   SCALE(RMS_NORM(x), c)
//
// The SCALE has no bias. With a weight, three programs become two: c * w (one tile row) and the norm with that weight.
// Without one (the GDN q / k normalization's form), the norm reads a kept FLOAT32 row of c: one program instead of two.
// Behind the rms_norm_scale path (GGML_METALIUM_RMS_NORM_SCALE). Registered ahead of NormWeightLowering, which would
// claim the MUL, and after the GDN fusions, which take their q / k normalizations first.
class RmsNormScaleLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * norm   = nullptr;
        ggml_tensor * x      = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * scale  = nullptr;
        ggml_tensor * mul    = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "rms_norm_scale"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * root, const FusionFacts & facts) const;
    static bool shape(const Site & site);
};

// Fusing an activation into the ADD it reads: one add program with the activation as its post activation.
//   UNARY(ADD(a, b))
//
// a and b of one shape, or one of them a row the width of the other (a bias); the ADD has no other reader. Covers the
// conv bias and SiLU after SSM_CONV (Mamba-2, Falcon-H1, Nemotron-H). Behind the add_activation path
// (GGML_METALIUM_ADD_ACTIVATION). Registered after the fusions that take an activation with its producer.
class AddActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * add  = nullptr;
        ttnn::operations::unary::EltwiseUnaryWithParam act{ttnn::operations::unary::UnaryOpType::SILU};
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "add_activation"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * u, const FusionFacts & facts) const;
};

// Fusing a residual add into the norm it feeds, computing the add at FP32 instead of storing a BF16 intermediate.
// RMS_NORM(ADD(a,b)) is the shape every transformer layer boundary builds; rounding the add to BF16 before the norm
// loses precision the norm's own accumulation cannot recover.
//   RMS_NORM(ADD(a,b))
//
// Registered after NormWeightLowering/NormAffineLowering, so a site with a per-channel weight keeps the larger fusion.
class AddRmsNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * add  = nullptr;
        ggml_tensor * a    = nullptr;
        ggml_tensor * b    = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "add_rms_norm"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * norm, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Same graph shape as NormAffineLowering, but prefer ttprm for plain layer norm.
//   ADD(MUL(NORM(x), weight), bias)
//
// RMS_NORM stays on the generic TTNN lowering unless a ttprm RMS affine policy is added explicitly.
class TtprmNormAffineLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * norm   = nullptr;
        ggml_tensor * x      = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * bias   = nullptr;
        ggml_tensor * mul    = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "ttprm_norm_affine"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing an activation into its producing matmul or linear op.
//   UNARY(MUL_MAT(weight, input))
//   UNARY(ADD(MUL_MAT(weight, input), bias))
//
// Supports the unary activations accepted by the Metalium matmul path.
class ActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root      = nullptr;
        ggml_tensor * weight    = nullptr;
        ggml_tensor * input     = nullptr;
        ggml_tensor * bias      = nullptr;
        ggml_tensor * matmul    = nullptr;
        std::string   act;
        bool          is_linear = false;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "activation"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * u, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool linear_shape(const Site & site);
};

// Fusing a scalar SCALE into a following unary activation.
//   UNARY(SCALE(x))
//
// The SCALE bias form is left to the existing two-op path.
class ScaleActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root  = nullptr;
        ggml_tensor * x     = nullptr;
        ggml_tensor * scale = nullptr;
        ttnn::operations::unary::EltwiseUnaryWithParam act{ttnn::operations::unary::UnaryOpType::SIGMOID};
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "scale_activation"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * u, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Fusing two unary-like activations into a scalar multiply using lhs and post activations.
//   POST(PRE(x)) -> multiply(x, 1, lhs_activation=PRE, post_activation=POST)
class UnaryActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * x    = nullptr;
        ggml_tensor * pre  = nullptr;
        ttnn::operations::unary::EltwiseUnaryWithParam lhs_act{ttnn::operations::unary::UnaryOpType::SIGMOID};
        ttnn::operations::unary::EltwiseUnaryWithParam post_act{ttnn::operations::unary::UnaryOpType::SIGMOID};
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "unary_activation"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * u, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Fusing unary-like activations into a multiply operand.
//   MUL(ACT(a), b)
//   MUL(a, ACT(b))
//   MUL(ACT(a), ACT(b))
//
// A plain MUL is intentionally not matched; empty activation lists are identity for the side
// without an activation.
class MulActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root  = nullptr;
        ggml_tensor * a     = nullptr;
        ggml_tensor * b     = nullptr;
        ggml_tensor * act_a = nullptr;
        ggml_tensor * act_b = nullptr;
        std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations;
        std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "mul_activation"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * mul, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Fusing multiply-add into ttnn::mac.
//   ADD(MUL(a, b), c)
//   POST(ADD(MUL(a, b), c))
//
// Lower priority than more specific ADD-rooted fusions.
class MacLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root  = nullptr;
        ggml_tensor * add   = nullptr;
        ggml_tensor * a     = nullptr;
        ggml_tensor * b     = nullptr;
        ggml_tensor * c     = nullptr;
        ggml_tensor * mul   = nullptr;
        ggml_tensor * act_a = nullptr;
        ggml_tensor * act_b = nullptr;
        std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations;
        std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations;
        std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> post_activations;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "mac"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Fusing per-head L2 normalization of a product into ttprm::mul_l2_norm.
//   L2_NORM(RESHAPE(MUL(a, b)))
//
// The reshape must be a flat [n_embd, nt] to [head_size, head_count, nt] view.
class L2HeadNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * a          = nullptr;
        ggml_tensor * b          = nullptr;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        float         eps        = 0.0f;
        ggml_tensor * mul        = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "l2_head_norm"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * l2, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing per-head layer norm into ttprm::layer_norm.
//   NORM(RESHAPE(x))
//
// The reshape must be a flat-to-head view with more than one head.
class HeadNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * x          = nullptr;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        float         eps        = 0.0f;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "head_norm"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * nrm, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing per-head norm followed by per-channel affine.
//   ADD(MUL(RESHAPE(NORM(RESHAPE(x))), weight), bias)
//
// Enabled only for the ttprm affine path.
class HeadAffineLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * x          = nullptr;
        ggml_tensor * norm_flat  = nullptr;
        ggml_tensor * weight     = nullptr;
        ggml_tensor * bias       = nullptr;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        float         eps        = 0.0f;
        ggml_tensor * norm       = nullptr;
        ggml_tensor * reshape_h  = nullptr;
        ggml_tensor * mul        = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "head_affine"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing RWKV rk gate into ttprm::rk.
//   ADD(cur, RESHAPE(MUL(v, SUM_ROWS(MUL(MUL(k, r), r_k)))))
//
// May absorb a private ttprm-expressible cur chain.
class RkGateLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * r          = nullptr;
        ggml_tensor * k          = nullptr;
        ggml_tensor * v          = nullptr;
        ggml_tensor * cur        = nullptr;
        ggml_tensor * r_k        = nullptr;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        bool          absorb_cur = false;
        ggml_tensor * reshape = nullptr;
        ggml_tensor * mul_v_rk = nullptr;
        ggml_tensor * rk = nullptr;
        ggml_tensor * mul_kr_rk = nullptr;
        ggml_tensor * mul_kr = nullptr;
        std::vector<ggml_tensor *> kill_requests;
        bool cur_ttprm_view = false;
    };

    std::string_view name() const override { return "rk_gate"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing RWKV k update into ttprm::k_update.
//   ADD(k, SUB(MUL(a, MUL(k, k_a)), MUL(k, k_a)))
class KUpdateLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * k          = nullptr;
        ggml_tensor * a          = nullptr;
        ggml_tensor * k_a        = nullptr;
        ggml_tensor * ka         = nullptr;
        ggml_tensor * mul_a_ka   = nullptr;
        ggml_tensor * sub        = nullptr;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
    };

    std::string_view name() const override { return "k_update"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * add, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// Fusing head-grid elementwise ops over absorbable operand views.
//   ADD/MUL/SUB(a, b)
//
// At least one operand must contain a private view chain expressible by ttprm.
class ElemwiseViewLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root       = nullptr;
        ggml_tensor * op_node    = nullptr;
        ggml_tensor * a          = nullptr;
        ggml_tensor * b          = nullptr;
        int32_t       op         = 0;
        int64_t       head_size  = 0;
        int64_t       head_count = 0;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "elemwise_view"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
    static bool shape(const Site & site);
};

// GGML_METALIUM_MOE_COMPUTE, tri-state (compute-policy.hpp "The switch families"): unset takes the device's verdict of
// the path, 1 runs it whatever the verdict, 0 keeps the per-op nodes.
static const ggml_metalium_arch_switch g_moe_compute_switch =
    ggml_metalium_env_switch("GGML_METALIUM_MOE_COMPUTE");
// GGML_METALIUM_MOE_COMPUTE_BIASED: moe_compute also takes the FFNs with expert biases (moe-ffn.hpp).
static const bool g_moe_compute_biased = ggml_metalium_env_flag("GGML_METALIUM_MOE_COMPUTE_BIASED", false);

ggml_metalium_arch_switch metalium_moe_combine_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_COMBINE");
    return setting;
}

ggml_metalium_arch_switch metalium_moe_combine_rows_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_COMBINE_ROWS");
    return setting;
}

ggml_metalium_arch_switch metalium_moe_glu_groups_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MOE_GLU_GROUPS");
    return setting;
}

ggml_metalium_arch_switch metalium_topk_moe_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_TOPK_MOE");
    return setting;
}

// The MoE router of build_moe_ffn as one program (moe-router.hpp, topk_moe.hpp), rooted at its ARGSORT:
//   ARGSORT([ADD](gate(logits), bias)) .. GET_ROWS .. [k-softmax] .. [normalization] .. [SCALE]
// The ARGSORT takes the k ids (its prefix views read them), the weights' last computing node takes the weights, and every
// node between becomes inert.
// The ARGSORT of a router whose ids a planned moe_compute site reads (MoeComputeLowering marks it at bind) also writes
// them as UINT16 ROW_MAJOR rows, the op's form of them.
class TopkMoeLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "topk_moe"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    static std::optional<ggml_metalium_topk_moe_site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_ARGSORT) {
            return std::nullopt;
        }
        std::optional<ggml_metalium_topk_moe_site> site = ggml_metalium_topk_moe_match(node,
            [&](const ggml_tensor * t) { return facts.readers(t); }, [&](const ggml_tensor * t) { return facts.readers_of(t); });
        if (!site || site->experts > ttggml::topk_moe_max_experts) {
            return std::nullopt;
        }
        return site;
    }
    using Site = ggml_metalium_topk_moe_site;
};

// The routed MoE FFN as ttnn::experimental::moe_compute calls on one chip (moe-ffn.hpp, moe_compute.hpp): the MUL_MAT_IDs,
// the ADD_IDs, the GLU and the weighted slot sum become inert and the slot sum's root runs the op and the weighted sum of
// its rows. A matched site the switch, the build, the claim rules or the device refuse keeps its per-op nodes; under
// GGML_METALIUM_PRINT_REJECTED_OPS each distinct reason prints once.
class MoeComputeLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_compute"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    // the ADD that alone reads a slot sum, and its other operand
    struct Chain {
        ggml_tensor * add = nullptr;
        ggml_tensor * term = nullptr;
    };
    static std::optional<Chain> chain_of(ggml_tensor * sum_root, const FusionFacts & facts);
    // a claim: the FFN, and the ADD after its slot sum where the site takes it (then the root)
    struct Site {
        ggml_metalium_moe_ffn ffn;
        ggml_tensor * add = nullptr;
        ggml_tensor * term = nullptr;
    };
    // the FFN the device runs, or nullopt (the reason reported once)
    static std::optional<ggml_metalium_moe_ffn> site_of(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites);
};

// moe_groups_bias (moe-groups-bias.hpp): whether the MoE fusions read a biased projection through its ADD_ID here.
static bool moe_groups_bias_seen(const FusionFacts & facts) {
    return facts.admission != nullptr &&
           ggml_metalium_moe_groups_bias_refusal(ggml_metalium_moe_groups_bias_switch(), *facts.admission) == nullptr;
}

// The weighted k-slot sum of a MoE layer as one FP32 weighted sum over k (moe-ffn.hpp).
//   ADD(... ADD(VIEW(MUL(D, S), 0), VIEW(MUL(D, S), 1)) ..., VIEW(MUL(D, S), k - 1)), or CONT(VIEW(MUL(D, S), 0))
//
// The MUL, the k views and the ADDs below the root become inert; the root reads D and S. Where moe_combine_rows takes the
// site too (several tokens, D a MUL_MAT_ID or the MUL of its per-slot factor P), the factor's MUL is inert as well and the
// MUL_MAT_ID hands the root its rows in pair order: the root sums them by one batched matmul with P folded into S
// (ggml_metalium_moe_combine_slot_rows). A MUL_MAT_ID that made its ggml-shaped result instead (another form) leaves the
// root the factor's MUL and today's sum.
class MoeCombineLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_combine"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    friend class MoeCombineChainLowering;   // takes the same slot sum and its rows refinement
    struct Site {
        ggml_metalium_moe_slot_sum sum;
        std::optional<ggml_metalium_moe_combine_rows> rows;
        std::optional<ggml_metalium_moe_slot_combine> combine;
    };
    // the one-token program (moe_slot_combine) where its switch takes it and no moe_compute claim makes the rows
    static std::optional<ggml_metalium_moe_slot_combine> combine_of(const ggml_metalium_moe_slot_sum & sum, const FusionFacts & facts) {
        static const bool enabled = ggml_metalium_env_flag("GGML_METALIUM_MOE_SLOT_COMBINE", true);
        if (!enabled || facts.admission == nullptr || sum.tokens != 1) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        if (ggml_metalium_moe_combine_rows_compute_refusal(sum.root, uses, ggml_metalium_tensor_store,
                g_moe_compute_switch, *facts.admission, GGML_METALIUM_MOE_COMPUTE_LOWERED,
                [&](const ggml_metalium_moe_ffn & site) { return facts.moe_compute_device_refusal(site); },
                ggml_metalium_expert_records) != nullptr) {
            return std::nullopt;
        }
        return ggml_metalium_moe_match_slot_combine(sum, uses);
    }
    // the refinement where its switch takes it and no moe_compute claim makes the rows (*declined names that reason)
    static std::optional<ggml_metalium_moe_combine_rows> rows_of(const ggml_metalium_moe_slot_sum & sum, const FusionFacts & facts,
                                                                 const char ** declined = nullptr) {
        if (facts.admission == nullptr ||
            ggml_metalium_moe_combine_rows_refusal(metalium_moe_combine_rows_switch(), *facts.admission) != nullptr) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        if (facts.planned_slot_rows != nullptr) {
            std::optional<ggml_metalium_moe_combine_rows> rows = ggml_metalium_moe_match_combine_rows(sum, uses, moe_groups_bias_seen(facts));
            return rows && facts.planned_slot_rows->count(rows->matmul) != 0 ? rows : std::nullopt;
        }
        if (const char * reason = ggml_metalium_moe_combine_rows_compute_refusal(sum.root, uses, ggml_metalium_tensor_store,
                g_moe_compute_switch, *facts.admission, GGML_METALIUM_MOE_COMPUTE_LOWERED,
                [&](const ggml_metalium_moe_ffn & site) { return facts.moe_compute_device_refusal(site); },
                ggml_metalium_expert_records)) {
            if (declined != nullptr) {
                *declined = reason;
            }
            return std::nullopt;
        }
        return ggml_metalium_moe_match_combine_rows(sum, uses, moe_groups_bias_seen(facts));
    }
};

// Fusing the ADD after a MoE layer's weighted slot sum into the sum's last step (the reference backends' ADD chain):
//   ADD(slot_sum, r)   with slot_sum the moe_combine site's root (MUL -> VIEW x k -> ADD x (k - 1))
//
// r is computed, of the root's shape and not a MUL_MAT (a shared expert's down projection stays LinearLowering's, which
// takes this ADD as its bias); the slot sum has no other reader. r is added to the FP32 sum in the program that rounds it
// to the chain's dtype. Behind the moe_combine_chain path (GGML_METALIUM_MOE_COMBINE_CHAIN), only where moe_combine is
// admitted. Registered ahead of MoeCombineLowering.
class MoeCombineChainLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_combine_chain"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * term = nullptr;
        ggml_metalium_moe_slot_sum sum;
        std::optional<ggml_metalium_moe_combine_rows> rows;
    };
    std::optional<Site> match(ggml_tensor * root, const FusionFacts & facts) const;
};

// The split GLU of a multi-token MoE layer on the expert groups' product tiles (moe-ffn.hpp ggml_metalium_moe_match_glu_groups):
//   GLU(gate, up) with gate / up the products of expert-groups MUL_MAT_IDs (or VIEWs of the halves of a fused gate_up one),
//   read by the down MUL_MAT_ID of the same ids alone
// The views become inert; the gate / up MUL_MAT_IDs run and, where they take the expert-groups form, hand the root each
// call's [1, per_call, 32, N] product tiles (group_rows_requests). The root runs the GLU's own program on each call's tiles
// (a fused gate_up's halves sliced by tile columns first) and hands them to the down, which takes each call's A from them
// where it runs the same plan (ggml_backend_metalium_mul_mat_id). A product that came in the pairs' order (another form)
// makes the root run the per-op GLU, any product in the groups' order first made into its ggml-shaped tensor.
class MoeGluGroupsLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_glu_groups"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    // a tensor's one reader in the split, or null
    static ggml_metalium_moe_reader_of reader_of(const FusionFacts & facts) {
        return [&facts](const ggml_tensor * t) -> ggml_tensor * {
            const std::vector<ggml_tensor *> * readers = facts.readers_of(t);
            return readers != nullptr && readers->size() == 1 ? readers->front() : nullptr;
        };
    }
    static std::optional<ggml_metalium_moe_glu_groups> site_of(ggml_tensor * node, const FusionFacts & facts) {
        return ggml_metalium_moe_match_glu_groups(node, [&](const ggml_tensor * t) { return facts.readers(t); }, reader_of(facts),
                                                  moe_groups_bias_seen(facts));
    }
    using Site = ggml_metalium_moe_glu_groups;
};

// GGML_METALIUM_GGUF_GLU: the GLU in the GGUF op's epilogue, default on (0: the product and the per-op GLU). Measured on
// gemma-4-26B-A4B Q4_0: decode -8.1 µs a MoE layer, tg128 +1.2 %; prefill unchanged.
static const bool g_gguf_glu_on = ggml_metalium_env_flag("GGML_METALIUM_GGUF_GLU", true);

// The GLU of a fused gate_up product held as GGUF records in the GGUF op's epilogue (moe-ffn.hpp ggml_metalium_match_gguf_glu):
//   GLU(VIEW(P, 0), VIEW(P, n)) with P a one-token MUL_MAT_ID or a one-row MUL_MAT [2 n, ..] read by the two views alone
// The views and P become inert; the root runs P as the GGUF op whose compute applies act(gate) * up to each output tile pair
// and writes the [.., n] product (ttggml::gguf_linear_experts_token_glu, gguf_linear_glu). Where that form is refused at run
// time (weight not GGUF-held, L1, runs) the root runs P and the GLU per op.
class GgufGluLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "gguf_glu"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    static std::optional<ggml_metalium_gguf_glu_site> site_of(ggml_tensor * node, const FusionFacts & facts) {
        if (!g_gguf_glu_on || facts.admission == nullptr || node == nullptr || node->op != GGML_OP_GLU) {
            return std::nullopt;
        }
        std::optional<ggml_metalium_gguf_glu_site> site =
            ggml_metalium_match_gguf_glu(node, [&](const ggml_tensor * t) { return facts.readers(t); });
        if (!site || metalium_gguf_weight(site->product->src[0]) == nullptr) {
            return std::nullopt;
        }
        return site;
    }
    using Site = ggml_metalium_gguf_glu_site;
};

// GGML_METALIUM_MOE_SLAB_DECODE, tri-state: the one-token MoE GLU on the sparse matmul's slabs.
static const ggml_metalium_arch_switch g_moe_slab_decode_switch =
    ggml_metalium_env_switch("GGML_METALIUM_MOE_SLAB_DECODE");

// The split GLU of a one-token MoE layer on the slabs of its gate / up products (moe-ffn.hpp ggml_metalium_moe_match_slab_decode):
//   GLU(gate, up) with gate / up projections (MUL_MAT_ID, optionally under ADD_ID) or VIEW halves of a fused gate_up one,
//   read by the down MUL_MAT_ID of the same ids alone
// The projections run in their place and hold their products as the sparse matmul writes them, [1, k, 1, N]
// (expert_slab_requests); the root runs the GLU's own program on those slabs (a fused gate_up's halves sliced first) and
// hands the down its result in that form, which the down reads as its A. A projection that made its ggml-shaped result
// instead makes the root run the per-op GLU, any slab first made into its ggml-shaped tensor.
class MoeSlabDecodeLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_slab_decode"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    static ggml_metalium_moe_reader_of reader_of(const FusionFacts & facts) {
        return [&facts](const ggml_tensor * t) -> ggml_tensor * {
            const std::vector<ggml_tensor *> * readers = facts.readers_of(t);
            return readers != nullptr && readers->size() == 1 ? readers->front() : nullptr;
        };
    }
    static std::optional<ggml_metalium_moe_slab_decode> site_of(ggml_tensor * node, const FusionFacts & facts) {
        return ggml_metalium_moe_match_slab_decode(node, [&](const ggml_tensor * t) { return facts.readers(t); }, reader_of(facts));
    }
    using Site = ggml_metalium_moe_slab_decode;
};

// GGML_METALIUM_HC_GATE_FOLD, tri-state: the hc_gate_fold path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_hc_gate_fold_switch =
    ggml_metalium_env_switch("GGML_METALIUM_HC_GATE_FOLD");

// A bias-free SCALE(rows) as an HC gate reads it: the scale itself, or a window of whole columns of it (a VIEW with its
// row stride), the stream weights or the low-rank half of a merged projection.
struct HcScaledRows {
    ggml_tensor * scale  = nullptr;
    ggml_tensor * window = nullptr;  // the VIEW, nullptr where the scale is read whole
    ggml_tensor * rows   = nullptr;
    float         factor = 1.0f;
    uint32_t      first  = 0;
};

static std::optional<HcScaledRows> hc_scaled_rows(ggml_tensor * node) {
    if (node == nullptr) {
        return std::nullopt;
    }
    HcScaledRows r;
    r.scale = node;
    if (node->op == GGML_OP_VIEW) {
        r.window = node;
        r.scale = node->src[0];
        if (r.scale == nullptr || node->view_src != r.scale || node->type != r.scale->type ||
            node->ne[1] != r.scale->ne[1] || node->nb[1] != r.scale->nb[1] || node->nb[0] != ggml_type_size(node->type) ||
            node->view_offs % ggml_type_size(node->type) != 0 ||
            node->view_offs / ggml_type_size(node->type) + node->ne[0] > (size_t) r.scale->ne[0] ||
            node->ne[2] != 1 || node->ne[3] != 1) {
            return std::nullopt;
        }
        r.first = (uint32_t) (node->view_offs / ggml_type_size(node->type));
    }
    if (r.scale->op != GGML_OP_SCALE || r.scale->type != GGML_TYPE_F32 || r.scale->src[0] == nullptr ||
        r.scale->src[0]->type != GGML_TYPE_F32 || r.scale->ne[2] != 1 || r.scale->ne[3] != 1 ||
        ggml_get_op_params_f32(r.scale, 1) != 0.0f) {
        return std::nullopt;
    }
    r.rows = r.scale->src[0];
    r.factor = ggml_get_op_params_f32(r.scale, 0);
    return r;
}

// The gated stream weights of an identity-comb DSV4_HC_POST in the stream form (fewer than 32 tokens) folded into its
// broadcast multiply as rhs and post activations.
//   DSV4_HC_POST(x, residual, SCALE(b, SIGMOID(SCALE(a, rows))))
//   DSV4_HC_POST(x, residual, SCALE(b, SIGMOID(VIEW(SCALE(a, rows)))))   the stream weights of a merged projection
//
// The scales are bias-free; the outer scale, the sigmoid and the view are private. The inner scale is folded where it is
// private; a merged projection's scale, also read by the low-rank view, is dropped by HcScaleActLowering.
class HcPostGateLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        HcScaledRows inner;
        float outer = 1.0f;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "hc_post_gate"; }

    static std::optional<Site> match(ggml_tensor * post, const FusionFacts & facts) {
        if (post->op != GGML_OP_DSV4_HC_POST || !ggml_metalium_admits_dsv4_hc(post) || facts.admission == nullptr ||
            ggml_metalium_hc_gate_fold_refusal(g_hc_gate_fold_switch, *facts.admission) != nullptr ||
            ggml_metalium_dsv4_hc_token_rows(post->ne[2], post->ne[1], post->ne[0])) {
            return std::nullopt;
        }
        ggml_tensor * outer = post->src[2];
        if (outer == nullptr || outer->op != GGML_OP_SCALE || ggml_get_op_params_f32(outer, 1) != 0.0f ||
            !facts.is_private(outer)) {
            return std::nullopt;
        }
        ggml_tensor * sigmoid = outer->src[0];
        if (sigmoid == nullptr || sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
            !facts.is_private(sigmoid)) {
            return std::nullopt;
        }
        std::optional<HcScaledRows> inner = hc_scaled_rows(sigmoid->src[0]);
        if (!inner || inner->rows->ne[1] != post->ne[2] || sigmoid->ne[0] != post->ne[1] || sigmoid->ne[1] != post->ne[2]) {
            return std::nullopt;
        }
        Site site;
        site.root = post;
        site.inner = *inner;
        site.outer = ggml_get_op_params_f32(outer, 0);
        site.kill_requests = {outer, sigmoid};
        if (inner->window != nullptr) {
            if (!facts.is_private(inner->window)) {
                return std::nullopt;
            }
            site.kill_requests.push_back(inner->window);
        }
        if (inner->window == nullptr || facts.is_private(inner->scale)) {
            if (!facts.is_private(inner->scale)) {
                return std::nullopt;
            }
            site.kill_requests.push_back(inner->scale);
        }
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill_requests;
        candidate.root_reads = {site->inner.rows};
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_gate_fold);
        sites.bind<Site>(node, std::move(*site));
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        GGML_UNUSED(ctx);
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        const Site & site = *found;
        ggml_metalium_dsv4_hc_post_gated(site.root, site.inner.rows, site.inner.first, site.inner.factor, site.outer);
        return true;
    }
};

// A scale folded into the activation of a window of whole columns of it: the low-rank half of a merged HC projection,
// whose other window (the stream weights) HcPostGateLowering folds. The scale is dropped once every reader is covered.
//   UNARY(VIEW(SCALE(a, rows)))
//
// The view is private; the scale's other readers are views that HcPostGateLowering takes, so the scale runs nowhere.
class HcScaleActLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        HcScaledRows lo;
        ttnn::operations::unary::EltwiseUnaryWithParam act{ttnn::operations::unary::UnaryOpType::SILU};
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
    };

    std::string_view name() const override { return "hc_scale_activation"; }

    static std::optional<Site> match(ggml_tensor * u, const FusionFacts & facts) {
        std::optional<ttnn::operations::unary::EltwiseUnaryWithParam> act = ggml_unary_to_tt_activation(u);
        if (!act || facts.admission == nullptr ||
            ggml_metalium_hc_gate_fold_refusal(g_hc_gate_fold_switch, *facts.admission) != nullptr) {
            return std::nullopt;
        }
        std::optional<HcScaledRows> lo = hc_scaled_rows(u->src[0]);
        if (!lo || lo->window == nullptr || !facts.is_private(lo->window) || (lo->scale->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(lo->scale);
        if (readers == nullptr || (int) readers->size() != facts.readers(lo->scale)) {
            return std::nullopt;
        }
        for (ggml_tensor * reader : *readers) {
            if (reader == lo->window) {
                continue;
            }
            // the stream weights' window, folded by HcPostGateLowering: VIEW -> SIGMOID -> SCALE -> DSV4_HC_POST
            const std::vector<ggml_tensor *> * sig = facts.readers_of(reader);
            const std::vector<ggml_tensor *> * outer = sig != nullptr && sig->size() == 1 ? facts.readers_of((*sig)[0]) : nullptr;
            const std::vector<ggml_tensor *> * post = outer != nullptr && outer->size() == 1 ? facts.readers_of((*outer)[0]) : nullptr;
            if (post == nullptr || post->size() != 1) {
                return std::nullopt;
            }
            const std::optional<HcPostGateLowering::Site> gate = HcPostGateLowering::match((*post)[0], facts);
            if (!gate || gate->inner.window != reader) {
                return std::nullopt;
            }
        }
        Site site;
        site.root = u;
        site.lo = *lo;
        site.act = *act;
        site.kill_requests = {lo->window};
        site.internal_kill_requests = {lo->scale};
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill_requests;
        candidate.internal_kill_requests = site->internal_kill_requests;
        candidate.root_reads = {site->lo.rows};
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_gate_fold);
        sites.bind<Site>(node, std::move(*site));
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        GGML_UNUSED(ctx);
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        const Site & site = *found;
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        const std::shared_ptr<ttnn::Tensor> rows = realize_ggml_view(site.lo.rows);
        const ttnn::Shape & shape = rows->logical_shape();
        const uint32_t count = (uint32_t) site.root->ne[0];
        ttnn::Tensor lo = site.lo.first == 0 && shape[-1] == count ? *rows
            : ttnn::slice(*rows, ttsl::SmallVector<uint32_t>{0, 0, 0, site.lo.first},
                          ttsl::SmallVector<uint32_t>{shape[0], shape[1], shape[2], site.lo.first + count},
                          ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
        const std::array<ttnn::operations::unary::EltwiseUnaryWithParam, 1> post{site.act};
        ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(
            ttnn::multiply(lo, site.lo.factor, std::nullopt, meta->memory_config, std::nullopt,
                           ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>(post)), site.root));
        return true;
    }
};

// A one-token gated identity-comb DSV4_HC_POST (HcPostGateLowering's form) whose result the next module normalizes per
// stream and weights, as one program (ggml_metalium_hc_post_norm): the post, the RMS norm and the [n_embd, hc] weight
// multiply, the MUL a root write. The RMS_NORM is private to the MUL; the post keeps its other readers (the next post).
//   MUL(RMS_NORM(DSV4_HC_POST(x, residual, SCALE(b, SIGMOID(SCALE(a, rows))))), gamma [n_embd, hc])
// Registered ahead of HcPostGateLowering, which takes the post alone.
class HcPostNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        HcPostGateLowering::Site gate;
        ggml_tensor * norm = nullptr;
        ggml_tensor * mul = nullptr;
        const ggml_tensor * gamma = nullptr;
    };

    std::string_view name() const override { return "hc_post_norm"; }

    static std::optional<Site> match(ggml_tensor * post, const FusionFacts & facts) {
        if (post->op != GGML_OP_DSV4_HC_POST || post->ne[2] != 1 || post->ne[3] != 1 || post->type != GGML_TYPE_F32 ||
            facts.admission == nullptr || ggml_metalium_hc_post_norm_path_refusal(*facts.admission) != nullptr) {
            return std::nullopt;
        }
        std::optional<HcPostGateLowering::Site> gate = HcPostGateLowering::match(post, facts);
        if (!gate) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(post);
        if (readers == nullptr) {
            return std::nullopt;
        }
        ggml_tensor * norm = nullptr;
        for (ggml_tensor * reader : *readers) {
            if (reader->op != GGML_OP_RMS_NORM || reader->src[0] != post) {
                continue;
            }
            if (norm != nullptr) {
                return std::nullopt;
            }
            norm = reader;
        }
        if (norm == nullptr || !facts.is_private(norm) || !ggml_are_same_shape(norm, post) || norm->type != GGML_TYPE_F32) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * norm_readers = facts.readers_of(norm);
        if (norm_readers == nullptr || norm_readers->size() != 1) {
            return std::nullopt;
        }
        ggml_tensor * mul = norm_readers->front();
        if (mul->op != GGML_OP_MUL || !ggml_are_same_shape(mul, post) || mul->type != GGML_TYPE_F32) {
            return std::nullopt;
        }
        const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[1] == norm ? mul->src[0] : nullptr;
        if (gamma == nullptr || gamma->op != GGML_OP_NONE || gamma->type != GGML_TYPE_F32 || gamma->ne[0] != post->ne[0] ||
            gamma->ne[1] != post->ne[1] || gamma->ne[2] != 1 || gamma->ne[3] != 1 || !ggml_is_contiguous(gamma)) {
            return std::nullopt;
        }
        Site site;
        site.gate = std::move(*gate);
        site.norm = norm;
        site.mul = mul;
        site.gamma = gamma;
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->gate.kill_requests;
        candidate.kill_requests.push_back(site->norm);
        candidate.root_writes = {site->mul};
        candidate.root_reads = {site->gate.inner.rows};
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_gate_fold);
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_post_norm);
        sites.bind<Site>(node, std::move(*site));
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        const Site & site = *found;
        ggml_metalium_hc_post_norm(ctx, site.gate.root, site.gate.inner.rows, site.gate.inner.first, site.gate.inner.factor,
                                   site.gate.outer, site.norm, site.mul, site.gamma);
        return true;
    }
};

// GGML_METALIUM_GDN_AB_MERGE, tri-state: the gdn_ab_merge path (the fused GDN layer's alpha / b projections).
static const ggml_metalium_arch_switch g_gdn_ab_merge_switch = ggml_metalium_env_switch("GGML_METALIUM_GDN_AB_MERGE");

// GGML_METALIUM_SIBLING_MATMUL_MERGE, tri-state: the sibling_matmul_merge path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_sibling_matmul_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SIBLING_MATMUL_MERGE");

// Two MUL_MATs of one activation of at most one tile row, one of them no wider than a tile, as one matmul over their
// weights' merged store (ggml_metalium_sibling_matmul): a hyper-connection module's down and inject projections of its
// flat norm. Apart, the narrow program reads the whole activation for one output tile, and each realizes the activation's
// reshape again.
//   MUL_MAT(w_wide, x), MUL_MAT(w_narrow, x)
//
// Rooted at the first of the two in the graph, the other a root write. Registered after every other fusion: a MUL_MAT
// another fusion claims keeps its place, and an activation read by more than two MUL_MATs keeps all of them.
class SiblingMatmulLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * wide = nullptr;
        ggml_tensor * narrow = nullptr;
        bool stream_block = false;   // the activation flattens S rows and stream_block_matmul is planned
    };

    std::string_view name() const override { return "sibling_matmul_merge"; }

    static std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_MUL_MAT || node->src[1] == nullptr || facts.admission == nullptr ||
            ggml_metalium_sibling_matmul_refusal(g_sibling_matmul_switch, *facts.admission) != nullptr) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(node->src[1]);
        if (readers == nullptr) {
            return std::nullopt;
        }
        // exactly one other MUL_MAT of the activation
        ggml_tensor * other = nullptr;
        for (ggml_tensor * reader : *readers) {
            if (reader == node || reader->op != GGML_OP_MUL_MAT) {
                continue;
            }
            if (other != nullptr) {
                return std::nullopt;
            }
            other = reader;
        }
        // a weight held as its GGUF records has no upload to merge: both run as the native MUL_MAT
        if (other == nullptr || other->src[0] == nullptr || node->src[0] == nullptr ||
            ggml_metalium_holds_gguf(node->src[0]) || ggml_metalium_holds_gguf(other->src[0])) {
            return std::nullopt;
        }
        const bool node_wide = node->src[0]->ne[1] >= other->src[0]->ne[1];
        const Site site{ node_wide ? node : other, node_wide ? other : node };
        if (ggml_metalium_sibling_matmul_shape_refusal(site.wide, site.narrow) != nullptr) {
            return std::nullopt;
        }
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.root_writes = { site->wide == node ? site->narrow : site->wide };
        candidate.root_reads = { node->src[1] };
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::sibling_matmul_merge);
        site->stream_block = stream_block_planned(*site, facts);
        if (site->stream_block) {
            facts.admission->mark_taken(ggml_metalium_arch_path::stream_block_matmul);
        }
        sites.bind<Site>(node, *site);
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        if (found->stream_block) {
            ggml_metalium_stream_block_matmul(ctx, found->wide, found->narrow);
        } else {
            ggml_metalium_sibling_matmul(ctx, found->wide, found->narrow);
        }
        return true;
    }

    // Whether the pair also runs as one stream-block matmul (its activation flattens S rows): planned with the merge.
    static bool stream_block_planned(const Site & site, const FusionFacts & facts);
};

// GGML_METALIUM_PREFILL_SIBLING_MATMUL, tri-state: the prefill_sibling_matmul path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_prefill_sibling_matmul_switch =
    ggml_metalium_env_switch("GGML_METALIUM_PREFILL_SIBLING_MATMUL");

// SiblingMatmulLowering's pair at two or more tile rows of activation (a prefill): one matmul over the same merged store
// (ggml_metalium_prefill_sibling_matmul). Apart, the narrow program reads the whole activation for one tile column.
//   MUL_MAT(w_wide, x), MUL_MAT(w_narrow, x)
//
// Rooted at the first of the two in the graph, the other a root write; an activation read by more than two MUL_MATs keeps
// all of them.
class PrefillSiblingMatmulLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * wide = nullptr;
        ggml_tensor * narrow = nullptr;
    };

    std::string_view name() const override { return "prefill_sibling_matmul"; }

    static std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_MUL_MAT || node->src[1] == nullptr || node->src[0] == nullptr || facts.admission == nullptr ||
            ggml_metalium_prefill_sibling_matmul_refusal(g_prefill_sibling_matmul_switch, *facts.admission) != nullptr) {
            return std::nullopt;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(node->src[1]);
        if (readers == nullptr) {
            return std::nullopt;
        }
        ggml_tensor * other = nullptr;
        for (ggml_tensor * reader : *readers) {
            if (reader == node || reader->op != GGML_OP_MUL_MAT) {
                continue;
            }
            if (other != nullptr) {
                return std::nullopt;
            }
            other = reader;
        }
        if (other == nullptr || other->src[0] == nullptr || ggml_metalium_holds_gguf(node->src[0]) ||
            ggml_metalium_holds_gguf(other->src[0])) {
            return std::nullopt;
        }
        const bool node_wide = node->src[0]->ne[1] >= other->src[0]->ne[1];
        const Site site{ node_wide ? node : other, node_wide ? other : node };
        if (ggml_metalium_prefill_sibling_matmul_shape_refusal(site.wide, site.narrow) != nullptr) {
            return std::nullopt;
        }
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.root_writes = { site->wide == node ? site->narrow : site->wide };
        candidate.root_reads = { node->src[1] };
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::prefill_sibling_matmul);
        sites.bind<Site>(node, *site);
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        ggml_metalium_prefill_sibling_matmul(ctx, found->wide, found->narrow);
        return true;
    }
};

// GGML_METALIUM_HC_STREAM_NORM_WEIGHT, tri-state: the hc_stream_norm_weight path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_hc_stream_norm_weight_switch =
    ggml_metalium_env_switch("GGML_METALIUM_HC_STREAM_NORM_WEIGHT");

// An RMS norm of hyper-connection streams [n_embd, hc, T] (T a tile multiple: the hc_rows_held form) times their per-stream
// weight [n_embd, hc], as one program over the held token rows (ggml_metalium_hc_stream_norm_weight); the norm is read by
// the MUL alone.
//   MUL(RMS_NORM(x), w)   (either order)
class HcStreamNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root   = nullptr;
        ggml_tensor * norm   = nullptr;
        ggml_tensor * x      = nullptr;
        ggml_tensor * weight = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "hc_stream_norm_weight"; }

    static bool shape(const Site & site) {
        const ggml_tensor * norm = site.norm;
        const ggml_tensor * w = site.weight;
        if (site.root == nullptr || norm == nullptr || site.x == nullptr || w == nullptr || norm->ne[3] != 1 ||
            !ggml_metalium_hc_streams_shape(norm->ne[2], norm->ne[1], norm->ne[0]) || !ggml_are_same_shape(site.root, norm)) {
            return false;
        }
        return w->ne[0] == norm->ne[0] && w->ne[1] == norm->ne[1] && w->ne[2] == 1 && w->ne[3] == 1 &&
            (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16);
    }

    static std::optional<Site> match(ggml_tensor * mul, const FusionFacts & facts) {
        if (mul->op != GGML_OP_MUL || facts.admission == nullptr ||
            ggml_metalium_hc_stream_norm_weight_refusal(g_hc_stream_norm_weight_switch, *facts.admission) != nullptr) {
            return std::nullopt;
        }
        static const Pat pattern = [] {
            Pat norm = op(GGML_OP_RMS_NORM)
                .bind(&Site::norm)
                .kill()
                .of(any().bind(&Site::x));
            return any_order(GGML_OP_MUL)
                .bind(&Site::root)
                .guard(&HcStreamNormLowering::shape)
                .of(norm, any().bind(&Site::weight));
        }();
        auto r = match_site<Site>(pattern, mul);
        if (!r) {
            return std::nullopt;
        }
        Site site = std::move(r->site);
        site.kill_requests = std::move(r->kill_requests);
        return site;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        auto site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill_requests;
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        auto site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_stream_norm_weight);
        sites.bind<Site>(site->root, std::move(*site));
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        ggml_metalium_hc_stream_norm_weight(ctx, found->root, found->norm, found->weight);
        return true;
    }
};

// GGML_METALIUM_HC_UP_MIX, tri-state: the hc_up_mix path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_hc_up_mix_switch = ggml_metalium_env_switch("GGML_METALIUM_HC_UP_MIX");

// A gated DSV4_HC_PRE of hyper-connection streams [n_embd, hc, T] (T a tile multiple: the hc_rows_held form) whose gate is
// a weight leaf's MUL_MAT (a module's up projection), with the gate in the mix's program (ggml_metalium_hc_up_mix): the
// gate [hc x n_embd, T] is never written. The MUL_MAT and the reshapes between it and the root are private and inert.
//   DSV4_HC_PRE(x, RESHAPE*(MUL_MAT(w, lo)))
class HcUpMixLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "hc_up_mix"; }

    static ggml_tensor * match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(node, 1) == 0 || facts.admission == nullptr ||
            ggml_metalium_hc_up_mix_refusal(g_hc_up_mix_switch, *facts.admission) != nullptr) {
            return nullptr;
        }
        const ggml_tensor * x = node->src[0];
        if (x->ne[3] != 1 || !ggml_metalium_hc_streams_shape(x->ne[2], x->ne[1], x->ne[0])) {
            return nullptr;
        }
        ggml_tensor * t = node->src[1];
        while (t != nullptr && t->op == GGML_OP_RESHAPE && facts.is_private(t)) {
            t = t->src[0];
        }
        if (t == nullptr || t->op != GGML_OP_MUL_MAT || !facts.is_private(t) || ggml_nelements(t) != ggml_nelements(x)) {
            return nullptr;
        }
        const ggml_tensor * w = t->src[0];
        const ggml_tensor * lo = t->src[1];
        if (ggml_metalium_matmul_weight_leaf(w) == nullptr || ggml_metalium_holds_gguf(w) || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->ne[1] != x->ne[0] * x->ne[1] || lo->ne[1] != x->ne[2] || lo->ne[2] != 1 || lo->ne[3] != 1) {
            return nullptr;
        }
        return t;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        ggml_tensor * up = match(node, facts);
        if (up == nullptr) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        for (ggml_tensor * t = node->src[1]; t != up; t = t->src[0]) {
            candidate.kill_requests.push_back(t);
        }
        candidate.kill_requests.push_back(up);
        candidate.root_reads = { up->src[0], up->src[1] };
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        ggml_tensor * up = match(node, facts);
        if (up == nullptr) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_up_mix);
        sites.bind<Site>(node, up);
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        ggml_metalium_hc_up_mix(ctx, node, *found);
        return true;
    }

private:
    using Site = ggml_tensor *;
};

// GGML_METALIUM_STREAM_BLOCK_MATMUL, tri-state: the stream_block_matmul path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_stream_block_switch =
    ggml_metalium_env_switch("GGML_METALIUM_STREAM_BLOCK_MATMUL");

// GGML_METALIUM_STREAM_BLOCK_MAX_N (policy-matmul.hpp ggml_metalium_stream_block_width_refusal): 0 takes any width.
static const int64_t g_stream_block_max_n = ggml_metalium_env_int(
    "GGML_METALIUM_STREAM_BLOCK_MAX_N", ggml_metalium_stream_block_max_n_default, 0, INT64_MAX);

// the admission asked last: under a bind's collector it marks the path, so only for a pair that takes the stream block
bool SiblingMatmulLowering::stream_block_planned(const Site & site, const FusionFacts & facts) {
    return facts.admission != nullptr &&
        ggml_metalium_stream_block_width_refusal(site.wide, g_stream_block_max_n) == nullptr &&
        ggml_metalium_stream_block_groups(site.wide) != 0 &&
        ggml_metalium_stream_block_groups(site.narrow) == ggml_metalium_stream_block_groups(site.wide) &&
        ggml_metalium_stream_block_matmul_refusal(g_stream_block_switch, *facts.admission) == nullptr;
}

// A one-row MUL_MAT whose activation flattens S rows of K / S (a hyper-connection module's down projection of its
// [n_embd, hc] norm, ggml_metalium_stream_block_groups) as one matmul of the S rows over the weight's stream-block store
// and a fold of its diagonal blocks (ggml_metalium_stream_block_matmul): the flatten is never realized (a relayout program
// otherwise), and the matmul has S times the output columns over a K S times shorter, so S times the cores read the same
// weight bytes.
//   MUL_MAT(w, RESHAPE(rows [K / S, S]) [K, 1])
//
// Registered after SiblingMatmulLowering, which plans the same form for a pair of such MUL_MATs.
class StreamBlockMatmulLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "stream_block_matmul"; }

    static bool match(ggml_tensor * node, const FusionFacts & facts) {
        return node->op == GGML_OP_MUL_MAT && facts.admission != nullptr &&
            ggml_metalium_stream_block_matmul_refusal(g_stream_block_switch, *facts.admission) == nullptr &&
            ggml_metalium_stream_block_groups(node) != 0 && !ggml_metalium_holds_gguf(node->src[0]) &&
            ggml_metalium_stream_block_width_refusal(node, g_stream_block_max_n) == nullptr;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        if (!match(node, facts)) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.root_reads = { node->src[1], node->src[1]->src[0] };
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        if (!match(node, facts)) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::stream_block_matmul);
        sites.bind<Site>(node, true);
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        if (!sites.contains(node)) {
            return false;
        }
        ggml_metalium_stream_block_matmul(ctx, node, nullptr);
        return true;
    }

private:
    using Site = bool;
};

// GGML_METALIUM_HC_PRE_FLAT_GATE, tri-state: the hc_pre_flat_gate path (compute-policy.hpp).
static const ggml_metalium_arch_switch g_hc_pre_flat_gate_switch =
    ggml_metalium_env_switch("GGML_METALIUM_HC_PRE_FLAT_GATE");

// A gated one-token DSV4_HC_PRE whose gate is the reshape of one row of hc x n_embd (a hyper-connection module's up
// projection, ggml_metalium_hc_pre_flat_gate_source), run without the reshape: the row's tile pages are the hc streams
// stacked as tile rows, so one small matmul picks stream s into row s (no relayout program), and the mean over the
// streams is a second small matmul in place of the padded reduction (ggml_metalium_hc_pre_flat_gate).
//   DSV4_HC_PRE(xs [n_embd, hc, 1], RESHAPE(row [hc x n_embd, 1]))
//
// The gate reshape is private to the root and never realized.
class HcPreFlatGateLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "hc_pre_flat_gate"; }

    static const ggml_tensor * match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_DSV4_HC_PRE || facts.admission == nullptr ||
            ggml_metalium_hc_pre_flat_gate_refusal(g_hc_pre_flat_gate_switch, *facts.admission) != nullptr) {
            return nullptr;
        }
        const ggml_tensor * row = ggml_metalium_hc_pre_flat_gate_source(node);
        if (row == nullptr) {
            return nullptr;
        }
        for (const ggml_tensor * t = node->src[1]; t != row; t = t->src[0]) {
            if (!facts.is_private(t)) {
                return nullptr;
            }
        }
        return row;
    }

    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites &) const override {
        const ggml_tensor * row = match(node, facts);
        if (row == nullptr) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        for (ggml_tensor * t = node->src[1]; t != row; t = t->src[0]) {
            candidate.kill_requests.push_back(t);
        }
        candidate.root_reads = {const_cast<ggml_tensor *>(row)};
        return candidate;
    }

    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        const ggml_tensor * row = match(node, facts);
        if (row == nullptr) {
            return false;
        }
        facts.admission->mark_taken(ggml_metalium_arch_path::hc_pre_flat_gate);
        sites.bind<Site>(node, row);
        return true;
    }

    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        ggml_metalium_hc_pre_flat_gate(ctx, node, *found);
        return true;
    }

private:
    using Site = const ggml_tensor *;
};

// The decode_gated_ffn_l1 path (compute-policy.hpp), tri-state: unset takes the device's verdict, 1 runs it, 0 keeps
// the four nodes.
static const ggml_metalium_arch_switch g_gated_ffn_l1_switch =
    ggml_metalium_env_switch("GGML_METALIUM_GATED_FFN_L1");

// A gated FFN of one tile row as one lowering (ggml_metalium_gated_ffn): gate's and up's results, the GLU and its product
// stay in L1 between the DRAM-sharded programs.
//   MUL_MAT(down, GLU(MUL_MAT(gate, x), MUL_MAT(up, x)))
//
// The weights are 2-D leaves; the GLU and both projections are private.
class GatedFfnLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "gated_ffn_l1"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * down, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// A prefill GLU the prefill_glu_bf16 path keeps in BFLOAT16 as one lowering (ggml_metalium_prefill_glu): both projections
// from one read of x into BFLOAT16, the gate activation in the gate matmul's program, one multiply.
//   GLU(MUL_MAT(gate, x), MUL_MAT(up, x))
//
// The weights are 2-D leaves; both projections are private.
class PrefillGluLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "prefill_glu"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * glu, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// The SSM_SCAN of one sequence over a resident one-row store as one fused program (ssm_scan_fused.hpp), with the store's
// write-back folded in (mamba-base.cpp build_mamba2_layer at one sequence and one snapshot):
//
//   root = SSM_SCAN(RESHAPE(RESHAPE(store)), x, dt, A, B, C, ids)      the state, read from the store
//   sink = CPY(VIEW(root, state rows), VIEW(store, row))              the new state written back
//
// Planned where the switches run the fused lowering and ggml_metalium_plan_ssm_scan_fused takes the node in the store
// form: the one-token step, or the token loop where GGML_METALIUM_SSM_SCAN_FUSED_LOOP runs it. The program updates the
// store's row fold in place and the root holds y alone, so the CPY is inert (a sink kill). The state operand has no
// other reader and the result two, the y view and the state view only the CPY reads; any other shape leaves the node
// to the SSM_SCAN lowering.
class SsmScanFusedLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * store = nullptr;       // the store's root
        ggml_tensor * write_back = nullptr;  // the CPY of the new state
        uint32_t row = 0;                    // the store row it writes
        ggml_metalium_ssm_scan_fused_schedule schedule = ggml_metalium_ssm_scan_fused_schedule::step;
    };

    explicit SsmScanFusedLowering(MetaliumSsmScanFusedFacts facts) : facts_(std::move(facts)) {}
    std::string_view name() const override { return "ssm_scan_fused"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
private:
    MetaliumSsmScanFusedFacts facts_;
};

// The fused SSM_SCAN step with Mamba-2's D skip and output gate (the gate form of ssm_scan_fused.hpp,
// mamba-base.cpp build_mamba2_layer):
//
//   root = GLU(SWIGLU, [CONT(]z[)], ADD(VIEW(scan, y rows), MUL(x, D)))   x = the scan's x operand
//   scan = the SsmScanFusedLowering site (store form, one token), its write-back a sink
//
// Planned where GGML_METALIUM_SSM_SCAN_GATE and the device's ssm_scan_gate verdict run it. The program writes y = (y +
// D x) SiLU(z) in the store form's y rows (row-held), so the y view, the ADD, the MUL, the CONT and the scan are inert.
class SsmScanGateLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        SsmScanFusedLowering::Site scan;
        const ggml_tensor * z = nullptr;
        const ggml_tensor * d = nullptr;
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
        std::vector<ggml_tensor *> sink_kill_requests;
        std::vector<ggml_tensor *> root_reads;
    };

    explicit SsmScanGateLowering(MetaliumSsmScanFusedFacts facts) : facts_(facts), scan_(std::move(facts)) {}
    std::string_view name() const override { return "ssm_scan_gate"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;

    MetaliumSsmScanFusedFacts facts_;
    SsmScanFusedLowering scan_;
};

// The one-token GATED_DELTA_NET step of one sequence over a resident one-row store as one fused program
// (gdn_step_fused.hpp), with its q / k head normalization, the store's gather and the write-back folded in (qwen35.cpp
// build_layer_attn_linear and delta-net-base.cpp build_recurrent_attn at one token):
//
//   root = GATED_DELTA_NET(NORM(q), NORM(k), v, g, beta, RESHAPE(GATHER))
//   NORM = L2_NORM, or SCALE(RMS_NORM) as llama's build_gdn_l2_norm writes it (metalium_gdn_qk_norm)
//   GATHER = GET_ROWS(RESHAPE(store), ids), or the view of it build_rs writes (metalium_gdn_rs_gather)
//   sink = CPY(VIEW(root, state rows), VIEW(store, row))
//
// Planned where the switches run the fused step and ggml_metalium_plan_gdn_step_fused takes the node. The program reads
// and writes the store's row fold in place and the root holds the output rows alone, so the norms, the gather and its
// reshape are inert (each read by the next alone) and the CPY is a sink kill. A store of several rows or not held here
// as its FLOAT32 row fold, another reader of a norm, the gather or the result, or a result view other than the output
// rows and the state the CPY writes back: the node keeps the composed step.
class GdnStepFusedLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_gdn_qk_norm q;
        ggml_metalium_gdn_qk_norm k;
        std::vector<ggml_tensor *> norms;    // the nodes of both normalizations
        ggml_tensor * gather = nullptr;      // GET_ROWS of the store's rows
        std::vector<ggml_tensor *> gather_kills, gather_internal, gather_sinks;  // metalium_gdn_rs_gather
        ggml_tensor * state = nullptr;       // its reshape, the root's state operand
        ggml_tensor * store = nullptr;       // the store's root
        ggml_tensor * write_back = nullptr;  // the CPY of the new state
        uint32_t row = 0;                    // the store row it reads and writes
    };

    explicit GdnStepFusedLowering(MetaliumGdnStepFusedFacts facts) : facts_(std::move(facts)) {}
    std::string_view name() const override { return "gdn_step_fused"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;

    MetaliumGdnStepFusedFacts facts_;
};

// The one-token GDN layer between its projections as one fused program (gdn_step_fused.hpp, the layer form): the fused
// step (GdnStepFusedLowering) together with the conv window, the gates and the output gate around it (qwen35.cpp
// build_layer_attn_linear with delta-net-base.cpp build_conv_state and build_recurrent_attn, and build_norm_gated):
//
//   root = MUL(MUL(RMS_NORM(VIEW(gdn, output rows)), w), gate(z)),  gate SILU or SIGMOID
//   gdn  = GATED_DELTA_NET(NORM(VIEW(mix, q)), NORM(VIEW(mix, k)), VIEW(mix, v), g, beta, the state store's gather)
//   NORM = L2_NORM, or SCALE(RMS_NORM) as llama's build_gdn_l2_norm writes it (metalium_gdn_qk_norm)
//   mix  = SILU(SSM_CONV(conv_input, kernel)),  conv_input = CONCAT(RESHAPE(the conv store's gather), TRANSPOSE(x), 0)
//   each store's gather GET_ROWS, or the view of it build_rs writes (metalium_gdn_rs_gather)
//   g    = RESHAPE(MUL(SOFTPLUS(ADD(alpha, dt_bias)), A)),  beta = SIGMOID(b)
//   sinks: CPY(VIEW(conv_input, the last taps), VIEW(conv store, row)) and the fused step's state write-back, each
//          also as the CPY of a CONT of the view read by the CPY alone
//
// Planned where the switches run the fused layer and ggml_metalium_plan_gdn_layer_fused takes the GATED_DELTA_NET node,
// with both stores one-row stores held here as their FLOAT32 row folds. The program reads x, the kernel, alpha, b,
// dt_bias, A, z and w where they live and updates both stores in place, so every node between them and the root is
// inert and both write-backs are sink kills; the root holds the gated output. Any other shape, a second reader of a
// node inside (an output among them), or a store not held so: the layer is left to the fused step or the composed ops.
//
// The snapshot form (n_rs_seq > 0, the speculative verify's rollback): the stores hold K rows a cell, read at the row the
// index names. After token t the state goes to snapshot row T - 1 - t and the conv window to a kept row that the
// SET_ROWS's index maps to a slot once the tokens have run; GGML_METALIUM_GDN_SNAPSHOT_ROWS writes both in the program,
// GGML_METALIUM_GDN_SLOT_COPIES takes the windows as K per-slot CPYs (qwen4exp's build_conv_state_at).
class GdnLayerFusedLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * gdn = nullptr;
        ggml_tensor * x = nullptr;            // the token's q | k | v channels, [C, 1, 1]
        ggml_tensor * conv_kernel = nullptr;  // [taps, C]
        ggml_tensor * alpha = nullptr;        // [H_v]
        ggml_tensor * dt_bias = nullptr;
        ggml_tensor * neg_exp_a = nullptr;
        ggml_tensor * b = nullptr;
        ggml_tensor * z = nullptr;            // [S, H_v]
        ggml_tensor * norm_weight = nullptr;  // [S]
        ggml_tensor * conv_store = nullptr;   // the stores' roots
        ggml_tensor * state_store = nullptr;
        uint32_t conv_row = 0;
        uint32_t state_row = 0;
        float norm_eps = 0.0f;
        ggml_unary_op gate = GGML_UNARY_OP_SILU;
        ggml_metalium_gdn_qk_norm q;
        ggml_metalium_gdn_qk_norm k;
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
        std::vector<ggml_tensor *> sink_kill_requests;
        // the snapshot form: the stores' gathers, the conv windows' SET_ROWS and the state snapshots' rows
        bool snapshots = false;
        ggml_tensor * conv_gather = nullptr;
        ggml_tensor * state_gather = nullptr;
        ggml_tensor * conv_windows = nullptr;
        uint32_t windows = 1;                                   // the windows kept: min(T + 1, K) in the snapshot form
        std::vector<std::pair<uint32_t, uint32_t>> slot_rows;   // the slot-copies form: (window, conv store row) per CPY
        ggml_metalium_rs_row_plan state_rows;
        std::vector<ggml_tensor *> root_reads;
        bool loop = false;   // the tokens run as one program (compute-policy.hpp, ggml_metalium_gdn_layer_loop_refusal)
        // gdn_ab_merge: alpha and b as the MUL_MATs of one activation, run by the root as one matmul over their merged store
        ggml_tensor * ab_activation = nullptr;
        ggml_tensor * alpha_weight = nullptr;
        ggml_tensor * b_weight = nullptr;
    };

    explicit GdnLayerFusedLowering(MetaliumGdnStepFusedFacts facts) : facts_(std::move(facts)) {}
    std::string_view name() const override { return "gdn_layer_fused"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const;

    MetaliumGdnStepFusedFacts facts_;
};

// The multi-token conv window of a recurrent layer, token-major (ggml_metalium_ssm_conv_rows):
//   root  = SILU(conv),  conv = SSM_CONV(conv_input, kernel),  conv_input = CONCAT(history, TRANSPOSE(x), 0)
//   sink  = CPY(VIEW(conv_input, its last taps - 1 columns), the store's row)
// x [C, T, B] contiguous F32, T >= taps - 1 >= 1, conv_input read by the conv and the write-back view alone. The root
// computes the conv from x's rows and the history, carries the SiLU and runs the write-back CPY itself; the conv, the
// transpose, the concat and the view are inert. Planned where the gdn_prefill_rows path runs.
class SsmConvRowsLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_ssm_conv_rows_operands op{};
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
        std::vector<ggml_tensor *> sink_kill_requests;
    };

    explicit SsmConvRowsLowering(bool switched_on) : switched_on_(switched_on) {}
    std::string_view name() const override { return "ssm_conv_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;

    bool switched_on_;
};

// The one-token conv window of a recurrent layer as one program (ggml_metalium_ssm_conv_step; mamba-base.cpp's
// build_mamba2_layer, bailingmoe3.cpp's causal conv):
//   root  = SILU([ADD(][RESHAPE(]conv[)][, bias)]),  conv = SSM_CONV(conv_input, kernel)
//   conv_input = CONCAT(history, TRANSPOSE(x), 0),  history a view of the gather of a one-row store (build_rs) at its
//                element `segment` of the row, whose views are read by nothing outside
//   sink  = CPY([CONT(]VIEW(conv_input, its last taps - 1 columns)[)], the store row's segment `segment`)
// at one token of one sequence, the store held here as its FLOAT32 row fold. The program reads the history from the fold
// and writes the rolled window back in place, so the conv, the add, the reshape, the concat, the transpose and the
// write-back are inert; the history's views and the gather are inert where nothing else reads them.
class SsmConvStepLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_ssm_conv_step_operands op{};
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
        std::vector<ggml_tensor *> sink_kill_requests;
        std::vector<ggml_tensor *> root_reads;
        std::vector<ggml_tensor *> shared_kill_chain;   // the gather's chain other windows read too
    };

    explicit SsmConvStepLowering(MetaliumSsmScanFusedFacts facts) : facts_(std::move(facts)) {}
    std::string_view name() const override { return "ssm_conv_step"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;   // also AttnInputsLowering's
private:
    MetaliumSsmScanFusedFacts facts_;
};

// A multi-token GATED_DELTA_NET on the chunk kernel's token-major inputs (ggml_metalium_gdn_chunk_rows):
//   root = GATED_DELTA_NET(NORM(VIEW(mix, q)), NORM(VIEW(mix, k)), VIEW(mix, v), RESHAPE(gate), SIGMOID(RESHAPE(b)), state)
//   NORM = SCALE(RMS_NORM(x, eps / S), 1 / sqrt(S)), eps the kernel's 1e-6 (its in-kernel q / k norm)
// mix [C, T, B] F32 (C = 2 S H_k + S H_v), S the kernel's head width, T a multiple of its 32-token chunk, the per-head
// gate, one snapshot and B H_v cores at most (one call group). The norms, the views and the gate and beta reshapes and
// sigmoid are inert; mix, the gate and b are read where they live. Planned where the gdn_prefill_rows path runs.
// Where the gdn_heads_norm path runs too, the core's output read by its gated norm alone (one sequence) stays head-major:
//   root = MUL_MAT(w, RESHAPE(MUL(NORM_W(VIEW(gdn, output rows)), SILU(RESHAPE(z)))))   NORM_W = RMS_NORM [x weight]
// and where the gdn_heads_sigmoid_gate path runs as well, the gate may be SIGMOID and z's head view an offset-0 contiguous
// VIEW of z (the same elements as the RESHAPE).
// a second root at the out-proj MUL_MAT (ggml_metalium_gdn_heads_norm); the view, the norm, the gate and the reshapes
// are inert.
class GdnChunkRowsLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_gdn_chunk_rows_operands op{};
        ggml_metalium_gdn_heads_norm_operands heads{};   // a gated-norm root's operands (root a MUL_MAT)
        std::vector<ggml_tensor *> kill_requests;
    };

    GdnChunkRowsLowering(bool switched_on, uint32_t head_cores, bool heads_norm_on, bool heads_gate_forms_on)
        : switched_on_(switched_on), head_cores_(head_cores), heads_norm_on_(heads_norm_on),
          heads_gate_forms_on_(heads_gate_forms_on) {}
    std::string_view name() const override { return "gdn_chunk_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
    std::optional<Site> match_core(ggml_tensor * node, const FusionFacts & facts) const;
    std::optional<Site> match_heads_norm(ggml_tensor * gdn, const FusionFacts & facts) const;

    bool switched_on_;
    uint32_t head_cores_;
    bool heads_norm_on_;
    bool heads_gate_forms_on_;
};

// GGML_METALIUM_ATTN_HEADS_JOIN, tri-state: unset takes the device's verdict of the attn_heads_join path, 1 runs it, 0 keeps
// the attention's token-major result and the head join's transpose back.
static const ggml_metalium_arch_switch g_attn_heads_join_switch =
    ggml_metalium_env_switch("GGML_METALIUM_ATTN_HEADS_JOIN");

// A prefill attention read through its head join (ggml_metalium_attn_heads_join):
//   root = MUL_MAT(w, J) | MUL(J, Y) | MUL(Y, J)   J = RESHAPE(FLASH_ATTN_EXT [Dv, n_head, T, 1] -> [Dv n_head, T])
// T a tile multiple above one tile row, Dv a tile multiple; the attention and J read by the next alone; Y of J's shape, or a
// private activation of such a node (its op rides the multiply). The attention and J are inert: the root runs the attention.
class AttnHeadsJoinLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_attn_heads_join_operands op{};
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "attn_heads_join"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
};

// GGML_METALIUM_MLA_HEADS_V, tri-state: unset takes the device's verdict of the mla_heads_v path, 1 runs it, 0 keeps the
// MLA attention's token-major result, the transposes around its v_b absorption and the CONT before wo.
static const ggml_metalium_arch_switch g_mla_heads_v_switch = ggml_metalium_env_switch("GGML_METALIUM_MLA_HEADS_V");
// GGML_METALIUM_MLA_DECODE_HEADS_V, tri-state: unset takes the device's verdict of the mla_decode_heads_v path, 1 runs the
// one-token form, 0 keeps the CONT's transpose and wo's head join.
static const ggml_metalium_arch_switch g_mla_decode_heads_v_switch = ggml_metalium_env_switch("GGML_METALIUM_MLA_DECODE_HEADS_V");

// An MLA prefill attention read through its v_b absorption and head join into wo (ggml_metalium_mla_heads_v):
//   root = MUL_MAT(wo, R)  R = RESHAPE(C)  C = CONT(P2)  P2 = PERMUTE(V, 0, 2, 1, 3)  V = MUL_MAT(wv_b, P1)
//   P1 = PERMUTE(A, 0, 2, 1, 3)  A = FLASH_ATTN_EXT [Dv, H, T, 1]
// T a tile multiple above one tile row (mla_heads_v), or one token (mla_decode_heads_v: the attention as its own node, the
// join a view, q untouched); Dv and V's head width tile multiples, each intermediate read by the next alone. The
// intermediates are inert: the root runs the attention, the absorption, the join and itself.
class MlaHeadsVLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_metalium_mla_heads_v_operands op{};
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "mla_heads_v"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = std::move(site->kill_requests);
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        facts.admission->mark_taken(site->op.attention->ne[2] == 1 ? ggml_metalium_arch_path::mla_decode_heads_v
                                                                   : ggml_metalium_arch_path::mla_heads_v);
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * found = sites.find<Site>(node);
        if (found == nullptr) {
            return false;
        }
        ggml_metalium_mla_heads_v(ctx, found->op);
        return true;
    }
private:
    static bool head_permute(const ggml_tensor * t) {
        return t != nullptr && t->op == GGML_OP_PERMUTE && t->op_params[0] == 0 && t->op_params[1] == 2 && t->op_params[2] == 1 &&
            t->op_params[3] == 3;
    }
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const {
        static constexpr int64_t tile = 32;
        if (node->op != GGML_OP_MUL_MAT || facts.admission == nullptr) {
            return std::nullopt;
        }
        ggml_tensor * r = node->src[1];
        ggml_tensor * c = r != nullptr && r->op == GGML_OP_RESHAPE ? r->src[0] : nullptr;
        ggml_tensor * p2 = c != nullptr && c->op == GGML_OP_CONT ? c->src[0] : nullptr;
        ggml_tensor * v = head_permute(p2) ? p2->src[0] : nullptr;
        ggml_tensor * p1 = v != nullptr && v->op == GGML_OP_MUL_MAT ? v->src[1] : nullptr;
        ggml_tensor * a = head_permute(p1) ? p1->src[0] : nullptr;
        // the one-token form covers GLM-4.7-Flash's decode shape alone: 20 heads, Dv 512, v_b's head 256
        const bool one_token = a != nullptr && a->ne[2] == 1;
        if (a == nullptr || a->op != GGML_OP_FLASH_ATTN_EXT || a->ne[3] != 1 ||
            (one_token ? a->ne[1] != 20 || a->ne[0] != 512 || v->ne[0] != 256 : a->ne[2] <= tile || a->ne[2] % tile != 0) ||
            a->ne[0] % tile != 0 || a->ne[1] < 2 || v->ne[0] % tile != 0 || v->ne[1] != a->ne[2] || v->ne[2] != a->ne[1] ||
            v->ne[3] != 1 || r->ne[0] != v->ne[0] * v->ne[2] || r->ne[1] != a->ne[2] || ggml_nelements(r) != ggml_nelements(v)) {
            return std::nullopt;
        }
        for (const ggml_tensor * t : {r, c, p2, v, p1, a}) {
            if (!facts.is_private(t)) {
                return std::nullopt;
            }
        }
        const char * reason = nullptr;
        if (one_token ? !ggml_metalium_mla_decode_heads_v_admits(g_mla_decode_heads_v_switch, *facts.admission, &reason)
                      : !ggml_metalium_mla_heads_v_admits(g_mla_heads_v_switch, *facts.admission, &reason)) {
            return std::nullopt;
        }
        Site site;
        site.op.root = node;
        site.op.attention = a;
        site.op.attention_perm = p1;
        site.op.v = v;
        site.kill_requests = {r, c, p2, v, p1, a};
        if (one_token) {
            return site;
        }
        // the q side: PERMUTE([VIEW(]CONCAT(PERMUTE(MUL_MAT), ROPE, 0)[)]) read head-major
        ggml_tensor * q = a->src[0];
        ggml_tensor * qv = head_permute(q) ? q->src[0] : nullptr;
        ggml_tensor * qcat = qv != nullptr && qv->op == GGML_OP_VIEW && qv->view_offs == 0 && ggml_are_same_shape(qv, qv->src[0])
            ? qv->src[0] : qv;
        ggml_tensor * qa_perm = qcat != nullptr && qcat->op == GGML_OP_CONCAT && ggml_get_op_params_i32(qcat, 0) == 0 ? qcat->src[0] : nullptr;
        ggml_tensor * qa = head_permute(qa_perm) ? qa_perm->src[0] : nullptr;
        ggml_tensor * qpe = qcat != nullptr ? qcat->src[1] : nullptr;
        if (qa != nullptr && qa->op == GGML_OP_MUL_MAT && qpe != nullptr && qpe->op == GGML_OP_ROPE && qcat->ne[3] == 1 &&
            qa->ne[0] % tile == 0 && qpe->ne[0] % tile == 0 && qa->ne[1] == a->ne[2] && qa->ne[2] == qcat->ne[1] &&
            qpe->ne[1] == qcat->ne[1] && qpe->ne[2] == qcat->ne[2] && qpe->ne[3] == 1 && facts.is_private(q) &&
            facts.is_private(qcat) && facts.is_private(qa_perm) && (qv == qcat || facts.is_private(qv))) {
            site.op.q = q;
            site.op.q_absorbed = qa;
            site.op.q_pe = qpe;
            site.kill_requests.push_back(q);
            if (qv != qcat) {
                site.kill_requests.push_back(qv);
            }
            site.kill_requests.push_back(qcat);
            site.kill_requests.push_back(qa_perm);
        }
        return site;
    }
};

// GGML_METALIUM_ATTN_HEADS_ROPE, tri-state: unset takes the device's verdict of the attn_heads_rope path, 1 runs it, 0 keeps
// the token-major q norm and RoPE and the transpose to head-major for the attention.
static const ggml_metalium_arch_switch g_attn_heads_rope_switch =
    ggml_metalium_env_switch("GGML_METALIUM_ATTN_HEADS_ROPE");
ggml_metalium_arch_switch metalium_attn_heads_kv_switch() {
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_ATTN_HEADS_KV");
    return setting;
}

// A prefill attention's q head-major through its norm and RoPE (ggml_metalium_attn_heads_rope):
//   root = ROPE(X, pos)   X = MUL(RMS_NORM(H), w) | MUL(w, RMS_NORM(H)) | RMS_NORM(H) | H
// read by a PERMUTE(root, 0, 2, 1, 3) (build_attn_mha's q; attn_heads_rope) or written into a KV cache by a SET_ROWS
// whose head tensor it is (llama's cpy_k; attn_heads_kv); T a tile multiple above one tile row, D a tile multiple, one
// sequence, not in place; the norm and its MUL read by the next alone, w of [D]. The norm and MUL are inert: the root
// runs them head-major and holds its result head-major, which that PERMUTE, or the paired KV writer, reads as it is.
class AttnHeadsRopeLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_metalium_attn_heads_rope_operands op{};
        ggml_metalium_arch_path path = ggml_metalium_arch_path::attn_heads_rope;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "attn_heads_rope"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
};

// A K or V write into a Q8_0 / Q4_0 KV root of llama's attention rotation of its rows: the rotation runs inside the write
// (metalium_execute_kv_rotated_update) from the rotation's input, the MUL_MAT inert.
class KvRotatedWriteLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        const ggml_tensor * rotation = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "kv_rotated_write"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
};

// GGML_METALIUM_ROPE_KV, tri-state: unset takes the device's verdict of the rope_kv_write path, 1 writes a one-token K RoPE
// straight into the KV cache, 0 keeps the RoPE and the cache update apart.
static const ggml_metalium_arch_switch g_rope_kv_switch = ggml_metalium_env_switch("GGML_METALIUM_ROPE_KV");

// GGML_METALIUM_ROPE_NORM, tri-state: unset takes the device's verdict of the rope_norm path, 1 runs a one-token
// ROPE(MUL(RMS_NORM(x), w)) as one RoPE program, 0 keeps the norm program apart.
static const ggml_metalium_arch_switch g_rope_norm_switch = ggml_metalium_env_switch("GGML_METALIUM_ROPE_NORM");

// The norm and weight of a one-token ROPE(MUL(RMS_NORM(x), w)) whose MUL and RMS_NORM are read by the next alone, where the
// rope_norm path admits it, or the rope_decode_norm path does and its program takes the RoPE (ggml_metalium_rope_norm_source);
// false otherwise. rope_norm_on: whether the rope_norm path itself admits it.
static bool rope_norm_operands(const ggml_tensor * rope, const FusionFacts & facts, const ggml_tensor ** norm,
                               const ggml_tensor ** weight, bool * rope_norm_on = nullptr) {
    const ggml_tensor * n = nullptr;
    const ggml_tensor * w = nullptr;
    if (!ggml_metalium_rope_norm_source(rope, &n, &w) || !facts.is_private(rope->src[0]) || !facts.is_private(n)) {
        return false;
    }
    const char * reason = nullptr;
    const bool on = ggml_metalium_rope_norm_admits(g_rope_norm_switch, *facts.admission, &reason);
    if (!on && !(ggml_metalium_rope_decode_norm_on(*facts.admission) && ggml_metalium_rope_decode_norm_fits(rope))) {
        return false;
    }
    *norm = n;
    *weight = w;
    if (rope_norm_on != nullptr) {
        *rope_norm_on = on;
    }
    return true;
}

// A one-token K RoPE and its KV write as one program (ggml_metalium_rope_kv_write):
//   root = SET_ROWS(cache, RESHAPE | VIEW (ROPE(X, pos)), idx)   ROPE of [D, H, 1] (ggml_metalium_rope_kv_source)
// The ROPE and its aliases read by the next alone. The ROPE is inert: the root rotates and writes the cache rows. Where the
// rope_norm path takes X = MUL(RMS_NORM(x), w), the MUL and RMS_NORM are inert too and the program normalizes first.
class RopeKvWriteLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * rope = nullptr;
        const ggml_tensor * norm = nullptr;
        const ggml_tensor * weight = nullptr;
        bool rope_norm_on = false;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "rope_kv_write"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
};

// A one-token q or K norm and RoPE as one RoPE program (ggml_metalium_rope_norm):
//   root = ROPE(MUL(RMS_NORM(x), w), pos)   (ggml_metalium_rope_norm_source; the MUL in either order)
// The MUL and RMS_NORM read by the next alone are inert. A K RoPE that rope_kv_write takes is left to it.
class RopeNormLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        const ggml_tensor * norm = nullptr;
        const ggml_tensor * weight = nullptr;
        bool rope_norm_on = false;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "rope_norm"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
};

// A chain of CONCATs along one axis, each read only by the next (a depth mix's states built block by block:
//   concat(b_k, concat(b_k-1, ... concat(b_1, b_0)))) as one ttnn::concat over the chain's leaves in order. The inner
// CONCATs are inert. GGML_METALIUM_CONCAT_CHAIN=0 keeps one program chain per CONCAT.
class ConcatChainLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        std::vector<ggml_tensor *> leaves;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "concat_chain"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// The SITU expert activation over a fused gate_up product's halves (moe-situ.hpp) as one moe_situ program (moe_situ.hpp,
// moe_situ_run.cpp); every node between the halves' VIEWs and the root MUL is inert. GGML_METALIUM_MOE_SITU=0 keeps the
// per-op chain.
class MoeSituLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "moe_situ"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_moe_situ_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.root_reads.push_back(site->product);
        // GGML_METALIUM_MOE_SITU_SLAB (default on, =0 off): the gate_up product handed over as the sparse matmul writes it and
        // the activation handed on to the down in that form, so neither side reshapes its slots (moe_situ_run.cpp)
        static const bool slab = ggml_metalium_env_flag("GGML_METALIUM_MOE_SITU_SLAB", true);
        if (slab && ggml_metalium_moe_situ_slab_site(*site, [&](const ggml_tensor * t) { return facts.readers(t); },
                                                     [&](const ggml_tensor * t) -> ggml_tensor * {
                                                         const std::vector<ggml_tensor *> * readers = facts.readers_of(t);
                                                         return readers != nullptr && readers->size() == 1 ? readers->front() : nullptr;
                                                     })) {
            candidate.expert_slab_requests.push_back(site->product);
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_moe_situ_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_moe_situ_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_moe_situ_site * site = sites.find<ggml_metalium_moe_situ_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_moe_situ_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_moe_situ_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_MOE_SITU", true);
        if (!on) {
            return std::nullopt;
        }
        return ggml_metalium_moe_match_situ(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    }
};

// The per-head attention mask of a relative-position bias at one token (rel-bias-mask.hpp) as one rel_bias_mask program
// (rel_bias_mask.hpp, rel_bias_mask_run.cpp): the sinks' SUB, both permutes, the gather and the mask's ADD in one; every
// node from the SUB to kq_b is inert. GGML_METALIUM_REL_BIAS_MASK=0 keeps the per-op chain.
class RelBiasMaskLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "rel_bias_mask"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_rel_bias_mask_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        if (site->cast != nullptr) {
            candidate.root_writes.push_back(site->cast);
        }
        candidate.root_reads = { site->table, site->sinks, site->ids };
        if (site->table_mm != nullptr) {
            candidate.root_reads = { site->fold_w, site->fold_r, site->table_mm->src[0], site->sinks, site->ids };
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_rel_bias_mask_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_rel_bias_mask_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_rel_bias_mask_site * site = sites.find<ggml_metalium_rel_bias_mask_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_rel_bias_mask_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_rel_bias_mask_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_REL_BIAS_MASK", true);
        if (!on) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        std::optional<ggml_metalium_rel_bias_mask_site> site = ggml_metalium_match_rel_bias_mask(node, uses,
            [&](const ggml_tensor * t) { return facts.readers_of(t); });
        // GGML_METALIUM_REL_BIAS_FOLD=0: the table's MUL_MAT runs as its own node
        static const bool fold = ggml_metalium_env_flag("GGML_METALIUM_REL_BIAS_FOLD", true);
        if (site && fold && ggml_metalium_rel_bias_fold(*site, uses)) {
            site->kill.push_back(site->table_mm);
        }
        return site;
    }
};

// t as a program operand in `shape`: 32 x 32 tiles, DRAM interleaved, FLOAT32 or BFLOAT16 (no program where it is held so)
static ttnn::Tensor metalium_dram_tile_operand(const ggml_tensor * t, const ttnn::Shape & shape) {
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    ttnn::Tensor x = ttnn::reshape(*realize_ggml_view(t), shape);
    if (x.layout() == Layout::TILE && (x.tensor_spec().tile().get_height() != tt::constants::TILE_HEIGHT ||
                                       x.tensor_spec().tile().get_width() != tt::constants::TILE_WIDTH)) {
        x = ttnn::to_layout(x, Layout::ROW_MAJOR);
    }
    if (x.layout() != Layout::TILE) {
        x = ttnn::to_layout(x, Layout::TILE);
    }
    if (x.is_sharded() || x.buffer() == nullptr || !x.buffer()->is_dram()) {
        x = ttnn::to_memory_config(x, ttnn::DRAM_MEMORY_CONFIG);
    }
    if (x.dtype() == DataType::BFLOAT8_B || x.dtype() == DataType::BFLOAT4_B) {
        x = ttnn::typecast(x, DataType::BFLOAT16);
    } else if (x.dtype() != DataType::FLOAT32 && x.dtype() != DataType::BFLOAT16) {
        x = ttnn::typecast(x, DataType::FLOAT32);
    }
    return x;
}

// GGML_METALIUM_REL_BIAS_ROWS, tri-state: unset takes the device's verdict of the rel_bias_rows path, 1 builds a prompt chunk's
// relative-position mask as one rel_bias_rows program, 0 runs the op chain. The chain must be on the card first: past 1,920
// cells its GET_ROWS also needs GGML_METALIUM_WIDE_GATHER=1.
static const ggml_metalium_arch_switch g_rel_bias_rows_switch = ggml_metalium_env_switch("GGML_METALIUM_REL_BIAS_ROWS");

// The mask of RelBiasMaskLowering over a prompt chunk (rel-bias-mask.hpp, ggml_metalium_match_rel_bias_rows) as one
// rel_bias_rows program (rel_bias_rows.hpp), the table's product included: every node from it to kq_b is inert.
class RelBiasRowsLowering final : public FusionLoweringBase {
public:
    using Site = ggml_metalium_rel_bias_rows_site;

    std::string_view name() const override { return "rel_bias_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.root_reads = { site->w, site->padded, site->r, site->sinks, site->ids };
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * site = sites.find<Site>(node);
        return site != nullptr && apply(ctx, *site);
    }

private:
    static std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (facts.admission == nullptr ||
            !ggml_metalium_rel_bias_rows_admits(g_rel_bias_rows_switch, *facts.admission, nullptr)) {
            return std::nullopt;
        }
        return ggml_metalium_match_rel_bias_rows(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    }

    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const {
        using tt::tt_metal::DataType;
        using tt::tt_metal::Layout;
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        const uint32_t n = (uint32_t) site.root->ne[0], T = (uint32_t) site.root->ne[1], H = (uint32_t) site.root->ne[2];
        const uint32_t K = (uint32_t) site.w->ne[0], Pw = (uint32_t) site.w->ne[1];
        const ttnn::Tensor w = metalium_dram_tile_operand(site.w, ttnn::Shape({1, 1, Pw, K}));
        const ttnn::Tensor r = metalium_dram_tile_operand(site.r, ttnn::Shape({1, T, H, K}));
        const ttnn::Tensor sinks = metalium_dram_tile_operand(site.sinks, ttnn::Shape({1, 1, T, H}));
        const ttnn::Tensor mask = metalium_dram_tile_operand(site.mask, ttnn::Shape({1, 1, T, n}));
        ttnn::Tensor ids = ttnn::reshape(*realize_ggml_view(site.ids), ttnn::Shape({1, 1, T, n}));
        if (ids.layout() != Layout::ROW_MAJOR) {
            ids = ttnn::to_layout(ids, Layout::ROW_MAJOR);
        }
        if (ids.is_sharded() || ids.buffer() == nullptr || !ids.buffer()->is_dram()) {
            ids = ttnn::to_memory_config(ids, ttnn::DRAM_MEMORY_CONFIG);
        }
        if (const char * refusal = ttggml::rel_bias_rows_operand_refusal(w, r, sinks, ids, mask)) {
            GGML_ABORT("rel_bias_rows: %s", refusal);
        }
        // as the ADD's result: the node's device mapping (rel_bias_mask_run.cpp)
        const tt::ARCH arch = ctx->device->arch();
        const DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, arch)
                                                              : ggml2tt_type(site.root->type, arch);
        const DataType out_dtype = mapping == DataType::FLOAT32 ? mapping : DataType::BFLOAT16;
        const ttnn::Tensor out = ttggml::rel_bias_rows(w, r, sinks, ids, mask, out_dtype);
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::rel_bias_rows);
        auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
        ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
        meta->head_mask_prescaled = false;
        metalium_log_once(fmt::format(
            "rel_bias_rows: one program, {} heads, {} features, {} distances, w {} r {} sinks {} mask {}, out {}",
            H, K, Pw, w.dtype(), r.dtype(), sinks.dtype(), mask.dtype(), out_dtype));
        return true;
    }
};

// A MUL_MAT whose src0 is the contiguous transpose of an activation x ([K, N, B] = cont(transpose(x [N, K, B])), the depth
// mix's states read by its output product): ttnn::matmul reads x as it is (transpose_b false), so the transpose copy is
// inert. GGML_METALIUM_MATMUL_TRANSPOSED_SRC0=0 keeps the copy.
class MatmulTransposedSrc0Lowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * x = nullptr;
        std::vector<ggml_tensor *> kill_requests;
    };

    std::string_view name() const override { return "matmul_transposed_src0"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

// Inkling 2's per-head norm clip (head-clip.hpp) as one head_clip program (head_clip.hpp, head_clip_run.cpp): the scale's
// MUL, SQR, SUM_ROWS, the norm's tail, the factor and the clip's MUL in one. GGML_METALIUM_HEAD_CLIP=0 keeps the per-op chain.
class HeadClipLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "head_clip"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_head_clip_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.internal_kill_requests = site->internal;
        candidate.root_reads.push_back(site->cur);
        if (site->cur->op == GGML_OP_RESHAPE && site->cur->src[0] != nullptr) {
            candidate.root_reads.push_back(site->cur->src[0]);   // read as the heads' row (head_clip_run.cpp)
        }
        if (site->scale != nullptr) {
            candidate.root_reads.push_back(site->scale);
        }
        if (site->tau != nullptr) {
            candidate.root_reads.push_back(site->tau);
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_head_clip_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_head_clip_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_head_clip_site * site = sites.find<ggml_metalium_head_clip_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_head_clip_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_head_clip_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_HEAD_CLIP", true);
        if (!on) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        // GGML_METALIUM_HEAD_CLIP_TAU=1: a clip times a one-value tensor folds the multiply in (default off: its HEAD_CLIP op test
        // with tau measured NMSE 1.2e-5 / 2.3e-5 against 1e-5, the separate multiply passes)
        static const bool tau_on = ggml_metalium_env_flag("GGML_METALIUM_HEAD_CLIP_TAU", false);
        std::optional<ggml_metalium_head_clip_site> site = tau_on ? ggml_metalium_match_head_clip_tau(node, uses) : std::nullopt;
        if (!site) {
            site = ggml_metalium_match_head_clip(node, uses);
            // a clip whose one reader multiplies it by a one-value tensor is that reader's (the tau form)
            const std::vector<ggml_tensor *> * readers = site && tau_on ? facts.readers_of(node) : nullptr;
            if (readers != nullptr && readers->size() == 1 && facts.readers(node) == 1 &&
                ggml_metalium_match_head_clip_tau(readers->front(), uses).has_value()) {
                return std::nullopt;
            }
        }
        // GGML_METALIUM_HEAD_CLIP_PLACED=0: the root stays in DRAM where a KV cache write is its only reader
        static const bool placed = ggml_metalium_env_flag("GGML_METALIUM_HEAD_CLIP_PLACED", true);
        if (site && placed && node->ne[0] % 32 == 0) {
            site->placed = kv_writes_only(node, facts);
        }
        return site;
    }
public:
    // Whether every reader of `node` is a SET_ROWS (a KV cache write), directly or through one view.
    static bool kv_writes_only(const ggml_tensor * node, const FusionFacts & facts) {
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(node);
        bool kv = readers != nullptr && !readers->empty() && static_cast<int>(readers->size()) == facts.readers(node);
        for (size_t i = 0; kv && i < readers->size(); ++i) {
            const ggml_tensor * r = (*readers)[i];
            if (r->op == GGML_OP_SET_ROWS && r->src[0] == node) {
                continue;
            }
            const std::vector<ggml_tensor *> * next = r->view_src == node ? facts.readers_of(r) : nullptr;
            kv = next != nullptr && !next->empty() && static_cast<int>(next->size()) == facts.readers(r) &&
                std::all_of(next->begin(), next->end(), [&](const ggml_tensor * w) {
                    return w->op == GGML_OP_SET_ROWS && w->src[0] == r;
                });
        }
        return kv;
    }
};

// GGML_METALIUM_QKVR_ROWS, tri-state: unset takes the device's verdict of the qkvr_rows path, 1 makes each of Inkling 2's attention
// inputs of a prompt chunk with one qkvr_rows program, 0 runs the op chain. Off in the precise mode, which holds them in FLOAT32.
static const ggml_metalium_arch_switch g_qkvr_rows_switch = ggml_metalium_env_switch("GGML_METALIUM_QKVR_ROWS");

// The Q, K, V and R of a chunk (qkvr-rows.hpp) as one qkvr_rows program each (qkvr_rows.hpp). Heads of 128 are held head-major,
// as the attention's q permute and the paired KV writer read them; R in ggml's order, as rel_bias_rows reads it. A Q read by
// one attention alone takes its scale in, which spares ttnn's rescaling of the whole mask (metalium_heads_gain).
class QkvrRowsLowering final : public FusionLoweringBase {
public:
    struct Site : ggml_metalium_qkvr_site {
        float gain = 0.0f;   // the attention's scale, 0 for none
    };

    std::string_view name() const override { return "qkvr_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = std::move(site->kill);
        candidate.internal_kill_requests = std::move(site->internal);
        for (ggml_tensor * t : { site->flat, site->scale, site->tau }) {
            if (t != nullptr) {
                candidate.root_reads.push_back(t);
            }
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * site = sites.find<Site>(node);
        return site != nullptr && apply(ctx, *site);
    }

private:
    static std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) {
        if ((node->op != GGML_OP_MUL && node->op != GGML_OP_RMS_NORM) || ggml_metalium_precise_mode() || facts.admission == nullptr ||
            !ggml_metalium_qkvr_rows_admits(g_qkvr_rows_switch, *facts.admission, nullptr)) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        std::optional<ggml_metalium_qkvr_site> site;
        if (node->op == GGML_OP_MUL) {
            site = ggml_metalium_match_qkvr_clip(node, uses);
        } else if (HeadClipLowering::kv_writes_only(node, facts)) {
            site = ggml_metalium_match_qkvr_norm(node);
        }
        // a clip whose one reader multiplies it by tau is that reader's
        const std::vector<ggml_tensor *> * readers = site && !site->norm && site->tau == nullptr ? facts.readers_of(node) : nullptr;
        if (!site || (readers != nullptr && readers->size() == 1 && ggml_metalium_match_qkvr_clip(readers->front(), uses).has_value())) {
            return std::nullopt;
        }
        return Site{ std::move(*site), attention_scale(node, facts) };
    }

    // The scale of the one attention that alone reads q through its head permute, under a mask per head and sinks (the prefill
    // SDPA's route, which takes any scale); 0 where anything else may read q or the attention needs its own scale.
    static float attention_scale(const ggml_tensor * q, const FusionFacts & facts) {
        const auto reader = [&](const ggml_tensor * t) -> const ggml_tensor * {
            const std::vector<ggml_tensor *> * all = facts.readers_of(t);
            return all != nullptr && all->size() == 1 && facts.is_private(t) ? all->front() : nullptr;
        };
        // only a result held head-major says that it carries the scale
        const ggml_tensor * permute = q->ne[0] % tt::constants::TILE_WIDTH == 0 ? reader(q) : nullptr;
        if (permute != nullptr && permute->op == GGML_OP_VIEW && ggml_metalium_attn_heads_holder(permute) == q) {
            permute = reader(permute);
        }
        if (permute == nullptr || permute->op != GGML_OP_PERMUTE || ggml_metalium_attn_heads_holder(permute->src[0]) != q ||
            ggml_get_op_params_i32(permute, 0) != 0 || ggml_get_op_params_i32(permute, 1) != 2 ||
            ggml_get_op_params_i32(permute, 2) != 1 || ggml_get_op_params_i32(permute, 3) != 3) {
            return 0.0f;
        }
        const ggml_tensor * fa = reader(permute);
        if (fa == nullptr || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[0] != permute || fa->src[3] == nullptr ||
            fa->src[3]->ne[2] != q->ne[1] || fa->src[4] == nullptr || fa->src[5] != nullptr || ggml_get_op_params_f32(fa, 1) != 0.0f ||
            ggml_get_op_params_f32(fa, 2) != 0.0f) {
            return 0.0f;
        }
        const float scale = ggml_get_op_params_f32(fa, 0);
        return scale > 0.0f && std::isfinite(scale) ? scale : 0.0f;
    }

    static bool apply(ggml_backend_metalium_context * ctx, const Site & site) {
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        const uint32_t D = (uint32_t) site.root->ne[0], H = (uint32_t) site.root->ne[1], T = (uint32_t) site.root->ne[2];
        const ttnn::Tensor x = metalium_dram_tile_operand(site.flat, ttnn::Shape({1, 1, T, H * D}));
        std::optional<ttnn::Tensor> scale, tau;
        if (site.scale != nullptr) {
            scale = metalium_dram_tile_operand(site.scale, ttnn::Shape({1, 1, H, D}));
        }
        if (site.tau != nullptr) {
            tau = metalium_dram_tile_operand(site.tau, ttnn::Shape({1, 1, 1, T}));
        }
        if (const char * refusal = ttggml::qkvr_rows_operand_refusal(x, scale, tau, H)) {
            GGML_ABORT("qkvr_rows: %s", refusal);
        }
        auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
        const float gain = meta->trace_anchor ? 0.0f : site.gain;   // an anchor is stored in ggml's order, for any reader
        ttnn::Tensor out = ttggml::qkvr_rows(x, scale, tau, H, site.norm, site.eps, site.threshold, gain != 0.0f ? gain : 1.0f);
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::qkvr_rows);
        if (D % tt::constants::TILE_WIDTH == 0) {
            metalium_store_heads_major(meta, std::move(out), gain);
        } else {
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
        }
        const auto held = [](const std::optional<ttnn::Tensor> & t) { return t ? fmt::format("{}", t->dtype()) : std::string("none"); };
        metalium_log_once(fmt::format("qkvr_rows: one program, {} heads of {}, {}, x {} scale {} tau {}, attention scale {}", H, D,
                                      site.norm ? "norm" : "clip", x.dtype(), held(scale), held(tau), gain));
        return true;
    }
};

// Inkling 2's loop-controller gate (norm-concat.hpp ggml_metalium_match_ctrl_gate) as one ctrl_gate program (ctrl_gate.hpp):
// both RMS_NORMs, the CONCAT and the down projection's MUL_MAT in one. GGML_METALIUM_CTRL_GATE=0 keeps norm_concat and the
// matmul.
class CtrlGateLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "ctrl_gate"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_ctrl_gate_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = {site->gate.root, site->gate.norm[0], site->gate.norm[1]};
        candidate.root_reads = {site->gate.src[0], site->gate.src[1], site->w};
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_ctrl_gate_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_ctrl_gate_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_ctrl_gate_site * site = sites.find<ggml_metalium_ctrl_gate_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_ctrl_gate_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_ctrl_gate_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_CTRL_GATE", true);
        if (!on) {
            return std::nullopt;
        }
        return ggml_metalium_match_ctrl_gate(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    }
};

// Inkling 2's loop-controller gate input (norm-concat.hpp) as one norm_concat program (norm_concat.hpp, norm_concat_run.cpp):
// both RMS_NORMs and the CONCAT in one. GGML_METALIUM_NORM_CONCAT=0 keeps the per-op chain.
class NormConcatLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "norm_concat"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_norm_concat_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = { site->norm[0], site->norm[1] };
        candidate.root_reads.push_back(site->src[0]);
        candidate.root_reads.push_back(site->src[1]);
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_norm_concat_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_norm_concat_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_norm_concat_site * site = sites.find<ggml_metalium_norm_concat_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_norm_concat_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_norm_concat_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_NORM_CONCAT", true);
        if (!on) {
            return std::nullopt;
        }
        return ggml_metalium_match_norm_concat(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    }
};

// A FILL read only as the sinks of FLASH_ATTN_EXT nodes (Inkling 2's zero sinks): its constant made once per shape and value
// and kept (ggml_metalium_fill_constant) instead of a program each pass; attention reads the sink layout made from the op's
// constant. GGML_METALIUM_SINK_FILL=0 runs the FILL.
class SinkFillLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "sink_fill"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        if (!match(node, facts)) {
            return std::nullopt;
        }
        return FusionCandidate{};
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        return match(node, facts);
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        GGML_METALIUM_OP_SANITY_CHECK(node);
        ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) node->extra, ggml_metalium_fill_constant(ctx, node));
        return true;
    }
private:
    static bool match(const ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_SINK_FILL", true);
        if (!on || node->op != GGML_OP_FILL || node->view_src != nullptr || node->type != GGML_TYPE_F32 ||
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        const std::vector<ggml_tensor *> * readers = facts.readers_of(node);
        if (readers == nullptr || readers->empty() || static_cast<int>(readers->size()) != facts.readers(node)) {
            return false;
        }
        for (const ggml_tensor * reader : *readers) {
            if (reader->op != GGML_OP_FLASH_ATTN_EXT || reader->src[4] != node) {
                return false;
            }
        }
        return true;
    }
};

// Inkling 2's V norm (head-clip.hpp head_norm) read only by its KV cache write: the head_clip program in RMS mode reads the
// projection row as the heads side by side and writes the result placed for the cache update (no relayout, no copy).
// GGML_METALIUM_HEAD_RMS_KV=0 keeps the RMS_NORM.
class HeadRmsKvLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "head_rms_kv"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_head_norm_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.root_reads.push_back(site->cur);
        candidate.root_reads.push_back(site->row);
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_head_norm_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_head_norm_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_head_norm_site * site = sites.find<ggml_metalium_head_norm_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_head_norm_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_head_norm_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_HEAD_RMS_KV", true);
        if (!on) {
            return std::nullopt;
        }
        std::optional<ggml_metalium_head_norm_site> site = ggml_metalium_match_head_norm(node);
        if (!site || !HeadClipLowering::kv_writes_only(node, facts)) {
            return std::nullopt;
        }
        return site;
    }
};

// GGML_METALIUM_DEPTH_MIX_INPLACE, tri-state: unset takes the device's verdict of the depth_mix_inplace path, 1 has the
// depth_mix program read the states of a mix's CONCAT chain in place (the chain inert), 0 runs the concat.
static const ggml_metalium_arch_switch g_depth_mix_inplace_switch = ggml_metalium_env_switch("GGML_METALIUM_DEPTH_MIX_INPLACE");

// Inkling 2's loop-controller tail (ctrl-tail.hpp) as one ctrl_tail program (ctrl_tail.hpp, ctrl_tail_run.cpp): the forget
// and gain matmuls, their TANHs and the tail's MULs, SUB and ADD in one. GGML_METALIUM_CTRL_TAIL=0 keeps the per-op chain.
// A depth mix at one token (Inkling 2's mix of the earlier block outputs with learned queries):
//   n = rms_norm(x, eps), out = mul_mat(cont(transpose(n)), soft_max_ext(mul_mat(n, repeat(q)), scale))
// x [W, k] (k states, the CONCAT of the blocks), q [W, nq] a weight, out [W, nq]: one depth_mix program (depth_mix.hpp).
// The norm, both products, the softmax and the transpose copy are inert; x's CONCAT runs. GGML_METALIUM_DEPTH_MIX=0 off.
class DepthMixLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        ggml_tensor * x = nullptr;
        ggml_tensor * q = nullptr;
        float eps = 0.0f;
        float scale = 1.0f;
        std::vector<ggml_tensor *> kill;
        std::vector<ggml_tensor *> internal;
        std::vector<ggml_tensor *> states;   // depth_mix_inplace: x's states in row order (x's chain inert)
    };

    std::string_view name() const override { return "depth_mix"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.internal_kill_requests = site->internal;
        candidate.root_reads = {site->x, site->q};
        if (!site->states.empty()) {
            candidate.root_reads = site->states;
            candidate.root_reads.push_back(site->q);
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * site = sites.find<Site>(node);
        return site != nullptr && apply(ctx, *site);
    }

private:
    static bool float_type(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }

    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_DEPTH_MIX", true);
        if (!on) {
            return std::nullopt;
        }
        const auto count = [&](const ggml_tensor * t) { return facts.readers(t); };
        std::optional<ggml_metalium_depth_mix_site> m = ggml_metalium_match_depth_mix(node, count, count);
        if (!m) {
            return std::nullopt;
        }
        Site site;
        site.root = m->root;
        site.x = m->x;
        site.q = m->q;
        site.eps = m->eps;
        site.scale = m->scale;
        site.kill = std::move(m->kill);
        site.internal = std::move(m->internal);
        // depth_mix_inplace: the states read in place, the CONCAT chain inert
        if (facts.admission != nullptr &&
            ggml_metalium_depth_mix_inplace_admits(g_depth_mix_inplace_switch, *facts.admission, nullptr)) {
            ggml_metalium_depth_mix_states chain =
                ggml_metalium_match_depth_mix_states(site.x, site.root->ne[0], ttggml::depth_mix_inplace_max_states, count);
            if (!chain.states.empty()) {
                site.states = std::move(chain.states);
                site.kill.insert(site.kill.end(), chain.chain.begin(), chain.chain.end());
            }
        }
        return site;
    }

    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const {
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *) site.root->extra;
        const uint32_t W = (uint32_t) site.root->ne[0], k = (uint32_t) site.x->ne[1], nq = (uint32_t) site.root->ne[1];
        ttnn::Tensor q = ttnn::reshape(*realize_ggml_view(site.q), ttnn::Shape({1, 1, nq, W}));
        tt::tt_metal::DataType out_dtype = ggml2tt_type(site.root->type, ctx->device->arch());
        if (out_dtype != tt::tt_metal::DataType::FLOAT32 && out_dtype != tt::tt_metal::DataType::BFLOAT16) {
            out_dtype = tt::tt_metal::DataType::FLOAT32;
        }
        ttnn::Tensor x;
        if (!site.states.empty()) {
            std::vector<ttnn::Tensor> states;
            for (const ggml_tensor * t : site.states) {
                states.push_back(ttnn::reshape(*realize_ggml_view(t), ttnn::Shape({1, 1, 1, W})));
            }
            const char * refusal = ttggml::depth_mix_inplace_refusal(states, q);
            if (refusal == nullptr) {
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::depth_mix_inplace);
                metalium_log_once(fmt::format("depth_mix: one program, {} states read in place ({}) x {} queries of {}", k,
                                              states[0].dtype() == tt::tt_metal::DataType::FLOAT32 ? "FLOAT32" : "BFLOAT16", nq, W));
                ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(
                    ttggml::depth_mix_inplace(states, q, site.scale, site.eps, out_dtype), site.root));
                return true;
            }
            // the chain is inert: its concat here, then the mix as below
            metalium_log_once(fmt::format("depth_mix: states concatenated ({})", refusal));
            // ttnn::concat takes one dtype and layout: states held in mixed forms join as FLOAT32 tiles
            const bool mixed = std::any_of(states.begin(), states.end(), [&](const ttnn::Tensor & t) {
                return t.dtype() != states[0].dtype() || t.layout() != states[0].layout();
            });
            if (mixed) {
                for (ttnn::Tensor & t : states) {
                    if (t.layout() != tt::tt_metal::Layout::TILE) {
                        t = ttnn::to_layout(t, tt::tt_metal::Layout::TILE);
                    }
                    if (t.dtype() != tt::tt_metal::DataType::FLOAT32) {
                        t = ttnn::typecast(t, tt::tt_metal::DataType::FLOAT32);
                    }
                }
            }
            x = metalium_concat(states, 2);
        } else {
            x = *realize_ggml_view(site.x);
        }
        x = ttnn::reshape(x, ttnn::Shape({1, 1, k, W}));
        if (const char * refusal = ttggml::depth_mix_operand_refusal(x, q)) {
            // the same arithmetic per op: the norm, both products and the softmax
            metalium_log_once(fmt::format("depth_mix: per op ({})", refusal));
            if (x.layout() != tt::tt_metal::Layout::TILE) {
                x = ttnn::to_layout(x, tt::tt_metal::Layout::TILE);
            }
            if (q.layout() != tt::tt_metal::Layout::TILE) {
                q = ttnn::to_layout(q, tt::tt_metal::Layout::TILE);
            }
            const ttnn::Tensor n = ttnn::rms_norm(x, site.eps);
            const ttnn::Tensor s = ttnn::operations::matmul::matmul(q, n, false, true);
            const ttnn::Tensor p = ttnn::softmax(ttnn::multiply(s, site.scale), -1);
            ttnn::Tensor out = ttnn::operations::matmul::matmul(p, n, false, false);
            if (out.dtype() != out_dtype) {
                out = ttnn::typecast(out, out_dtype);
            }
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
            return true;
        }
        metalium_log_once(fmt::format("depth_mix: one program, {} states x {} queries of {}", k, nq, W));
        ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(ttggml::depth_mix(x, q, site.scale, site.eps, out_dtype), site.root));
        return true;
    }
};

// GGML_METALIUM_DEPTH_MIX_ROWS, tri-state: unset takes the device's verdict of the depth_mix_rows path, 1 runs a prompt
// chunk's depth mix as one depth_mix_rows program, 0 runs the op chain.
static const ggml_metalium_arch_switch g_depth_mix_rows_switch = ggml_metalium_env_switch("GGML_METALIUM_DEPTH_MIX_ROWS");

// A depth mix over a prompt chunk (depth-mix.hpp, ggml_metalium_match_depth_mix_rows) as one depth_mix_rows program
// (depth_mix_rows.hpp): the CONCAT chain, the norm, the REPEAT, both products, the softmax and the transpose copy are
// inert, and the padded [W, nq, T] result is never made. Each CONT(VIEW) reader of a query's rows gets the program's
// [T, W] output for that query, a second reader of the query a copy (root writes: no two nodes share a buffer). RESHAPE
// readers (one query) read the output through the mix node, which holds it as rows (row_held, view-realize.cpp).
class DepthMixRowsLowering final : public FusionLoweringBase {
public:
    using Site = ggml_metalium_depth_mix_rows_site;

    std::string_view name() const override { return "depth_mix_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.internal_kill_requests = site->internal;
        for (const auto & [cont, j] : site->conts) {
            GGML_UNUSED(j);
            candidate.root_writes.push_back(cont);
        }
        candidate.root_reads = site->states;
        candidate.root_reads.push_back(site->q);
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * site = sites.find<Site>(node);
        return site != nullptr && apply(ctx, *site);
    }

private:
    static std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (facts.admission == nullptr ||
            !ggml_metalium_depth_mix_rows_admits(g_depth_mix_rows_switch, *facts.admission, nullptr)) {
            return std::nullopt;
        }
        const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
        const auto readers_of = [&](const ggml_tensor * t) { return facts.readers_of(t); };
        return ggml_metalium_match_depth_mix_rows(node, uses, readers_of);
    }

    static const char * dtype_name(tt::tt_metal::DataType d) {
        return d == tt::tt_metal::DataType::FLOAT32 ? "FLOAT32" : "BFLOAT16";
    }

    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const {
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        const uint32_t W = (uint32_t) site.root->ne[0], nq = (uint32_t) site.root->ne[1], T = (uint32_t) site.root->ne[2];
        const tt::ARCH arch = ctx->device->arch();
        std::vector<ttnn::Tensor> states;
        std::string dtypes;
        for (const ggml_tensor * t : site.states) {
            states.push_back(metalium_dram_tile_operand(t, ttnn::Shape({1, 1, T, W})));
            dtypes += fmt::format("{}{}", dtypes.empty() ? "" : ", ", dtype_name(states.back().dtype()));
        }
        const ttnn::Tensor q = metalium_dram_tile_operand(site.q, ttnn::Shape({1, 1, nq, W}));
        if (const char * refusal = ttggml::depth_mix_rows_operand_refusal(states, q)) {
            GGML_ABORT("depth_mix_rows: %s", refusal);
        }
        tt::tt_metal::DataType out_dtype = ggml2tt_type_for_tensor(site.root, arch);
        if (out_dtype != tt::tt_metal::DataType::BFLOAT16) {
            out_dtype = tt::tt_metal::DataType::FLOAT32;
        }
        std::vector<ttnn::Tensor> outs = ttggml::depth_mix_rows(states, q, site.scale, site.eps, out_dtype);
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::depth_mix_rows);

        std::vector<bool> handed(nq, false);   // outs[j] is some node's own tensor
        ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *) site.root->extra;
        if (!site.reshapes.empty()) {
            ggml_metalium_store_tensor(meta, outs[0]);
            meta->row_held = true;
            handed[0] = true;
        } else {
            meta->tensor.reset();   // a read of the node itself must not find an earlier value
            meta->row_held = false;
            meta->readers_hold_rows = true;
        }
        meta->held_rotation = 0;
        size_t copies = 0;
        for (const auto & [cont, j] : site.conts) {
            ttnn::Tensor out = outs[j];
            const tt::tt_metal::DataType want = ggml2tt_type_for_tensor(cont, arch);
            if (out.dtype() != want) {
                out = ttnn::typecast(out, want);
            } else if (handed[j]) {
                out = ttnn::clone(out, std::nullopt, std::nullopt, std::nullopt);
                ++copies;
            } else {
                handed[j] = true;
            }
            ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) cont->extra, reshape_tt_tensor_into_ggml(out, cont));
        }
        metalium_log_once(fmt::format(
            "depth_mix_rows: one program, {} states ({}) x {} queries of {}, up to {} token blocks, {} CONT readers ({} copies), {}",
            states.size(), dtypes, nq, W, std::bit_ceil((T + 31) / 32), site.conts.size(), copies,
            site.reshapes.empty() ? "no RESHAPE reader" : fmt::format("held as rows for {} RESHAPE readers", site.reshapes.size())));
        return true;
    }
};

class CtrlTailLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "ctrl_tail"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_ctrl_tail_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = site->kill;
        candidate.root_reads = { site->gate, site->w_forget, site->w_gain, site->cur, site->msg };
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_ctrl_tail_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_ctrl_tail_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_ctrl_tail_site * site = sites.find<ggml_metalium_ctrl_tail_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_ctrl_tail_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_ctrl_tail_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_CTRL_TAIL", true);
        if (!on) {
            return std::nullopt;
        }
        std::optional<ggml_metalium_ctrl_tail_site> site =
            ggml_metalium_match_ctrl_tail(node, [&](const ggml_tensor * t) { return facts.readers(t); });
        // a weight held as GGUF records is read by its own MUL_MAT only (gguf_linear)
        if (site && (ggml_metalium_holds_gguf(site->w_forget) || ggml_metalium_holds_gguf(site->w_gain))) {
            return std::nullopt;
        }
        return site;
    }
};

// An attention output gated per element (heads-gate.hpp) as one heads_gate program (heads_gate.hpp, heads_gate_run.cpp):
// the heads read as rows in place, the SIGMOID and the MUL in one. GGML_METALIUM_HEADS_GATE=0 keeps the per-op pair.
class HeadsGateLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "heads_gate"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<ggml_metalium_heads_gate_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = { site->sigmoid };
        candidate.root_reads = { site->view, site->heads, site->gate };
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_heads_gate_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_heads_gate_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_heads_gate_site * site = sites.find<ggml_metalium_heads_gate_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->root);
        ggml_metalium_heads_gate_run(ctx, *site);
        return true;
    }
private:
    static std::optional<ggml_metalium_heads_gate_site> match(ggml_tensor * node, const FusionFacts & facts) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_HEADS_GATE", true);
        if (!on) {
            return std::nullopt;
        }
        return ggml_metalium_match_heads_gate(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    }
};

// GGML_METALIUM_ATTN_STEP, tri-state: unset takes the device's verdict of the attn_step path, 1 runs Inkling 2's one-token attention as one
// attn_step program, 0 as its separate steps. Off in the precise mode, which holds the operands in FLOAT32.
static const ggml_metalium_arch_switch g_attn_step_switch = ggml_metalium_env_switch("GGML_METALIUM_ATTN_STEP");

// One token's attention from q, r and the sinks to the gated heads (attn-step.hpp) as one attn_step program (attn_step.hpp, attn_step_run.cpp)
// that reads the K/V caches in place. Ahead of RelBiasMaskLowering and HeadsGateLowering, which take the same nodes.
class AttnStepLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "attn_step"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        std::optional<ggml_metalium_attn_step_site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = std::move(site->kill);
        candidate.internal_kill_requests = std::move(site->internal);
        const ggml_metalium_rel_bias_mask_site & mask = site->mask;
        candidate.root_reads = { mask.fa->src[0], mask.fa->src[0]->src[0], mask.fa->src[1], mask.fa->src[2], mask.fa->src[4], mask.fold_w,
                                 mask.fold_r, mask.table_mm->src[0], mask.sinks, mask.ids, mask.mask, site->gate.gate };
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<ggml_metalium_attn_step_site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<ggml_metalium_attn_step_site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_attn_step_site * site = sites.find<ggml_metalium_attn_step_site>(node);
        if (site == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(site->gate.root);
        ggml_metalium_attn_step_run(ctx, *site);
        return true;
    }

private:
    static std::optional<ggml_metalium_attn_step_site> match(ggml_tensor * node, const FusionFacts & facts) {
        if (node->op != GGML_OP_MUL || ggml_metalium_precise_mode() || facts.admission == nullptr ||
            !ggml_metalium_attn_step_admits(g_attn_step_switch, *facts.admission, nullptr)) {
            return std::nullopt;
        }
        return ggml_metalium_match_attn_step(node, [&](const ggml_tensor * t) { return facts.readers(t); },
                                             [&](const ggml_tensor * t) { return facts.readers_of(t); });
    }
};

// GGML_METALIUM_ATTN_INPUTS, tri-state: unset takes the device's verdict of the attn_inputs path, 1 makes Inkling 2's Q, R and cache rows of one
// written token from the raw products as one fusion, 0 as separate ones. Off in the precise mode, which holds them in FLOAT32.
static const ggml_metalium_arch_switch g_attn_inputs_switch = ggml_metalium_env_switch("GGML_METALIUM_ATTN_INPUTS");

// One written token's attention inputs (attn-inputs.hpp) with both convolutions, their saved tokens and both cache writes, run at R's last node
// (attn_inputs_run.cpp). Ahead of HeadClipLowering, HeadRmsKvLowering and SsmConvStepLowering, which take the same nodes one by one.
class AttnInputsLowering final : public FusionLoweringBase {
public:
    explicit AttnInputsLowering(MetaliumSsmScanFusedFacts facts) : convs_(std::move(facts)) {}
    std::string_view name() const override { return "attn_inputs"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const std::optional<Match> m = match(node, facts);
        if (!m) {
            return std::nullopt;
        }
        const ggml_metalium_attn_inputs_site & site = m->site;
        FusionCandidate candidate;
        const auto add = [](std::vector<ggml_tensor *> & to, const std::vector<ggml_tensor *> & from) { to.insert(to.end(), from.begin(), from.end()); };
        for (const std::vector<ggml_tensor *> * kill : { &site.k.kill, &site.v.kill, &site.clip_q.kill, &site.clip_r.kill, &m->conv_k.kill_requests,
                                                         &m->conv_v.kill_requests }) {
            add(candidate.kill_requests, *kill);
        }
        add(candidate.kill_requests, { site.k.conv, site.v.conv });
        if (site.tau != nullptr) {
            add(candidate.kill_requests, { site.clip_q.root, site.clip_r.root });
        }
        for (const std::vector<ggml_tensor *> * internal : { &site.k.internal, &site.v.internal, &site.clip_q.internal, &site.clip_r.internal,
                                                             &m->conv_k.internal_kill_requests, &m->conv_v.internal_kill_requests }) {
            add(candidate.internal_kill_requests, *internal);
        }
        candidate.sink_kill_requests = { site.k.set_rows, site.v.set_rows };
        add(candidate.sink_kill_requests, m->conv_k.sink_kill_requests);
        add(candidate.sink_kill_requests, m->conv_v.sink_kill_requests);
        candidate.root_writes = { site.q };
        for (const SsmConvStepLowering::Site * conv : { &m->conv_k, &m->conv_v }) {
            add(candidate.root_reads, conv->root_reads);
            if (!conv->shared_kill_chain.empty()) {
                candidate.shared_kill_chains.push_back(conv->shared_kill_chain);
            }
        }
        for (ggml_tensor * t : { site.clip_q.cur, site.clip_q.cur->src[0], site.clip_r.cur, site.clip_r.cur->src[0], site.clip_q.scale, site.clip_r.scale,
                                 site.tau, site.k.set_rows->src[1], site.v.set_rows->src[1] }) {
            if (t != nullptr) {
                candidate.root_reads.push_back(t);
            }
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Match> m = match(node, facts);
        if (!m) {
            return false;
        }
        ggml_metalium_attn_inputs_bound bound;
        bound.conv_k = m->conv_k.op;
        bound.conv_v = m->conv_v.op;
        bound.cpy_k = m->conv_k.sink_kill_requests.back();
        bound.cpy_v = m->conv_v.sink_kill_requests.back();
        bound.done = std::make_shared<uint32_t>(0);
        bound.site = std::move(m->site);
        sites.bind<ggml_metalium_attn_inputs_bound>(node, std::move(bound));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const ggml_metalium_attn_inputs_bound * bound = sites.find<ggml_metalium_attn_inputs_bound>(node);
        if (bound == nullptr) {
            return false;
        }
        GGML_METALIUM_OP_SANITY_CHECK(bound->site.root);
        ggml_metalium_attn_inputs_run(ctx, *bound);
        return true;
    }

private:
    struct Match {
        ggml_metalium_attn_inputs_site site;
        SsmConvStepLowering::Site conv_k, conv_v;
    };

    std::optional<Match> match(ggml_tensor * node, const FusionFacts & facts) const {
        if (node->op != GGML_OP_MUL || ggml_metalium_precise_mode() || facts.admission == nullptr || facts.order == nullptr ||
            !ggml_metalium_attn_inputs_admits(g_attn_inputs_switch, *facts.admission, nullptr)) {
            return std::nullopt;
        }
        const auto readers_of = [&](const ggml_tensor * t) { return facts.readers_of(t); };
        const auto order = [&](const ggml_tensor * t) {
            const auto it = facts.order->find(t);
            return it != facts.order->end() ? it->second : -1;
        };
        std::optional<ggml_metalium_attn_inputs_site> site =
            ggml_metalium_match_attn_inputs(node, [&](const ggml_tensor * t) { return facts.readers(t); }, readers_of, order);
        if (!site) {
            return std::nullopt;
        }
        std::optional<SsmConvStepLowering::Site> k = convs_.match(site->k.conv, facts), v = convs_.match(site->v.conv, facts);
        if (!k || !v) {
            return std::nullopt;
        }
        const uint32_t dyn_heads = site->tau != nullptr ? 8 : 0;
        const auto fits = [&](const ggml_metalium_ssm_conv_step_operands & op, uint32_t segment) {
            return op.residual && !op.silu && op.bias == nullptr && op.taps == 4 && op.channels == 1024 && op.segment == segment && op.store_row == 0 &&
                op.dyn_heads == dyn_heads && (op.dyn != nullptr) == (dyn_heads != 0);
        };
        if (!fits(k->op, 0) || !fits(v->op, 3072) || k->op.store != v->op.store || k->op.scale != v->op.scale ||
            k->sink_kill_requests.empty() || v->sink_kill_requests.empty()) {
            return std::nullopt;
        }
        ggml_tensor * cpy_k = k->sink_kill_requests.back(), * cpy_v = v->sink_kill_requests.back();
        // everything of the convolutions stands before the root, and nothing between reads the saved tokens
        for (const SsmConvStepLowering::Site * conv : { &*k, &*v }) {
            for (const std::vector<ggml_tensor *> * nodes : { &conv->kill_requests, &conv->internal_kill_requests, &conv->sink_kill_requests, &conv->root_reads }) {
                if (!std::all_of(nodes->begin(), nodes->end(), [&](const ggml_tensor * t) { return ggml_metalium_attn_inputs_before(t, node, order); })) {
                    return std::nullopt;
                }
            }
        }
        if (!ggml_metalium_attn_inputs_write_waits(k->op.store, cpy_k, cpy_v, node, readers_of, order) ||
            !ggml_metalium_attn_inputs_write_waits(k->op.store, cpy_v, cpy_k, node, readers_of, order)) {
            return std::nullopt;
        }
        site->clip_k.placed = HeadClipLowering::kv_writes_only(site->clip_k.root, facts);
        return Match{ std::move(*site), std::move(*k), std::move(*v) };
    }

    SsmConvStepLowering convs_;
};

// Debugging (GGML_METALIUM_MM_PROBE=<variant>): a MUL_MAT named mm_probe* of [K, 32] by [K, 32] runs the mm_probe program
// (mm_probe.hpp) with that init variant; any operand it does not take runs the MUL_MAT.
class MmProbeLowering final : public FusionLoweringBase {
public:
    std::string_view name() const override { return "mm_probe"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        GGML_UNUSED(facts);
        if (!match(node)) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.root_reads = { node->src[0], node->src[1] };
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        GGML_UNUSED(facts);
        GGML_UNUSED(sites);
        return match(node);
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        const uint32_t K = static_cast<uint32_t>(node->src[0]->ne[0]);
        const auto shaped = [&](const ggml_tensor * t) {
            const std::shared_ptr<ttnn::Tensor> v = realize_ggml_view(t);
            const ttnn::Shape shape({1, 1, 32, K});
            return v->logical_shape() == shape ? *v : ttnn::reshape(*v, shape);
        };
        const ttnn::Tensor x = shaped(node->src[1]);
        const ttnn::Tensor w = shaped(node->src[0]);
        const bool float_w = w.dtype() == tt::tt_metal::DataType::BFLOAT16 || w.dtype() == tt::tt_metal::DataType::FLOAT32;
        if ((variant() & 1u) == 0 && !float_w) {
            metalium_log_once(fmt::format("mm_probe: variant {} transposes w in the reader, which takes BFLOAT16 or FLOAT32 only "
                                          "({}): the MUL_MAT runs", variant(), w.dtype()));
            ggml_metalium_run_mul_mat(ctx, node);
            return true;
        }
        metalium_log_once(fmt::format("mm_probe: variant {}, x {}, w {}, K {}", variant(), x.dtype(), w.dtype(), K));
        ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) node->extra,
                                   reshape_tt_tensor_into_ggml(ttggml::mm_probe(x, w, variant()), node));
        return true;
    }
private:
    static int variant() {
        static const int v = [] {
            const char * e = getenv("GGML_METALIUM_MM_PROBE");
            return e != nullptr ? atoi(e) : -1;
        }();
        return v;
    }
    static bool match(const ggml_tensor * node) {
        return variant() >= 0 && node->op == GGML_OP_MUL_MAT && strncmp(node->name, "mm_probe", 8) == 0 &&
            node->src[0]->ne[1] == 32 && node->src[1]->ne[1] == 32 && node->src[0]->ne[0] % 32 == 0 &&
            node->src[0]->ne[0] <= 128 && node->src[0]->ne[2] == 1 && node->src[1]->ne[2] == 1;
    }
};

#define DEFINE_FUSION_PLUMBING(Lowering)                                                                      \
std::optional<FusionCandidate> Lowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,           \
                                                     MetaliumFusionSites &) const {                           \
    auto site = match(node, facts);                                                                           \
    if (!site) {                                                                                              \
        return std::nullopt;                                                                                  \
    }                                                                                                         \
    FusionCandidate candidate;                                                                                \
    candidate.kill_requests = site->kill_requests;                                                            \
    return candidate;                                                                                         \
}                                                                                                             \
bool Lowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const { \
    auto site = match(node, facts);                                                                           \
    if (!site) {                                                                                              \
        return false;                                                                                         \
    }                                                                                                         \
    sites.bind<Site>(site->root, std::move(*site));                                                           \
    return true;                                                                                              \
}                                                                                                             \
bool Lowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,                           \
                           MetaliumFusionSites & sites) const {                                               \
    const Site * found = sites.find<Site>(node);                                                              \
    return found != nullptr && apply(ctx, *found);                                                            \
}

DEFINE_FUSION_PLUMBING(LerpLowering)
DEFINE_FUSION_PLUMBING(ConcatChainLowering)
DEFINE_FUSION_PLUMBING(MatmulTransposedSrc0Lowering)
DEFINE_FUSION_PLUMBING(LinearLowering)
DEFINE_FUSION_PLUMBING(TtprmNormAffineLowering)
DEFINE_FUSION_PLUMBING(NormAffineLowering)
DEFINE_FUSION_PLUMBING(NormWeightLowering)
DEFINE_FUSION_PLUMBING(AddRmsNormLowering)
DEFINE_FUSION_PLUMBING(ActLowering)
DEFINE_FUSION_PLUMBING(ScaleActLowering)
DEFINE_FUSION_PLUMBING(UnaryActLowering)
DEFINE_FUSION_PLUMBING(MulActLowering)
DEFINE_FUSION_PLUMBING(MacLowering)
DEFINE_FUSION_PLUMBING(L2HeadNormLowering)
DEFINE_FUSION_PLUMBING(HeadNormLowering)
DEFINE_FUSION_PLUMBING(HeadAffineLowering)
DEFINE_FUSION_PLUMBING(RkGateLowering)
DEFINE_FUSION_PLUMBING(ElemwiseViewLowering)
DEFINE_FUSION_PLUMBING(GatedFfnLowering)
DEFINE_FUSION_PLUMBING(PrefillGluLowering)

#undef DEFINE_FUSION_PLUMBING

std::optional<LerpLowering::Site>
LerpLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
    GGML_UNUSED(facts);
    static const Pat without_repeat = [] {
        Pat cur = any().bind(&LerpLowering::Site::cur);
        Pat sub = op(GGML_OP_SUB)
            .bind(&LerpLowering::Site::sub)
            .kill()
            .of(any().bind(&LerpLowering::Site::x_prev), cur);
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&LerpLowering::Site::mul)
            .kill()
            .of(sub, any().bind(&LerpLowering::Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&LerpLowering::Site::root)
            .of(mul, cur);
    }();
    static const Pat with_repeat = [] {
        Pat cur = any().bind(&LerpLowering::Site::cur);
        Pat sub = op(GGML_OP_SUB)
            .bind(&LerpLowering::Site::sub)
            .kill()
            .of(any().bind(&LerpLowering::Site::x_prev), cur);
        Pat repeat = op(GGML_OP_REPEAT)
            .bind(&LerpLowering::Site::repeat)
            .kill()
            .of(sub);
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&LerpLowering::Site::mul)
            .kill()
            .of(repeat, any().bind(&LerpLowering::Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&LerpLowering::Site::root)
            .of(mul, cur);
    }();

    const Pat * forms[] = { &with_repeat, &without_repeat };
    for (const Pat * pattern : forms) {
        if (auto r = match_site<LerpLowering::Site>(*pattern, add)) {
            LerpLowering::Site site = std::move(r->site);
            site.kill_requests = std::move(r->kill_requests);
            return site;
        }
    }
    return std::nullopt;
}

bool LinearLowering::shape(const LinearLowering::Site & site) {
    return is_linear_bias(site.bias, site.matmul);
}

// GGML_METALIUM_GGUF_RESIDUAL, tri-state: unset takes the device's verdict of the gguf_residual path, 1 adds a one-row GGUF
// MUL_MAT's residual row inside the native op, 0 keeps the GGUF op and the ADD apart.
static const ggml_metalium_arch_switch g_gguf_residual_switch = ggml_metalium_env_switch("GGML_METALIUM_GGUF_RESIDUAL");

std::optional<LinearLowering::Site>
LinearLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
    static const Pat pattern = [] {
        Pat matmul = op(GGML_OP_MUL_MAT)
            .bind(&LinearLowering::Site::matmul)
            .kill()
            .of(any().bind(&LinearLowering::Site::weight), any().bind(&LinearLowering::Site::input));
        return any_order(GGML_OP_ADD)
            .bind(&LinearLowering::Site::root)
            .guard(&LinearLowering::shape)
            .of(matmul, any().bind(&LinearLowering::Site::bias));
    }();

    auto r = match_site<LinearLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }
    // A GGUF weight: the gguf_residual site (gguf_linear's addend, ggml_metalium_gguf_linear_residual).
    if (ggml_metalium_holds_gguf(r->site.weight)) {
        const ttggml::gguf_linear_weight * w = metalium_gguf_weight(r->site.weight);
        if (w == nullptr || facts.admission == nullptr ||
            ggml_metalium_gguf_residual_refusal(g_gguf_residual_switch, *facts.admission, r->site.input, r->site.bias,
                                                r->site.root, w->plan->n, w->experts) != nullptr) {
            return std::nullopt;
        }
    }
    LinearLowering::Site site = std::move(r->site);
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

bool NormAffineLowering::shape(const NormAffineLowering::Site & site) {
    ggml_tensor * nrm = site.norm;
    ggml_tensor * x = site.x;
    ggml_tensor * weight = site.weight;
    ggml_tensor * bias = site.bias;
    if (nrm == nullptr || x == nullptr || weight == nullptr || bias == nullptr) {
        return false;
    }
    // The fused program obeys the same width rule as the standalone norm.
    const int64_t n = nrm->ne[0];
#ifdef GGML_METALIUM_HAVE_TTPRM
    const bool have_ttprm = true;
#else
    const bool have_ttprm = false;
#endif
    if (x->ne[0] == 1 || !ggml_metalium_admits_norm_width(nrm->op, n, have_ttprm)) {
        return false;
    }
    if (weight->ne[0] != n || weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (bias->ne[0] != n || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
        return false;
    }
#ifdef GGML_METALIUM_HAVE_TTPRM
    if (site.norm->op == GGML_OP_NORM) {
        return false;
    }
#endif
    return bias->op == GGML_OP_NONE;
}

std::optional<NormAffineLowering::Site>
NormAffineLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat norm = op({ GGML_OP_NORM, GGML_OP_RMS_NORM })
            .bind(&NormAffineLowering::Site::norm)
            .kill()
            .of(any().bind(&NormAffineLowering::Site::x));
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&NormAffineLowering::Site::mul)
            .kill()
            .of(norm, any().bind(&NormAffineLowering::Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&NormAffineLowering::Site::root)
            .guard(&NormAffineLowering::shape)
            .of(mul, any().bind(&NormAffineLowering::Site::bias));
    }();

    auto r = match_site<NormAffineLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }
    NormAffineLowering::Site site = std::move(r->site);
    site.is_rms = site.norm->op == GGML_OP_RMS_NORM;
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

bool NormWeightLowering::shape(const Site & site) {
    ggml_tensor * nrm = site.norm;
    ggml_tensor * x = site.x;
    ggml_tensor * weight = site.weight;
    if (nrm == nullptr || x == nullptr || weight == nullptr) {
        return false;
    }
    const int64_t n = nrm->ne[0];
#ifdef GGML_METALIUM_HAVE_TTPRM
    const bool have_ttprm = true;
#else
    const bool have_ttprm = false;
#endif
    if (x->ne[0] == 1 || !ggml_metalium_admits_norm_width(nrm->op, n, have_ttprm)) {
        return false;
    }
    return weight->ne[0] == n && weight->ne[1] == 1 && weight->ne[2] == 1 && weight->ne[3] == 1;
}

std::optional<NormWeightLowering::Site>
NormWeightLowering::match(ggml_tensor * mul, const FusionFacts & facts) const {
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat norm = op({ GGML_OP_NORM, GGML_OP_RMS_NORM })
            .bind(&Site::norm)
            .kill()
            .of(any().bind(&Site::x));
        return any_order(GGML_OP_MUL)
            .bind(&Site::root)
            .guard(&NormWeightLowering::shape)
            .of(norm, any().bind(&Site::weight));
    }();

    auto r = match_site<Site>(pattern, mul);
    if (!r) {
        return std::nullopt;
    }
    Site site = std::move(r->site);
    site.is_rms = site.norm->op == GGML_OP_RMS_NORM;
    const bool marked_swiglu_f32 =
        mul->extra != nullptr && ((const ggml_tensor_extra_metalium *) mul->extra)->swiglu_f32;
#ifdef GGML_METALIUM_HAVE_TTPRM
    const bool have_ttprm = true;
#else
    const bool have_ttprm = false;
#endif
    if (!ggml_metalium_norm_weight_admits_site(site.is_rms, marked_swiglu_f32, have_ttprm)) {
        return std::nullopt;
    }
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

bool AddRmsNormLowering::shape(const Site & site) {
    if (site.root == nullptr || site.add == nullptr) {
        return false;
    }
    // Width 1 takes the sign() special case in the plain lowering (ggml_backend_metalium_norm);
    // leave it on that path instead of duplicating the hack here.
    return site.root->ne[0] != 1;
}

std::optional<AddRmsNormLowering::Site>
AddRmsNormLowering::match(ggml_tensor * norm, const FusionFacts & facts) const {
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat add = any_order(GGML_OP_ADD)
            .bind(&Site::add)
            .kill()
            .of(any().bind(&Site::a), any().bind(&Site::b));
        return op(GGML_OP_RMS_NORM)
            .bind(&Site::root)
            .guard(&AddRmsNormLowering::shape)
            .of(add);
    }();

    auto r = match_site<Site>(pattern, norm);
    if (!r) {
        return std::nullopt;
    }
    Site site = std::move(r->site);
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

// GGML_METALIUM_NORM_RESIDUAL, tri-state: unset takes the device's verdict of the norm_residual path, 1 runs a one-row
// post-norm residual add as the norm's bias row, 0 keeps the norm and the ADD apart.
static const ggml_metalium_arch_switch g_norm_residual_switch =
    ggml_metalium_env_switch("GGML_METALIUM_NORM_RESIDUAL");

bool NormResidualLowering::shape(const Site & site) {
    const ggml_tensor * root = site.root;
    const ggml_tensor * residual = site.bias;
    if (root == nullptr || site.norm == nullptr || site.x == nullptr || site.weight == nullptr || residual == nullptr) {
        return false;
    }
    const int64_t n = site.norm->ne[0];
    if (root->ne[0] != n || root->ne[1] != 1 || root->ne[2] != 1 || root->ne[3] != 1 || !ggml_are_same_shape(residual, root) ||
        residual->op == GGML_OP_NONE || !NormWeightLowering::shape(site)) {
        return false;
    }
    return residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_F16 || residual->type == GGML_TYPE_BF16;
}

std::optional<NormResidualLowering::Site>
NormResidualLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
    static const Pat pattern = [] {
        Pat norm = op(GGML_OP_RMS_NORM)
            .bind(&Site::norm)
            .kill()
            .of(any().bind(&Site::x));
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&Site::mul)
            .kill()
            .of(norm, any().bind(&Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&Site::root)
            .guard(&NormResidualLowering::shape)
            .of(mul, any().bind(&Site::bias));
    }();

    auto r = match_site<Site>(pattern, add);
    const char * reason = nullptr;
    if (!r || facts.admission == nullptr ||
        !ggml_metalium_norm_residual_admits(g_norm_residual_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    Site site = std::move(r->site);
    site.is_rms = true;
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

std::optional<FusionCandidate> NormResidualLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    auto site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->kill_requests;
    return candidate;
}

bool NormResidualLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    auto site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::norm_residual);
    sites.bind<Site>(site->root, std::move(*site));
    return true;
}

// GGML_METALIUM_RMS_NORM_SCALE, tri-state: unset takes the device's verdict of the rms_norm_scale path, 1 folds the
// SCALE between an RMS norm and its weight into the weight, 0 keeps the three programs.
static const ggml_metalium_arch_switch g_rms_norm_scale_switch =
    ggml_metalium_env_switch("GGML_METALIUM_RMS_NORM_SCALE");

bool RmsNormScaleLowering::shape(const Site & site) {
    if (site.root == nullptr || site.norm == nullptr || site.x == nullptr || site.scale == nullptr ||
        (site.weight == nullptr) != (site.mul == nullptr)) {
        return false;
    }
    if (site.scale->type != GGML_TYPE_F32 || site.scale->view_src != nullptr || ggml_get_op_params_f32(site.scale, 1) != 0.0f ||
        !std::isfinite(ggml_get_op_params_f32(site.scale, 0))) {
        return false;
    }
    if (site.weight == nullptr) {
#ifdef GGML_METALIUM_HAVE_TTPRM
        const bool have_ttprm = true;
#else
        const bool have_ttprm = false;
#endif
        return site.x->ne[0] != 1 && ggml_metalium_admits_norm_width(GGML_OP_RMS_NORM, site.norm->ne[0], have_ttprm);
    }
    NormAffineLowering::Site weighted;
    weighted.norm = site.norm;
    weighted.x = site.x;
    weighted.weight = site.weight;
    return NormWeightLowering::shape(weighted);
}

std::optional<RmsNormScaleLowering::Site>
RmsNormScaleLowering::match(ggml_tensor * root, const FusionFacts & facts) const {
    static const Pat scale_inside = [] {
        Pat norm = op(GGML_OP_RMS_NORM)
            .bind(&Site::norm)
            .kill()
            .of(any().bind(&Site::x));
        Pat scale = op(GGML_OP_SCALE)
            .bind(&Site::scale)
            .kill()
            .of(norm);
        return any_order(GGML_OP_MUL)
            .bind(&Site::root)
            .bind(&Site::mul)
            .guard(&RmsNormScaleLowering::shape)
            .of(scale, any().bind(&Site::weight));
    }();
    static const Pat scale_outside = [] {
        Pat norm = op(GGML_OP_RMS_NORM)
            .bind(&Site::norm)
            .kill()
            .of(any().bind(&Site::x));
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&Site::mul)
            .kill()
            .of(norm, any().bind(&Site::weight));
        return op(GGML_OP_SCALE)
            .bind(&Site::root)
            .bind(&Site::scale)
            .guard(&RmsNormScaleLowering::shape)
            .of(mul);
    }();

    static const Pat scale_only = [] {
        Pat norm = op(GGML_OP_RMS_NORM)
            .bind(&Site::norm)
            .kill()
            .of(any().bind(&Site::x));
        return op(GGML_OP_SCALE)
            .bind(&Site::root)
            .bind(&Site::scale)
            .guard(&RmsNormScaleLowering::shape)
            .of(norm);
    }();

    if (root == nullptr || (root->op != GGML_OP_MUL && root->op != GGML_OP_SCALE)) {
        return std::nullopt;
    }
    const bool weightless = root->op == GGML_OP_SCALE && root->src[0] != nullptr && root->src[0]->op == GGML_OP_RMS_NORM;
    if (weightless) {
        // a scaled norm whose one reader weights it is that reader's site (the scale-inside form)
        const std::vector<ggml_tensor *> * readers = facts.readers_of(root);
        if (readers != nullptr && readers->size() == 1 && facts.is_private(root) && (*readers)[0]->op == GGML_OP_MUL &&
            match_site<Site>(scale_inside, (*readers)[0])) {
            return std::nullopt;
        }
    }
    auto r = match_site<Site>(root->op == GGML_OP_MUL ? scale_inside : weightless ? scale_only : scale_outside, root);
    const char * reason = nullptr;
    if (!r || facts.admission == nullptr ||
        !ggml_metalium_rms_norm_scale_admits(g_rms_norm_scale_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    const bool marked_swiglu_f32 = root->extra != nullptr && ((const ggml_tensor_extra_metalium *) root->extra)->swiglu_f32;
    if (marked_swiglu_f32) {
        return std::nullopt;
    }
    Site site = std::move(r->site);
    site.kill_requests = std::move(r->kill_requests);
    return site;
}

std::optional<FusionCandidate> RmsNormScaleLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    auto site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->kill_requests;
    return candidate;
}

bool RmsNormScaleLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    auto site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::rms_norm_scale);
    sites.bind<Site>(site->root, std::move(*site));
    return true;
}

// GGML_METALIUM_ADD_ACTIVATION, tri-state: unset takes the device's verdict of the add_activation path, 1 runs an
// activation of a private ADD as the add's post activation, 0 keeps the two programs.
static const ggml_metalium_arch_switch g_add_activation_switch =
    ggml_metalium_env_switch("GGML_METALIUM_ADD_ACTIVATION");

std::optional<AddActLowering::Site> AddActLowering::match(ggml_tensor * u, const FusionFacts & facts) const {
    const auto act = ggml_unary_to_tt_activation(u);
    if (!act || u->src[0] == nullptr || u->src[0]->op != GGML_OP_ADD || u->view_src != nullptr) {
        return std::nullopt;
    }
    ggml_tensor * add = u->src[0];
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (!facts.is_private(add) || add->view_src != nullptr || a == nullptr || b == nullptr || !ggml_are_same_shape(add, u)) {
        return std::nullopt;
    }
    const auto row = [&](const ggml_tensor * t) {
        return t->ne[0] == add->ne[0] && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
    };
    const auto float_type = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16;
    };
    if (!(ggml_are_same_shape(a, b) || (ggml_are_same_shape(a, add) && row(b)) || (ggml_are_same_shape(b, add) && row(a))) ||
        !float_type(a) || !float_type(b) || !float_type(add)) {
        return std::nullopt;
    }
    if (add->extra != nullptr && ((const ggml_tensor_extra_metalium *) add->extra)->swiglu_f32) {
        return std::nullopt;
    }
    const char * reason = nullptr;
    if (facts.admission == nullptr || !ggml_metalium_add_activation_admits(g_add_activation_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    Site site;
    site.root = u;
    site.add = add;
    site.act = *act;
    site.kill_requests = {add};
    return site;
}

std::optional<FusionCandidate> AddActLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                           MetaliumFusionSites &) const {
    auto site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->kill_requests;
    return candidate;
}

bool AddActLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    auto site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::add_activation);
    sites.bind<Site>(site->root, std::move(*site));
    return true;
}

// The ADD's own operands and result dtype (a mixed FLOAT32 / BFLOAT16 pair widened, as the ADD's lowering does), the
// activation applied in the same program before the result is packed.
bool AddActLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                 MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto a = realize_ggml_view(site.add->src[0]);
    auto b = realize_ggml_view(site.add->src[1]);
    metalium_widen_mixed_float_pair(a, b);
    const bool f32 = ctx->index_f32_operands.count(site.root) != 0 || ctx->index_f32_operands.count(site.add) != 0;
    const auto dtype = f32 ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
                           : std::optional<const tt::tt_metal::DataType>{};
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    ggml_metalium_store_tensor(meta, ttnn::add(*a, *b, dtype, meta->memory_config, std::nullopt,
                                               std::vector<ttnn::operations::unary::EltwiseUnaryWithParam>{site.act}));
    return true;
}

bool TtprmNormAffineLowering::shape(const TtprmNormAffineLowering::Site & site) {
    ggml_tensor * nrm = site.norm;
    ggml_tensor * x = site.x;
    ggml_tensor * weight = site.weight;
    ggml_tensor * bias = site.bias;
    if (nrm == nullptr || x == nullptr || weight == nullptr || bias == nullptr) {
        return false;
    }
    if (nrm->op != GGML_OP_NORM || x->ne[0] == 1 || x->ne[0] != nrm->ne[0]) {
        return false;
    }
    const int64_t n = nrm->ne[0];
    if (weight->ne[0] != n || weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (bias->ne[0] != n || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
        return false;
    }
    return bias->op == GGML_OP_NONE;
}

std::optional<TtprmNormAffineLowering::Site>
TtprmNormAffineLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(add);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat norm = op(GGML_OP_NORM)
            .bind(&TtprmNormAffineLowering::Site::norm)
            .kill()
            .of(any().bind(&TtprmNormAffineLowering::Site::x));
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&TtprmNormAffineLowering::Site::mul)
            .kill()
            .of(norm, any().bind(&TtprmNormAffineLowering::Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&TtprmNormAffineLowering::Site::root)
            .guard(&TtprmNormAffineLowering::shape)
            .of(mul, any().bind(&TtprmNormAffineLowering::Site::bias));
    }();

    auto r = match_site<TtprmNormAffineLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }
    TtprmNormAffineLowering::Site site = std::move(r->site);
    site.kill_requests = std::move(r->kill_requests);
    return site;
#endif
}

std::optional<MacLowering::Site>
MacLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
    Site site;
    site.root = add;

    auto post = ggml_unary_to_tt_activation(add);
    if (post) {
        if (add->src[0] == nullptr || add->src[0]->op != GGML_OP_ADD || !facts.is_private(add->src[0])) {
            return std::nullopt;
        }
        site.add = add->src[0];
        site.post_activations.push_back(*post);
        site.kill_requests.push_back(site.add);
    } else if (add != nullptr && add->op == GGML_OP_ADD) {
        site.add = add;
    } else {
        return std::nullopt;
    }

    auto bind = [&](ggml_tensor * lhs, ggml_tensor * rhs) {
        if (lhs == nullptr || rhs == nullptr || lhs->op != GGML_OP_MUL || !facts.is_private(lhs)) {
            return false;
        }
        site.mul = lhs;
        site.a = lhs->src[0];
        site.b = lhs->src[1];
        site.c = rhs;
        site.kill_requests.push_back(lhs);
        return true;
    };
    if (!bind(site.add->src[0], site.add->src[1]) && !bind(site.add->src[1], site.add->src[0])) {
        return std::nullopt;
    }

    auto peel = [&](ggml_tensor *& operand,
                    ggml_tensor *& act_node,
                    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> & activations) {
        auto act = ggml_unary_to_tt_activation(operand);
        if (!act || operand->src[0] == nullptr || !facts.is_private(operand)) {
            return;
        }
        act_node = operand;
        operand = operand->src[0];
        activations.push_back(*act);
        site.kill_requests.push_back(act_node);
    };
    peel(site.a, site.act_a, site.lhs_activations);
    peel(site.b, site.act_b, site.rhs_activations);

    return site;
}

bool ActLowering::linear_shape(const ActLowering::Site & site) {
    return is_linear_bias(site.bias, site.matmul);
}

std::optional<ActLowering::Site>
ActLowering::match(ggml_tensor * u, const FusionFacts & facts) const {
    const char * act = ggml_unary_act_string(u);
    if (act == nullptr) {
        return std::nullopt;
    }
    // GGML_METALIUM_GATE_MUL_ACT (default on): a SIGMOID or TANH whose one reader is a MUL (an attention output gate, a
    // loop controller's gain or forget) is left to mul_activation, which takes it as the multiply's operand activation; here
    // the matmul's program would apply it as a program of its own wherever the matmul's config does not fuse it (3 programs
    // against 2).
    static const bool gate_mul_act = ggml_metalium_env_flag("GGML_METALIUM_GATE_MUL_ACT", true);
    if (gate_mul_act && u->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(u) == GGML_UNARY_OP_TANH) && facts.is_private(u)) {
        const std::vector<ggml_tensor *> * readers = facts.readers_of(u);
        if (readers != nullptr && readers->size() == 1 && (*readers)[0]->op == GGML_OP_MUL) {
            return std::nullopt;
        }
    }

    static const Pat bare = [] {
        Pat matmul = op(GGML_OP_MUL_MAT)
            .bind(&ActLowering::Site::matmul)
            .kill()
            .of(any().bind(&ActLowering::Site::weight), any().bind(&ActLowering::Site::input));
        return op(GGML_OP_UNARY).bind(&ActLowering::Site::root).of(matmul);
    }();

    static const Pat linear = [] {
        Pat matmul = op(GGML_OP_MUL_MAT)
            .bind(&ActLowering::Site::matmul)
            .kill()
            .of(any().bind(&ActLowering::Site::weight), any().bind(&ActLowering::Site::input));
        Pat add = any_order(GGML_OP_ADD)
            .kill()
            .of(matmul, any().bind(&ActLowering::Site::bias));
        return op(GGML_OP_UNARY)
            .bind(&ActLowering::Site::root)
            .guard(&ActLowering::linear_shape)
            .of(add);
    }();

    const Pat * forms[] = { &linear, &bare };
    for (const Pat * pattern : forms) {
        if (auto r = match_site<ActLowering::Site>(*pattern, u)) {
            if (ggml_metalium_holds_gguf(r->site.weight)) {
                return std::nullopt;
            }
            ActLowering::Site site = std::move(r->site);
            site.kill_requests = std::move(r->kill_requests);
            site.act = act;
            site.is_linear = site.bias != nullptr;
            return site;
        }
    }
    return std::nullopt;
}

std::optional<ScaleActLowering::Site>
ScaleActLowering::match(ggml_tensor * u, const FusionFacts & facts) const {
    auto act = ggml_unary_to_tt_activation(u);
    if (!act || u->src[0] == nullptr || u->src[0]->op != GGML_OP_SCALE) {
        return std::nullopt;
    }

    ggml_tensor * scale = u->src[0];
    if (!facts.is_private(scale) || scale->src[0] == nullptr) {
        return std::nullopt;
    }

    std::array<float, 2> params;
    memcpy(params.data(), scale->op_params, sizeof(params));
    if (params[1] != 0.0f) {
        return std::nullopt;
    }

    Site site;
    site.root = u;
    site.x = scale->src[0];
    site.scale = scale;
    site.act = *act;
    site.kill_requests.push_back(scale);
    return site;
}

std::optional<UnaryActLowering::Site>
UnaryActLowering::match(ggml_tensor * u, const FusionFacts & facts) const {
    auto post_act = ggml_unary_to_tt_activation(u);
    if (!post_act || u->src[0] == nullptr) {
        return std::nullopt;
    }

    ggml_tensor * pre = u->src[0];
    auto lhs_act = ggml_unary_to_tt_activation(pre);
    if (!lhs_act || pre->src[0] == nullptr || !facts.is_private(pre)) {
        return std::nullopt;
    }

    Site site;
    site.root = u;
    site.x = pre->src[0];
    site.pre = pre;
    site.lhs_act = *lhs_act;
    site.post_act = *post_act;
    site.kill_requests.push_back(pre);
    return site;
}

std::optional<MulActLowering::Site>
MulActLowering::match(ggml_tensor * mul, const FusionFacts & facts) const {
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->src[0] == nullptr || mul->src[1] == nullptr) {
        return std::nullopt;
    }

    Site site;
    site.root = mul;
    site.a = mul->src[0];
    site.b = mul->src[1];

    auto peel = [&](ggml_tensor *& operand,
                    ggml_tensor *& act_node,
                    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> & activations) {
        auto act = ggml_unary_to_tt_activation(operand);
        if (!act || operand->src[0] == nullptr || !facts.is_private(operand)) {
            return false;
        }
        act_node = operand;
        operand = operand->src[0];
        activations.push_back(*act);
        site.kill_requests.push_back(act_node);
        return true;
    };

    const bool lhs = peel(site.a, site.act_a, site.lhs_activations);
    const bool rhs = peel(site.b, site.act_b, site.rhs_activations);
    if (!lhs && !rhs) {
        return std::nullopt;
    }
    return site;
}

bool L2HeadNormLowering::shape(const L2HeadNormLowering::Site & site) {
    ggml_tensor * l2 = site.root;
    ggml_tensor * mul = site.mul;
    if (l2 == nullptr || mul == nullptr) {
        return false;
    }
    if (l2->ne[1] <= 1 || l2->ne[3] != 1) {
        return false;
    }
    return l2->ne[0] * l2->ne[1] == mul->ne[0] && mul->ne[1] == l2->ne[2];
}

std::optional<L2HeadNormLowering::Site>
L2HeadNormLowering::match(ggml_tensor * l2, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(l2);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat mul = op(GGML_OP_MUL)
            .bind(&L2HeadNormLowering::Site::mul)
            .kill()
            .of(any().bind(&L2HeadNormLowering::Site::a), any().bind(&L2HeadNormLowering::Site::b));
        Pat reshape = op(GGML_OP_RESHAPE).of(mul);
        return op(GGML_OP_L2_NORM)
            .bind(&L2HeadNormLowering::Site::root)
            .guard(&L2HeadNormLowering::shape)
            .of(reshape);
    }();

    auto r = match_site<L2HeadNormLowering::Site>(pattern, l2);
    if (!r) {
        return std::nullopt;
    }
    L2HeadNormLowering::Site site = std::move(r->site);
    site.head_size = site.root->ne[0];
    site.head_count = site.root->ne[1];
    memcpy(&site.eps, site.root->op_params, sizeof(site.eps));
    site.kill_requests = std::move(r->kill_requests);
    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.root->ne[2];
    const int64_t n_embd = hs * hc;

    auto is_private = [&](const ggml_tensor * n) { return facts.is_private(n); };
    auto request_kill = [&](ggml_tensor * n) {
        if (n != nullptr && std::find(site.kill_requests.begin(), site.kill_requests.end(), n) == site.kill_requests.end()) {
            site.kill_requests.push_back(n);
        }
    };
    auto request_leaf_relayout = [&](ggml_tensor * operand) {
        if (operand == nullptr || !facts.is_private(operand)) {
            return;
        }
        ViewChain chain = analyze_view_chain(operand, hs, hc, nt, is_private, /*is_root=*/false);
        if (chain.kind != ViewChain::Leaf) {
            return;
        }
        for (ggml_tensor * n : chain.absorbed) {
            request_kill(n);
        }
        if (chain.leaf.target != operand) {
            request_kill(operand);
        }
        if (is_flat_head_reshape(operand, n_embd, nt)) {
            request_kill(operand);
        }
    };
    request_leaf_relayout(site.a);
    request_leaf_relayout(site.b);
    return site;
#endif
}

bool HeadNormLowering::shape(const HeadNormLowering::Site & site) {
    ggml_tensor * nrm = site.root;
    ggml_tensor * x = site.x;
    if (nrm == nullptr || x == nullptr) {
        return false;
    }
    if (nrm->ne[1] <= 1 || nrm->ne[3] != 1) {
        return false;
    }
    return ggml_nelements(x) == nrm->ne[0] * nrm->ne[1] * nrm->ne[2];
}

std::optional<HeadNormLowering::Site>
HeadNormLowering::match(ggml_tensor * nrm, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(nrm);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat reshape = op(GGML_OP_RESHAPE).of(any().bind(&HeadNormLowering::Site::x));
        return op(GGML_OP_NORM)
            .bind(&HeadNormLowering::Site::root)
            .guard(&HeadNormLowering::shape)
            .of(reshape);
    }();

    auto r = match_site<HeadNormLowering::Site>(pattern, nrm);
    if (!r) {
        return std::nullopt;
    }
    HeadNormLowering::Site site = std::move(r->site);
    site.head_size = site.root->ne[0];
    site.head_count = site.root->ne[1];
    memcpy(&site.eps, site.root->op_params, sizeof(site.eps));
    return site;
#endif
}

bool HeadAffineLowering::shape(const HeadAffineLowering::Site & site) {
    ggml_tensor * add = site.root;
    ggml_tensor * x = site.x;
    ggml_tensor * nrm = site.norm;
    ggml_tensor * norm_flat = site.norm_flat;
    ggml_tensor * weight = site.weight;
    ggml_tensor * bias = site.bias;
    if (add == nullptr || x == nullptr || nrm == nullptr || norm_flat == nullptr ||
        weight == nullptr || bias == nullptr) {
        return false;
    }
    const int64_t hs = nrm->ne[0];
    const int64_t hc = nrm->ne[1];
    const int64_t nt = nrm->ne[2];
    const int64_t n_embd = hs * hc;
    if (hc <= 1 || nrm->ne[3] != 1) {
        return false;
    }
    if (norm_flat->ne[0] != n_embd || norm_flat->ne[1] != nt) {
        return false;
    }
    if (weight->ne[0] != n_embd || weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return false;
    }
    if (bias->ne[0] != n_embd || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
        bias->op != GGML_OP_NONE) {
        return false;
    }
    return ggml_nelements(x) == n_embd * nt;
}

std::optional<HeadAffineLowering::Site>
HeadAffineLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(add);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    GGML_UNUSED(facts);
    static const Pat pattern = [] {
        Pat reshape_h = op(GGML_OP_RESHAPE)
            .bind(&HeadAffineLowering::Site::reshape_h)
            .kill()
            .of(any().bind(&HeadAffineLowering::Site::x));
        Pat norm = op(GGML_OP_NORM)
            .bind(&HeadAffineLowering::Site::norm)
            .kill()
            .of(reshape_h);
        Pat norm_flat = op(GGML_OP_RESHAPE)
            .bind(&HeadAffineLowering::Site::norm_flat)
            .kill()
            .of(norm);
        Pat mul = any_order(GGML_OP_MUL)
            .bind(&HeadAffineLowering::Site::mul)
            .kill()
            .of(norm_flat, any().bind(&HeadAffineLowering::Site::weight));
        return any_order(GGML_OP_ADD)
            .bind(&HeadAffineLowering::Site::root)
            .guard(&HeadAffineLowering::shape)
            .of(mul, any().bind(&HeadAffineLowering::Site::bias));
    }();

    auto r = match_site<HeadAffineLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }
    HeadAffineLowering::Site site = std::move(r->site);
    site.head_size = site.norm->ne[0];
    site.head_count = site.norm->ne[1];
    memcpy(&site.eps, site.norm->op_params, sizeof(site.eps));
    site.kill_requests = std::move(r->kill_requests);
    return site;
#endif
}

bool RkGateLowering::shape(const RkGateLowering::Site & site) {
    ggml_tensor * add = site.root;
    ggml_tensor * cur = site.cur;
    ggml_tensor * r   = site.r;
    ggml_tensor * k   = site.k;
    ggml_tensor * v   = site.v;
    ggml_tensor * rkw = site.r_k;
    ggml_tensor * rk  = site.rk;
    if (add == nullptr || cur == nullptr || r == nullptr || k == nullptr ||
        v == nullptr || rkw == nullptr || rk == nullptr) {
        return false;
    }

    const int64_t n_embd = add->ne[0];
    const int64_t nt     = add->ne[1];
    if (add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }

    const int64_t hs = v->ne[0];
    const int64_t hc = v->ne[1];
    if (hc <= 1 || hs * hc != n_embd || v->ne[2] != nt) {
        return false;
    }
    if (k->ne[0] != hs || k->ne[1] != hc || r->ne[0] != hs || r->ne[1] != hc) {
        return false;
    }
    if (rk->ne[0] != 1 || rk->ne[1] != hc || rkw->ne[0] != hs || rkw->ne[1] != hc) {
        return false;
    }
    return true;
}

std::optional<RkGateLowering::Site>
RkGateLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(add);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    static const Pat pattern = [] {
        Pat k = any().bind(&RkGateLowering::Site::k);
        Pat r = any().bind(&RkGateLowering::Site::r);
        Pat r_k = any().bind(&RkGateLowering::Site::r_k);
        Pat v = any().bind(&RkGateLowering::Site::v);
        Pat cur = any().collect_ttprm_view(&RkGateLowering::Site::cur, &RkGateLowering::Site::cur_ttprm_view);
        Pat mul_kr = any_order(GGML_OP_MUL)
            .bind(&RkGateLowering::Site::mul_kr)
            .kill()
            .of(k, r);
        Pat mul_kr_rk = any_order(GGML_OP_MUL)
            .bind(&RkGateLowering::Site::mul_kr_rk)
            .kill()
            .of(mul_kr, r_k);
        Pat rk = op(GGML_OP_SUM_ROWS)
            .bind(&RkGateLowering::Site::rk)
            .kill()
            .of(mul_kr_rk);
        Pat mul_v_rk = any_order(GGML_OP_MUL)
            .bind(&RkGateLowering::Site::mul_v_rk)
            .kill()
            .of(v, rk);
        Pat reshape = op(GGML_OP_RESHAPE)
            .bind(&RkGateLowering::Site::reshape)
            .kill()
            .of(mul_v_rk);
        return any_order(GGML_OP_ADD)
            .bind(&RkGateLowering::Site::root)
            .guard(&RkGateLowering::shape)
            .of(cur, reshape);
    }();

    auto r = match_site<RkGateLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }

    RkGateLowering::Site site = std::move(r->site);
    site.kill_requests = std::move(r->kill_requests);
    site.head_size = site.v->ne[0];
    site.head_count = site.v->ne[1];
    const int64_t nt = site.root->ne[1];
    if (site.cur_ttprm_view && facts.is_private(site.cur) && (site.head_count % 32) == 0) {
        auto is_private = [&](const ggml_tensor * n) {
            return facts.is_private(n);
        };
        ViewChain cur_chain = analyze_view_chain(site.cur, site.head_size, site.head_count, nt, is_private);
        if (cur_chain.kind != ViewChain::Leaf) {
            site.absorb_cur = true;
            for (ggml_tensor * n : cur_chain.absorbed) {
                site.kill_requests.push_back(n);
            }
        }
    }
    return site;
#endif
}

bool KUpdateLowering::shape(const KUpdateLowering::Site & site) {
    ggml_tensor * add = site.root;
    ggml_tensor * k   = site.k;
    ggml_tensor * a   = site.a;
    ggml_tensor * k_a = site.k_a;
    ggml_tensor * ka  = site.ka;
    if (add == nullptr || k == nullptr || a == nullptr || k_a == nullptr || ka == nullptr) {
        return false;
    }
    const int64_t n_embd = add->ne[0];
    const int64_t nt     = add->ne[1];
    if (add->ne[2] != 1 || add->ne[3] != 1 || n_embd % 64 != 0) {
        return false;
    }
    const int64_t hc = n_embd / 64;
    if (hc <= 1 || hc % 32 != 0) {
        return false;
    }
    auto flat = [&](const ggml_tensor * x) {
        return x != nullptr && x->ne[0] == n_embd && x->ne[1] == nt && x->ne[2] == 1 && x->ne[3] == 1;
    };
    if (!flat(k) || !flat(a) || !flat(ka)) {
        return false;
    }
    return k_a->ne[0] == n_embd && k_a->ne[1] == 1 && k_a->ne[2] == 1 && k_a->ne[3] == 1;
}

std::optional<KUpdateLowering::Site>
KUpdateLowering::match(ggml_tensor * add, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(add);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    static const Pat pattern = [] {
        Pat k = any().bind(&KUpdateLowering::Site::k);
        Pat ka = any_order(GGML_OP_MUL)
            .bind(&KUpdateLowering::Site::ka)
            .of(k, any().bind(&KUpdateLowering::Site::k_a));
        Pat mul_a_ka = any_order(GGML_OP_MUL)
            .bind(&KUpdateLowering::Site::mul_a_ka)
            .kill()
            .of(any().bind(&KUpdateLowering::Site::a), ka);
        Pat sub = op(GGML_OP_SUB)
            .bind(&KUpdateLowering::Site::sub)
            .kill()
            .of(mul_a_ka, ka);
        return any_order(GGML_OP_ADD)
            .bind(&KUpdateLowering::Site::root)
            .guard(&KUpdateLowering::shape)
            .of(k, sub);
    }();

    auto r = match_site<KUpdateLowering::Site>(pattern, add);
    if (!r) {
        return std::nullopt;
    }
    KUpdateLowering::Site site = std::move(r->site);
    if (facts.uses == nullptr) {
        return std::nullopt;
    }
    const auto uses_it = facts.uses->find(site.ka);
    if (uses_it == facts.uses->end() || uses_it->second != 2) {
        return std::nullopt;
    }
    site.kill_requests = std::move(r->kill_requests);
    site.internal_kill_requests.push_back(site.ka);
    site.head_size = 64;
    site.head_count = site.root->ne[0] / site.head_size;
    return site;
#endif
}

std::optional<FusionCandidate>
KUpdateLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites &) const {
    auto site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->kill_requests;
    candidate.internal_kill_requests = site->internal_kill_requests;
    return candidate;
}

bool KUpdateLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    auto site = match(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(site->root, std::move(*site));
    return true;
}

bool KUpdateLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                  MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    return found != nullptr && apply(ctx, *found);
}

bool ElemwiseViewLowering::shape(const ElemwiseViewLowering::Site & site) {
    ggml_tensor * op_node = site.op_node;
    ggml_tensor * a = site.a;
    ggml_tensor * b = site.b;
    if (op_node == nullptr || a == nullptr || b == nullptr) {
        return false;
    }
    if (op_node->ne[3] != 1) {
        return false;
    }
    const int64_t hs = op_node->ne[0];
    const int64_t hc = op_node->ne[1];
    const int64_t nt = op_node->ne[2];
    if (hc <= 1) {
        return false;
    }
    auto operand_ok = [&](const ggml_tensor * x) {
        return x != nullptr && x->ne[0] == hs && x->ne[1] == hc && x->ne[2] == nt && x->ne[3] == 1;
    };
    if (!operand_ok(a) || !operand_ok(b)) {
        return false;
    }
    return true;
}

std::optional<ElemwiseViewLowering::Site>
ElemwiseViewLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
#ifndef GGML_METALIUM_HAVE_TTPRM
    GGML_UNUSED(node);
    GGML_UNUSED(facts);
    return std::nullopt;
#else
    if (!is_elemwise_op(node) || node->src[0] == nullptr || node->src[1] == nullptr) {
        return std::nullopt;
    }

    Site site;
    site.root       = node;
    site.op_node    = node;
    site.a          = node->src[0];
    site.b          = node->src[1];
    site.op         = (int32_t) node->op;
    site.head_size  = node->ne[0];
    site.head_count = node->ne[1];
    if (!shape(site)) {
        return std::nullopt;
    }

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.op_node->ne[2];
    const int64_t n_embd = hs * hc;

    auto is_private = [&](const ggml_tensor * n) { return facts.is_private(n); };
    ViewChain a_chain = analyze_view_chain(site.a, hs, hc, nt, is_private, /*is_root=*/false);
    ViewChain b_chain = analyze_view_chain(site.b, hs, hc, nt, is_private, /*is_root=*/false);

    auto request_kill = [&](ggml_tensor * n) {
        if (n == nullptr) {
            return;
        }
        if (std::find(site.kill_requests.begin(), site.kill_requests.end(), n) == site.kill_requests.end()) {
            site.kill_requests.push_back(n);
        }
    };
    auto request_absorbed = [&](ggml_tensor * operand, const ViewChain & chain) {
        for (ggml_tensor * n : chain.absorbed) {
            request_kill(n);
        }
        if (chain.kind == ViewChain::Leaf && chain.leaf.target != operand) {
            request_kill(operand);
        }
        if (is_flat_head_reshape(operand, n_embd, nt)) {
            request_kill(operand);
        }
    };
    request_absorbed(site.a, a_chain);
    request_absorbed(site.b, b_chain);

    if (site.kill_requests.empty()) {
        return std::nullopt;
    }
    return site;
#endif
}

std::optional<ggml_metalium_moe_ffn>
MoeComputeLowering::site_of(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) {
    if (facts.admission == nullptr) {
        return std::nullopt;
    }
    std::optional<ggml_metalium_moe_ffn> site = ggml_metalium_moe_match_ffn(
        node, [&](const ggml_tensor * t) { return facts.readers(t); }, ggml_metalium_tensor_store, ggml_metalium_tp_reduce_scatter_source,
        ggml_metalium_expert_records);
    if (!site) {
        return std::nullopt;
    }
    const char * reason = ggml_metalium_moe_compute_refusal(*site, g_moe_compute_switch, *facts.admission, GGML_METALIUM_MOE_COMPUTE_LOWERED);
    if (reason == nullptr && site->has_bias && !g_moe_compute_biased) {
        reason = GGML_METALIUM_MOE_COMPUTE_BIAS_REFUSAL;
    }
    if (reason == nullptr) {
        reason = facts.moe_compute_device_refusal(*site);
    }
    if (reason != nullptr && facts.admission->print_taken && sites.firstReport(reason)) {
        GGML_LOG_INFO("Metalium: MoE FFN H %lld ff %lld E %lld k %lld %s%s%s, stores %s/%s/%s keeps its per-op nodes: %s\n",
                (long long) site->hidden, (long long) site->ff, (long long) site->experts, (long long) site->k,
                site->situ ? "SITU" : ggml_glu_op_name(site->glu), site->fused ? ", fused gate_up" : "", site->has_bias ? ", biased" : "",
                ggml_metalium_store_name(site->gate_store), ggml_metalium_store_name(site->up_store),
                ggml_metalium_store_name(site->down_store), reason);
    }
    if (reason != nullptr) {
        for (const ggml_tensor * stack : { site->gate.stack, site->up.stack, site->down.stack }) {
            metalium_scaled_stack_refused(stack, reason);
        }
        return std::nullopt;
    }
    return site;
}

// GGML_METALIUM_MOE_COMPUTE_CHAIN (default on): the ADD that alone reads a moe_compute site's slot sum, with a term of
// its shape, runs in the site's weighted sum (moe_rows_wsum.hpp), the sum and the term added in FP32 and rounded once.
static const bool g_moe_compute_chain = ggml_metalium_env_flag("GGML_METALIUM_MOE_COMPUTE_CHAIN", true);

std::optional<MoeComputeLowering::Chain>
MoeComputeLowering::chain_of(ggml_tensor * sum_root, const FusionFacts & facts) {
    if (!g_moe_compute_chain || sum_root == nullptr || !facts.is_private(sum_root)) {
        return std::nullopt;
    }
    const std::vector<ggml_tensor *> * readers = facts.readers_of(sum_root);
    if (readers == nullptr || readers->size() != 1) {
        return std::nullopt;
    }
    ggml_tensor * add = readers->front();
    if (add == nullptr || add->op != GGML_OP_ADD || add->view_src != nullptr || add->src[0] == add->src[1]) {
        return std::nullopt;
    }
    ggml_tensor * term = add->src[0] == sum_root ? add->src[1] : add->src[1] == sum_root ? add->src[0] : nullptr;
    if (term == nullptr || term->op == GGML_OP_NONE || term->op == GGML_OP_MUL_MAT || !ggml_are_same_shape(term, add) ||
        !ggml_are_same_shape(sum_root, add) ||
        (term->type != GGML_TYPE_F32 && term->type != GGML_TYPE_BF16 && term->type != GGML_TYPE_F16)) {
        return std::nullopt;
    }
    return Chain{add, term};
}

std::optional<FusionCandidate>
MoeComputeLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    if (node->op == GGML_OP_ADD) {
        // an ADD after a site's slot sum: the site rooted here
        for (int i = 0; i < 2; i++) {
            ggml_tensor * inner = node->src[i];
            const std::optional<Chain> chain = inner != nullptr ? chain_of(inner, facts) : std::nullopt;
            if (!chain || chain->add != node) {
                continue;
            }
            const std::optional<ggml_metalium_moe_ffn> site = site_of(inner, facts, sites);
            if (!site || site->collective != nullptr) {
                continue;   // an ADD inside a slot sum reads the one before it alone too; a chip's slice is claimed alone
            }
            FusionCandidate candidate;
            candidate.kill_requests = site->kill;
            candidate.kill_requests.push_back(inner);
            candidate.internal_kill_requests = site->internal;
            return candidate;
        }
    }
    const std::optional<ggml_metalium_moe_ffn> site = site_of(node, facts, sites);
    if (!site || (site->collective == nullptr && chain_of(node, facts))) {
        return std::nullopt;   // a slot sum whose ADD takes it is claimed at the ADD
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->kill;
    candidate.internal_kill_requests = site->internal;
    return candidate;
}

bool MoeComputeLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    // the plan's claim, matched again on this pass's nodes; the path marks when the root runs
    Site claim;
    const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
    std::optional<ggml_metalium_moe_ffn> site;
    if (node->op == GGML_OP_ADD) {
        // an ADD after a site's slot sum (an ADD inside a slot sum reads the one before it alone too, but is no site's)
        for (int i = 0; i < 2 && !site; i++) {
            const std::optional<Chain> chain = node->src[i] != nullptr ? chain_of(node->src[i], facts) : std::nullopt;
            if (chain && chain->add == node) {
                site = ggml_metalium_moe_match_ffn(node->src[i], uses, ggml_metalium_tensor_store, ggml_metalium_tp_reduce_scatter_source,
                                                   ggml_metalium_expert_records);
                if (site && site->collective != nullptr) {
                    site.reset();   // the sum of a chip's slice is claimed at its root; the ADD runs after the collective
                } else if (site) {
                    claim.add = chain->add;
                    claim.term = chain->term;
                }
            }
        }
    }
    if (!site) {
        site = ggml_metalium_moe_match_ffn(node, uses, ggml_metalium_tensor_store, ggml_metalium_tp_reduce_scatter_source,
                                           ggml_metalium_expert_records);
    }
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::moe_compute);
    }
    // the router program writes the ids in the op's form too (TopkMoeLowering reads the mark)
    const ggml_tensor * ids = site->ids->view_src != nullptr ? site->ids->view_src : site->ids;
    if (ids->op == GGML_OP_ARGSORT) {
        sites.mark(ids);
    }
    claim.ffn = std::move(*site);
    sites.bind<Site>(node, std::move(claim));
    return true;
}

// The weighted sum in BFLOAT16, or with the ADD's term in the dtype the ADD would have produced (FLOAT32 where the term
// or the ADD's operands are).
bool MoeComputeLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                     MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    using tt::tt_metal::DataType;
    const Site & claim = *found;
    const ggml_metalium_moe_ffn & site = claim.ffn;
    ggml_tensor * root = claim.add != nullptr ? claim.add : site.sum.root;
    GGML_METALIUM_OP_SANITY_CHECK(root);
    std::optional<ttnn::Tensor> term;
    DataType dtype = DataType::BFLOAT16;
    if (claim.term != nullptr) {
        ttnn::Tensor t = *realize_ggml_view(claim.term);
        if (t.dtype() != DataType::FLOAT32 && t.dtype() != DataType::BFLOAT16) {
            t = ttnn::typecast(t, DataType::FLOAT32);
        }
        if (t.layout() != tt::tt_metal::Layout::TILE) {
            t = ttnn::to_layout(t, tt::tt_metal::Layout::TILE);
        }
        if (t.is_sharded()) {
            t = ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG);
        }
        const ttnn::Shape shape({1, 1, static_cast<uint32_t>(site.tokens), static_cast<uint32_t>(site.hidden)});
        term = t.logical_shape() == shape ? t : ttnn::reshape(t, shape);
        dtype = t.dtype() == DataType::FLOAT32 || ctx->index_f32_operands.count(root) != 0 ? DataType::FLOAT32 : DataType::BFLOAT16;
    }
    const ttnn::Tensor sum = ggml_metalium_moe_compute(ctx, site, term, dtype);
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) root->extra, reshape_tt_tensor_into_ggml(sum, root));
    return true;
}

std::optional<FusionCandidate>
MoeGluGroupsLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    if (facts.admission == nullptr || node == nullptr || node->op != GGML_OP_GLU) {
        return std::nullopt;
    }
    // the compiler's plan of the GLU node (moe-ffn.hpp)
    const char * reason = nullptr;
    const std::optional<ggml_metalium_moe_glu_groups> site = ggml_metalium_moe_glu_groups_plan(node,
        [&](const ggml_tensor * t) { return facts.readers(t); }, reader_of(facts), metalium_moe_glu_groups_switch(), *facts.admission, &reason,
        moe_groups_bias_seen(facts));
    if (!site) {
        if (reason != nullptr && facts.admission->print_taken && sites.firstReport(reason)) {
            GGML_LOG_INFO("Metalium: MoE GLU %s n %lld k %lld T %lld keeps the per-op GLU (moe_glu_groups): %s\n",
                    ggml_glu_op_name(ggml_get_glu_op(node)), (long long) node->ne[0], (long long) node->ne[1],
                    (long long) node->ne[2], reason);
        }
        return std::nullopt;
    }
    FusionCandidate candidate;
    for (ggml_tensor * view : { site->gate_view, site->up_view }) {
        if (view != nullptr) {
            candidate.kill_requests.push_back(view);
        }
    }
    candidate.group_rows_requests.push_back(site->gate);
    if (site->up != site->gate) {
        candidate.group_rows_requests.push_back(site->up);
    }
    if (site->gate_bias != nullptr) {
        candidate.bias_requests.emplace_back(site->gate, site->gate_bias);
    }
    if (site->up_bias != nullptr) {
        candidate.bias_requests.emplace_back(site->up, site->up_bias);
    }
    return candidate;
}

bool MoeGluGroupsLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    std::optional<ggml_metalium_moe_glu_groups> site = site_of(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(node, *site);
    return true;
}

// Each call's GLU on the gate / up products in the groups' order: the same program, operands and dtype as the per-op GLU
// on the realized views (ggml_metalium_glu_of), over the tiles of the call's groups; a row no pair names is zero in both
// products and so in the result.
bool MoeGluGroupsLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const ggml_metalium_moe_glu_groups & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.glu);
    // a biased projection's rows come through its ADD_ID (moe_groups_bias)
    auto * gate_meta = (ggml_tensor_extra_metalium *) (site.gate_bias != nullptr ? site.gate_bias : site.gate)->extra;
    auto * up_meta = (ggml_tensor_extra_metalium *) (site.up_bias != nullptr ? site.up_bias : site.up)->extra;
    auto * glu_meta = (ggml_tensor_extra_metalium *) site.glu->extra;
    const std::shared_ptr<ggml_metalium_group_rows> gate_rows = gate_meta != nullptr ? gate_meta->group_rows : nullptr;
    const std::shared_ptr<ggml_metalium_group_rows> up_rows = up_meta != nullptr ? up_meta->group_rows : nullptr;
    const bool grouped = gate_rows != nullptr && up_rows != nullptr && gate_rows->ids == up_rows->ids &&
        gate_rows->calls == up_rows->calls && gate_rows->per_call == up_rows->per_call && gate_rows->height == up_rows->height &&
        gate_rows->slabs.size() == gate_rows->calls &&
        up_rows->slabs.size() == up_rows->calls;
    const char * why = grouped ? nullptr : gate_rows == nullptr || up_rows == nullptr
        ? "a gate or up MUL_MAT_ID took another form" : "the gate and up plans differ";
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    if (glu_meta != nullptr && admission.print_taken &&
        sites.firstReport(std::to_string(site.glu->ne[0]) + " " + std::to_string(site.glu->ne[1]) + " " + std::to_string(site.glu->ne[2]) +
                         " " + (why == nullptr ? "" : why))) {
        GGML_LOG_INFO("Metalium: MoE GLU %s n %lld k %lld T %lld %s%s\n", ggml_glu_op_name(ggml_get_glu_op(site.glu)),
                (long long) site.glu->ne[0], (long long) site.glu->ne[1], (long long) site.glu->ne[2],
                grouped ? "runs on the expert groups' product tiles" : "keeps the per-op GLU (moe_glu_groups): ", why == nullptr ? "" : why);
    }
    if (!grouped) {
        for (ggml_tensor_extra_metalium * meta : { gate_meta, up_meta }) {
            if (meta != nullptr && meta->group_rows != nullptr) {
                const std::shared_ptr<ggml_metalium_group_rows> rows = meta->group_rows;
                ggml_metalium_store_tensor(meta, ggml_metalium_group_rows_tensor(*rows));
            }
        }
        ggml_metalium_run_glu(ctx, site.glu);
        return true;
    }
    admission.mark_taken(ggml_metalium_arch_path::moe_glu_groups);
    const uint32_t width = static_cast<uint32_t>(site.glu->ne[0]);
    auto result = std::make_shared<ggml_metalium_group_rows>(*gate_rows);
    result->slabs.clear();
    result->width = width;
    for (uint32_t call = 0; call < gate_rows->calls; ++call) {
        const ttnn::Tensor gate = site.gate_view != nullptr
            ? ggml_metalium_group_rows_columns(gate_rows->slabs[call], static_cast<uint32_t>(site.gate_column), width) : gate_rows->slabs[call];
        const ttnn::Tensor up = site.up_view != nullptr
            ? ggml_metalium_group_rows_columns(up_rows->slabs[call], static_cast<uint32_t>(site.up_column), width) : up_rows->slabs[call];
        result->slabs.push_back(ggml_metalium_glu_of(admission, site.glu, gate, up));
    }
    gate_meta->group_rows.reset();
    up_meta->group_rows.reset();
    glu_meta->tensor.reset();
    glu_meta->group_rows = std::move(result);
    return true;
}

std::optional<FusionCandidate>
MoeSlabDecodeLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    if (facts.admission == nullptr || node == nullptr || node->op != GGML_OP_GLU) {
        return std::nullopt;
    }
    const char * reason = nullptr;
    const std::optional<ggml_metalium_moe_slab_decode> site = ggml_metalium_moe_slab_decode_plan(node,
        [&](const ggml_tensor * t) { return facts.readers(t); }, reader_of(facts), g_moe_slab_decode_switch, *facts.admission, &reason);
    if (!site) {
        if (reason != nullptr && facts.admission->print_taken && sites.firstReport(reason)) {
            GGML_LOG_INFO("Metalium: MoE GLU %s n %lld k %lld T %lld keeps the per-op products (moe_slab_decode): %s\n",
                    ggml_glu_op_name(ggml_get_glu_op(node)), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                    reason);
        }
        return std::nullopt;
    }
    FusionCandidate candidate;
    for (ggml_tensor * view : { site->gate_view, site->up_view }) {
        if (view != nullptr) {
            candidate.kill_requests.push_back(view);
        }
    }
    candidate.expert_slab_requests = site->slabs;
    return candidate;
}

bool MoeSlabDecodeLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                       MetaliumFusionSites & sites) const {
    std::optional<ggml_metalium_moe_slab_decode> site = site_of(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

// The GLU on the gate / up slabs: the same program, operands and dtype as the per-op GLU on the realized products
// (ggml_metalium_glu_of), over one tile row a slot; the down reads the result as its A.
bool MoeSlabDecodeLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                        MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const ggml_metalium_moe_slab_decode & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.glu);
    const auto meta = [](const ggml_tensor * t) { return static_cast<ggml_tensor_extra_metalium *>(t->extra); };
    ggml_tensor * gate_src = site.gate.out();
    ggml_tensor * up_src = site.up_view != nullptr ? gate_src : site.up.out();
    const bool slabbed = meta(gate_src) != nullptr && meta(gate_src)->expert_slab && meta(up_src) != nullptr && meta(up_src)->expert_slab;
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    if (admission.print_taken &&
        sites.firstReport(std::to_string(site.glu->ne[0]) + " " + std::to_string(site.glu->ne[1]) + " " + std::to_string(site.glu->ne[2]) +
                         (slabbed ? " slab" : ""))) {
        GGML_LOG_INFO("Metalium: MoE GLU %s n %lld k %lld T %lld %s\n", ggml_glu_op_name(ggml_get_glu_op(site.glu)),
                (long long) site.glu->ne[0], (long long) site.glu->ne[1], (long long) site.glu->ne[2],
                slabbed ? "runs on the sparse matmul's slabs" : "keeps the per-op products (moe_slab_decode): a projection took another form");
    }
    if (!slabbed) {
        ggml_metalium_run_glu(ctx, site.glu);
        return true;
    }
    admission.mark_taken(ggml_metalium_arch_path::moe_slab_decode);
    const uint32_t width = static_cast<uint32_t>(site.glu->ne[0]), slots = static_cast<uint32_t>(site.glu->ne[1]);
    const auto half = [&](const ttnn::Tensor & slab, int64_t column) {
        const uint32_t first = static_cast<uint32_t>(column);
        return ttnn::slice(slab, ttsl::SmallVector<uint32_t>{0, 0, 0, first}, ttsl::SmallVector<uint32_t>{1, slots, 1, first + width},
                           ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    const ttnn::Tensor & gate_slab = *meta(gate_src)->tensor;
    const ttnn::Tensor & up_slab = *meta(up_src)->tensor;
    const ttnn::Tensor gate = site.gate_view != nullptr ? half(gate_slab, site.gate_column) : gate_slab;
    const ttnn::Tensor up = site.up_view != nullptr ? half(up_slab, site.up_column) : up_slab;
    ttnn::Tensor result = ggml_metalium_glu_of(admission, site.glu, gate, up);
    meta(gate_src)->tensor.reset();
    meta(gate_src)->expert_slab = false;
    meta(up_src)->tensor.reset();
    meta(up_src)->expert_slab = false;
    ggml_metalium_store_expert_slab(meta(site.glu), std::move(result));
    return true;
}

std::optional<FusionCandidate>
GgufGluLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites &) const {
    const std::optional<Site> site = site_of(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = {site->gate_view, site->up_view};
    candidate.internal_kill_requests = {site->product};
    return candidate;
}

bool GgufGluLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = site_of(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(node, *site);
    return true;
}

bool GgufGluLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.glu);
    const char * why = ggml_metalium_gguf_glu_run(ctx, site.glu, site.product);
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    if (admission.print_taken &&
        sites.firstReport(std::string("gguf_glu ") + std::to_string(site.glu->ne[0]) + " " + std::to_string(site.glu->ne[1]) +
                          " " + (why == nullptr ? "" : why))) {
        GGML_LOG_INFO("Metalium: GLU %s n %lld rows %lld over %s %s%s\n", ggml_glu_op_name(ggml_get_glu_op(site.glu)),
                (long long) site.glu->ne[0], (long long) site.glu->ne[1], ggml_op_name(site.product->op),
                why == nullptr ? "runs in the GGUF op's epilogue (gguf_glu)" : "runs per op (gguf_glu): ", why == nullptr ? "" : why);
    }
    if (why == nullptr) {
        return true;
    }
    if (site.product->op == GGML_OP_MUL_MAT_ID) {
        ggml_backend_metalium_mul_mat_id(ctx, site.product);
        metalium_mul_mat_id_zero_skipped(site.product);
    } else {
        ggml_metalium_run_mul_mat(ctx, site.product);
    }
    ggml_metalium_run_glu(ctx, site.glu);
    static_cast<ggml_tensor_extra_metalium *>(site.product->extra)->tensor.reset();
    return true;
}

std::optional<FusionCandidate>
TopkMoeLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites &) const {
    if (node->op != GGML_OP_ARGSORT || facts.admission == nullptr ||
        ggml_metalium_topk_moe_refusal(metalium_topk_moe_switch(), *facts.admission) != nullptr) {
        return std::nullopt;
    }
    const std::optional<ggml_metalium_topk_moe_site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.internal_kill_requests = site->inner;
    candidate.root_writes.push_back(site->weights);
    return candidate;
}

bool TopkMoeLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<ggml_metalium_topk_moe_site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::topk_moe);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

// The logits as the program's [1, 1, T, E] interleaved TILE operand, FLOAT32 or BFLOAT16 as they are held; the bias as
// its uploaded FLOAT32 values in one [1, 1, 1, E] TILE row.
bool TopkMoeLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                  MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const ggml_metalium_topk_moe_site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.head.argsort);
    GGML_METALIUM_OP_SANITY_CHECK(site.weights);
    using tt::tt_metal::DataType;
    const auto operand = [](ttnn::Tensor t, uint32_t rows, uint32_t width) {
        if (t.dtype() != DataType::FLOAT32 && t.dtype() != DataType::BFLOAT16) {
            t = ttnn::typecast(t, DataType::FLOAT32);
        }
        if (t.layout() != tt::tt_metal::Layout::TILE) {
            t = ttnn::to_layout(t, tt::tt_metal::Layout::TILE);
        }
        if (t.is_sharded() || t.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM) {
            t = ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG);
        }
        const ttnn::Shape shape({1, 1, rows, width});
        return t.logical_shape() == shape ? t : ttnn::reshape(t, shape);
    };
    const uint32_t experts = static_cast<uint32_t>(site.experts), tokens = static_cast<uint32_t>(site.tokens);
    const ttnn::Tensor logits = operand(*realize_ggml_view(site.head.logits), tokens, experts);
    std::optional<ttnn::Tensor> bias;
    if (site.head.bias != nullptr) {
        ttnn::Tensor b = operand(*ggml_metalium_index_f32_operand(site.head.bias, realize_ggml_view(site.head.bias)), 1, experts);
        bias = b.dtype() == DataType::FLOAT32 ? b : ttnn::typecast(b, DataType::FLOAT32);
    }
    const MetaliumFusionSites * compute_sites = ctx != nullptr && ctx->compiler != nullptr ? ctx->compiler->plannedSites("moe_compute") : nullptr;
    // GGML_METALIUM_TOPK_IDS_STICK (default on): at one token the program also writes the ids as the UINT16 stick a
    // MUL_MAT_ID reads (metalium_mul_mat_id_stick), so no typecast and untilize make it
    static const bool ids_stick = ggml_metalium_env_flag("GGML_METALIUM_TOPK_IDS_STICK", true);
    const bool ids_rows = (compute_sites != nullptr && compute_sites->marked(site.head.argsort)) ||
                          (ids_stick && site.tokens == 1 && site.experts <= 65536);
    // GGML_METALIUM_ROUTE_FAST (on by default, =0 off): the pruned sigmoid router (a sigmoid gate with a selection bias or
    // expert groups), the same picks and weights
    static const bool route_fast_env = ggml_metalium_env_flag("GGML_METALIUM_ROUTE_FAST", true);
    // GGML_METALIUM_ROUTE_FAST_UNSCORED (on by default, =0 off; with ROUTE_FAST): also the routers without a bias or groups
    // (softmax: Qwen3.6, gemma-4), the picks read in place, the same picks and weights
    static const bool route_fast_unscored_env = ggml_metalium_env_flag("GGML_METALIUM_ROUTE_FAST_UNSCORED", true);
    const bool scored = site.head.bias != nullptr || site.head.groups > 1;
    const bool route_fast = route_fast_env && ((scored && site.head.gate == ggml_metalium_topk_moe_gate::sigmoid &&
        experts <= ttggml::topk_moe_fast_max_experts && static_cast<uint32_t>(site.k) <= ttggml::topk_moe_fast_max_k) ||
        (!scored && route_fast_unscored_env));
    // GGML_METALIUM_TOPK_WEIGHTS_COLUMN (default on, =0 off): at one token the program writes weights of ggml shape [1, k, 1]
    // as their [1, 1, k, 1] column tile, so no reshape program turns its row into the column
    static const bool weights_column_env = ggml_metalium_env_flag("GGML_METALIUM_TOPK_WEIGHTS_COLUMN", true);
    const bool weights_column = weights_column_env && site.tokens == 1 && site.k <= 32 && site.weights->ne[0] == 1 &&
        site.weights->ne[1] == site.k && site.weights->ne[2] == 1 && site.weights->ne[3] == 1;
    const ttggml::topk_moe_device::operation_attributes_t attributes{
        experts, static_cast<uint32_t>(site.k), static_cast<ttggml::topk_moe_gate>(site.head.gate), site.weight_softmax,
        site.norm, site.scaled, site.clamp_min, site.scale, static_cast<uint32_t>(site.head.groups),
        static_cast<uint32_t>(site.head.groups_used), ids_rows, route_fast, site.norm_add, weights_column};
    ttggml::topk_moe_result routed = ttggml::topk_moe(logits, bias, attributes);
    auto * argsort_meta = (ggml_tensor_extra_metalium *) site.head.argsort->extra;
    ggml_metalium_store_tensor(argsort_meta, std::move(routed.ids));
    argsort_meta->topk_prefix = site.k;
    argsort_meta->ids_rows_u16.reset();
    argsort_meta->ids_rows_u16_of.reset();
    if (routed.ids_rows_u16) {
        argsort_meta->ids_rows_u16 = std::make_shared<ttnn::Tensor>(std::move(*routed.ids_rows_u16));
        argsort_meta->ids_rows_u16_of = argsort_meta->tensor;
    }
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) site.weights->extra, reshape_tt_tensor_into_ggml(routed.weights, site.weights));
    return true;
}

std::optional<FusionCandidate>
MoeCombineLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    const std::optional<ggml_metalium_moe_slot_sum> site =
        ggml_metalium_moe_match_slot_sum(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    if (!site || site->weights == nullptr || facts.admission == nullptr ||
        ggml_metalium_moe_combine_refusal(metalium_moe_combine_switch(), *facts.admission) != nullptr) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->views;
    candidate.kill_requests.insert(candidate.kill_requests.end(), site->adds.begin(), site->adds.end());
    candidate.internal_kill_requests.push_back(site->slots);
    const char * declined = nullptr;
    const std::optional<ggml_metalium_moe_combine_rows> rows = rows_of(*site, facts, &declined);
    if (declined != nullptr && facts.admission->print_taken && sites.firstReport(declined)) {
        GGML_LOG_INFO("Metalium: MoE slot sum H %lld k %lld T %lld keeps moe_combine's sum (moe_combine_rows): %s\n",
                (long long) site->hidden, (long long) site->k, (long long) site->tokens, declined);
    }
    if (rows) {
        candidate.slot_rows_requests.push_back(rows->matmul);
        if (rows->scale_mul != nullptr) {
            candidate.kill_requests.push_back(rows->scale_mul);
        }
        if (rows->bias_add != nullptr) {
            candidate.bias_requests.emplace_back(rows->matmul, rows->bias_add);
        }
    } else if (const std::optional<ggml_metalium_moe_slot_combine> combine = combine_of(*site, facts)) {
        if (combine->scale_mul != nullptr) {
            candidate.kill_requests.push_back(combine->scale_mul);
            candidate.kill_requests.push_back(combine->factor);
        }
        // GGML_METALIUM_MOE_COMBINE_SLAB (default on, =0 off): the down hands its products over as the sparse matmul writes
        // them, [1, k, 1, H], which the program reads in place (no reshape of the slots into one tile row)
        static const bool combine_slab = ggml_metalium_env_flag("GGML_METALIUM_MOE_COMBINE_SLAB", true);
        if (combine_slab && combine->matmul->ne[1] > 1) {
            candidate.expert_slab_requests.push_back(combine->matmul);
        }
    }
    return candidate;
}

bool MoeCombineLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<ggml_metalium_moe_slot_sum> site =
        ggml_metalium_moe_match_slot_sum(node, [&](const ggml_tensor * t) { return facts.readers(t); });
    if (!site || site->weights == nullptr) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::moe_combine);
    }
    std::optional<ggml_metalium_moe_combine_rows> rows = rows_of(*site, facts);
    std::optional<ggml_metalium_moe_slot_combine> combine = rows ? std::nullopt : combine_of(*site, facts);
    sites.bind<Site>(node, Site{std::move(*site), std::move(rows), std::move(combine)});
    return true;
}

// moe_combine's products and their sum over the k axis, FLOAT32 ([1, T, 1, H]); `chain_f32` says whether the ADD chain
// would have kept FLOAT32 (the rows are FLOAT32 or carry the SWIGLU F32 mark).
static ttnn::Tensor metalium_moe_slot_sum_f32(const ggml_metalium_moe_slot_sum & site, bool & chain_f32) {
    const auto * slots_meta = (const ggml_tensor_extra_metalium *) site.slots->extra;
    // [1, T, k, H] rows and [1, T, k, 1] weights; a mixed pair is widened as the MUL widens it
    auto experts = realize_ggml_view(site.experts);
    auto weights = realize_ggml_view(site.weights);
    // the sum's dtype: FLOAT32 where the rows are (or carry the SWIGLU F32 mark), else BFLOAT16; FLOAT32 router weights (the
    // topk_moe program's) widen the products, not the layer's output
    chain_f32 = experts->dtype() == tt::tt_metal::DataType::FLOAT32 || (slots_meta != nullptr && slots_meta->swiglu_f32);
    metalium_widen_mixed_float_pair(experts, weights);
    const ttnn::Tensor products = ttnn::multiply(*experts, *weights,
        std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32));
    const ttnn::WormholeComputeKernelConfig config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    return ttnn::sum(products, 2, /*keepdim=*/true, std::nullopt, config);
}

// The one-token slot sum as one program (moe_slot_combine.hpp) over the MUL_MAT_ID's products as held, the weights'
// stored tensor (through the RESHAPEs above it) and the factor's table and ids; false where it does not take them.
// The result's dtype is the plain sum's: FLOAT32 where the products are (or carry the SWIGLU F32 mark), else BFLOAT16.
static bool metalium_moe_slot_combine_run(const ggml_metalium_moe_slot_sum & site, const ggml_metalium_moe_slot_combine & combine) {
    using tt::tt_metal::DataType;
    const ggml_tensor * w = site.weights;
    while (w->op == GGML_OP_RESHAPE && w->src[0] != nullptr && ggml_is_contiguous(w->src[0]) &&
           ggml_nelements(w->src[0]) == ggml_nelements(w)) {
        w = w->src[0];
    }
    // the products as the sparse matmul wrote them where the down handed them so (moe_combine slab), else ggml-shaped
    const auto * products_meta = (const ggml_tensor_extra_metalium *) combine.matmul->extra;
    const std::shared_ptr<ttnn::Tensor> rows = products_meta != nullptr && products_meta->expert_slab && products_meta->tensor != nullptr
        ? products_meta->tensor : realize_ggml_view(combine.matmul);
    const std::shared_ptr<ttnn::Tensor> weights = realize_ggml_view(w);
    std::optional<ttggml::moe_slot_factor> factor;
    if (combine.factor != nullptr) {
        factor = ttggml::moe_slot_factor{*realize_ggml_view(combine.factor->src[0]), *realize_ggml_view(combine.factor->src[1])};
    }
    const uint32_t k = static_cast<uint32_t>(site.k);
    if (const char * reason = ttggml::moe_slot_combine_refusal(*rows, *weights, factor, k)) {
        metalium_log_once("moe_slot_combine: H " + std::to_string(site.hidden) + " k " + std::to_string(k) +
                          (factor.has_value() ? " with a factor" : "") + ": per-op sum: " + reason);
        return false;
    }
    metalium_log_once("moe_slot_combine: H " + std::to_string(site.hidden) + " k " + std::to_string(k) +
                      (factor.has_value() ? " with a factor" : "") + ": one program");
    const auto * slots_meta = (const ggml_tensor_extra_metalium *) site.slots->extra;
    const bool f32 = rows->dtype() == DataType::FLOAT32 || (slots_meta != nullptr && slots_meta->swiglu_f32);
    const ttnn::Tensor sum = ttggml::moe_slot_combine(*rows, *weights, factor, k, f32 ? DataType::FLOAT32 : DataType::BFLOAT16);
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(sum, site.root));
    return true;
}

// out[t] = sum_i S[i, t] D[:, i, t]: the products in FLOAT32 (exact for BFLOAT16 operands), their sum over the k axis
// on the FP32 SFPU reduce (ttnn::sum of a FLOAT32 operand under fp32_dest_acc_en), one rounding to the dtype the ADD chain
// would have produced, where the chain rounds every product and every partial sum.
bool MoeCombineLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                     MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const ggml_metalium_moe_slot_sum & site = found->sum;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    const auto * slots_meta = (const ggml_tensor_extra_metalium *) site.slots->extra;
    if (const std::optional<ggml_metalium_moe_combine_rows> & rows = found->rows) {
        auto * matmul_meta = (ggml_tensor_extra_metalium *) (rows->bias_add != nullptr ? rows->bias_add : rows->matmul)->extra;
        if (matmul_meta != nullptr && matmul_meta->slot_rows != nullptr) {
            const std::shared_ptr<ggml_metalium_slot_rows> slot_rows = std::move(matmul_meta->slot_rows);
            const bool f32 = slots_meta != nullptr && slots_meta->swiglu_f32;
            const ttnn::Tensor sum = ggml_metalium_moe_combine_slot_rows(*slot_rows,
                ggml_metalium_moe_slot_coefficients(site.weights, rows->scale),
                f32 ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16);
            auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(sum, site.root));
            return true;
        }
        if (rows->scale_mul != nullptr) {
            ggml_metalium_run_binary(ctx, rows->scale_mul);
        }
    }
    if (const std::optional<ggml_metalium_moe_slot_combine> & combine = found->combine) {
        if (metalium_moe_slot_combine_run(site, *combine)) {
            return true;
        }
        // operands the program does not take: the factor's GET_ROWS and MUL run per op, then the plain sum
        if (combine->scale_mul != nullptr) {
            ggml_metalium_run_get_rows(ctx, combine->factor);
            ggml_metalium_run_binary(ctx, combine->scale_mul);
        }
    }
    bool chain_f32 = false;
    ttnn::Tensor sum = metalium_moe_slot_sum_f32(site, chain_f32);
    if (!chain_f32) {
        sum = ttnn::typecast(sum, tt::tt_metal::DataType::BFLOAT16);
    }
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(sum, site.root));
    return true;
}

// GGML_METALIUM_MOE_COMBINE_CHAIN, tri-state: unset takes the device's verdict of the moe_combine_chain path, 1 adds the
// ADD after a weighted slot sum in the program that rounds the sum, 0 keeps the ADD apart.
static const ggml_metalium_arch_switch g_moe_combine_chain_switch =
    ggml_metalium_env_switch("GGML_METALIUM_MOE_COMBINE_CHAIN");

std::optional<MoeCombineChainLowering::Site>
MoeCombineChainLowering::match(ggml_tensor * root, const FusionFacts & facts) const {
    if (root == nullptr || root->op != GGML_OP_ADD || root->view_src != nullptr || facts.admission == nullptr ||
        ggml_metalium_moe_combine_refusal(metalium_moe_combine_switch(), *facts.admission) != nullptr) {
        return std::nullopt;
    }
    const char * reason = nullptr;
    if (!ggml_metalium_moe_combine_chain_admits(g_moe_combine_chain_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    const auto uses = [&](const ggml_tensor * t) { return facts.readers(t); };
    for (int i = 0; i < 2; i++) {
        ggml_tensor * inner = root->src[i];
        ggml_tensor * term = root->src[1 - i];
        if (inner == nullptr || term == nullptr || inner == term || !facts.is_private(inner) || term->op == GGML_OP_NONE ||
            term->op == GGML_OP_MUL_MAT || !ggml_are_same_shape(term, root) || !ggml_are_same_shape(inner, root) ||
            (term->type != GGML_TYPE_F32 && term->type != GGML_TYPE_BF16 && term->type != GGML_TYPE_F16)) {
            continue;
        }
        std::optional<ggml_metalium_moe_slot_sum> sum = ggml_metalium_moe_match_slot_sum(inner, uses);
        if (!sum || sum->weights == nullptr) {
            continue;
        }
        Site site;
        site.root = root;
        site.term = term;
        site.rows = MoeCombineLowering::rows_of(*sum, facts);
        site.sum = std::move(*sum);
        return site;
    }
    return std::nullopt;
}

std::optional<FusionCandidate> MoeCombineChainLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                    MetaliumFusionSites &) const {
    const std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->sum.views;
    candidate.kill_requests.insert(candidate.kill_requests.end(), site->sum.adds.begin(), site->sum.adds.end());
    candidate.kill_requests.push_back(site->sum.root);
    candidate.internal_kill_requests.push_back(site->sum.slots);
    if (site->rows) {
        candidate.slot_rows_requests.push_back(site->rows->matmul);
        if (site->rows->scale_mul != nullptr) {
            candidate.kill_requests.push_back(site->rows->scale_mul);
        }
        if (site->rows->bias_add != nullptr) {
            candidate.bias_requests.emplace_back(site->rows->matmul, site->rows->bias_add);
        }
    }
    return candidate;
}

bool MoeCombineChainLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                         MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::moe_combine_chain);
    sites.bind<Site>(node, std::move(*site));
    return true;
}

// The FP32 slot sum of moe_combine plus the term, rounded once to the dtype the ADD chain would have produced (FLOAT32
// where the sum or the term is, else the root's).
bool MoeCombineChainLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                          MetaliumFusionSites & sites) const {
    GGML_UNUSED(ctx);
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    using tt::tt_metal::DataType;
    auto term = std::make_shared<ttnn::Tensor>(*realize_ggml_view(site.term));
    if (term->dtype() != DataType::FLOAT32 && term->dtype() != DataType::BFLOAT16) {
        term = std::make_shared<ttnn::Tensor>(ttnn::typecast(*term, DataType::FLOAT32));
    }
    auto * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const auto * slots_meta = (const ggml_tensor_extra_metalium *) site.sum.slots->extra;
    bool chain_f32 = slots_meta != nullptr && slots_meta->swiglu_f32;
    const auto out_of = [&](bool f32) {
        return f32 || term->dtype() == DataType::FLOAT32 || meta->swiglu_f32 || ctx->index_f32_operands.count(site.root) != 0
            ? DataType::FLOAT32 : DataType::BFLOAT16;
    };
    if (site.rows) {
        auto * matmul_meta = (ggml_tensor_extra_metalium *) (site.rows->bias_add != nullptr ? site.rows->bias_add : site.rows->matmul)->extra;
        if (matmul_meta != nullptr && matmul_meta->slot_rows != nullptr) {
            const std::shared_ptr<ggml_metalium_slot_rows> slot_rows = std::move(matmul_meta->slot_rows);
            const ttnn::Tensor coefficients = ggml_metalium_moe_slot_coefficients(site.sum.weights, site.rows->scale);
            if (site.sum.tokens == 1 && term->is_sharded() == false) {
                const ttnn::Tensor bias = term->reshape(ttnn::Shape({1, 1, 1, static_cast<uint32_t>(site.root->ne[0])}));
                const ttnn::Tensor sum = ggml_metalium_moe_combine_slot_rows(*slot_rows, coefficients, out_of(chain_f32), bias);
                ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(sum, site.root));
                return true;
            }
            const ttnn::Tensor sum = ggml_metalium_moe_combine_slot_rows(*slot_rows, coefficients, DataType::FLOAT32);
            ggml_metalium_store_tensor(meta, ttnn::add(reshape_tt_tensor_into_ggml(sum, site.root), *term,
                std::optional<const DataType>(out_of(chain_f32)), meta->memory_config));
            return true;
        }
        if (site.rows->scale_mul != nullptr) {
            ggml_metalium_run_binary(ctx, site.rows->scale_mul);
        }
    }
    const ttnn::Tensor sum = reshape_tt_tensor_into_ggml(metalium_moe_slot_sum_f32(site.sum, chain_f32), site.sum.root);
    ggml_metalium_store_tensor(meta, ttnn::add(sum, *term, std::optional<const DataType>(out_of(chain_f32)), meta->memory_config));
    return true;
}

std::optional<GatedFfnLowering::Site>
GatedFfnLowering::match(ggml_tensor * down, const FusionFacts & facts) const {
    const auto weight_leaf = [](const ggml_tensor * w) {
        return w != nullptr && w->op == GGML_OP_NONE && w->view_src == nullptr && w->ne[2] == 1 && w->ne[3] == 1;
    };
    if (down->op != GGML_OP_MUL_MAT || !weight_leaf(down->src[0]) || facts.admission == nullptr ||
        ggml_metalium_gated_ffn_l1_refusal(g_gated_ffn_l1_switch, *facts.admission) != nullptr) {
        return std::nullopt;
    }
    ggml_tensor * glu = down->src[1];
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr ||
        !facts.is_private(glu)) {
        return std::nullopt;
    }
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up = glu->src[1];
    const ggml_tensor * x = gate->src[1];
    for (const ggml_tensor * projection : {gate, up}) {
        if (projection->op != GGML_OP_MUL_MAT || projection->src[1] != x || !weight_leaf(projection->src[0]) ||
            !facts.is_private(projection)) {
            return std::nullopt;
        }
    }
    if (x == nullptr || x->ne[1] > 32 || x->ne[2] != 1 || x->ne[3] != 1) {
        return std::nullopt;
    }
    Site site;
    site.root = down;
    site.kill_requests = {gate, up, glu};
    return site;
}

bool GatedFfnLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    ggml_metalium_gated_ffn(ctx, site.root);
    return true;
}

std::optional<PrefillGluLowering::Site>
PrefillGluLowering::match(ggml_tensor * glu, const FusionFacts & facts) const {
    const auto weight_leaf = [](const ggml_tensor * w) {
        return w != nullptr && w->op == GGML_OP_NONE && w->view_src == nullptr && w->ne[2] == 1 && w->ne[3] == 1;
    };
    if (facts.admission == nullptr || !ggml_metalium_prefill_glu_bf16_takes(*facts.admission, glu)) {
        return std::nullopt;
    }
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up = glu->src[1];
    const ggml_tensor * x = gate->src[1];
    if (x == nullptr || x->ne[2] != 1 || x->ne[3] != 1 || x->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    for (const ggml_tensor * projection : {gate, up}) {
        if (projection->src[1] != x || !weight_leaf(projection->src[0]) || !facts.is_private(projection)) {
            return std::nullopt;
        }
    }
    Site site;
    site.root = glu;
    site.kill_requests = {gate, up};
    return site;
}

bool PrefillGluLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    ggml_metalium_prefill_glu(ctx, site.root);
    return true;
}

std::optional<SsmScanFusedLowering::Site>
SsmScanFusedLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (!facts_.switched_on || node->op != GGML_OP_SSM_SCAN || !facts_.store_resident) {
        return std::nullopt;
    }
    // the state: the whole of a one-row store held here, read by this node alone
    const ggml_tensor * state = node->src[0];
    const ggml_tensor * store = ggml_metalium_storage_leaf(state);
    if (store == nullptr || !facts_.store_resident(store, metalium_leaf_uses(store, facts)) || store->ne[1] != 1 ||
        state->view_src != store || state->view_offs != 0 || ggml_nelements(state) != ggml_nelements(store) || facts.readers(state) != 1) {
        return std::nullopt;
    }
    const ggml_metalium_ssm_scan_fused_plan plan =
        ggml_metalium_plan_ssm_scan_fused(node, ggml_metalium_ssm_scan_state_form::store, facts_.l1_budget_bytes, facts_.cores);
    if (plan.refusal != nullptr || (plan.schedule == ggml_metalium_ssm_scan_fused_schedule::loop && !facts_.loop_on)) {
        return std::nullopt;
    }
    // the result: the y view and the state view, whose one reader is the CPY into the store's row
    const std::vector<ggml_tensor *> * result_readers = facts.readers_of(node);
    if (result_readers == nullptr || result_readers->size() != 2 || facts.readers(node) != 2) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.store = const_cast<ggml_tensor *>(store);
    site.schedule = plan.schedule;
    const size_t y_bytes = static_cast<size_t>(ggml_nelements(node->src[1])) * ggml_element_size(node);
    for (ggml_tensor * view : *result_readers) {
        if (view->op != GGML_OP_VIEW || view->view_src != node) {
            return std::nullopt;
        }
        if (ggml_metalium_ssm_scan_view_takes_output_rows(node, view)) {
            continue;
        }
        const std::vector<ggml_tensor *> * view_readers = facts.readers_of(view);
        if (site.write_back != nullptr || view->view_offs != y_bytes || ggml_nelements(view) != ggml_nelements(state) ||
            !ggml_is_contiguous(view) || view_readers == nullptr || view_readers->size() != 1 || facts.readers(view) != 1) {
            return std::nullopt;
        }
        ggml_tensor * cpy = view_readers->front();
        if (cpy->op != GGML_OP_CPY || cpy->src[0] != view || cpy->src[1] == nullptr || ggml_metalium_storage_leaf(cpy->src[1]) != store) {
            return std::nullopt;
        }
        const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(cpy->src[1], store);
        if (!rows.ok || rows.count != 1 || rows.groups != 1 || rows.offset != 0 || rows.width != store->ne[0]) {
            return std::nullopt;
        }
        site.write_back = cpy;
        site.row = rows.first;
    }
    if (site.write_back == nullptr) {
        return std::nullopt;
    }
    return site;
}

std::optional<FusionCandidate> SsmScanFusedLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    const std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.sink_kill_requests.push_back(site->write_back);
    return candidate;
}

bool SsmScanFusedLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_ssm_scan_fused_path(site->schedule));
    }
    sites.bind<Site>(node, *site);
    return true;
}

bool SsmScanFusedLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto * store = static_cast<ggml_tensor_extra_metalium *>(site.store->extra);
    GGML_ASSERT(store != nullptr && store->is_row_folded() && "metalium: the fused SSM_SCAN plan's store is not held as its row fold");
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(site.root->extra);
    ggml_metalium_store_tensor(meta, ggml_metalium_ssm_scan_fused(ctx, site.root, *store->row_folded,
                                                                  ggml_metalium_ssm_scan_state_form::store, site.row));
    meta->row_held = true;
    meta->state_in_store = true;
    return true;
}

std::optional<SsmScanGateLowering::Site>
SsmScanGateLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (!facts_.gate_on || node->op != GGML_OP_GLU || ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(node, 1) != 0 ||
        node->type != GGML_TYPE_F32 || node->src[0] == nullptr || node->src[1] == nullptr || !ggml_is_contiguous(node)) {
        return std::nullopt;
    }
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    Site site;
    site.root = node;
    ggml_tensor * z = node->src[0];
    if (z->op == GGML_OP_CONT && read_by(z, 1)) {
        site.kill_requests.push_back(z);
        z = z->src[0];
    }
    ggml_tensor * add = node->src[1];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !read_by(add, 1)) {
        return std::nullopt;
    }
    ggml_tensor * y = add->src[0];
    ggml_tensor * skip = add->src[1];
    ggml_tensor * scan = y != nullptr && y->op == GGML_OP_VIEW ? y->view_src : nullptr;
    if (scan == nullptr || scan->op != GGML_OP_SSM_SCAN || y->src[0] != scan || !ggml_metalium_ssm_scan_view_takes_output_rows(scan, y) ||
        !read_by(y, 1) || skip == nullptr || skip->op != GGML_OP_MUL || !read_by(skip, 1) || skip->src[0] != scan->src[1]) {
        return std::nullopt;
    }
    const ggml_tensor * x = scan->src[1];
    const ggml_tensor * d = skip->src[1];
    const int64_t head_dim = x->ne[0], n_head = x->ne[1];
    if (x->ne[2] != 1 || x->ne[3] != 1 || d == nullptr || d->type != GGML_TYPE_F32 || ggml_nelements(d) != n_head || d->ne[0] != 1 ||
        !ggml_is_contiguous(d) || z->type != GGML_TYPE_F32 || z->ne[0] != head_dim || z->ne[1] != n_head || ggml_nelements(z) != head_dim * n_head ||
        z->nb[0] != sizeof(float) || z->nb[1] != static_cast<size_t>(head_dim) * sizeof(float) ||
        node->ne[0] != head_dim || ggml_nelements(node) != head_dim * n_head) {
        return std::nullopt;
    }
    const std::optional<SsmScanFusedLowering::Site> scan_site = scan_.match(scan, facts);
    if (!scan_site || scan_site->schedule != ggml_metalium_ssm_scan_fused_schedule::step) {
        return std::nullopt;
    }
    // the scan's other reader: the state view the write-back CPY reads alone
    for (ggml_tensor * view : *facts.readers_of(scan)) {
        if (view != y) {
            site.kill_requests.push_back(view);
        }
    }
    site.scan = *scan_site;
    site.z = z;
    site.d = d;
    site.kill_requests.insert(site.kill_requests.end(), {y, add, skip});
    site.internal_kill_requests.push_back(scan);
    site.sink_kill_requests.push_back(scan_site->write_back);
    site.root_reads = {z};
    return site;
}

std::optional<FusionCandidate> SsmScanGateLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    candidate.internal_kill_requests = std::move(site->internal_kill_requests);
    candidate.sink_kill_requests = std::move(site->sink_kill_requests);
    candidate.root_reads = std::move(site->root_reads);
    return candidate;
}

bool SsmScanGateLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_ssm_scan_fused_path(site->scan.schedule));
        facts.admission->mark_taken(ggml_metalium_arch_path::ssm_scan_gate);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool SsmScanGateLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                      MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto * store = static_cast<ggml_tensor_extra_metalium *>(site.scan.store->extra);
    GGML_ASSERT(store != nullptr && store->is_row_folded() && "metalium: the fused SSM_SCAN gate's store is not held as its row fold");
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(site.root->extra);
    ggml_metalium_store_tensor(meta, ggml_metalium_ssm_scan_fused(ctx, site.scan.root, *store->row_folded,
                                                                  ggml_metalium_ssm_scan_state_form::store, site.scan.row, site.z, site.d));
    meta->row_held = true;
    return true;
}

// A GDN q / k head normalization over rows of n = x->ne[0] as the model graphs write it, or nothing:
//   L2_NORM(x, eps)                          = x / max(|x|, eps)        (ggml_l2_norm)
//   SCALE(RMS_NORM(x, eps / n), 1 / sqrt(n)) = x / sqrt(|x|^2 + eps)    (llama's build_gdn_l2_norm)
// The fused GDN programs take either in (ggml_metalium_gdn_qk_norm); `nodes` gets the nodes they absorb, which the
// fusion kills (each read by the next alone). Another scale, a scale bias or a root epsilon of 0 keeps the composed ops.
static std::optional<ggml_metalium_gdn_qk_norm> metalium_gdn_qk_norm(ggml_tensor * norm, std::vector<ggml_tensor *> & nodes) {
    if (norm != nullptr && norm->op == GGML_OP_L2_NORM && norm->src[0] != nullptr) {
        nodes.push_back(norm);
        return ggml_metalium_gdn_qk_norm{norm->src[0], ggml_get_op_params_f32(norm, 0), 0.0f};
    }
    ggml_tensor * rms = norm != nullptr && norm->op == GGML_OP_SCALE && norm->view_src == nullptr ? norm->src[0] : nullptr;
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->src[0] == nullptr || rms->view_src != nullptr ||
        ggml_get_op_params_f32(norm, 1) != 0.0f) {
        return std::nullopt;
    }
    const float n = static_cast<float>(rms->ne[0]);
    const float root = ggml_get_op_params_f32(rms, 0) * n;
    if (std::fabs(ggml_get_op_params_f32(norm, 0) * std::sqrt(n) - 1.0f) > 1e-6f || !(root > 0.0f) || !std::isfinite(root)) {
        return std::nullopt;
    }
    nodes.push_back(norm);
    nodes.push_back(rms);
    return ggml_metalium_gdn_qk_norm{rms->src[0], 0.0f, root};
}

// The recurrent store gather under a GDN state or conv history operand (the RESHAPE's source) as llama's build_rs writes
// it, or nothing: GET_ROWS(store, s_copy) itself, or the view of the ubatch's rows at
// the head of one gather of every state the ubatch touches,
//   VIEW(GET_ROWS(store, s_copy), rows 0 .. n_seqs)
// whose gather's other reader is the copy of the extra states back into the store, CPY(VIEW(gather, rows n_seqs .. n_rs),
// VIEW(store)). Over a gather the view holds whole that copy is empty, and the fusion takes it too: the gather is read
// inside the fusion alone (`internal`), the views are private (`kills`) and the empty CPY is a sink (`sinks`).
struct metalium_rs_gather {
    ggml_tensor * gather = nullptr;
    std::vector<ggml_tensor *> kills, internal, sinks;
};

static std::optional<metalium_rs_gather> metalium_gdn_rs_gather(ggml_tensor * t, const FusionFacts & facts) {
    if (t != nullptr && t->op == GGML_OP_GET_ROWS) {
        return metalium_rs_gather{t, {t}, {}, {}};
    }
    ggml_tensor * gather = t != nullptr && t->op == GGML_OP_VIEW ? t->src[0] : nullptr;
    if (gather == nullptr || gather->op != GGML_OP_GET_ROWS || t->view_src != gather || t->view_offs != 0 ||
        ggml_nelements(t) != ggml_nelements(gather) || !ggml_is_contiguous(t)) {
        return std::nullopt;
    }
    const std::vector<ggml_tensor *> * readers = facts.readers_of(gather);
    if (readers == nullptr || facts.readers(gather) != static_cast<int>(readers->size())) {
        return std::nullopt;
    }
    metalium_rs_gather out{gather, {t}, {gather}, {}};
    for (ggml_tensor * extra : *readers) {
        if (extra == t) {
            continue;
        }
        const std::vector<ggml_tensor *> * copies = facts.readers_of(extra);
        ggml_tensor * cpy = copies != nullptr && copies->size() == 1 && facts.readers(extra) == 1 ? copies->front() : nullptr;
        if (extra->op != GGML_OP_VIEW || extra->view_src != gather || ggml_nelements(extra) != 0 || cpy == nullptr ||
            cpy->op != GGML_OP_CPY || cpy->src[0] != extra || cpy->src[1] == nullptr || ggml_nelements(cpy->src[1]) != 0 ||
            ggml_metalium_storage_leaf(cpy->src[1]) != ggml_metalium_storage_leaf(gather->src[0])) {
            return std::nullopt;
        }
        out.kills.push_back(extra);
        out.sinks.push_back(cpy);
    }
    return out;
}

std::optional<GdnStepFusedLowering::Site>
GdnStepFusedLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (!facts_.switched_on || node->op != GGML_OP_GATED_DELTA_NET || !facts_.store_resident ||
        ggml_metalium_plan_gdn_step_fused(node, facts_.l1_budget_bytes, facts_.cores, 1, false, facts_.kda_step_on).refusal != nullptr) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.state = node->src[5];
    const std::optional<ggml_metalium_gdn_qk_norm> q = metalium_gdn_qk_norm(node->src[0], site.norms);
    const std::optional<ggml_metalium_gdn_qk_norm> k = metalium_gdn_qk_norm(node->src[1], site.norms);
    const std::optional<metalium_rs_gather> gathered =
        site.state->op == GGML_OP_RESHAPE ? metalium_gdn_rs_gather(site.state->src[0], facts) : std::nullopt;
    if (!q || !k || node->src[0] == node->src[1] || !gathered) {
        return std::nullopt;
    }
    site.q = *q;
    site.k = *k;
    // the state: the gather of the whole of a one-row store held here
    site.gather = gathered->gather;
    site.gather_kills = gathered->kills;
    site.gather_internal = gathered->internal;
    site.gather_sinks = gathered->sinks;
    const ggml_tensor * store = ggml_metalium_storage_leaf(site.gather->src[0]);
    if (store == nullptr || !facts_.store_resident(store, metalium_leaf_uses(store, facts)) || store->ne[1] != 1 ||
        ggml_nelements(site.gather->src[0]) != ggml_nelements(store) || ggml_nelements(site.gather) != ggml_nelements(store)) {
        return std::nullopt;
    }
    site.store = const_cast<ggml_tensor *>(store);
    // the result: the output view and the state view, whose one reader is the CPY into the store's row
    const std::vector<ggml_tensor *> * result_readers = facts.readers_of(node);
    if (result_readers == nullptr || result_readers->size() != 2 || facts.readers(node) != 2) {
        return std::nullopt;
    }
    const size_t output_bytes = static_cast<size_t>(ggml_nelements(node->src[2])) * ggml_element_size(node);
    for (ggml_tensor * view : *result_readers) {
        if (view->op != GGML_OP_VIEW || view->view_src != node) {
            return std::nullopt;
        }
        // the output rows are read as held rows, whole rows of S (realize_ggml_view_impl)
        if (ggml_metalium_gdn_view_takes_output_rows(node, view)) {
            if (!ggml_is_contiguous(view)) {
                return std::nullopt;
            }
            continue;
        }
        const std::vector<ggml_tensor *> * view_readers = facts.readers_of(view);
        if (site.write_back != nullptr || view->view_offs != output_bytes || ggml_nelements(view) != ggml_nelements(store) ||
            !ggml_is_contiguous(view) || view_readers == nullptr || view_readers->size() != 1 || facts.readers(view) != 1) {
            return std::nullopt;
        }
        ggml_tensor * cpy = view_readers->front();
        if (cpy->op != GGML_OP_CPY || cpy->src[0] != view || cpy->src[1] == nullptr || ggml_metalium_storage_leaf(cpy->src[1]) != store) {
            return std::nullopt;
        }
        const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(cpy->src[1], store);
        if (!rows.ok || rows.count != 1 || rows.groups != 1 || rows.offset != 0 || rows.width != store->ne[0]) {
            return std::nullopt;
        }
        site.write_back = cpy;
        site.row = rows.first;
    }
    if (site.write_back == nullptr) {
        return std::nullopt;
    }
    return site;
}

std::optional<FusionCandidate> GdnStepFusedLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    const std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = site->norms;
    candidate.kill_requests.push_back(site->state);
    candidate.kill_requests.insert(candidate.kill_requests.end(), site->gather_kills.begin(), site->gather_kills.end());
    candidate.internal_kill_requests = site->gather_internal;
    candidate.sink_kill_requests = site->gather_sinks;
    candidate.sink_kill_requests.push_back(site->write_back);
    return candidate;
}

bool GdnStepFusedLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::gdn_fused_step);
    }
    sites.bind<Site>(node, *site);
    return true;
}

bool GdnStepFusedLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    GGML_UNUSED(ctx);
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto * store = static_cast<ggml_tensor_extra_metalium *>(site.store->extra);
    GGML_ASSERT(store != nullptr && store->is_row_folded() && "metalium: the fused GDN step's store is not held as its row fold");
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(site.root->extra);
    ggml_metalium_store_tensor(meta, ggml_metalium_gdn_step_fused(site.root, site.q, site.k, *store->row_folded, site.row));
    meta->row_held = true;
    meta->held_rotation = 0;
    meta->state_in_store = true;
    return true;
}

// The one-row recurrent store held here whose whole row `gather` gathers, or null; `by_index`: one row of a store of
// several, the row the index names (the snapshot form).
static ggml_tensor * metalium_gdn_layer_store_gather(const ggml_tensor * gather, const MetaliumGdnStepFusedFacts & device,
                                                     const FusionFacts & facts, bool by_index) {
    const ggml_tensor * store = gather != nullptr && gather->op == GGML_OP_GET_ROWS ? ggml_metalium_storage_leaf(gather->src[0]) : nullptr;
    if (store == nullptr || !device.store_resident(store, metalium_leaf_uses(store, facts)) ||
        ggml_nelements(gather->src[0]) != ggml_nelements(store) ||
        (by_index ? gather->ne[0] != store->ne[0] || gather->ne[1] != 1 || gather->ne[2] != 1 || gather->ne[3] != 1
                  : store->ne[1] != 1 || ggml_nelements(gather) != ggml_nelements(store))) {
        return nullptr;
    }
    return const_cast<ggml_tensor *>(store);
}

// The row of `store` that `view`'s one reader, a CPY of all of `view` into one whole row, writes (build_conv_state's and
// build_recurrent_attn's write-backs), or nothing. The CPY may read a CONT of `view` whose one reader it is (`cont_out`).
static std::optional<ggml_metalium_rs_row_plan> metalium_gdn_layer_write_back(const ggml_tensor * view, const ggml_tensor * store,
                                                                             const FusionFacts & facts, ggml_tensor ** cpy_out,
                                                                             ggml_tensor ** cont_out, uint32_t snapshots = 0) {
    auto one_reader = [&facts](const ggml_tensor * t) {
        const std::vector<ggml_tensor *> * readers = facts.readers_of(t);
        return readers != nullptr && readers->size() == 1 && facts.readers(t) == 1 ? readers->front() : nullptr;
    };
    ggml_tensor * cpy = one_reader(view);
    ggml_tensor * cont = nullptr;
    if (cpy != nullptr && cpy->op == GGML_OP_CONT) {
        cont = cpy;
        cpy = one_reader(cont);
    }
    if (cpy == nullptr || cpy->op != GGML_OP_CPY || cpy->src[0] != (cont != nullptr ? cont : view) || cpy->src[1] == nullptr ||
        ggml_metalium_storage_leaf(cpy->src[1]) != store ||
        ggml_nelements(view) != (snapshots == 0 ? ggml_nelements(store) : store->ne[0] * static_cast<int64_t>(snapshots))) {
        return std::nullopt;
    }
    const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(cpy->src[1], store);
    if (!rows.ok || rows.count != 1 || rows.groups != std::max<uint32_t>(snapshots, 1) || rows.offset != 0 ||
        rows.width != store->ne[0]) {
        return std::nullopt;
    }
    *cpy_out = cpy;
    *cont_out = cont;
    return rows;
}

std::optional<GdnLayerFusedLowering::Site>
GdnLayerFusedLowering::match(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    if (!facts_.layer_switched_on || !facts_.store_resident || node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    auto unary = [](const ggml_tensor * t, ggml_unary_op op) {
        return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
    };
    // A tensor of exactly these elements in ggml's flat order (a contiguous F32 tensor of these dims).
    auto flat = [](const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2 = 1) {
        return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == n0 && t->ne[1] == n1 &&
               t->ne[2] == n2 && t->ne[3] == 1;
    };
    // The reader counts of a node inside the fusion: `readers` here and in the whole graph.
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    Site site;
    site.root = node;
    // the output gate
    ggml_tensor * normed = node->src[0];
    ggml_tensor * gate_z = node->src[1];
    if (normed == nullptr || normed->op != GGML_OP_MUL ||
        !(unary(gate_z, GGML_UNARY_OP_SILU) || unary(gate_z, GGML_UNARY_OP_SIGMOID))) {
        return std::nullopt;
    }
    site.gate = ggml_get_unary_op(gate_z);
    ggml_tensor * rms = normed->src[0];
    site.norm_weight = normed->src[1];
    site.z = gate_z->src[0];
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->src[0] == nullptr || rms->src[0]->op != GGML_OP_VIEW) {
        return std::nullopt;
    }
    ggml_tensor * output = rms->src[0];
    site.gdn = output->view_src;
    site.norm_eps = ggml_get_op_params_f32(rms, 0);
    ggml_tensor * gdn = site.gdn;
    if (gdn == nullptr || gdn->op != GGML_OP_GATED_DELTA_NET || output->src[0] != gdn || output->view_offs != 0) {
        return std::nullopt;
    }
    // T tokens of one sequence (the plan bounds T): the per-token tensors carry them in their next dimension
    const ggml_tensor * v_geometry = gdn->src[2];
    const int64_t S = v_geometry->ne[0], H_v = v_geometry->ne[1], H_k = gdn->src[0]->ne[1], C = 2 * S * H_k + S * H_v;
    const int64_t T = v_geometry->ne[2];
    // K > 1 snapshots: the snapshot form (the class comment)
    const int64_t K = ggml_get_op_params_i32(gdn, 0);
    site.snapshots = K > 1;
    if (!flat(node, S, H_v, T) || !flat(normed, S, H_v, T) || !flat(rms, S, H_v, T) || !flat(output, S, H_v, T) ||
        !flat(gate_z, S, H_v, T) || !flat(site.z, S, H_v, T) || !flat(site.norm_weight, S, 1)) {
        return std::nullopt;
    }
    // the step, its q / k / v views of the conv output and the state
    std::vector<ggml_tensor *> norms;
    const std::optional<ggml_metalium_gdn_qk_norm> q = metalium_gdn_qk_norm(gdn->src[0], norms);
    const std::optional<ggml_metalium_gdn_qk_norm> k = metalium_gdn_qk_norm(gdn->src[1], norms);
    if (!q || !k || gdn->src[0] == gdn->src[1]) {
        return std::nullopt;
    }
    site.q = *q;
    site.k = *k;
    ggml_tensor * views[3] = {const_cast<ggml_tensor *>(q->input), const_cast<ggml_tensor *>(k->input), gdn->src[2]};
    ggml_tensor * mix = views[0]->view_src;
    const size_t f32 = sizeof(float);
    const size_t offsets[3] = {0, static_cast<size_t>(S * H_k) * f32, static_cast<size_t>(2 * S * H_k) * f32};
    const int64_t heads[3] = {H_k, H_k, H_v};
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * view = views[i];
        if (view->op != GGML_OP_VIEW || view->view_src != mix || view->src[0] != mix || view->view_offs != offsets[i] ||
            view->ne[0] != S || view->ne[1] != heads[i] || view->ne[2] != T || view->ne[3] != 1 || view->nb[0] != f32 ||
            view->nb[1] != static_cast<size_t>(S) * f32 || (T > 1 && view->nb[2] != static_cast<size_t>(C) * f32)) {
            return std::nullopt;
        }
    }
    if (!unary(mix, GGML_UNARY_OP_SILU) || !flat(mix, C, T)) {
        return std::nullopt;
    }
    // the conv: its window, the store's history and the new token
    ggml_tensor * conv = mix->src[0];
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || !flat(conv, C, T)) {
        return std::nullopt;
    }
    ggml_tensor * conv_input = conv->src[0];
    site.conv_kernel = conv->src[1];
    const int64_t taps = site.conv_kernel->ne[0];
    if (ggml_metalium_plan_gdn_layer_fused(gdn, taps, facts_.l1_budget_bytes, facts_.cores, UINT64_MAX, 0, facts_.layer_tokens).refusal != nullptr ||
        !flat(site.conv_kernel, taps, C) || conv_input == nullptr || conv_input->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(conv_input, 0) != 0 || conv_input->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv_input) ||
        conv_input->ne[0] != taps - 1 + T || conv_input->ne[1] != C || conv_input->ne[2] != 1 || conv_input->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * history = conv_input->src[0];
    ggml_tensor * token = conv_input->src[1];
    if (history == nullptr || history->op != GGML_OP_RESHAPE || history->ne[0] != taps - 1 || history->ne[1] != C ||
        token == nullptr || token->op != GGML_OP_TRANSPOSE || token->ne[0] != T || token->ne[1] != C ||
        !flat(token->src[0], C, T)) {
        return std::nullopt;
    }
    site.x = token->src[0];
    ggml_tensor * state = gdn->src[5];
    const std::optional<metalium_rs_gather> gathered[2] = {
        metalium_gdn_rs_gather(history->src[0], facts),
        state != nullptr && state->op == GGML_OP_RESHAPE ? metalium_gdn_rs_gather(state->src[0], facts) : std::nullopt};
    if (!gathered[0] || !gathered[1]) {
        return std::nullopt;
    }
    site.conv_store = metalium_gdn_layer_store_gather(gathered[0]->gather, facts_, facts, site.snapshots);
    site.state_store = metalium_gdn_layer_store_gather(gathered[1]->gather, facts_, facts, site.snapshots);
    site.conv_gather = gathered[0]->gather;
    site.state_gather = gathered[1]->gather;
    if (site.conv_store == nullptr || site.state_store == nullptr || site.conv_store == site.state_store) {
        return std::nullopt;
    }
    // the conv write-back: the window's last taps-1 columns (from column T), conv_input's only reader besides the conv
    // (the slot-copies form: the conv and K windows, each a CPY into its slot's row)
    const std::vector<ggml_tensor *> * input_readers = facts.readers_of(conv_input);
    if (input_readers == nullptr || facts.readers(conv_input) != static_cast<int>(input_readers->size()) ||
        std::find(input_readers->begin(), input_readers->end(), conv) == input_readers->end()) {
        return std::nullopt;
    }
    const bool slot_copies = site.snapshots && input_readers->size() == static_cast<size_t>(K) + 1 && facts_.slot_copies &&
        facts_.slot_copies(false);
    if (!slot_copies && input_readers->size() != 2) {
        return std::nullopt;
    }
    ggml_tensor * last = (*input_readers)[0] == conv ? (*input_readers)[1] : (*input_readers)[0];
    ggml_tensor * conv_cpy = nullptr;
    ggml_tensor * conv_cont = nullptr;
    std::optional<ggml_metalium_rs_row_plan> conv_row;
    std::vector<ggml_tensor *> slot_kills;
    std::vector<ggml_tensor *> slot_sinks;
    if (slot_copies) {
        // window w starts at column T - (Kw - 1) + w; a slot reaching back past the ubatch copies the history (w = 0)
        const int64_t Kw = std::min(T + 1, K);
        for (ggml_tensor * view : *input_readers) {
            if (view == conv) {
                continue;
            }
            if (view->op != GGML_OP_VIEW || view->view_src != conv_input || view->ne[0] != taps - 1 || view->ne[1] != C ||
                view->ne[2] != 1 || view->ne[3] != 1 || view->nb[0] != f32 || view->nb[1] != conv_input->nb[1] ||
                view->view_offs % f32 != 0) {
                return std::nullopt;
            }
            const int64_t window = static_cast<int64_t>(view->view_offs / f32) - (T - (Kw - 1));
            ggml_tensor * cpy = nullptr;
            ggml_tensor * cont = nullptr;
            const std::optional<ggml_metalium_rs_row_plan> row = window >= 0 && window < Kw ?
                metalium_gdn_layer_write_back(view, site.conv_store, facts, &cpy, &cont, 1) : std::nullopt;
            if (!row) {
                return std::nullopt;
            }
            for (const auto & seen : site.slot_rows) {
                if (seen.second == row->first) {
                    return std::nullopt;
                }
            }
            site.slot_rows.push_back({static_cast<uint32_t>(window), row->first});
            slot_kills.push_back(view);
            if (cont != nullptr) {
                slot_kills.push_back(cont);
            }
            slot_sinks.push_back(cpy);
        }
        site.windows = static_cast<uint32_t>(Kw);
        conv_row = ggml_metalium_rs_row_plan{};
    } else if (site.snapshots) {
        // the snapshot form: SET_ROWS of the last min(T + 1, K) windows into the conv store's slots
        const std::vector<ggml_tensor *> * window_readers = facts.readers_of(last);
        ggml_tensor * set_rows = window_readers != nullptr && window_readers->size() == 1 ? window_readers->front() : nullptr;
        // window w starts at column T - (Kw - 1) + w, one column apart: the window after token T - Kw + w (w = 0 with
        // Kw = T + 1 is the history); the slots are whole rows of the store, written at the rows the index names
        const int64_t Kw = std::min(T + 1, K);
        const ggml_tensor * slots = set_rows != nullptr ? set_rows->src[2] : nullptr;
        const ggml_tensor * slot_ids = set_rows != nullptr ? set_rows->src[1] : nullptr;
        const size_t row_bytes = site.conv_store->nb[1];
        if (last->op != GGML_OP_VIEW || last->view_src != conv_input || last->ne[0] != taps - 1 || last->ne[1] != Kw ||
            last->ne[2] != C || last->ne[3] != 1 || last->nb[0] != f32 || last->nb[1] != f32 || last->nb[2] != conv_input->nb[1] ||
            last->view_offs != static_cast<size_t>(T - (Kw - 1)) * f32 || set_rows == nullptr || set_rows->op != GGML_OP_SET_ROWS ||
            set_rows->src[0] != last || slot_ids == nullptr || slots == nullptr ||
            ggml_metalium_storage_leaf(slots) != site.conv_store || slot_ids->type != GGML_TYPE_I32 || slot_ids->ne[0] != Kw ||
            ggml_nelements(slot_ids) != Kw || !ggml_is_contiguous(slot_ids) || slots->type != GGML_TYPE_F32 ||
            slots->ne[0] != taps - 1 || slots->ne[2] != C || slots->ne[3] != 1 || slots->nb[0] != f32 ||
            slots->nb[2] != static_cast<size_t>(taps - 1) * f32 || row_bytes != static_cast<size_t>((taps - 1) * C) * f32 ||
            slots->nb[1] % row_bytes != 0 || slots->view_offs % row_bytes != 0) {
            return std::nullopt;
        }
        site.conv_windows = set_rows;
        site.windows = static_cast<uint32_t>(Kw);
        conv_row = ggml_metalium_rs_row_plan{};
    } else {
        if (last->op != GGML_OP_VIEW || last->view_src != conv_input || last->view_offs != static_cast<size_t>(T) * f32 ||
            last->ne[0] != taps - 1 || last->ne[1] != C || last->ne[2] != 1 || last->nb[1] != conv_input->nb[1]) {
            return std::nullopt;
        }
        conv_row = metalium_gdn_layer_write_back(last, site.conv_store, facts, &conv_cpy, &conv_cont);
    }
    // the state write-back: the result's state rows, its only reader besides the output view
    const std::vector<ggml_tensor *> * result_readers = facts.readers_of(gdn);
    if (!conv_row || result_readers == nullptr || result_readers->size() != 2 || facts.readers(gdn) != 2) {
        return std::nullopt;
    }
    ggml_tensor * new_state = (*result_readers)[0] == output ? (*result_readers)[1] : (*result_readers)[0];
    ggml_tensor * state_cpy = nullptr;
    ggml_tensor * state_cont = nullptr;
    if (new_state->op != GGML_OP_VIEW || new_state->view_src != gdn ||
        new_state->view_offs != static_cast<size_t>(S * H_v * T) * f32 || !ggml_is_contiguous(new_state)) {
        return std::nullopt;
    }
    // the snapshot form writes the last min(T, K) states, slot s at row first + s * group_stride
    const std::optional<ggml_metalium_rs_row_plan> state_row = metalium_gdn_layer_write_back(new_state, site.state_store, facts,
        &state_cpy, &state_cont, site.snapshots ? static_cast<uint32_t>(std::min(T, K)) : 0);
    if (!state_row) {
        return std::nullopt;
    }
    site.conv_row = conv_row->first;
    site.state_row = state_row->first;
    site.state_rows = *state_row;
    // the gates
    ggml_tensor * g = gdn->src[3];
    ggml_tensor * beta = gdn->src[4];
    ggml_tensor * gate = g != nullptr && g->op == GGML_OP_RESHAPE ? g->src[0] : nullptr;
    ggml_tensor * softplus = gate != nullptr && gate->op == GGML_OP_MUL ? gate->src[0] : nullptr;
    ggml_tensor * biased = unary(softplus, GGML_UNARY_OP_SOFTPLUS) ? softplus->src[0] : nullptr;
    if (biased == nullptr || biased->op != GGML_OP_ADD || !unary(beta, GGML_UNARY_OP_SIGMOID)) {
        return std::nullopt;
    }
    site.neg_exp_a = gate->src[1];
    site.alpha = biased->src[0];
    site.dt_bias = biased->src[1];
    site.b = beta->src[0];
    for (const ggml_tensor * t : {gate, softplus, biased, site.alpha, site.dt_bias, site.neg_exp_a}) {
        const int64_t per_token = t == site.dt_bias || t == site.neg_exp_a ? 1 : T;
        if (ggml_nelements(t) != H_v * per_token || !ggml_is_contiguous(t) || t->type != GGML_TYPE_F32 || t->ne[0] != H_v) {
            return std::nullopt;
        }
    }
    if (ggml_nelements(site.b) != H_v * T || !ggml_is_contiguous(site.b) || site.b->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    // every node inside read by the fusion alone; the private ones the planner checks itself
    if (!read_by(mix, 3) || !read_by(output, 1) || !read_by(new_state, 1) || (!slot_copies && !read_by(last, 1))) {
        return std::nullopt;
    }
    site.kill_requests = {normed, rms, output, gate_z, views[0], views[1], views[2], conv, g, gate, softplus, biased, beta,
                          state, new_state};
    if (slot_copies) {
        site.kill_requests.insert(site.kill_requests.end(), slot_kills.begin(), slot_kills.end());
    } else {
        site.kill_requests.push_back(last);
    }
    site.kill_requests.insert(site.kill_requests.end(), norms.begin(), norms.end());
    // gdn_ab_merge (one token, one sequence): alpha and b, through RESHAPEs, MUL_MATs of one one-row activation over 2-D
    // weight leaves of one type, read by the fusion alone; the root runs them as one matmul over a merged store
    if (T == 1 && !site.snapshots && facts.admission != nullptr &&
        ggml_metalium_gdn_ab_merge_refusal(g_gdn_ab_merge_switch, *facts.admission) == nullptr) {
        std::vector<ggml_tensor *> chain;
        auto product_of = [&](ggml_tensor * t) -> ggml_tensor * {
            while (t != nullptr && t->op == GGML_OP_RESHAPE && read_by(t, 1)) {
                chain.push_back(t);
                t = t->src[0];
            }
            return t != nullptr && t->op == GGML_OP_MUL_MAT && read_by(t, 1) ? t : nullptr;
        };
        const size_t base = chain.size();
        ggml_tensor * alpha_mm = product_of(site.alpha);
        ggml_tensor * b_mm = product_of(site.b);
        if (alpha_mm != nullptr && b_mm != nullptr && alpha_mm != b_mm &&
            ggml_metalium_gdn_ab_merge_shape_refusal(alpha_mm, b_mm, H_v) == nullptr) {
            chain.push_back(alpha_mm);
            chain.push_back(b_mm);
            site.kill_requests.insert(site.kill_requests.end(), chain.begin() + static_cast<std::ptrdiff_t>(base), chain.end());
            site.root_reads.push_back(alpha_mm->src[1]);
            site.ab_activation = alpha_mm->src[1];
            site.alpha_weight = alpha_mm->src[0];
            site.b_weight = b_mm->src[0];
        }
    }
    for (ggml_tensor * cont : {conv_cont, state_cont}) {
        if (cont != nullptr) {
            site.kill_requests.push_back(cont);
        }
    }
    site.kill_requests.insert(site.kill_requests.end(), {history, token});
    site.internal_kill_requests = {gdn, mix, conv_input};
    site.sink_kill_requests = {state_cpy};
    if (slot_copies) {
        site.sink_kill_requests.insert(site.sink_kill_requests.end(), slot_sinks.begin(), slot_sinks.end());
    } else {
        site.sink_kill_requests.push_back(site.snapshots ? site.conv_windows : conv_cpy);
    }
    // the snapshot form: the root reads the gathers' and the windows' indices
    if (site.snapshots) {
        site.root_reads = {site.x, site.conv_gather->src[1], site.state_gather->src[1]};
        if (site.conv_windows != nullptr) {
            site.root_reads.push_back(site.conv_windows->src[1]);
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        const metalium_rs_gather & g_rs = *gathered[i];
        site.kill_requests.insert(site.kill_requests.end(), g_rs.kills.begin(), g_rs.kills.end());
        site.internal_kill_requests.insert(site.internal_kill_requests.end(), g_rs.internal.begin(), g_rs.internal.end());
        site.sink_kill_requests.insert(site.sink_kill_requests.end(), g_rs.sinks.begin(), g_rs.sinks.end());
    }
    // the program against the kernel config buffer, sized once the layer has matched
    if (facts_.layer_program_bytes) {
        const ggml_metalium_gdn_step_fused_plan plan = ggml_metalium_plan_gdn_layer_fused(gdn, taps, facts_.l1_budget_bytes, facts_.cores,
            facts_.kernel_config_bytes, facts_.layer_program_bytes(static_cast<uint32_t>(S), static_cast<uint32_t>(H_v), static_cast<uint32_t>(H_k),
                                                                   site.gate), facts_.layer_tokens);
        if (plan.refusal != nullptr) {
            if (facts.admission != nullptr && facts.admission->print_taken &&
                sites.firstReport(std::to_string(S) + " " + std::to_string(H_v) + " " + std::to_string(H_k) + " " +
                                 ggml_unary_op_name(site.gate))) {
                GGML_LOG_INFO("Metalium: the fused GDN layer at S %lld, %lld value heads over %lld key heads (%s gate) keeps the fused "
                        "step and the composed ops: %s (%llu B of a %llu B buffer)\n", (long long) S, (long long) H_v, (long long) H_k,
                        ggml_unary_op_name(site.gate), plan.refusal,
                        (unsigned long long) plan.program_bytes, (unsigned long long) facts_.kernel_config_bytes);
            }
            return std::nullopt;
        }
    }
    // the token loop where it is on and fits, else a program per token
    const uint32_t tokens = static_cast<uint32_t>(T);
    const uint32_t windows = site.snapshots ? std::min(tokens, site.windows) : 1;
    const char * loop_refusal = ggml_metalium_gdn_layer_loop_refusal(facts_.layer_loop,
        ggml_metalium_plan_gdn_layer_fused(gdn, taps, UINT64_MAX, facts_.cores, UINT64_MAX, 0, facts_.layer_tokens),
        static_cast<uint32_t>(S / 32), tokens, windows, facts_.l1_budget_bytes);
    site.loop = tokens > 1 && loop_refusal == nullptr && site.slot_rows.empty();
    if (tokens > 1 && facts_.layer_loop && loop_refusal != nullptr &&
        sites.firstReport("loop " + std::to_string(S) + " " + std::to_string(H_v) + " " + std::to_string(tokens) + " " +
                         std::to_string(windows))) {
        GGML_LOG_DEBUG("Metalium: the fused GDN layer at S %lld, %lld value heads keeps a program per token for %u tokens (%u windows): %s\n",
                (long long) S, (long long) H_v, tokens, windows, loop_refusal);
    }
    return site;
}

std::optional<FusionCandidate> GdnLayerFusedLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                  MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts, sites);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    candidate.internal_kill_requests = std::move(site->internal_kill_requests);
    candidate.sink_kill_requests = std::move(site->sink_kill_requests);
    candidate.root_reads = std::move(site->root_reads);
    return candidate;
}

bool GdnLayerFusedLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                       MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts, sites);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::gdn_fused_layer);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool GdnLayerFusedLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                        MetaliumFusionSites & sites) const {
    GGML_UNUSED(ctx);
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto * conv_store = static_cast<ggml_tensor_extra_metalium *>(site.conv_store->extra);
    auto * state_store = static_cast<ggml_tensor_extra_metalium *>(site.state_store->extra);
    GGML_ASSERT(conv_store != nullptr && conv_store->is_row_folded() && state_store != nullptr && state_store->is_row_folded() &&
                "metalium: a store of the fused GDN layer is not held as its row fold");
    ggml_metalium_gdn_layer_operands layer{site.root, site.gdn, site.x, site.conv_kernel, site.alpha, site.dt_bias,
                                           site.neg_exp_a, site.b, site.z, site.norm_weight, site.norm_eps, site.gate,
                                           site.q, site.k};
    layer.ab_activation = site.ab_activation;
    layer.alpha_weight = site.alpha_weight;
    layer.b_weight = site.b_weight;
    // one program per token, in order: each advances the conv window and the state in place for the next
    const uint32_t tokens = static_cast<uint32_t>(site.gdn->src[2]->ne[2]);
    std::vector<ttnn::Tensor> outputs;
    outputs.reserve(tokens);
    if (site.loop) {
        // the token loop: one program, the rows the per-token programs and their copies write
        ggml_metalium_gdn_layer_loop loop;
        loop.tokens = tokens;
        loop.state_rows.assign(tokens, ggml_metalium_gdn_layer_loop_none);
        if (!site.snapshots) {
            loop.state_rows.back() = site.state_row;
            loop.windows = {{tokens - 1, site.conv_row}};
            loop.window_out = conv_store->row_folded.get();
            loop.state_out = state_store->row_folded.get();
            outputs.push_back(ggml_metalium_gdn_layer_fused(layer, *conv_store->row_folded, site.conv_row, *state_store->row_folded,
                                                            site.state_row, 0, &loop));
        } else {
            const ttnn::Tensor conv_rows = ggml_metalium_gdn_layer_gathered_row(site.conv_gather);
            const ttnn::Tensor state_rows = ggml_metalium_gdn_layer_gathered_row(site.state_gather);
            const uint32_t windows = site.windows;
            ttnn::Tensor kept = ggml_metalium_gdn_layer_window_rows(conv_rows, windows);
            if (windows > tokens) {
                ggml_metalium_gdn_layer_keep_window(conv_rows, kept, 0);
            }
            for (uint32_t t = 0; t < tokens; ++t) {
                const uint32_t back = tokens - 1 - t;
                if (back < site.state_rows.groups) {
                    loop.state_rows[t] = site.state_rows.first + back * site.state_rows.group_stride;
                }
                if (t + windows >= tokens) {
                    loop.windows.push_back({t, t + windows - tokens});
                }
            }
            loop.window_out = &kept;
            loop.state_out = ggml_metalium_gdn_layer_store_rows(site.state_store);
            outputs.push_back(ggml_metalium_gdn_layer_fused(layer, conv_rows, 0, state_rows, 0, 0, &loop));
            ggml_metalium_gdn_layer_write_windows(site.conv_windows, kept);
        }
    } else if (!site.snapshots) {
        for (uint32_t t = 0; t < tokens; ++t) {
            outputs.push_back(ggml_metalium_gdn_layer_fused(layer, *conv_store->row_folded, site.conv_row, *state_store->row_folded,
                                                            site.state_row, t));
        }
    } else {
        // over one-row copies of the rows the index names: after token t the state goes to snapshot T - 1 - t, and the
        // conv row, the window after token t, to window T - Kw + t's row of the windows the SET_ROWS writes at its index
        const ttnn::Tensor conv_rows = ggml_metalium_gdn_layer_gathered_row(site.conv_gather);
        const ttnn::Tensor state_rows = ggml_metalium_gdn_layer_gathered_row(site.state_gather);
        const uint32_t windows = site.windows;
        const bool slots = !site.slot_rows.empty();
        if (slots) {
            facts_.slot_copies(true);
        }
        if (slots && facts_.snapshot_rows && facts_.snapshot_rows()) {
            // the slot-copies form: each token writes its window straight to its slot's store row (and reads the
            // previous token's there); a window of several slots is copied to the others, the history to its slots
            const ttnn::Tensor * store_rows = ggml_metalium_gdn_layer_store_rows(site.state_store);
            const ttnn::Tensor * conv_rows_out = ggml_metalium_gdn_layer_store_rows(site.conv_store);
            std::vector<std::pair<uint32_t, uint32_t>> history, copies;
            std::vector<int64_t> first_row(windows, -1);
            for (const auto & [w, row] : site.slot_rows) {
                if (windows > tokens && w == 0) {
                    history.push_back({0, row});
                } else if (first_row[w] < 0) {
                    first_row[w] = row;
                } else {
                    copies.push_back({static_cast<uint32_t>(first_row[w]), row});
                }
            }
            ggml_metalium_gdn_layer_rows_out in{&conv_rows, 0, &state_rows, 0};
            for (uint32_t t = 0; t < tokens; ++t) {
                const uint32_t back = tokens - 1 - t;
                ggml_metalium_gdn_layer_rows_out out = in;
                if (back < site.state_rows.groups) {
                    out.state = store_rows;
                    out.state_row = site.state_rows.first + back * site.state_rows.group_stride;
                }
                if (t + windows >= tokens && first_row[t + windows - tokens] >= 0) {
                    out.conv = conv_rows_out;
                    out.conv_row = static_cast<uint32_t>(first_row[t + windows - tokens]);
                }
                outputs.push_back(ggml_metalium_gdn_layer_fused(layer, *in.conv, in.conv_row, *in.state, in.state_row, t, nullptr, &out));
                in = out;
            }
            ggml_metalium_gdn_layer_write_conv_rows(site.conv_store, conv_rows, history);
            ggml_metalium_gdn_layer_write_conv_rows(site.conv_store, *conv_rows_out, copies);
            ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.root->extra),
                tokens == 1 ? std::move(outputs.front()) : reshape_tt_tensor_into_ggml(ttnn::concat(outputs, 1), site.root));
            return true;
        }
        ttnn::Tensor kept = ggml_metalium_gdn_layer_window_rows(conv_rows, windows);
        if (windows > tokens) {
            ggml_metalium_gdn_layer_keep_window(conv_rows, kept, 0);
        }
        // the kept windows to the SET_ROWS's slots, or (the slot-copies form) each to its CPYs' rows
        auto write_windows = [&site](const ttnn::Tensor & kept_windows) {
            if (site.conv_windows != nullptr) {
                ggml_metalium_gdn_layer_write_windows(site.conv_windows, kept_windows);
            } else {
                ggml_metalium_gdn_layer_write_conv_rows(site.conv_store, kept_windows, site.slot_rows);
            }
        };
        if (facts_.snapshot_rows && facts_.snapshot_rows()) {
            // each token reads the rows the previous one wrote and writes its state to its snapshot row and its window
            // to its kept row directly; a token with neither keeps the one-row copy in place
            const ttnn::Tensor * store_rows = ggml_metalium_gdn_layer_store_rows(site.state_store);
            ggml_metalium_gdn_layer_rows_out in{&conv_rows, 0, &state_rows, 0};
            for (uint32_t t = 0; t < tokens; ++t) {
                const uint32_t back = tokens - 1 - t;
                ggml_metalium_gdn_layer_rows_out out = in;
                if (back < site.state_rows.groups) {
                    out.state = store_rows;
                    out.state_row = site.state_rows.first + back * site.state_rows.group_stride;
                }
                if (t + windows >= tokens) {
                    out.conv = &kept;
                    out.conv_row = t + windows - tokens;
                }
                outputs.push_back(ggml_metalium_gdn_layer_fused(layer, *in.conv, in.conv_row, *in.state, in.state_row, t, nullptr, &out));
                in = out;
            }
            write_windows(kept);
            ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.root->extra),
                tokens == 1 ? std::move(outputs.front()) : reshape_tt_tensor_into_ggml(ttnn::concat(outputs, 1), site.root));
            return true;
        }
        for (uint32_t t = 0; t < tokens; ++t) {
            outputs.push_back(ggml_metalium_gdn_layer_fused(layer, conv_rows, 0, state_rows, 0, t));
            const uint32_t back = tokens - 1 - t;
            if (back < site.state_rows.groups) {
                ggml_metalium_gdn_layer_write_store_row(site.state_store, state_rows,
                                                        site.state_rows.first + back * site.state_rows.group_stride);
            }
            if (t + windows >= tokens) {
                ggml_metalium_gdn_layer_keep_window(conv_rows, kept, t + windows - tokens);
            }
        }
        write_windows(kept);
    }
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.root->extra),
        tokens == 1 ? std::move(outputs.front())
                    : reshape_tt_tensor_into_ggml(outputs.size() == 1 ? outputs.front() : ttnn::concat(outputs, 1), site.root));
    return true;
}

std::optional<SsmConvRowsLowering::Site>
SsmConvRowsLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (!switched_on_ || node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SILU || node->type != GGML_TYPE_F32) {
        return std::nullopt;
    }
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    ggml_tensor * conv = node->src[0];
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        !read_by(conv, 1)) {
        return std::nullopt;
    }
    ggml_tensor * conv_input = conv->src[0];
    const ggml_tensor * kernel = conv->src[1];
    if (conv_input == nullptr || kernel == nullptr || kernel->type != GGML_TYPE_F32 || !ggml_is_contiguous(kernel) ||
        kernel->ne[2] != 1 || kernel->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t taps = kernel->ne[0], C = kernel->ne[1], T = conv->ne[1], B = conv->ne[2];
    if (taps < 2 || conv->ne[0] != C || conv->ne[3] != 1 || T < 2 || T + 1 < taps ||
        conv_input->op != GGML_OP_CONCAT || ggml_get_op_params_i32(conv_input, 0) != 0 || conv_input->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_input) || conv_input->ne[0] != T + taps - 1 || conv_input->ne[1] != C ||
        conv_input->ne[2] != B || conv_input->ne[3] != 1) {
        return std::nullopt;
    }
    const ggml_tensor * history = conv_input->src[0];
    ggml_tensor * token = conv_input->src[1];
    if (history == nullptr || history->ne[0] != taps - 1 || history->ne[1] != C || history->ne[2] != B ||
        token == nullptr || token->op != GGML_OP_TRANSPOSE || token->ne[0] != T || token->ne[1] != C || token->ne[2] != B) {
        return std::nullopt;
    }
    const ggml_tensor * x = token->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != C || x->ne[1] != T || x->ne[2] != B ||
        x->ne[3] != 1 || !read_by(token, 1)) {
        return std::nullopt;
    }
    // the write-back: the window's last taps - 1 columns, conv_input's only reader besides the conv, copied by a CPY
    // that nothing reads
    const std::vector<ggml_tensor *> * input_readers = facts.readers_of(conv_input);
    if (input_readers == nullptr || input_readers->size() != 2 || facts.readers(conv_input) != 2) {
        return std::nullopt;
    }
    ggml_tensor * last = (*input_readers)[0] == conv ? (*input_readers)[1] : (*input_readers)[0];
    if (last->op != GGML_OP_VIEW || last->view_src != conv_input || last->src[0] != conv_input ||
        last->view_offs != static_cast<size_t>(T) * sizeof(float) || last->ne[0] != taps - 1 || last->ne[1] != C ||
        last->ne[2] != B || last->ne[3] != 1 || last->nb[0] != sizeof(float) || last->nb[1] != conv_input->nb[1] ||
        last->nb[2] != conv_input->nb[2] || !read_by(last, 1)) {
        return std::nullopt;
    }
    ggml_tensor * cpy = facts.readers_of(last)->front();
    if (cpy->op != GGML_OP_CPY || cpy->src[0] != last || facts.readers(cpy) != 0) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.op = {node, x, history, last, cpy};
    site.kill_requests = {conv, token, last};
    site.internal_kill_requests = {conv_input};
    site.sink_kill_requests = {cpy};
    return site;
}

std::optional<FusionCandidate> SsmConvRowsLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    candidate.internal_kill_requests = std::move(site->internal_kill_requests);
    candidate.sink_kill_requests = std::move(site->sink_kill_requests);
    return candidate;
}

bool SsmConvRowsLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::gdn_prefill_rows);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool SsmConvRowsLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                      MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    ggml_metalium_ssm_conv_rows(ctx, found->op);
    return true;
}

namespace {
// Inkling 2's convolution above a conv (inkling2.cpp convolve), T = 1 token, or with `chunk` T >= 3:
//   root = SCALE(ADD(cur, out), s),  out = RESHAPE(conv) [+ term_0 .. + term_{taps-1}]
//   term_lag = RESHAPE(MUL(RESHAPE(CONT(TRANSPOSE(VIEW(conv_input, T columns from taps - 1 - lag)))), VIEW(RESHAPE(dyn), lag)))
// each node read by the next alone; the tap views of RESHAPE(dyn) [taps, heads, T] are its only readers.
struct inkling_conv_form {
    ggml_tensor * conv = nullptr;
    ggml_tensor * cur = nullptr;
    std::vector<ggml_tensor *> kills;
    std::vector<ggml_tensor *> internal;
    std::vector<ggml_tensor *> windows;   // conv_input's views the terms read
    std::vector<uint32_t> window_lags;    // each window's lag (its column is taps - 1 - lag)
    const ggml_tensor * dyn = nullptr;
    uint32_t heads = 0;
    float scale = 1.0f;
};

std::optional<inkling_conv_form> metalium_inkling_conv_form(ggml_tensor * root, const FusionFacts & facts, bool chunk = false) {
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers) &&
            (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    if (root == nullptr || root->op != GGML_OP_SCALE || ggml_get_op_params_f32(root, 1) != 0.0f || root->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(root) || (chunk ? root->ne[1] < 3 : root->ne[1] != 1) || root->ne[2] != 1 || root->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t T = root->ne[1];
    inkling_conv_form f;
    f.scale = ggml_get_op_params_f32(root, 0);
    ggml_tensor * add = root->src[0];
    if (add == nullptr || add->op != GGML_OP_ADD || !read_by(add, 1) || !ggml_are_same_shape(add, root)) {
        return std::nullopt;
    }
    f.kills.push_back(add);
    f.cur = add->src[0];
    ggml_tensor * out = add->src[1];
    const ggml_tensor * dyn3d = nullptr;
    uint32_t lags = 0;
    while (out != nullptr && out->op == GGML_OP_ADD) {
        if (!read_by(out, 1)) {
            return std::nullopt;
        }
        ggml_tensor * term = out->src[1];
        ggml_tensor * mul = term != nullptr && term->op == GGML_OP_RESHAPE && read_by(term, 1) ? term->src[0] : nullptr;
        ggml_tensor * win3d = mul != nullptr && mul->op == GGML_OP_MUL && read_by(mul, 1) ? mul->src[0] : nullptr;
        ggml_tensor * tap = mul != nullptr ? mul->src[1] : nullptr;
        ggml_tensor * cont = win3d != nullptr && win3d->op == GGML_OP_RESHAPE && read_by(win3d, 1) ? win3d->src[0] : nullptr;
        ggml_tensor * tr = cont != nullptr && cont->op == GGML_OP_CONT && read_by(cont, 1) ? cont->src[0] : nullptr;
        ggml_tensor * view = tr != nullptr && tr->op == GGML_OP_TRANSPOSE && read_by(tr, 1) ? tr->src[0] : nullptr;
        if (view == nullptr || view->op != GGML_OP_VIEW || !read_by(view, 1) || tap == nullptr || tap->op != GGML_OP_VIEW ||
            !read_by(tap, 1) || tap->src[0] == nullptr || tap->src[0]->op != GGML_OP_RESHAPE ||
            (dyn3d != nullptr && tap->src[0] != dyn3d) || tap->type != GGML_TYPE_F32 || view->type != GGML_TYPE_F32) {
            return std::nullopt;
        }
        dyn3d = tap->src[0];
        const size_t lag = tap->view_offs / sizeof(float);
        if (tap->view_offs % sizeof(float) != 0 || lag >= 32 || (lags & (1u << lag)) != 0 || tap->ne[0] != 1 ||
            tap->ne[1] != dyn3d->ne[1] || win3d->ne[1] != dyn3d->ne[1] || win3d->ne[0] * win3d->ne[1] != root->ne[0] ||
            (chunk && (tap->ne[2] != T || win3d->ne[2] != T || tap->nb[1] != dyn3d->nb[1] || tap->nb[2] != dyn3d->nb[2]))) {
            return std::nullopt;
        }
        lags |= 1u << lag;
        f.window_lags.push_back(static_cast<uint32_t>(lag));
        f.kills.insert(f.kills.end(), {out, term, mul, win3d, cont, tr, view, tap});
        f.windows.push_back(view);
        out = out->src[0];
    }
    if (out == nullptr || out->op != GGML_OP_RESHAPE || !read_by(out, 1) || out->src[0] == nullptr ||
        out->src[0]->op != GGML_OP_SSM_CONV) {
        return std::nullopt;
    }
    f.kills.push_back(out);
    f.conv = out->src[0];
    const int64_t taps = f.conv->src[1] != nullptr ? f.conv->src[1]->ne[0] : 0;
    if (dyn3d != nullptr) {
        // every lag once, the tap views dyn3d's only readers, dyn3d [taps, heads, T] over the dynamic taps
        if (lags != (1u << taps) - 1 || dyn3d->ne[0] != taps || dyn3d->ne[2] != T || !read_by(dyn3d, static_cast<size_t>(taps)) ||
            dyn3d->src[0] == nullptr || dyn3d->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn3d->src[0]) ||
            ggml_nelements(dyn3d->src[0]) != taps * dyn3d->ne[1] * T) {
            return std::nullopt;
        }
        f.internal.push_back(const_cast<ggml_tensor *>(dyn3d));
        f.dyn = dyn3d->src[0];
        f.heads = static_cast<uint32_t>(dyn3d->ne[1]);
    }
    return f;
}
}  // namespace

// The history's views down to the gather: inert while each is read by the next alone; the gather too (with build_rs's
// view of it and its empty copy of extra rows, metalium_gdn_rs_gather) where the whole chain is. Appended to the site's kill
// lists; false where the history is no chain of views over the gather.
template <typename Site>
static bool metalium_history_kills(ggml_tensor * history, ggml_tensor * gather, const FusionFacts & facts, Site & site) {
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    for (ggml_tensor * v = history;; v = v->src[0]) {
        if (v == nullptr || (v->op != GGML_OP_VIEW && v->op != GGML_OP_RESHAPE)) {
            return false;
        }
        if (!read_by(v, 1)) {
            // read by the views of other windows too (Inkling 2's several convs on one gather): the rest of the chain dies
            // after planning where all its readers are inert (FusionCandidate::shared_kill_chains)
            std::vector<ggml_tensor *> chain;
            for (ggml_tensor * u = v; u != nullptr && (u->op == GGML_OP_VIEW || u->op == GGML_OP_RESHAPE); u = u->src[0]) {
                chain.push_back(u);
                ggml_tensor * under = u->src[0];
                if (under == gather || (under != nullptr && under->op == GGML_OP_VIEW && under->src[0] == gather)) {
                    if (const std::optional<metalium_rs_gather> rs = metalium_gdn_rs_gather(under, facts)) {
                        chain.insert(chain.end(), rs->kills.begin(), rs->kills.end());
                        chain.insert(chain.end(), rs->internal.begin(), rs->internal.end());
                        chain.insert(chain.end(), rs->sinks.begin(), rs->sinks.end());
                        site.shared_kill_chain = std::move(chain);
                    }
                    break;
                }
            }
            break;
        }
        site.kill_requests.push_back(v);
        ggml_tensor * below = v->src[0];
        const bool rs_view = below != nullptr && below->op == GGML_OP_VIEW && below->src[0] == gather;
        if (below == gather || rs_view) {
            const std::optional<metalium_rs_gather> rs = metalium_gdn_rs_gather(below, facts);
            if (rs && read_by(below, 1)) {
                site.kill_requests.insert(site.kill_requests.end(), rs->kills.begin(), rs->kills.end());
                site.internal_kill_requests.insert(site.internal_kill_requests.end(), rs->internal.begin(), rs->internal.end());
                site.sink_kill_requests.insert(site.sink_kill_requests.end(), rs->sinks.begin(), rs->sinks.end());
            }
            break;
        }
    }
    return true;
}

std::optional<SsmConvStepLowering::Site>
SsmConvStepLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    // root: the SiLU over the conv, the conv itself where no SiLU reads it (a plain window, act none), or Inkling 2's SCALE
    // over the token plus the conv and its dynamic taps (metalium_inkling_conv_form; GGML_METALIUM_INKLING_CONV=0 off)
    static const bool inkling_conv_on = ggml_metalium_env_flag("GGML_METALIUM_INKLING_CONV", true);
    std::optional<inkling_conv_form> ink;
    if (inkling_conv_on && node->op == GGML_OP_SCALE) {
        ink = metalium_inkling_conv_form(node, facts);
        if (!ink) {
            return std::nullopt;
        }
    }
    const bool plain_root = node->op == GGML_OP_SSM_CONV;
    if (!facts_.conv_step_on || !facts_.store_resident ||
        (!plain_root && !ink && (node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SILU)) ||
        node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return std::nullopt;
    }
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    Site site;
    site.root = node;
    // down to the conv through the bias ADD and a RESHAPE, each read by the next alone
    ggml_tensor * t = plain_root ? node : node->src[0];
    const ggml_tensor * bias = nullptr;
    if (plain_root) {
        // a conv a SiLU reads (through a RESHAPE and a bias ADD, each read alone) is the SiLU-rooted site's
        const ggml_tensor * up = node;
        for (int step = 0; step < 3; ++step) {
            const std::vector<ggml_tensor *> * of = facts.readers_of(up);
            if (of == nullptr || of->size() != 1) {
                break;
            }
            up = of->front();
            if (up->op == GGML_OP_UNARY && ggml_get_unary_op(up) == GGML_UNARY_OP_SILU) {
                return std::nullopt;
            }
            if (up->op != GGML_OP_RESHAPE && up->op != GGML_OP_ADD) {
                break;
            }
        }
        // a conv under Inkling 2's form is that form's root's
        if (inkling_conv_on) {
            ggml_tensor * walk = node;
            for (int step = 0; step < 12; ++step) {
                const std::vector<ggml_tensor *> * of = facts.readers_of(walk);
                if (of == nullptr || of->size() != 1) {
                    break;
                }
                walk = of->front();
                if (walk->op == GGML_OP_SCALE) {
                    const std::optional<inkling_conv_form> above = metalium_inkling_conv_form(walk, facts);
                    if (above && above->conv == node) {
                        return std::nullopt;
                    }
                    break;
                }
                if (walk->op != GGML_OP_RESHAPE && walk->op != GGML_OP_ADD) {
                    break;
                }
            }
        }
    }
    if (ink) {
        t = ink->conv;
        site.kill_requests = ink->kills;
        site.internal_kill_requests = ink->internal;
    }
    if (!ink && !plain_root && t != nullptr && t->op == GGML_OP_ADD && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && read_by(t, 1)) {
        bias = t->src[1];
        site.kill_requests.push_back(t);
        t = t->src[0];
    }
    if (!ink && !plain_root && t != nullptr && t->op == GGML_OP_RESHAPE && read_by(t, 1)) {
        site.kill_requests.push_back(t);
        t = t->src[0];
    }
    ggml_tensor * conv = t;
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        (!plain_root && !read_by(conv, 1))) {
        return std::nullopt;
    }
    ggml_tensor * conv_input = conv->src[0];
    const ggml_tensor * kernel = conv->src[1];
    if (conv_input == nullptr || kernel == nullptr || kernel->type != GGML_TYPE_F32 || !ggml_is_contiguous(kernel) ||
        kernel->ne[2] != 1 || kernel->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t taps = kernel->ne[0], C = kernel->ne[1], K = taps - 1;
    if (conv->ne[0] != C || conv->ne[1] != 1 || conv->ne[2] != 1 || conv->ne[3] != 1 || ggml_nelements(node) != C ||
        (bias != nullptr && (bias->type != GGML_TYPE_F32 || ggml_nelements(bias) != C || bias->ne[0] != C || !ggml_is_contiguous(bias) ||
                             node->src[0]->src[1] != bias))) {
        return std::nullopt;
    }
    if (conv_input->op != GGML_OP_CONCAT || ggml_get_op_params_i32(conv_input, 0) != 0 || conv_input->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_input) || conv_input->ne[0] != taps || conv_input->ne[1] != C || conv_input->ne[2] != 1 ||
        conv_input->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * history = conv_input->src[0];
    ggml_tensor * token = conv_input->src[1];
    if (history == nullptr || history->type != GGML_TYPE_F32 || history->ne[0] != K || history->ne[1] != C || history->ne[2] != 1 ||
        history->ne[3] != 1 || history->nb[0] != sizeof(float) || history->nb[1] != static_cast<size_t>(K) * sizeof(float) ||
        token == nullptr || token->op != GGML_OP_TRANSPOSE || token->ne[0] != 1 || token->ne[1] != C || !read_by(token, 1)) {
        return std::nullopt;
    }
    const ggml_tensor * x = token->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->ne[0] != C || ggml_nelements(x) != C || x->nb[0] != sizeof(float)) {
        return std::nullopt;
    }
    // the token added back is the conv's own token
    if (ink && ink->cur != x && x->src[0] != ink->cur) {
        return std::nullopt;
    }
    // the history: a view of a whole one-row store's gather (build_rs), at element `segment` of the row
    ggml_tensor * gather = history->view_src;
    if (gather == nullptr || gather->op != GGML_OP_GET_ROWS || history->view_offs % sizeof(float) != 0) {
        return std::nullopt;
    }
    const ggml_tensor * store = ggml_metalium_storage_leaf(gather->src[0]);
    if (store == nullptr || store->type != GGML_TYPE_F32 || store->ne[1] != 1 || ggml_nelements(gather->src[0]) != ggml_nelements(store) ||
        ggml_nelements(gather) != ggml_nelements(store) || !facts_.store_resident(store, metalium_leaf_uses(store, facts))) {
        return std::nullopt;
    }
    const uint64_t segment = history->view_offs / sizeof(float);
    const ggml_metalium_ssm_conv_step_plan plan = ggml_metalium_plan_ssm_conv_step(C, taps, segment, facts_.cores);
    if (plan.refusal != nullptr || segment + static_cast<uint64_t>(K * C) > static_cast<uint64_t>(store->ne[0])) {
        return std::nullopt;
    }
    // the write-back: the window's last taps - 1 columns, conv_input's only reader besides the conv, copied (through a CONT
    // read by it alone) by a CPY nothing reads into the store row's segment the history reads
    const std::vector<ggml_tensor *> * input_readers = facts.readers_of(conv_input);
    const size_t windows = ink ? ink->windows.size() : 0;
    if (input_readers == nullptr || input_readers->size() != 2 + windows || facts.readers(conv_input) != static_cast<int>(2 + windows)) {
        return std::nullopt;
    }
    // Inkling 2's dynamic windows: conv_input's column taps - 1 - lag, one token of every channel
    for (size_t i = 0; i < windows; ++i) {
        const ggml_tensor * w = ink->windows[i];
        if (w->view_src != conv_input || w->src[0] != conv_input || w->view_offs != (taps - 1 - ink->window_lags[i]) * sizeof(float) ||
            w->ne[0] != 1 || w->ne[1] != C || w->ne[2] != 1 || w->nb[1] != conv_input->nb[1] ||
            (ink->dyn != nullptr && C % ink->heads != 0)) {
            return std::nullopt;
        }
    }
    ggml_tensor * last = nullptr;
    for (ggml_tensor * r : *input_readers) {
        if (r != conv && (!ink || std::find(ink->windows.begin(), ink->windows.end(), r) == ink->windows.end())) {
            last = r;
        }
    }
    if (last == nullptr) {
        return std::nullopt;
    }
    if (last->op != GGML_OP_VIEW || last->view_src != conv_input || last->src[0] != conv_input ||
        last->view_offs != sizeof(float) || last->ne[0] != K || last->ne[1] != C || last->ne[2] != 1 || last->ne[3] != 1 ||
        last->nb[0] != sizeof(float) || last->nb[1] != conv_input->nb[1] || !read_by(last, 1)) {
        return std::nullopt;
    }
    ggml_tensor * cpy = facts.readers_of(last)->front();
    ggml_tensor * cont = nullptr;
    if (cpy->op == GGML_OP_CONT && read_by(cpy, 1)) {
        cont = cpy;
        cpy = facts.readers_of(cont)->front();
    }
    if (cpy->op != GGML_OP_CPY || cpy->src[0] != (cont != nullptr ? cont : last) || cpy->src[1] == nullptr || facts.readers(cpy) != 0 ||
        ggml_metalium_storage_leaf(cpy->src[1]) != store) {
        return std::nullopt;
    }
    const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(cpy->src[1], store);
    if (!rows.ok || rows.count != 1 || rows.groups != 1 || rows.first != 0 || rows.offset != segment ||
        rows.width != static_cast<uint32_t>(K * C)) {
        return std::nullopt;
    }
    if (!metalium_history_kills(history, gather, facts, site)) {
        return std::nullopt;
    }
    site.op.root = node;
    site.op.x = x;
    site.op.kernel = kernel;
    site.op.bias = bias;
    site.op.store = store;
    site.op.store_row = rows.first;
    site.op.segment = static_cast<uint32_t>(segment);
    site.op.taps = static_cast<uint32_t>(taps);
    site.op.channels = static_cast<uint32_t>(C);
    site.op.silu = !plain_root && !ink;
    if (ink) {
        site.op.dyn = ink->dyn;
        site.op.dyn_heads = ink->heads;
        site.op.residual = true;
        site.op.scale = ink->scale;
    }
    if (!plain_root) {
        site.kill_requests.push_back(conv);
    }
    site.kill_requests.insert(site.kill_requests.end(), {token, last});
    if (cont != nullptr) {
        site.kill_requests.push_back(cont);
    }
    site.internal_kill_requests.push_back(conv_input);
    site.sink_kill_requests.push_back(cpy);
    site.root_reads = {const_cast<ggml_tensor *>(x)};
    if (ink && ink->dyn != nullptr) {
        site.root_reads.push_back(const_cast<ggml_tensor *>(ink->dyn));
    }
    return site;
}

std::optional<FusionCandidate> SsmConvStepLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    candidate.internal_kill_requests = std::move(site->internal_kill_requests);
    candidate.sink_kill_requests = std::move(site->sink_kill_requests);
    candidate.root_reads = std::move(site->root_reads);
    // GGML_METALIUM_SHARED_KILLS (default on, =0 off): the gather several conv steps read past dies with its readers
    static const bool shared_kills = ggml_metalium_env_flag("GGML_METALIUM_SHARED_KILLS", true);
    if (shared_kills && !site->shared_kill_chain.empty()) {
        candidate.shared_kill_chains.push_back(std::move(site->shared_kill_chain));
    }
    return candidate;
}

bool SsmConvStepLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(ggml_metalium_arch_path::ssm_conv_step);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool SsmConvStepLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                      MetaliumFusionSites & sites) const {
    GGML_UNUSED(ctx);
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    GGML_METALIUM_OP_SANITY_CHECK(found->root);
    ggml_metalium_ssm_conv_step(found->op);
    return true;
}

// GGML_METALIUM_SHORT_CONV_ROWS, tri-state: unset takes the device's verdict of the short_conv_rows path, 1 runs each of
// Inkling 2's short convolutions of a prompt chunk as one program, 0 runs the op chain. Off with GGML_METALIUM_SSM_CONV=0 and in
// the precise mode, whose op chain holds the window and the saved tokens in FLOAT32.
static const ggml_metalium_arch_switch g_short_conv_rows_switch = ggml_metalium_env_switch("GGML_METALIUM_SHORT_CONV_ROWS");

// Inkling 2's convolution (metalium_inkling_conv_form) over a chunk of T >= 3 tokens of one sequence as one short_conv_rows
// program (short_conv_rows.hpp), its saved tokens in a one-row store held here as its row fold (inkling2.cpp convolve):
//   conv_input = CONCAT(history, TRANSPOSE(x), 0),  history a view of the store's gather at element `segment` of the row
//   sink = CPY([CONT(]VIEW(conv_input, its last taps - 1 columns)[)], the store row's segment `segment`)
// The prompt-chunk counterpart of SsmConvStepLowering, with the same inert nodes; a chunk of 2 tokens would keep a saved token.
class ShortConvRowsLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        const ggml_tensor * x = nullptr;
        const ggml_tensor * kernel = nullptr;
        const ggml_tensor * dyn = nullptr;
        const ggml_tensor * store = nullptr;
        ggml_tensor * cpy = nullptr;
        uint32_t taps = 0;
        uint32_t heads = 0;
        uint32_t segment = 0;
        float scale = 1.0f;
        std::vector<ggml_tensor *> kill_requests;
        std::vector<ggml_tensor *> internal_kill_requests;
        std::vector<ggml_tensor *> sink_kill_requests;
        std::vector<ggml_tensor *> root_reads;
        std::vector<ggml_tensor *> shared_kill_chain;   // the gather's chain the layer's other convolutions read too
    };

    explicit ShortConvRowsLowering(MetaliumSsmScanFusedFacts facts) : facts_(std::move(facts)) {}
    std::string_view name() const override { return "short_conv_rows"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override {
        GGML_UNUSED(sites);
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return std::nullopt;
        }
        FusionCandidate candidate;
        candidate.kill_requests = std::move(site->kill_requests);
        candidate.internal_kill_requests = std::move(site->internal_kill_requests);
        candidate.sink_kill_requests = std::move(site->sink_kill_requests);
        candidate.root_reads = std::move(site->root_reads);
        static const bool shared_kills = ggml_metalium_env_flag("GGML_METALIUM_SHARED_KILLS", true);
        if (shared_kills && !site->shared_kill_chain.empty()) {
            candidate.shared_kill_chains.push_back(std::move(site->shared_kill_chain));
        }
        return candidate;
    }
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override {
        std::optional<Site> site = match(node, facts);
        if (!site) {
            return false;
        }
        sites.bind<Site>(node, std::move(*site));
        return true;
    }
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const override {
        const Site * site = sites.find<Site>(node);
        return site != nullptr && apply(ctx, *site);
    }

private:
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;

    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const {
        using tt::tt_metal::DataType;
        GGML_METALIUM_OP_SANITY_CHECK(site.root);
        const uint32_t C = (uint32_t) site.root->ne[0], T = (uint32_t) site.root->ne[1];
        std::string held;
        auto operand = [&](const char * what, const ggml_tensor * t, const ttnn::Shape & shape) {
            const ttnn::Tensor x = metalium_dram_tile_operand(t, shape);
            held += fmt::format(" {} {}", what, x.dtype());
            return x.dtype() == DataType::BFLOAT16 ? x : ttnn::typecast(x, DataType::BFLOAT16);
        };
        const ttnn::Tensor x = operand("x", site.x, ttnn::Shape({1, 1, T, C}));
        const ttnn::Tensor weight = operand("weight", site.kernel, ttnn::Shape({1, 1, C, site.taps}));
        std::optional<ttnn::Tensor> dyn;
        if (site.dyn != nullptr) {
            dyn = operand("taps", site.dyn, ttnn::Shape({1, 1, T, site.taps * site.heads}));
        } else {
            held += " taps none";
        }
        ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(site.store);
        GGML_ASSERT(folded != nullptr && "metalium: the short convolution's store is not held as its row fold");
        const ttnn::Tensor & store = *folded->row_folded;
        if (const char * refusal = ttggml::short_conv_rows_operand_refusal(x, weight, dyn, store, site.taps, site.heads, site.segment)) {
            GGML_ABORT("short_conv_rows: %s", refusal);
        }
        metalium_drop_host_copies(site.cpy);   // the inert write-back's: the store is the device's from here on
        const ttnn::Tensor out = ttggml::short_conv_rows(x, weight, dyn, store, site.taps, site.heads, site.segment, site.scale);
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::short_conv_rows);
        // FLOAT32, as the op chain's SCALE leaves it
        ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) site.root->extra, reshape_tt_tensor_into_ggml(out, site.root));
        metalium_log_once(fmt::format("short_conv_rows: one program, {} channels, {} taps, {} heads,{}", C, site.taps, site.heads, held));
        return true;
    }

    MetaliumSsmScanFusedFacts facts_;
};

std::optional<ShortConvRowsLowering::Site>
ShortConvRowsLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    static const bool ssm_conv_on = ggml_metalium_ssm_conv_on_device(ggml_metalium_env_switch("GGML_METALIUM_SSM_CONV", true));
    if (node->op != GGML_OP_SCALE || !ssm_conv_on || ggml_metalium_precise_mode() || !facts_.store_resident || facts.admission == nullptr ||
        !ggml_metalium_short_conv_rows_admits(g_short_conv_rows_switch, *facts.admission, nullptr)) {
        return std::nullopt;
    }
    const std::optional<inkling_conv_form> ink = metalium_inkling_conv_form(node, facts, true);
    if (!ink) {
        return std::nullopt;
    }
    auto read_by = [&facts](const ggml_tensor * t, size_t readers) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == readers && facts.readers(t) == static_cast<int>(readers);
    };
    ggml_tensor * conv = ink->conv;
    ggml_tensor * conv_input = conv->src[0];
    const ggml_tensor * kernel = conv->src[1];
    if (conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) || !read_by(conv, 1) || conv_input == nullptr || kernel == nullptr ||
        kernel->type != GGML_TYPE_F32 || !ggml_is_contiguous(kernel) || kernel->ne[2] != 1 || kernel->ne[3] != 1) {
        return std::nullopt;
    }
    const int64_t taps = kernel->ne[0], C = kernel->ne[1], K = taps - 1, T = node->ne[1], heads = ink->heads;
    if (taps < 2 || taps > ttggml::short_conv_rows_max_taps || C % 32 != 0 ||
        C / 32 > static_cast<int64_t>(ttggml::short_conv_rows_max_columns_per_core) * facts_.cores ||
        (heads != 0 && (C % heads != 0 || C / heads % 32 != 0 || taps * heads > ttggml::short_conv_rows_max_dyn)) ||
        node->ne[0] != C || conv->ne[0] != C || conv->ne[1] != T || conv->ne[2] != 1 || conv->ne[3] != 1) {
        return std::nullopt;
    }
    if (conv_input->op != GGML_OP_CONCAT || ggml_get_op_params_i32(conv_input, 0) != 0 || conv_input->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_input) || conv_input->ne[0] != K + T || conv_input->ne[1] != C || conv_input->ne[2] != 1 ||
        conv_input->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * history = conv_input->src[0];
    ggml_tensor * tokens = conv_input->src[1];
    if (history == nullptr || history->type != GGML_TYPE_F32 || history->ne[0] != K || history->ne[1] != C || history->ne[2] != 1 ||
        history->ne[3] != 1 || history->nb[0] != sizeof(float) || history->nb[1] != static_cast<size_t>(K) * sizeof(float) ||
        tokens == nullptr || tokens->op != GGML_OP_TRANSPOSE || tokens->ne[0] != T || tokens->ne[1] != C || !read_by(tokens, 1)) {
        return std::nullopt;
    }
    // the tokens added back are the conv's own
    const ggml_tensor * x = tokens->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->ne[0] != C || x->ne[1] != T || ggml_nelements(x) != C * T || !ggml_is_contiguous(x) ||
        (ink->cur != x && (x->op != GGML_OP_RESHAPE || x->src[0] != ink->cur))) {
        return std::nullopt;
    }
    // the history: a view of a whole one-row store's gather (build_rs), at element `segment` of the row
    ggml_tensor * gather = history->view_src;
    if (gather == nullptr || gather->op != GGML_OP_GET_ROWS || history->view_offs % sizeof(float) != 0) {
        return std::nullopt;
    }
    const ggml_tensor * store = ggml_metalium_storage_leaf(gather->src[0]);
    if (store == nullptr || store->type != GGML_TYPE_F32 || store->ne[1] != 1 || ggml_nelements(gather->src[0]) != ggml_nelements(store) ||
        ggml_nelements(gather) != ggml_nelements(store) || !facts_.store_resident(store, metalium_leaf_uses(store, facts))) {
        return std::nullopt;
    }
    const uint64_t segment = history->view_offs / sizeof(float);
    if (segment % static_cast<uint64_t>(32 * K) != 0 || segment + static_cast<uint64_t>(K * C) > static_cast<uint64_t>(store->ne[0])) {
        return std::nullopt;
    }
    // the window's readers: the conv, the per-token windows of lag 0 .. taps - 1 and the write-back's view
    const std::vector<ggml_tensor *> * input_readers = facts.readers_of(conv_input);
    const size_t windows = ink->windows.size();
    if (input_readers == nullptr || input_readers->size() != 2 + windows || facts.readers(conv_input) != static_cast<int>(2 + windows)) {
        return std::nullopt;
    }
    for (size_t i = 0; i < windows; ++i) {
        const ggml_tensor * w = ink->windows[i];
        if (w->view_src != conv_input || w->src[0] != conv_input || w->view_offs != (K - ink->window_lags[i]) * sizeof(float) ||
            w->ne[0] != T || w->ne[1] != C || w->ne[2] != 1 || w->nb[0] != sizeof(float) || w->nb[1] != conv_input->nb[1]) {
            return std::nullopt;
        }
    }
    ggml_tensor * last = nullptr;
    for (ggml_tensor * r : *input_readers) {
        if (r != conv && std::find(ink->windows.begin(), ink->windows.end(), r) == ink->windows.end()) {
            last = r;
        }
    }
    if (last == nullptr || last->op != GGML_OP_VIEW || last->view_src != conv_input || last->src[0] != conv_input ||
        last->view_offs != static_cast<size_t>(T) * sizeof(float) || last->ne[0] != K || last->ne[1] != C || last->ne[2] != 1 ||
        last->ne[3] != 1 || last->nb[0] != sizeof(float) || last->nb[1] != conv_input->nb[1] || !read_by(last, 1)) {
        return std::nullopt;
    }
    // copied (through a CONT read by it alone) by a CPY nothing reads into the segment the history reads
    ggml_tensor * cpy = facts.readers_of(last)->front();
    ggml_tensor * cont = nullptr;
    if (cpy->op == GGML_OP_CONT && read_by(cpy, 1)) {
        cont = cpy;
        cpy = facts.readers_of(cont)->front();
    }
    if (cpy->op != GGML_OP_CPY || cpy->src[0] != (cont != nullptr ? cont : last) || cpy->src[1] == nullptr || facts.readers(cpy) != 0 ||
        ggml_metalium_storage_leaf(cpy->src[1]) != store) {
        return std::nullopt;
    }
    const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(cpy->src[1], store);
    if (!rows.ok || rows.count != 1 || rows.groups != 1 || rows.first != 0 || rows.offset != segment ||
        rows.width != static_cast<uint32_t>(K * C)) {
        return std::nullopt;
    }
    Site site;
    site.kill_requests = ink->kills;
    site.internal_kill_requests = ink->internal;
    if (!metalium_history_kills(history, gather, facts, site)) {
        return std::nullopt;
    }
    site.kill_requests.insert(site.kill_requests.end(), {conv, tokens, last});
    if (cont != nullptr) {
        site.kill_requests.push_back(cont);
    }
    site.internal_kill_requests.push_back(conv_input);
    site.sink_kill_requests.push_back(cpy);
    site.root_reads = {const_cast<ggml_tensor *>(x), const_cast<ggml_tensor *>(kernel)};
    if (ink->dyn != nullptr) {
        site.root_reads.push_back(const_cast<ggml_tensor *>(ink->dyn));
    }
    site.root = node;
    site.x = x;
    site.kernel = kernel;
    site.dyn = ink->dyn;
    site.store = store;
    site.cpy = cpy;
    site.taps = static_cast<uint32_t>(taps);
    site.heads = ink->heads;
    site.segment = static_cast<uint32_t>(segment);
    site.scale = ink->scale;
    return site;
}

std::optional<GdnChunkRowsLowering::Site>
GdnChunkRowsLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (heads_norm_on_ && node->op == GGML_OP_MUL_MAT) {
        // the out-proj of a gated norm: back to its core, whose forward match names this root
        const ggml_tensor * joined = node->src[1];
        const ggml_tensor * gated = joined != nullptr && joined->op == GGML_OP_RESHAPE ? joined->src[0] : nullptr;
        if (gated == nullptr || gated->op != GGML_OP_MUL) {
            return std::nullopt;
        }
        for (const ggml_tensor * side : {gated->src[0], gated->src[1]}) {
            const ggml_tensor * norm = side->op == GGML_OP_MUL ? side->src[0] : side;
            const ggml_tensor * view = norm->op == GGML_OP_RMS_NORM ? norm->src[0] : nullptr;
            if (view != nullptr && view->op == GGML_OP_VIEW && view->view_src != nullptr &&
                view->view_src->op == GGML_OP_GATED_DELTA_NET) {
                std::optional<Site> site = match_heads_norm(view->view_src, facts);
                return site && site->root == node && match_core(view->view_src, facts) ? site : std::nullopt;
            }
        }
        return std::nullopt;
    }
    std::optional<Site> site = match_core(node, facts);
    if (site && heads_norm_on_) {
        if (const std::optional<Site> heads = match_heads_norm(node, facts)) {
            site->op.heads_root = heads->root;
        }
    }
    return site;
}

// The gated norm reading `gdn`'s output rows, as a root at its out-proj MUL_MAT: one sequence, the view the whole output
// [S, H_v, T, 1], RMS_NORM (with a [S] weight or none) and SILU(RESHAPE(z)) in either order of the MUL, z [S H_v, T, 1]
// contiguous, each node read by the next alone. Under gdn_heads_sigmoid_gate the gate may also be SIGMOID and z's head
// view an offset-0 contiguous VIEW of z.
std::optional<GdnChunkRowsLowering::Site>
GdnChunkRowsLowering::match_heads_norm(ggml_tensor * gdn, const FusionFacts & facts) const {
    const ggml_tensor * v = gdn->src[2];
    const int64_t S = v->ne[0], H_v = v->ne[1], T = v->ne[2];
    auto only_reader = [&facts](const ggml_tensor * t) -> ggml_tensor * {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == 1 && facts.is_private(t) ? of->front() : nullptr;
    };
    const std::vector<ggml_tensor *> * readers = facts.readers_of(gdn);
    if (v->ne[3] != 1 || readers == nullptr) {
        return std::nullopt;
    }
    // the whole output read by one view; every other reader a view of the state rows past it
    ggml_tensor * view = nullptr;
    const size_t output_bytes = static_cast<size_t>(S * H_v * T) * ggml_element_size(gdn);
    for (ggml_tensor * r : *readers) {
        if (r->op == GGML_OP_VIEW && r->view_src == gdn && r->view_offs == 0 && r->ne[0] == S && r->ne[1] == H_v &&
            r->ne[2] == T && r->ne[3] == 1 && ggml_is_contiguous(r) && view == nullptr) {
            view = r;
        } else if (r->op != GGML_OP_VIEW || r->view_src != gdn || r->view_offs < output_bytes) {
            return std::nullopt;
        }
    }
    ggml_tensor * norm = view != nullptr ? only_reader(view) : nullptr;
    if (norm == nullptr || norm->op != GGML_OP_RMS_NORM) {
        return std::nullopt;
    }
    ggml_tensor * normed = norm;
    const ggml_tensor * weight = nullptr;
    ggml_tensor * next = only_reader(norm);
    if (next != nullptr && next->op == GGML_OP_MUL && next->src[0] == norm && next->src[1]->ne[0] == S &&
        ggml_nelements(next->src[1]) == S && only_reader(next) != nullptr) {
        weight = next->src[1];
        normed = next;
        next = only_reader(next);
    }
    if (next == nullptr || next->op != GGML_OP_MUL) {
        return std::nullopt;
    }
    ggml_tensor * gated = next;
    if (gated->src[0] != normed && gated->src[1] != normed) {
        return std::nullopt;
    }
    ggml_tensor * act = gated->src[0] == normed ? gated->src[1] : gated->src[0];
    const ggml_unary_op gate = act != nullptr && act->op == GGML_OP_UNARY ? ggml_get_unary_op(act) : GGML_UNARY_OP_COUNT;
    const bool gate_ok = gate == GGML_UNARY_OP_SILU || (heads_gate_forms_on_ && gate == GGML_UNARY_OP_SIGMOID);
    ggml_tensor * z_heads = gate_ok && only_reader(act) == gated ? act->src[0] : nullptr;
    // z's head view: a RESHAPE, or under gdn_heads_sigmoid_gate an offset-0 contiguous VIEW of z (the same elements)
    const bool z_view = z_heads != nullptr && heads_gate_forms_on_ && z_heads->op == GGML_OP_VIEW && z_heads->view_offs == 0 &&
        z_heads->view_src == z_heads->src[0] && ggml_is_contiguous(z_heads);
    const ggml_tensor * z = z_heads != nullptr && (z_heads->op == GGML_OP_RESHAPE || z_view) && only_reader(z_heads) == act
        ? z_heads->src[0] : nullptr;
    if (z == nullptr || !ggml_is_contiguous(z) || z->ne[0] != S * H_v || z->ne[1] != T || ggml_nelements(z) != S * H_v * T ||
        z->type != z_heads->type || !ggml_are_same_shape(z_heads, view)) {
        return std::nullopt;
    }
    ggml_tensor * joined = only_reader(gated);
    ggml_tensor * root = joined != nullptr && joined->op == GGML_OP_RESHAPE && joined->ne[0] == S * H_v && joined->ne[1] == T &&
        ggml_nelements(joined) == S * H_v * T ? only_reader(joined) : nullptr;
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->src[1] != joined) {
        return std::nullopt;
    }
    Site site;
    site.root = root;
    site.heads = {root, gdn, view, norm, weight, z, joined, gate, gate != GGML_UNARY_OP_SILU || z_view};
    site.kill_requests = {view, norm, act, z_heads, gated, joined};
    if (weight != nullptr) {
        site.kill_requests.push_back(normed);
    }
    return site;
}

std::optional<GdnChunkRowsLowering::Site>
GdnChunkRowsLowering::match_core(ggml_tensor * node, const FusionFacts & facts) const {
    if (!switched_on_ || node->op != GGML_OP_GATED_DELTA_NET) {
        return std::nullopt;
    }
    const ggml_tensor * v_geometry = node->src[2];
    const int64_t S = v_geometry->ne[0], H_v = v_geometry->ne[1], T = v_geometry->ne[2], B = v_geometry->ne[3];
    const int64_t H_k = node->src[0] != nullptr ? node->src[0]->ne[1] : 0;
    if (S != GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH || T < 2 || T % GGML_METALIUM_GDN_CHUNK_TOKENS != 0 || H_k <= 0 ||
        H_v % H_k != 0 || ggml_get_op_params_i32(node, 0) != 1 || node->src[3] == nullptr || node->src[3]->ne[0] != 1 ||
        B * H_v > static_cast<int64_t>(head_cores_) || !ggml_metalium_gdn_chunked(node, head_cores_)) {
        return std::nullopt;
    }
    auto private_node = [&facts](const ggml_tensor * t) {
        const std::vector<ggml_tensor *> * of = facts.readers_of(t);
        return of != nullptr && of->size() == 1 && facts.readers(t) == 1;
    };
    // q and k: llama's build_gdn_l2_norm at the kernel's epsilon
    std::vector<ggml_tensor *> norms;
    const std::optional<ggml_metalium_gdn_qk_norm> q = metalium_gdn_qk_norm(node->src[0], norms);
    const std::optional<ggml_metalium_gdn_qk_norm> k = metalium_gdn_qk_norm(node->src[1], norms);
    constexpr float kernel_eps = 1e-6f;
    for (const std::optional<ggml_metalium_gdn_qk_norm> & n : {q, k}) {
        if (!n || n->clamp_eps != 0.0f || std::fabs(n->root_eps - kernel_eps) > kernel_eps * 1e-3f) {
            return std::nullopt;
        }
    }
    if (node->src[0] == node->src[1]) {
        return std::nullopt;
    }
    ggml_tensor * views[3] = {const_cast<ggml_tensor *>(q->input), const_cast<ggml_tensor *>(k->input), node->src[2]};
    const ggml_tensor * mix = views[0]->view_src;
    const int64_t C = 2 * S * H_k + S * H_v;
    const size_t f32 = sizeof(float);
    if (mix == nullptr || mix->type != GGML_TYPE_F32 || !ggml_is_contiguous(mix) || mix->ne[0] != C || mix->ne[1] != T ||
        mix->ne[2] != B || mix->ne[3] != 1) {
        return std::nullopt;
    }
    const size_t offsets[3] = {0, static_cast<size_t>(S * H_k) * f32, static_cast<size_t>(2 * S * H_k) * f32};
    const int64_t heads[3] = {H_k, H_k, H_v};
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * view = views[i];
        if (view->op != GGML_OP_VIEW || view->view_src != mix || view->view_offs != offsets[i] || view->ne[0] != S ||
            view->ne[1] != heads[i] || view->ne[2] != T || view->ne[3] != B || view->nb[0] != f32 ||
            view->nb[1] != static_cast<size_t>(S) * f32 || view->nb[2] != mix->nb[1] || view->nb[3] != mix->nb[2] ||
            !private_node(view)) {
            return std::nullopt;
        }
    }
    // g and beta: [H_v, T, B] rows before their head reshapes
    ggml_tensor * g = node->src[3];
    ggml_tensor * beta = node->src[4];
    ggml_tensor * beta_rows = beta != nullptr && beta->op == GGML_OP_UNARY && ggml_get_unary_op(beta) == GGML_UNARY_OP_SIGMOID
        ? beta->src[0] : nullptr;
    auto token_rows = [&](const ggml_tensor * reshape) {
        const ggml_tensor * rows = reshape != nullptr && reshape->op == GGML_OP_RESHAPE ? reshape->src[0] : nullptr;
        return rows != nullptr && rows->type == GGML_TYPE_F32 && ggml_is_contiguous(rows) && rows->ne[0] == H_v &&
               ggml_nelements(rows) == H_v * T * B && private_node(reshape) ? rows : nullptr;
    };
    const ggml_tensor * gate = token_rows(g);
    const ggml_tensor * b = token_rows(beta_rows);
    if (gate == nullptr || b == nullptr || !private_node(beta)) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.op = {node, mix, gate, b};
    site.kill_requests = {views[0], views[1], views[2], g, beta, beta_rows};
    site.kill_requests.insert(site.kill_requests.end(), norms.begin(), norms.end());
    return site;
}

std::optional<FusionCandidate> GdnChunkRowsLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool GdnChunkRowsLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                      MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (facts.admission != nullptr) {
        facts.admission->mark_taken(node->op == GGML_OP_MUL_MAT ? ggml_metalium_arch_path::gdn_heads_norm
                                                                : ggml_metalium_arch_path::gdn_prefill_rows);
        if (node->op == GGML_OP_MUL_MAT && site->heads.gate_forms) {
            facts.admission->mark_taken(ggml_metalium_arch_path::gdn_heads_sigmoid_gate);
        }
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool GdnChunkRowsLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    if (node->op == GGML_OP_MUL_MAT) {
        ggml_metalium_gdn_heads_norm(ctx, found->heads);
        return true;
    }
    ggml_metalium_gdn_chunk_rows_operands op = found->op;
    // head-major only where the gated-norm root that reads it is planned too
    if (op.heads_root != nullptr && !sites.contains(op.heads_root)) {
        op.heads_root = nullptr;
    }
    ggml_metalium_gdn_chunk_rows(ctx, op);
    return true;
}

std::optional<AttnHeadsJoinLowering::Site>
AttnHeadsJoinLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL) {
        return std::nullopt;
    }
    static constexpr int64_t tile = 32;
    auto head_join = [&facts](ggml_tensor * t) {
        const ggml_tensor * fa = t != nullptr && t->op == GGML_OP_RESHAPE ? t->src[0] : nullptr;
        return fa != nullptr && fa->op == GGML_OP_FLASH_ATTN_EXT && fa->ne[3] == 1 && fa->ne[2] > tile && fa->ne[2] % tile == 0 &&
            fa->ne[0] % tile == 0 &&
            t->ne[0] == fa->ne[0] * fa->ne[1] && t->ne[1] == fa->ne[2] && ggml_nelements(t) == ggml_nelements(fa) &&
            facts.is_private(t) && facts.is_private(fa);
    };
    // llama's attention rotation between the join and its reader: the reshape back of MUL_MAT(rot, RESHAPE(join)), each read
    // once, rot's blocks inside one head of the attention; the join, else null
    ggml_tensor * rotation = nullptr;
    auto rotated_join = [&facts, &head_join, &rotation](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * m = t != nullptr && t->op == GGML_OP_RESHAPE ? t->src[0] : nullptr;
        ggml_tensor * flat = m != nullptr && m->op == GGML_OP_MUL_MAT ? m->src[1] : nullptr;
        ggml_tensor * joined = flat != nullptr && flat->op == GGML_OP_RESHAPE ? flat->src[0] : nullptr;
        if (joined == nullptr || ggml_metalium_attn_rotation(t, joined) != m || !facts.is_private(t) || !facts.is_private(m) ||
            !facts.is_private(flat) || !head_join(joined) || joined->src[0]->ne[0] % m->src[0]->ne[0] != 0) {
            return nullptr;
        }
        rotation = m;
        return joined;
    };
    Site site;
    site.root = node;
    if (node->op == GGML_OP_MUL_MAT) {
        if (ggml_tensor * joined = rotated_join(node->src[1])) {
            site.kill_requests = {node->src[1], rotation, rotation->src[1]};
            site.op.rotation = rotation;
            site.op.joined = joined;
        } else if (!head_join(node->src[1])) {
            return std::nullopt;
        } else {
            site.op.joined = node->src[1];
        }
    } else {
        const bool first = head_join(node->src[0]);
        if (!first && !head_join(node->src[1])) {
            return std::nullopt;
        }
        ggml_tensor * joined = first ? node->src[0] : node->src[1];
        ggml_tensor * other = first ? node->src[1] : node->src[0];
        if (!ggml_are_same_shape(other, joined)) {
            return std::nullopt;
        }
        if (const auto act = ggml_unary_to_tt_activation(other); act && other->src[0] != nullptr && facts.is_private(other) &&
            ggml_are_same_shape(other->src[0], other)) {
            site.op.other_activations.push_back(*act);
            site.kill_requests.push_back(other);
            other = other->src[0];
        }
        site.op.joined = joined;
        site.op.other = other;
        site.op.joined_first = first;
    }
    if (facts.admission == nullptr) {
        return std::nullopt;
    }
    const char * reason = nullptr;
    if (!ggml_metalium_attn_heads_join_admits(g_attn_heads_join_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    site.op.root = node;
    site.op.attention = site.op.joined->src[0];
    site.kill_requests.push_back(const_cast<ggml_tensor *>(site.op.joined));
    site.kill_requests.push_back(site.op.attention);
    return site;
}

std::optional<FusionCandidate> AttnHeadsJoinLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                  MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool AttnHeadsJoinLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                       MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::attn_heads_join);
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool AttnHeadsJoinLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                        MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    ggml_metalium_attn_heads_join(ctx, found->op);
    return true;
}

std::optional<AttnHeadsRopeLowering::Site>
AttnHeadsRopeLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    static constexpr int64_t tile = 32;
    if (node->op != GGML_OP_ROPE || node->view_src != nullptr || node->ne[3] != 1 || node->ne[2] <= tile || node->ne[2] % tile != 0 ||
        node->ne[0] % tile != 0 || node->ne[1] < 2 || (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return std::nullopt;
    }
    // a q permute reads it: PERMUTE(node, 0, 2, 1, 3), or that permute of build_attn_mha's single-stream view of it
    const auto is_q_permute = [](const ggml_tensor * r, const ggml_tensor * src) {
        int32_t axes[4];
        if (r->op != GGML_OP_PERMUTE || r->src[0] != src) {
            return false;
        }
        memcpy(axes, r->op_params, sizeof(axes));
        return axes[0] == 0 && axes[1] == 2 && axes[2] == 1 && axes[3] == 3;
    };
    const std::vector<ggml_tensor *> * readers = facts.readers_of(node);
    const bool q_permute = readers != nullptr && std::any_of(readers->begin(), readers->end(), [&](const ggml_tensor * r) {
        if (is_q_permute(r, node)) {
            return true;
        }
        if (ggml_metalium_attn_heads_rope_source(r) != node) {
            return false;
        }
        const std::vector<ggml_tensor *> * view_readers = facts.readers_of(r);
        return view_readers != nullptr && std::any_of(view_readers->begin(), view_readers->end(),
                                                      [&](const ggml_tensor * v) { return is_q_permute(v, r); });
    });
    // or a q permute reads it through llama's attention rotation alone: RESHAPE -> MUL_MAT(rot) -> RESHAPE back, each read once
    const ggml_tensor * rotation = nullptr;
    if (!q_permute && readers != nullptr && readers->size() == 1 && (*readers)[0]->op == GGML_OP_RESHAPE && facts.is_private((*readers)[0])) {
        const std::vector<ggml_tensor *> * flat_readers = facts.readers_of((*readers)[0]);
        const ggml_tensor * m = flat_readers != nullptr && flat_readers->size() == 1 ? (*flat_readers)[0] : nullptr;
        const std::vector<ggml_tensor *> * back_readers = m != nullptr && facts.is_private(m) ? facts.readers_of(m) : nullptr;
        const ggml_tensor * back = back_readers != nullptr && back_readers->size() == 1 ? (*back_readers)[0] : nullptr;
        if (back != nullptr && ggml_metalium_attn_rotation(back, node) == m) {
            const std::vector<ggml_tensor *> * q_readers = facts.readers_of(back);
            if (q_readers != nullptr && std::any_of(q_readers->begin(), q_readers->end(), [&](const ggml_tensor * r) {
                    if (is_q_permute(r, back)) {
                        return true;
                    }
                    const std::vector<ggml_tensor *> * view_readers =
                        ggml_metalium_attn_heads_holder(r) == m ? facts.readers_of(r) : nullptr;
                    return view_readers != nullptr && std::any_of(view_readers->begin(), view_readers->end(),
                                                                  [&](const ggml_tensor * v) { return is_q_permute(v, r); });
                })) {
                rotation = m;
            }
        }
    }
    // or a KV write: a SET_ROWS whose head tensor it is, through the row view or reshape llama's cpy_k takes of it
    const bool kv_write = !q_permute && rotation == nullptr && readers != nullptr && std::any_of(readers->begin(), readers->end(), [&](const ggml_tensor * r) {
        const std::vector<ggml_tensor *> * row_readers = r->op == GGML_OP_VIEW || r->op == GGML_OP_RESHAPE ? facts.readers_of(r) : nullptr;
        return row_readers != nullptr && std::any_of(row_readers->begin(), row_readers->end(), [&](const ggml_tensor * w) {
            return w->op == GGML_OP_SET_ROWS && w->src[0] == r && ggml_metalium_kv_write_heads(w) == node;
        });
    });
    if (!q_permute && rotation == nullptr && !kv_write) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.path = kv_write ? ggml_metalium_arch_path::attn_heads_kv : ggml_metalium_arch_path::attn_heads_rope;
    site.op.kv = kv_write;
    site.op.rotation = rotation;
    ggml_tensor * x = node->src[0];
    if (x->op == GGML_OP_MUL && facts.is_private(x)) {
        const bool first = x->src[0]->op == GGML_OP_RMS_NORM;
        ggml_tensor * norm = first ? x->src[0] : x->src[1];
        ggml_tensor * weight = first ? x->src[1] : x->src[0];
        if (norm->op != GGML_OP_RMS_NORM || !facts.is_private(norm) || !ggml_are_same_shape(norm, x) || weight->ne[0] != x->ne[0] ||
            ggml_nelements(weight) != weight->ne[0]) {
            return std::nullopt;
        }
        site.op.norm = norm;
        site.op.weight = weight;
        site.op.heads = norm->src[0];
        site.kill_requests = {x, norm};
    } else if (x->op == GGML_OP_RMS_NORM && facts.is_private(x)) {
        site.op.norm = x;
        site.op.heads = x->src[0];
        site.kill_requests = {x};
    } else if (x->op == GGML_OP_VIEW || x->op == GGML_OP_RESHAPE) {
        site.op.heads = x;
    } else {
        return std::nullopt;
    }
    if (rotation != nullptr) {
        site.kill_requests.push_back(const_cast<ggml_tensor *>(rotation));
    }
    if (facts.admission == nullptr) {
        return std::nullopt;
    }
    const char * reason = nullptr;
    if (!kv_write ? !ggml_metalium_attn_heads_rope_admits(g_attn_heads_rope_switch, *facts.admission, &reason)
                  : !ggml_metalium_attn_heads_kv_admits(metalium_attn_heads_kv_switch(), *facts.admission, &reason)) {
        return std::nullopt;
    }
    site.op.rope = node;
    return site;
}

std::optional<FusionCandidate> AttnHeadsRopeLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                  MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool AttnHeadsRopeLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts,
                                       MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(site->path);
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool AttnHeadsRopeLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                        MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    ggml_metalium_attn_heads_rope(ctx, found->op);
    return true;
}

std::optional<RopeKvWriteLowering::Site>
RopeKvWriteLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (node->op != GGML_OP_SET_ROWS || facts.admission == nullptr) {
        return std::nullopt;
    }
    ggml_tensor * rope = const_cast<ggml_tensor *>(ggml_metalium_rope_kv_source(node));
    if (rope == nullptr || !facts.is_private(rope)) {
        return std::nullopt;
    }
    for (const ggml_tensor * alias = node->src[0]; alias != rope; alias = alias->src[0]) {
        if (!facts.is_private(alias)) {
            return std::nullopt;
        }
    }
    const char * reason = nullptr;
    if (!ggml_metalium_rope_kv_write_admits(g_rope_kv_switch, *facts.admission, &reason)) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.rope = rope;
    site.kill_requests = {rope};
    if (rope_norm_operands(rope, facts, &site.norm, &site.weight, &site.rope_norm_on)) {
        site.kill_requests.push_back(rope->src[0]);
        site.kill_requests.push_back(const_cast<ggml_tensor *>(site.norm));
    }
    return site;
}

std::optional<FusionCandidate> RopeKvWriteLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool RopeKvWriteLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    facts.admission->mark_taken(ggml_metalium_arch_path::rope_kv_write);
    if (site->norm != nullptr && site->rope_norm_on) {
        facts.admission->mark_taken(ggml_metalium_arch_path::rope_norm);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool RopeKvWriteLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                      MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    ggml_metalium_rope_kv_write(ctx, node, found->rope, found->norm, found->weight);
    return true;
}

std::optional<KvRotatedWriteLowering::Site>
KvRotatedWriteLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    // a prompt's write, or one token's (kvq_rotate_write); a few tokens' rotation reads less through the plain matmul than
    // through the block-diagonal one
    static constexpr int64_t tile = 32;
    if (node->op != GGML_OP_SET_ROWS || !ttggml::kv_quant_type(node->src[2]->type) || ggml_metalium_kv_quantized_root(node) == nullptr ||
        (node->src[1]->ne[0] <= tile && node->src[1]->ne[0] != 1)) {
        return std::nullopt;
    }
    // the written rows: whole aliases of the rotation's reshape back, each read once
    ggml_tensor * back = node->src[0];
    while (back != nullptr && (back->op == GGML_OP_VIEW || back->op == GGML_OP_RESHAPE) && back->src[0] != nullptr &&
           back->src[0]->op != GGML_OP_MUL_MAT && ggml_nelements(back) == ggml_nelements(back->src[0]) && ggml_is_contiguous(back) &&
           facts.is_private(back)) {
        back = back->src[0];
    }
    ggml_tensor * m = back != nullptr && back->op == GGML_OP_RESHAPE ? back->src[0] : nullptr;
    if (m == nullptr || m->op != GGML_OP_MUL_MAT || m->src[1]->op != GGML_OP_RESHAPE ||
        ggml_metalium_attn_rotation(back, m->src[1]->src[0]) != m || !facts.is_private(back) || !facts.is_private(m) ||
        !facts.is_private(m->src[1]) || (node->src[0] != back && !facts.is_private(node->src[0]))) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.rotation = m;
    site.kill_requests = {m};
    return site;
}

std::optional<FusionCandidate> KvRotatedWriteLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                   MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool KvRotatedWriteLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool KvRotatedWriteLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                         MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    return metalium_execute_kv_rotated_update(ctx, node, found->rotation);
}

std::optional<RopeNormLowering::Site>
RopeNormLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    if (node->op != GGML_OP_ROPE || facts.admission == nullptr) {
        return std::nullopt;
    }
    Site site;
    if (!rope_norm_operands(node, facts, &site.norm, &site.weight, &site.rope_norm_on)) {
        return std::nullopt;
    }
    // a K RoPE whose KV write rope_kv_write takes is that lowering's (it runs the norm in the cache program)
    const char * reason = nullptr;
    const std::vector<ggml_tensor *> * readers = facts.readers_of(node);
    if (readers != nullptr && ggml_metalium_rope_kv_write_admits(g_rope_kv_switch, *facts.admission, &reason)) {
        for (const ggml_tensor * alias : *readers) {
            const std::vector<ggml_tensor *> * writes = facts.readers_of(alias);
            if (writes != nullptr && std::any_of(writes->begin(), writes->end(), [&](const ggml_tensor * w) {
                    return ggml_metalium_rope_kv_source(w) == node;
                })) {
                return std::nullopt;
            }
        }
    }
    site.root = node;
    site.kill_requests = {node->src[0], const_cast<ggml_tensor *>(site.norm)};
    return site;
}

std::optional<FusionCandidate> RopeNormLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                             MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.kill_requests = std::move(site->kill_requests);
    return candidate;
}

bool RopeNormLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    if (site->rope_norm_on) {
        facts.admission->mark_taken(ggml_metalium_arch_path::rope_norm);
    }
    sites.bind<Site>(node, std::move(*site));
    return true;
}

bool RopeNormLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                   MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    ggml_metalium_rope_norm(ctx, node, found->norm, found->weight);
    return true;
}

MetaliumGraphCompiler::MetaliumGraphCompiler(const MetaliumLoweringSet & lowerings) : lowerings_(lowerings) {}

MetaliumGraphCompiler::~MetaliumGraphCompiler() = default;

bool MetaliumGraphCompiler::analyzeGraph(const ggml_cgraph * cgraph, bool refresh_stale) {
    last_build_plan_us_ = 0.0;
    inert_.clear();
    slot_rows_.clear();
    group_rows_.clear();
    expert_slab_.clear();
    groups_bias_.clear();
    root_writes_.clear();
    root_reads_.clear();
    planned_roots_.clear();
    planned_taken_.clear();
    uses_.clear();
    readers_.clear();
    for (auto & entry : sites_) {
        entry.second.clear();
    }
    if (cgraph == nullptr) {
        return false;
    }
    const uint64_t key = metalium_graph_key(cgraph);
    auto it = plan_cache_.find(key);
    // a plan made on other stored forms (an expert stack transposed or packed since) claims again where the caller can take
    // new claims (a step's graph_optimize, a row-bucket shadow's pass): a stale claim reads a stack moe_compute has packed away
    const uint64_t generation = ggml_metalium_store_generation_now();
    bool fresh = false;
    if (refresh_stale && it != plan_cache_.end() && it->second.store_generation != generation) {
        plan_cache_.erase(it);
        it = plan_cache_.end();
    }
    if (it == plan_cache_.end()) {
        // Every distinct graph content leaves a plan (each prefill shape, each n_kv window of a server run).
        // Past the bound the cache starts over: a plan is one scan of the graph to rebuild.
        if (plan_cache_.size() >= MAX_CACHED_PLANS) {
            plan_cache_.clear();
        }
        const bool timed = g_debug_flags.print_trace_stats;
        const auto built = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        it = plan_cache_.emplace(key, buildPlan(cgraph)).first;
        if (timed) {
            last_build_plan_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - built).count();
        }
        it->second.store_generation = generation;
        fresh = true;
    }
    bindPlan(cgraph, it->second);
    return fresh;
}

void MetaliumGraphCompiler::verifyBinding(const ggml_cgraph * cgraph) {
    const std::unordered_set<const ggml_tensor *> inert = inert_;
    const std::unordered_map<const ggml_tensor *, const MetaliumLowering *> roots = planned_roots_;
    analyzeGraph(cgraph);
    if (inert != inert_ || roots != planned_roots_) {
        GGML_ABORT("GGML_METALIUM_ANALYZE_REUSE_VERIFY: the held binding differs from a new one (inert %zu vs %zu, roots %zu vs %zu)",
                   inert.size(), inert_.size(), roots.size(), planned_roots_.size());
    }
}

void MetaliumGraphCompiler::rebuildAfterNodeReorder(
        const ggml_cgraph * cgraph,
        uint64_t previous_key) {
    if (cgraph == nullptr) {
        analyzeGraph(nullptr);
        return;
    }

    plan_cache_.erase(previous_key);
    plan_cache_.erase(metalium_graph_key(cgraph));
    analyzeGraph(cgraph);
}

MetaliumGraphCompiler::FusionPlan MetaliumGraphCompiler::buildPlan(const ggml_cgraph * cgraph) {
    // the matchers' predicates are questions here: a fusion's marks are collected at its bind (bindPlan)
    const ggml_metalium_plan_query_scope planning;
    FusionPlan plan;

    std::unordered_map<const ggml_tensor *, int> index_of;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        index_of[cgraph->nodes[i]] = i;
    }
    const std::unordered_map<const ggml_tensor *, int> uses = metalium_graph_uses(cgraph);
    const std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> readers = metalium_graph_readers(cgraph);
    const ggml_metalium_admission * admission = lowerings_.admission();
    FusionFacts facts{ &uses, admission, &readers, &lowerings_.moeComputeDevice(), nullptr, &index_of };

    // each claimed node with the fusion that claimed it (nullptr: a shared kill chain, claimed after the fusions)
    std::unordered_map<const ggml_tensor *, const MetaliumLowering *> claimed;
    std::vector<std::vector<ggml_tensor *>> shared_chains;

    auto commit = [&](const MetaliumLowering * lowering, int root_idx, const FusionCandidate & candidate) {
        plan.roots.push_back({ root_idx, lowering });
        claimed.emplace(cgraph->nodes[root_idx], lowering);
        std::vector<ggml_tensor *> all_kills = candidate.kill_requests;
        all_kills.insert(all_kills.end(), candidate.internal_kill_requests.begin(), candidate.internal_kill_requests.end());
        all_kills.insert(all_kills.end(), candidate.sink_kill_requests.begin(), candidate.sink_kill_requests.end());
        all_kills.insert(all_kills.end(), candidate.root_writes.begin(), candidate.root_writes.end());
        for (ggml_tensor * n : candidate.root_writes) {
            if (auto it = index_of.find(n); n != nullptr && it != index_of.end()) {
                plan.root_writes_idx.emplace_back(root_idx, it->second);
            }
        }
        for (ggml_tensor * n : all_kills) {
            auto it = index_of.find(n);
            if (n != nullptr && it != index_of.end()) {
                plan.inert_idx.push_back(it->second);
                claimed.emplace(n, lowering);
            }
        }
        for (ggml_tensor * n : candidate.slot_rows_requests) {
            auto it = index_of.find(n);
            if (n != nullptr && it != index_of.end()) {
                plan.slot_rows_idx.push_back(it->second);
                claimed.emplace(n, lowering);
            }
        }
        for (ggml_tensor * n : candidate.group_rows_requests) {
            auto it = index_of.find(n);
            if (n != nullptr && it != index_of.end()) {
                plan.group_rows_idx.push_back(it->second);
                claimed.emplace(n, lowering);
            }
        }
        for (ggml_tensor * n : candidate.expert_slab_requests) {
            auto it = index_of.find(n);
            if (n != nullptr && it != index_of.end()) {
                plan.expert_slab_idx.push_back(it->second);
                claimed.emplace(n, lowering);
            }
        }
        for (const auto & [matmul, bias_add] : candidate.bias_requests) {
            auto m = index_of.find(matmul), a = index_of.find(bias_add);
            if (m != index_of.end() && a != index_of.end()) {
                plan.groups_bias_idx.emplace_back(m->second, a->second);
                claimed.emplace(bias_add, lowering);
            }
        }
        // a leaf is never released, so only a node is held
        for (const ggml_tensor * n : candidate.root_reads) {
            auto it = index_of.find(ggml_metalium_read_storage(n));
            if (it != index_of.end()) {
                plan.root_reads_idx.emplace_back(root_idx, it->second);
            }
        }
    };

    // the request that keeps a candidate from its commit (*at) and its kind, nullptr when none does
    auto blocked = [&](const FusionCandidate & candidate, const ggml_tensor ** at) -> const char * {
        for (const ggml_tensor * n : candidate.kill_requests) {
            if (!facts.is_private(n) || claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end()) {
                *at = n;
                return "kill request";
            }
        }
        for (const ggml_tensor * n : candidate.internal_kill_requests) {
            if (n == nullptr || claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end() ||
                (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                *at = n;
                return "internal kill request";
            }
        }
        for (const ggml_tensor * n : candidate.sink_kill_requests) {
            if (n == nullptr || claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end() ||
                (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || facts.readers(n) != 0) {
                *at = n;
                return "sink kill request";
            }
        }
        for (const ggml_tensor * n : candidate.root_writes) {
            if (n == nullptr || claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end()) {
                *at = n;
                return "root write";
            }
        }
        for (const ggml_tensor * n : candidate.slot_rows_requests) {
            if (n == nullptr || n->op != GGML_OP_MUL_MAT_ID || !facts.is_private(n) || claimed.find(n) != claimed.end() ||
                index_of.find(n) == index_of.end()) {
                *at = n;
                return "slot rows request";
            }
        }
        for (const ggml_tensor * n : candidate.group_rows_requests) {
            if (n == nullptr || n->op != GGML_OP_MUL_MAT_ID || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end()) {
                *at = n;
                return "group rows request";
            }
        }
        for (const ggml_tensor * n : candidate.expert_slab_requests) {
            if (n == nullptr || (n->op != GGML_OP_MUL_MAT_ID && n->op != GGML_OP_ADD_ID) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                claimed.find(n) != claimed.end() || index_of.find(n) == index_of.end()) {
                *at = n;
                return "expert slab request";
            }
        }
        for (const auto & [matmul, bias_add] : candidate.bias_requests) {
            if (bias_add == nullptr || bias_add->op != GGML_OP_ADD_ID || bias_add->src[0] != matmul ||
                (bias_add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || claimed.find(bias_add) != claimed.end() ||
                index_of.find(bias_add) == index_of.end()) {
                *at = bias_add;
                return "bias ADD_ID request";
            }
        }
        return nullptr;
    };

    for (const auto & lowering : lowerings_.lowerings()) {
        if (!lowering->isFusion() ||
            (ggml_metalium_fusion_lowering_extended(lowering->name()) &&
             (admission == nullptr ||
              !ggml_metalium_arch_admits(*admission, ggml_metalium_arch_path::fusion_lowerings_extended)))) {
            continue;
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (claimed.find(node) != claimed.end()) {
                continue;
            }
            std::optional<FusionCandidate> candidate = lowering->matchFusion(node, facts, sites_[lowering.get()]);
            if (!candidate) {
                continue;
            }
            const ggml_tensor * at = nullptr;
            if (const char * request = blocked(*candidate, &at)) {
                const auto claim = at != nullptr ? claimed.find(at) : claimed.end();
                const std::string why = claim != claimed.end()
                    ? fmt::format("is claimed by {}", claim->second->name())
                    : std::string("fails the request's rule (shared, an output, another op or outside the graph)");
                metalium_log_once(fmt::format("fusion {} matched a {} but was not planned: its {} {} {}", lowering->name(),
                                              ggml_op_name(node->op), request, at != nullptr ? ggml_op_name(at->op) : "(none)", why));
                continue;
            }
            commit(lowering.get(), i, *candidate);
            shared_chains.insert(shared_chains.end(), candidate->shared_kill_chains.begin(), candidate->shared_kill_chains.end());
        }
    }
    // shared kill chains (FusionCandidate::shared_kill_chains), each chain once
    if (ggml_metalium_env_flag("GGML_METALIUM_SHARED_KILLS_LOG", false)) {
        fprintf(stderr, "Metalium shared kill: %zu chains in a graph of %d nodes\n", shared_chains.size(), cgraph->n_nodes);
    }
    std::unordered_set<const ggml_tensor *> inert_now;
    for (int idx : plan.inert_idx) {
        inert_now.insert(cgraph->nodes[idx]);
    }
    for (const std::vector<ggml_tensor *> & chain : shared_chains) {
        // a reader in the chain that provably writes nothing dies with it: build_rs's copy of the extra rows when there are
        // none (a CPY, read by no node, of an empty view into an empty view); any other sink is a state write and keeps it
        const auto chain_sink = [&](const ggml_tensor * r) {
            const auto rr = readers.find(r);
            return std::find(chain.begin(), chain.end(), r) != chain.end() && (rr == readers.end() || rr->second.empty()) &&
                (r->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && r->op == GGML_OP_CPY && r->src[0] != nullptr && r->src[1] != nullptr &&
                ggml_nelements(r->src[0]) == 0 && ggml_nelements(r->src[1]) == 0;
        };
        for (ggml_tensor * n : chain) {
            if (inert_now.count(n) != 0) {
                continue;
            }
            const auto at = index_of.find(n);
            const auto read = readers.find(n);
            const auto used = uses.find(n);
            const size_t count = read == readers.end() ? 0 : read->second.size();
            bool dead = at != index_of.end() && (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && claimed.find(n) == claimed.end() &&
                (used == uses.end() ? 0 : used->second) == static_cast<int>(count);
            for (size_t r = 0; dead && r < count; ++r) {
                dead = inert_now.count(read->second[r]) != 0 || chain_sink(read->second[r]);
            }
            // GGML_METALIUM_SHARED_KILLS_LOG: each chain node's verdict
            static const bool log_chains = ggml_metalium_env_flag("GGML_METALIUM_SHARED_KILLS_LOG", false);
            if (log_chains) {
                std::string why;
                for (size_t r = 0; r < count; ++r) {
                    why += fmt::format(" {}:{}{}", ggml_op_desc(read->second[r]), read->second[r]->name,
                                       inert_now.count(read->second[r]) != 0 ? "(inert)" : "");
                }
                fprintf(stderr, "Metalium shared kill: %s '%s' %s (in graph %d, output %d, claimed %d, uses %d, readers %zu:%s)\n",
                              ggml_op_desc(n), n->name, dead ? "dies" : "kept", at != index_of.end() ? 1 : 0,
                              (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ? 1 : 0, claimed.find(n) != claimed.end() ? 1 : 0,
                              used == uses.end() ? 0 : used->second, count, why.c_str());
            }
            if (!dead) {
                break;
            }
            plan.inert_idx.push_back(at->second);
            inert_now.insert(n);
            claimed.emplace(n, nullptr);
        }
    }
    return plan;
}

void MetaliumGraphCompiler::bindPlan(const ggml_cgraph * cgraph, const FusionPlan & plan) {
    auto node = [&](int idx) { return cgraph->nodes[idx]; };

    uses_ = metalium_graph_uses(cgraph);
    readers_ = metalium_graph_readers(cgraph);
    std::unordered_map<const ggml_tensor *, int> index_of;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        index_of[cgraph->nodes[i]] = i;
    }
    FusionFacts facts{ &uses_, lowerings_.admission(), &readers_, &lowerings_.moeComputeDevice(), &slot_rows_, &index_of };

    for (int idx : plan.inert_idx) {
        inert_.insert(node(idx));
    }
    for (int idx : plan.slot_rows_idx) {
        slot_rows_.insert(node(idx));
    }
    for (int idx : plan.group_rows_idx) {
        group_rows_.insert(node(idx));
    }
    for (int idx : plan.expert_slab_idx) {
        expert_slab_.insert(node(idx));
    }
    for (const auto & [matmul, bias_add] : plan.groups_bias_idx) {
        groups_bias_[node(matmul)] = node(bias_add);
    }
    for (const auto & [root, written] : plan.root_writes_idx) {
        root_writes_[node(written)] = node(root);
    }
    for (const auto & [root, read] : plan.root_reads_idx) {
        root_reads_[node(root)].push_back(node(read));
    }

    for (const FusionPlan::PlannedRoot & root : plan.roots) {
        if (root.lowering == nullptr || root.root_idx < 0 || root.root_idx >= cgraph->n_nodes) {
            continue;
        }
        ggml_tensor * root_node = node(root.root_idx);
        std::vector<ggml_metalium_arch_path> taken;
        bool bound = false;
        {
            const ggml_metalium_taken_collector_scope collect(taken);
            bound = root.lowering->bindFusion(root_node, facts, sites_[root.lowering]);
        }
        if (bound) {
            planned_roots_[root_node] = root.lowering;
            if (ggml_metalium_fusion_lowering_extended(root.lowering->name())) {
                taken.push_back(ggml_metalium_arch_path::fusion_lowerings_extended);
            }
            planned_taken_[root_node] = std::move(taken);
        } else {
            metalium_log_once(fmt::format("fusion {} planned at a {} but was not bound: its bind refused the site",
                                          root.lowering->name(), ggml_op_name(root_node->op)));
        }
    }
}

bool MetaliumGraphCompiler::isInert(const ggml_tensor * node) const {
    return inert_.find(node) != inert_.end();
}

const ggml_tensor * MetaliumGraphCompiler::rootWriter(const ggml_tensor * node) const {
    const auto it = root_writes_.find(node);
    return it != root_writes_.end() ? it->second : nullptr;
}

const std::vector<const ggml_tensor *> * MetaliumGraphCompiler::rootReads(const ggml_tensor * root) const {
    const auto it = root_reads_.find(root);
    return it == root_reads_.end() ? nullptr : &it->second;
}

bool MetaliumGraphCompiler::producesSlotRows(const ggml_tensor * node) const {
    return slot_rows_.find(node) != slot_rows_.end();
}

bool MetaliumGraphCompiler::producesGroupRows(const ggml_tensor * node) const {
    return group_rows_.find(node) != group_rows_.end();
}

bool MetaliumGraphCompiler::producesExpertSlab(const ggml_tensor * node) const {
    return expert_slab_.find(node) != expert_slab_.end();
}

const ggml_tensor * MetaliumGraphCompiler::groupsBias(const ggml_tensor * matmul) const {
    const auto it = groups_bias_.find(matmul);
    return it == groups_bias_.end() ? nullptr : it->second;
}

const ggml_tensor * MetaliumGraphCompiler::decodeBias(const ggml_tensor * matmul) const {
    const auto it = readers_.find(matmul);
    if (matmul == nullptr || matmul->op != GGML_OP_MUL_MAT_ID || it == readers_.end() || it->second.size() != 1 ||
        isInert(it->second.front())) {
        return nullptr;
    }
    const auto projection = ggml_metalium_moe_match_decode_bias(it->second.front(), [&](const ggml_tensor * t) { return uses(t); });
    return projection && projection->matmul == matmul ? projection->bias_add : nullptr;
}

int MetaliumGraphCompiler::uses(const ggml_tensor * tensor) const {
    const auto it = uses_.find(tensor);
    return it == uses_.end() ? 0 : it->second;
}

const std::vector<ggml_tensor *> * MetaliumGraphCompiler::readersOf(const ggml_tensor * tensor) const {
    const auto it = readers_.find(tensor);
    return it == readers_.end() ? nullptr : &it->second;
}

const char * MetaliumGraphCompiler::plannedLoweringName(const ggml_tensor * node) const {
    auto planned = planned_roots_.find(node);
    if (planned == planned_roots_.end()) {
        return nullptr;
    }
    return planned->second->name().data();
}


namespace {
int32_t concat_chain_axis(const ggml_tensor * node) {
    int32_t axis = 0;
    std::memcpy(&axis, node->op_params, sizeof(axis));
    return axis;
}

// A CONCAT the chain folds: same axis and type as the root, non-empty operands, read only by its CONCAT.
bool concat_chain_link(const ggml_tensor * t, const ggml_tensor * root, const FusionFacts & facts) {
    return t != nullptr && t->op == GGML_OP_CONCAT && t->view_src == nullptr && t->type == root->type &&
        concat_chain_axis(t) == concat_chain_axis(root) && facts.is_private(t) &&
        ggml_nelements(t->src[0]) > 0 && ggml_nelements(t->src[1]) > 0;
}

void concat_chain_collect(ggml_tensor * t, const ggml_tensor * root, const FusionFacts & facts,
                          std::vector<ggml_tensor *> & leaves, std::vector<ggml_tensor *> & kills) {
    for (int i = 0; i < 2; ++i) {
        ggml_tensor * src = t->src[i];
        if (concat_chain_link(src, root, facts)) {
            kills.push_back(src);
            concat_chain_collect(src, root, facts, leaves, kills);
        } else {
            leaves.push_back(src);
        }
    }
}
}  // namespace

std::optional<ConcatChainLowering::Site>
ConcatChainLowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_CONCAT_CHAIN", true);
    if (!on || node->op != GGML_OP_CONCAT || node->src[0] == nullptr || node->src[1] == nullptr ||
        ggml_nelements(node->src[0]) == 0 || ggml_nelements(node->src[1]) == 0 ||
        (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_BF16)) {
        return std::nullopt;
    }
    // the chain's top only: a CONCAT its one reader folds is that reader's leaf
    if (const std::vector<ggml_tensor *> * readers = facts.readers_of(node); readers != nullptr && readers->size() == 1 &&
            concat_chain_link(node, (*readers)[0], facts) && (*readers)[0]->op == GGML_OP_CONCAT) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    concat_chain_collect(node, node, facts, site.leaves, site.kill_requests);
    if (site.kill_requests.empty()) {
        return std::nullopt;
    }
    return site;
}

bool ConcatChainLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) site.root->extra;
    std::vector<std::shared_ptr<ttnn::Tensor>> parts;
    bool any_f32 = false;
    for (const ggml_tensor * leaf : site.leaves) {
        parts.push_back(realize_ggml_view(leaf));
        any_f32 = any_f32 || parts.back()->dtype() == tt::tt_metal::DataType::FLOAT32;
    }
    // one dtype across the operands, as the pairwise rule widens a mixed pair (metalium_widen_mixed_float_pair)
    const tt::tt_metal::DataType common = any_f32 ? tt::tt_metal::DataType::FLOAT32 : parts.front()->dtype();
    std::vector<ttnn::Tensor> targets;
    targets.reserve(parts.size());
    for (const auto & part : parts) {
        targets.push_back(part->dtype() == common ? *part : ttnn::typecast(*part, common));
    }
    const int32_t axis = GGML_MAX_DIMS - concat_chain_axis(site.root) - 1;
    ttnn::Tensor res = metalium_concat(targets, axis);
    // as the CONCAT lowering: a marked SWIGLU operand widens, any other result takes the node's device mapping
    const tt::tt_metal::DataType mapping = dst_meta->swiglu_f32 ? tt::tt_metal::DataType::FLOAT32
        : ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(site.root, ctx->device->arch())
                                       : ggml2tt_type(site.root->type, ctx->device->arch());
    if (res.dtype() != mapping && (!dst_meta->swiglu_f32 || res.dtype() != tt::tt_metal::DataType::FLOAT32)) {
        res = ttnn::typecast(res, mapping);
    }
    ggml_metalium_store_tensor(dst_meta, std::move(res));
    return true;
}

std::optional<MatmulTransposedSrc0Lowering::Site>
MatmulTransposedSrc0Lowering::match(ggml_tensor * node, const FusionFacts & facts) const {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_MATMUL_TRANSPOSED_SRC0", false);
    if (!on || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || node->src[1] == nullptr) {
        return std::nullopt;
    }
    ggml_tensor * cont = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (cont->op != GGML_OP_CONT || cont->view_src != nullptr || !facts.is_private(cont) || cont->src[0] == nullptr) {
        return std::nullopt;
    }
    const ggml_tensor * tr = cont->src[0];
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] == nullptr) {
        return std::nullopt;
    }
    ggml_tensor * x = tr->src[0];
    // x [N, K, B, 1] contiguous, an activation (a weight's transpose is a weight layout matter); src1 [K, M, B, 1]
    const bool float_type = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }(x->type);
    if (!float_type || cont->type != x->type || !ggml_is_contiguous(x) || x->op == GGML_OP_NONE ||
        (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16 && b->type != GGML_TYPE_BF16) || !ggml_is_contiguous(b) ||
        x->ne[3] != 1 || b->ne[3] != 1 || node->ne[3] != 1 || x->ne[2] != b->ne[2] || cont->ne[0] != x->ne[1] ||
        cont->ne[1] != x->ne[0] || b->ne[0] != cont->ne[0]) {
        return std::nullopt;
    }
    Site site;
    site.root = node;
    site.x = x;
    site.kill_requests = {cont};
    return site;
}

bool MatmulTransposedSrc0Lowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) site.root->extra;
    // x [1, B, K, N] (TTNN order), src1 [1, B, M, K]: src1 x reads [M, N] per batch, ggml's [N, M, B]
    std::shared_ptr<ttnn::Tensor> x = realize_ggml_view(site.x);
    std::shared_ptr<ttnn::Tensor> b = realize_ggml_view(site.root->src[1]);
    if (x->is_sharded()) {
        x = std::make_shared<ttnn::Tensor>(ttnn::to_memory_config(*x, ttnn::DRAM_MEMORY_CONFIG));
    }
    if (b->is_sharded()) {
        b = std::make_shared<ttnn::Tensor>(ttnn::to_memory_config(*b, ttnn::DRAM_MEMORY_CONFIG));
    }
    if (x->layout() != tt::tt_metal::Layout::TILE) {
        x = std::make_shared<ttnn::Tensor>(ttnn::to_layout(*x, tt::tt_metal::Layout::TILE));
    }
    if (b->layout() != tt::tt_metal::Layout::TILE) {
        b = std::make_shared<ttnn::Tensor>(ttnn::to_layout(*b, tt::tt_metal::Layout::TILE));
    }
    const auto compute_config = make_matmul_compute_kernel_config(
        x->device(), x->dtype(), site.root->src[0], false, ggml_metalium_matmul_requested_prec(site.root));
    ttnn::Tensor out = ttnn::operations::matmul::matmul(
        *b, *x,
        /* transpose_a            = */ false,
        /* transpose_b            = */ false,
        /* memory_config          = */ dst_meta->memory_config,
        /* dtype                  = */ std::nullopt,
        /* program_config         = */ std::nullopt,
        /* activation             = */ std::nullopt,
        /* compute_kernel_config  = */ compute_config);
    ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(out, site.root));
    return true;
}

bool LerpLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto cur    = realize_ggml_view(site.cur);
    auto x_prev = realize_ggml_view(site.x_prev);
    auto weight = realize_ggml_view(site.weight);

    // ttnn::lerp requires start/end/weight share a dtype; activations and the weight may differ.
    const auto dt = cur->dtype();
    auto match_dtype = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != dt) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, dt));
        }
    };
    match_dtype(x_prev);
    match_dtype(weight);

#ifdef GGML_METALIUM_HAVE_TTPRM
    const int64_t G = site.root->ne[3];        // gate-group count: 6 or 5 for time-mix, 1 otherwise
    if (dt == tt::tt_metal::DataType::BFLOAT16 && G > 1 && site.root->ne[2] == 1) {
        ttprm::View a = ttprm::view_of(*cur);     // [nt, n_embd]
        ttprm::View b = ttprm::view_of(*x_prev);  // [nt, n_embd]
        ttprm::View w = ttprm::view_of(*weight);  // [G,  n_embd]  (the per-group lerp weight)
        const bool is_grouped_tokenshift =
            w.rows() == G && a.rows() == site.root->ne[1] && a.cols() == site.root->ne[0] &&
            b.rows() == site.root->ne[1] && b.cols() == site.root->ne[0];
        if (is_grouped_tokenshift) {
            auto res = ttprm::lerp(a, b, w, ttprm::view_of_shape(a.rows() * G, a.cols()),
                                   /*canonical_out=*/true);
            if (res) {
                auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
                ggml_metalium_store_tensor(meta, res.value());
                return true;
            }
        }
    }
#endif

    auto out = ttnn::lerp(*cur, *x_prev, *weight);
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

bool LinearLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    if (ggml_metalium_holds_gguf(site.weight)) {
        return ggml_metalium_gguf_linear_residual(ctx, site.root, site.weight, site.input, site.bias);
    }
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;

    const auto handoff = metalium_l1_handoff_of(ctx, site.root);
    auto b    = realize_ggml_handoff(site.input);  // matmul src1
    // an L1 handoff producer adds the bias row (the residual at one token) in its result's shards
    auto bias = handoff.has_value() ? realize_ggml_handoff(site.bias) : realize_ggml_view(site.bias);

    const auto matmul_boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, site.root, site.input);
    const auto output_dtype = matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
        : matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::BFLOAT16)
            : std::optional<const tt::tt_metal::DataType>{};
    // The matmul kernel unpacks the bias with its own data format and adds it to the accumulator, so the
    // bias only has to be in the output dtype (the input's when no dtype is requested).
    const tt::tt_metal::DataType bias_dtype = output_dtype.value_or(b->dtype());
    if (bias->dtype() != bias_dtype) {
        bias = std::make_shared<ttnn::Tensor>(ttnn::typecast(*bias, bias_dtype));
    }
    // Over a DRAM-sharded or split-K weight store the bias is a separate add after the matmul. At one token the residual
    // stream is a [N, 1] row, so the attention output and FFN down projections of most decoders take this site.
    const bool f32_producer = matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32;
    const ggml_prec prec = ggml_metalium_matmul_requested_prec(site.matmul);
    const auto bias_from_dram = [&] {
        bias = realize_ggml_view(site.bias);
        if (bias->dtype() != bias_dtype) {
            bias = std::make_shared<ttnn::Tensor>(ttnn::typecast(*bias, bias_dtype));
        }
    };
    std::optional<ttnn::Tensor> stored = metalium_dram_sharded_matmul(site.weight, site.input, *b, output_dtype, f32_producer,
                                                                      prec, std::nullopt, std::nullopt, handoff);
    if (stored.has_value() && stored->is_sharded()) {
        ggml_metalium_store_handoff(
            ctx, site.root, ttnn::add(*stored, metalium_in_handoff_layout(*bias, stored->memory_config()), output_dtype));
        return true;
    }
    if (b->is_sharded()) {
        b = realize_ggml_view(site.input);   // the programs below take the activation from DRAM
    }
    if (bias->is_sharded()) {
        bias_from_dram();
    }
    if (!stored.has_value()) {
        stored = metalium_split_k_matmul(site.weight, *b, output_dtype, f32_producer, prec, std::nullopt);
    }
    if (stored.has_value()) {
        ggml_metalium_store_tensor(meta, ttnn::add(*stored, *bias, output_dtype, meta->memory_config));
        return true;
    }
    auto a    = realize_ggml_view(site.weight); // matmul src0

    const auto compute_config = make_matmul_compute_kernel_config(b->device(), a->dtype(), site.weight, f32_producer, prec);
    auto out = ttnn::operations::matmul::linear(
        *b, *a,
        /* bias                   = */ *bias,
        /* transpose_a            = */ false,
        /* transpose_b            = */ true,
        /* memory_config          = */ meta->memory_config,
        /* dtype                  = */ output_dtype,
        /* program_config         = */ make_decode_matmul_program_config(
            *b, *a, output_dtype, bias->dtype(), compute_config, meta->memory_config),
        /* activation             = */ std::nullopt,
        /* compute_kernel_config  = */ compute_config);

    if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
    } else if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::BFLOAT16);
    }

    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

// One norm program with the weight (and bias, when the site has one) as kernel arguments.
static bool lower_norm_affine(ggml_backend_metalium_context * ctx, const NormAffineLowering::Site & site) {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    // a per-head norm of a one-token projection row: the heads read in place, no head split
    if (site.is_rms && site.bias == nullptr && ggml_nelements(site.weight) == site.x->ne[0]) {
        if (const std::optional<metalium_norm_row0_heads> heads = metalium_norm_row0_heads_of(site.x)) {
            const ttggml::norm_row0_args args{.heads = static_cast<uint32_t>(site.x->ne[1]),
                                              .head_dim = static_cast<uint32_t>(site.x->ne[0]),
                                              .head_offset = heads->offset, .head_stride = heads->stride,
                                              .eps = ggml_get_op_params_f32(site.norm, 0)};
            if (std::optional<ttnn::Tensor> y = metalium_norm_row0(ctx->device, *realize_ggml_view(heads->row),
                                                                   realize_ggml_view(site.weight).get(), args,
                                                                   ttnn::DRAM_MEMORY_CONFIG)) {
                ggml_metalium_store_handoff(ctx, site.root, std::move(*y));
                return true;
            }
        }
    }

    auto x      = site.is_rms ? realize_ggml_handoff(site.x) : realize_ggml_view(site.x);
    auto weight = realize_ggml_view(site.weight);
    const std::shared_ptr<ttnn::Tensor> stored = weight;

    float eps = 0.0f;
    memcpy(&eps, site.norm->op_params, sizeof(eps));

    // gamma/beta must agree with the activation dtype.
    const auto dt = x->dtype();
    auto match_dtype = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != dt) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, dt));
        }
    };
    match_dtype(weight);
    std::optional<const ttnn::Tensor> bias;
    if (site.bias != nullptr) {
        auto beta = realize_ggml_view(site.bias);
        match_dtype(beta);
        bias.emplace(*beta);
    }

    ttnn::Tensor out;
    // GGML_METALIUM_NORM_ROW=1: a one-row RMS norm times its weight whose result goes to DRAM (no L1 handoff) as one
    // program (norm_concat.hpp norm_row) in place of the width-sharded norm's copy in, norm and copy out
    static const bool norm_row = ggml_metalium_env_flag("GGML_METALIUM_NORM_ROW", false);
    const bool handoff = metalium_l1_handoff_of(ctx, site.root).has_value();
    if (site.is_rms && norm_row && !handoff && !bias.has_value() && site.x->ne[1] == 1 && site.x->ne[2] == 1 && site.x->ne[3] == 1) {
        const ttnn::Shape row({1, 1, 1, static_cast<uint32_t>(site.x->ne[0])});
        const ttnn::Tensor xr = x->logical_shape() == row ? *x : ttnn::reshape(*x, row);
        const ttnn::Tensor wr = weight->logical_shape() == row ? *weight : ttnn::reshape(*weight, row);
        if (ttggml::norm_row_operand_refusal(xr, wr) == nullptr) {
            ggml_metalium_store_handoff(ctx, site.root, ttggml::norm_row(xr, wr, eps, xr.dtype()));
            return true;
        }
    }
    if (site.is_rms) {
        out = metalium_rms_norm(ctx->device, *x, eps, *weight, bias, handoff, stored.get());
    } else {
        out = ttnn::layer_norm(*x, eps, *weight, bias);
    }
    ggml_metalium_store_handoff(ctx, site.root, std::move(out));
    return true;
}

bool NormAffineLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    return lower_norm_affine(ctx, site);
}

bool NormWeightLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    return lower_norm_affine(ctx, site);
}

// The norm's bias row is the residual. A residual wider than the norm's result (FLOAT32 against a narrower x) or of
// another layout than the weight runs the norm and the ADD apart, as the ADD's own lowering would.
bool NormResidualLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto x        = realize_ggml_handoff(site.x);
    auto weight   = realize_ggml_view(site.weight);
    auto residual = realize_ggml_handoff(site.bias);
    const std::shared_ptr<ttnn::Tensor> stored = weight;
    float eps = 0.0f;
    memcpy(&eps, site.norm->op_params, sizeof(eps));
    if (weight->dtype() != x->dtype()) {
        weight = std::make_shared<ttnn::Tensor>(ttnn::typecast(*weight, x->dtype()));
    }

    using tt::tt_metal::DataType;
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(site.root->extra);
    const bool float_operands = (x->dtype() == DataType::FLOAT32 || x->dtype() == DataType::BFLOAT16) &&
        (residual->dtype() == DataType::FLOAT32 || residual->dtype() == DataType::BFLOAT16);
    const bool widens = residual->dtype() == DataType::FLOAT32 && x->dtype() != DataType::FLOAT32;
    if (!float_operands || widens || residual->layout() != weight->layout() || meta->swiglu_f32 ||
        ctx->index_f32_operands.count(site.root) != 0) {
        metalium_log_once("norm_residual: x dtype " + std::to_string(static_cast<int>(x->dtype())) + ", residual dtype " +
            std::to_string(static_cast<int>(residual->dtype())) + " layout " + std::to_string(static_cast<int>(residual->layout())) +
            ": the norm and the ADD run apart");
        ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.mul->extra),
            metalium_rms_norm(ctx->device, *x, eps, *weight, std::nullopt, false, stored.get()));
        ggml_metalium_run_binary(ctx, site.root);
        return true;
    }
    ttnn::Tensor out = metalium_rms_norm(ctx->device, *x, eps, *weight, *residual,
                                         metalium_l1_handoff_of(ctx, site.root).has_value());
    ggml_metalium_store_handoff(ctx, site.root, std::move(out));
    return true;
}

// The norm's weight is c * w, made on the device in the activation's dtype (one tile row), then one norm program.
bool RmsNormScaleLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                       MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    if (found == nullptr) {
        return false;
    }
    const Site & site = *found;
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto x = realize_ggml_handoff(site.x);
    const float eps = ggml_get_op_params_f32(site.norm, 0);
    const float factor = ggml_get_op_params_f32(site.scale, 0);
    const bool keep_sharded = metalium_l1_handoff_of(ctx, site.root).has_value();
    if (site.weight != nullptr && !keep_sharded && x->layout() == tt::tt_metal::Layout::TILE &&
        x->logical_volume() == x->logical_shape()[-1]) {
        const ttggml::norm_row0_args args{.heads = 1, .head_dim = x->logical_shape()[-1], .eps = eps, .scale = factor};
        if (std::optional<ttnn::Tensor> y = metalium_norm_row0(ctx->device, *x, realize_ggml_view(site.weight).get(), args,
                                                               x->is_sharded() ? ttnn::DRAM_MEMORY_CONFIG : x->memory_config())) {
            ggml_metalium_store_handoff(ctx, site.root, std::move(*y));
            return true;
        }
    }
    std::optional<ttnn::Tensor> scaled;
    if (site.weight != nullptr) {
        scaled = ttnn::multiply(*realize_ggml_view(site.weight), factor, x->dtype());
    } else if (const std::shared_ptr<ttnn::Tensor> row =
                   ggml_metalium_rms_norm_scale_row(x->device(), static_cast<uint32_t>(site.norm->ne[0]), factor)) {
        scaled = *row;
    } else {
        // capturing a trace before the row exists: the norm, then the scale
        metalium_log_once("rms_norm_scale: no row of " + std::to_string(factor) + " yet under a trace capture: the norm, then the scale");
        const ttnn::Tensor normed = metalium_rms_norm(ctx->device, *x, eps, std::nullopt, std::nullopt, false);
        ggml_metalium_store_handoff(ctx, site.root, ttnn::multiply(normed, factor));
        return true;
    }
    ttnn::Tensor out = metalium_rms_norm(ctx->device, *x, eps, *scaled, std::nullopt, keep_sharded);
    ggml_metalium_store_handoff(ctx, site.root, std::move(out));
    return true;
}

bool AddRmsNormLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    GGML_ASSERT(
        ctx->device->arch() == tt::ARCH::WORMHOLE_B0 ||
        ctx->device->arch() == tt::ARCH::BLACKHOLE);

    auto a = realize_ggml_view(site.a);
    auto b = realize_ggml_view(site.b);
    auto summed = ttnn::add(*a, *b, std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32));

    float eps = 0.0f;
    memcpy(&eps, site.root->op_params, sizeof(eps));

    ttnn::Tensor out = metalium_rms_norm(ctx->device, summed, eps, std::nullopt, std::nullopt, false);

    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

bool TtprmNormAffineLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto x      = realize_ggml_view(site.x);
    auto weight = realize_ggml_view(site.weight);
    auto bias   = realize_ggml_view(site.bias);

    float eps = 0.0f;
    memcpy(&eps, site.norm->op_params, sizeof(eps));

    const auto BF16 = tt::tt_metal::DataType::BFLOAT16;
    if (x->dtype() != BF16) {
        x = std::make_shared<ttnn::Tensor>(ttnn::typecast(*x, BF16));
    }
    if (weight->dtype() != BF16) {
        weight = std::make_shared<ttnn::Tensor>(ttnn::typecast(*weight, BF16));
    }
    if (bias->dtype() != BF16) {
        bias = std::make_shared<ttnn::Tensor>(ttnn::typecast(*bias, BF16));
    }

    auto live = [](const ttnn::Tensor & t) {
        ttprm::View v = ttprm::view_of(t);
        return v.slice({ { 0, v.rows(), 1 }, { 0, v.cols(), 1 } });
    };

    ttprm::View xv = live(*x);
    ttprm::View wv = ttprm::view_of(*weight).squeeze_dim(0).squeeze_dim(0);
    ttprm::View bv = ttprm::view_of(*bias).squeeze_dim(0).squeeze_dim(0);

    auto make_output = [&]() {
        return tt::tt_metal::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({
                    (uint32_t) site.root->ne[3],
                    (uint32_t) site.root->ne[2],
                    (uint32_t) site.root->ne[1],
                    (uint32_t) site.root->ne[0],
                }),
                tt::tt_metal::TensorLayout(
                    BF16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            x->device());
    };

    auto out = make_output();
    auto res = ttprm::layer_norm(xv, wv, bv, eps, live(out));
    if (!res) {
        GGML_ABORT("ttprm_norm_affine rejected layer norm: %s", res.error().c_str());
    }

    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    ggml_metalium_store_tensor(meta, res.value());
    return true;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool MacLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto a = realize_ggml_view(site.a);
    auto b = realize_ggml_view(site.b);
    auto c = realize_ggml_view(site.c);

    // A mixed FLOAT32 / BFLOAT16 pair is widened before the fused multiply and before the add (the reason in
    // ggml-metalium.cpp at metalium_widen_mixed_float_pair); a FLOAT32 operand names a FLOAT32 result.
    metalium_widen_mixed_float_pair(a, b);
    const std::optional<const tt::tt_metal::DataType> f32_out = a->dtype() == tt::tt_metal::DataType::FLOAT32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{};
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    auto prod = std::make_shared<ttnn::Tensor>(ttnn::multiply(
        *a, *b,
        f32_out,
        meta->memory_config,
        std::nullopt,
        /* post_activations = */ {},
        site.lhs_activations,
        site.rhs_activations));
    metalium_widen_mixed_float_pair(prod, c);
    auto out = ttnn::add(
        *prod, *c,
        prod->dtype() == tt::tt_metal::DataType::FLOAT32 ? f32_out : std::optional<const tt::tt_metal::DataType>{},
        meta->memory_config,
        std::nullopt,
        site.post_activations);
    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

bool ScaleActLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto x = realize_ggml_view(site.x);

    std::array<float, 2> params;
    memcpy(params.data(), site.scale->op_params, sizeof(params));
    const float scale = params[0];

    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> post_activations{site.act};
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    auto out = ttnn::multiply(*x, scale, std::nullopt, meta->memory_config, std::nullopt, post_activations);
    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

bool UnaryActLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto x = realize_ggml_view(site.x);

    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations{site.lhs_act};
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> post_activations{site.post_act};
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    auto out = ttnn::multiply(
        *x, 1.0f, std::nullopt, meta->memory_config, std::nullopt, post_activations, lhs_activations);
    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}

bool MulActLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    auto a = realize_ggml_view(site.a);
    auto b = realize_ggml_view(site.b);

    // The fused SILU-multiply over a BFLOAT16 gate and a FLOAT32 operand (the Mamba mixers' gate over the conv chain)
    // returns inf on Wormhole: the mixed pair is widened first and the result is FLOAT32 (the reason in
    // ggml-metalium.cpp at metalium_widen_mixed_float_pair).
    metalium_widen_mixed_float_pair(a, b);
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    // an L1 handoff for a matmul is written in the layout the matmul reads its activation in, or to DRAM
    const auto out_config = metalium_l1_handoff_of(ctx, site.root) == ggml_metalium_handoff_reader::matmul
        ? metalium_matmul_handoff_layout(ctx->device, static_cast<uint32_t>(site.root->ne[0]) / tt::constants::TILE_WIDTH, *a, *b)
        : meta->memory_config;
    auto out = ttnn::multiply(
        *a, *b,
        a->dtype() == tt::tt_metal::DataType::FLOAT32
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{},
        out_config,
        std::nullopt,
        /* post_activations = */ {},
        site.lhs_activations,
        site.rhs_activations);
    ggml_metalium_store_handoff(ctx, site.root, std::move(out));
    return true;
}

#ifdef GGML_METALIUM_HAVE_TTPRM
// Apply-time builder for a view-chain: realizes leaves and emits the ttprm ops, returning the head-grid
// View plus the tensors that must outlive it (bases + intermediate results). ok=false on any ttprm REJECT
// -> the caller falls back to a native recompute. This is the second half of the generic facility.
struct BuiltView {
    std::optional<ttprm::View>                         view;
    std::shared_ptr<ttnn::Tensor>              result; // materialized top-of-chain (for storing)
    std::vector<std::shared_ptr<ttnn::Tensor>> keep;   // bases + intermediate ttprm results
    bool                                               ok = true;
};

static BuiltView build_view_chain(const ViewChain & vc, int64_t hs, int64_t hc, int64_t nt) {
    const int64_t n_embd = hs * hc;
    const auto    BF16   = tt::tt_metal::DataType::BFLOAT16;
    auto to_bf16 = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != BF16) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, BF16));
        }
    };
    auto whole = [](const ttprm::View & v) { // peel the live rows off the padded tile grid before reshape
        return v.slice({ { 0, v.rows(), 1 }, { 0, v.cols(), 1 } });
    };
    BuiltView out;
    switch (vc.kind) {
        case ViewChain::Leaf: {
            auto t = realize_ggml_view(vc.leaf.target);
            to_bf16(t);
            ttprm::View v = ttprm::view_of(*t);
            switch (vc.leaf.how) {
                case GridLeaf::Flat:
                    out.view = v.slice({ { vc.leaf.row0, vc.leaf.row0 + nt, 1 }, { 0, n_embd, 1 } })
                                   .reshape({ hc * nt, hs });
                    break;
                case GridLeaf::Bcast:
                    out.view = whole(v).reshape({ hc, hs });
                    break;
                case GridLeaf::Head:
                default:
                    out.view = whole(v).reshape({ hc * nt, hs });
                    break;
            }
            out.result = t;
            out.keep.push_back(t);
            return out;
        }
        case ViewChain::Reshape:
            return build_view_chain(vc.in[0], hs, hc, nt); // flat<->head reshape is identity on the grid
        case ViewChain::Norm: {
            BuiltView c = build_view_chain(vc.in[0], hs, hc, nt);
            if (!c.ok) { out.ok = false; return out; }
            auto r = ttprm::layer_norm(*c.view, /*gamma=*/nullptr, /*beta=*/nullptr, vc.eps);
            if (!r) { out.ok = false; return out; }
            auto rt = std::make_shared<ttnn::Tensor>(r.value());
            out.keep = std::move(c.keep);
            out.keep.push_back(rt);
            out.result = rt;
            out.view = whole(ttprm::view_of(*rt));
            return out;
        }
        case ViewChain::Binary: {
            BuiltView a = build_view_chain(vc.in[0], hs, hc, nt);
            BuiltView b = build_view_chain(vc.in[1], hs, hc, nt);
            if (!a.ok || !b.ok) { out.ok = false; return out; }
            auto r = vc.op == GGML_OP_ADD ? ttprm::add(*a.view, *b.view)
                   : vc.op == GGML_OP_SUB ? ttprm::sub(*a.view, *b.view)
                   :                        ttprm::mul(*a.view, *b.view);
            if (!r) { out.ok = false; return out; }
            auto rt = std::make_shared<ttnn::Tensor>(r.value());
            out.keep = std::move(a.keep);
            for (auto & k : b.keep) {
                out.keep.push_back(k);
            }
            out.keep.push_back(rt);
            out.result = rt;
            out.view = whole(ttprm::view_of(*rt));
            return out;
        }
    }
    out.ok = false;
    return out;
}
#endif

bool L2HeadNormLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs = site.head_size;
    const int64_t hc = site.head_count;
    const int64_t nt = site.root->ne[2];

    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    std::unordered_set<const ggml_tensor *> killed(site.kill_requests.begin(), site.kill_requests.end());
    auto is_private = [&](const ggml_tensor * n) { return killed.find(n) != killed.end(); };
    BuiltView a = build_view_chain(analyze_view_chain(site.a, hs, hc, nt, is_private, /*is_root=*/false), hs, hc, nt);
    BuiltView b = build_view_chain(analyze_view_chain(site.b, hs, hc, nt, is_private, /*is_root=*/false), hs, hc, nt);

    if (a.ok && b.ok && a.view && b.view) {
        auto res = ttprm::mul_l2_norm(*a.view, *b.view, site.eps);
        if (res) {
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(res.value(), site.root));
            return true;
        }
    }

    auto ar = realize_ggml_view(site.a); // k     [nt, n_embd]
    auto br = realize_ggml_view(site.b); // k_k   [1,  n_embd]  (broadcast over the tokens)

    if (ar->dtype() != tt::tt_metal::DataType::BFLOAT16) {
        return false;
    }
    if (br->dtype() != ar->dtype()) {
        br = std::make_shared<ttnn::Tensor>(ttnn::typecast(*br, ar->dtype()));
    }

    ttprm::View av = ttprm::view_of(*ar);
    ttprm::View bv = ttprm::view_of(*br);
    ttprm::View a_head = av.slice({ { 0, av.rows(), 1 }, { 0, av.cols(), 1 } }).reshape({ hc * nt, hs });
    ttprm::View b_head = bv.slice({ { 0, bv.rows(), 1 }, { 0, bv.cols(), 1 } }).reshape({ hc, hs });

    auto res = ttprm::mul_l2_norm(a_head, b_head, site.eps);
    if (res) {
        ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(res.value(), site.root));
        return true;
    }
    return false;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool HeadNormLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.root->ne[2];
    const int64_t n_embd = hs * hc;

    ggml_tensor * xnode  = site.x;
    ggml_tensor * target = xnode;
    int64_t       row0   = 0;
    if (xnode->view_src != nullptr && xnode->view_src->ne[0] == n_embd && ggml_is_contiguous(xnode) &&
        (xnode->view_offs % (n_embd * ggml_type_size(xnode->type))) == 0) {
        target = xnode->view_src;
        row0   = xnode->view_offs / (n_embd * ggml_type_size(xnode->type));
    }

    auto x = realize_ggml_view(target);
    if (x->dtype() != tt::tt_metal::DataType::BFLOAT16) {
        return false;
    }

    ttprm::View xv = ttprm::view_of(*x);
    ttprm::View base = (target == xnode)
        ? xv.slice({ { 0, xv.rows(), 1 }, { 0, xv.cols(), 1 } })
        : xv.slice({ { row0, row0 + nt, 1 }, { 0, n_embd, 1 } });
    ttprm::View x_head = base.reshape({ hc * nt, hs });

    auto res = ttprm::layer_norm(x_head, /*gamma=*/nullptr, /*beta=*/nullptr, site.eps);
    if (!res) {
        return false;
    }
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(res.value(), site.root));
    return true;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool HeadAffineLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.root->ne[1];
    const auto    BF16   = tt::tt_metal::DataType::BFLOAT16;
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;

    std::unordered_set<const ggml_tensor *> killed(site.kill_requests.begin(), site.kill_requests.end());
    auto is_priv = [&](const ggml_tensor * n) {
        return killed.contains(n);
    };
    ViewChain chain = analyze_view_chain(site.root, hs, hc, nt, is_priv);
    BuiltView bv    = build_view_chain(chain, hs, hc, nt);
    if (bv.ok && bv.result) {
        ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(*bv.result, site.root));
        return true;
    }
    // The absorbed nodes are inert, so fallback recomputes the native result here.
    auto to_bf16 = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != BF16) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, BF16));
        }
    };
    auto nf = realize_ggml_view(site.norm_flat); to_bf16(nf); // [n_embd, nt]
    auto wt = realize_ggml_view(site.weight);    to_bf16(wt);
    auto bt = realize_ggml_view(site.bias);      to_bf16(bt);
    auto scaled = ttnn::multiply(*nf, *wt);
    ggml_metalium_store_tensor(meta, ttnn::add(scaled, *bt));
    return true;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool RkGateLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.root->ne[1];
    const int64_t n_embd = hs * hc;
    const auto    BF16   = tt::tt_metal::DataType::BFLOAT16;

    auto to_bf16 = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != BF16) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, BF16));
        }
    };
    auto head_realize = [&](ggml_tensor * node) {
        ggml_tensor * target = node;
        if (node->op == GGML_OP_RESHAPE && node->src[0] != nullptr &&
            node->src[0]->ne[0] == n_embd && ggml_is_contiguous(node->src[0])) {
            target = node->src[0];
        }
        auto t = realize_ggml_view(target);
        to_bf16(t);
        return t;
    };

    auto rt = head_realize(site.r);
    auto kt = head_realize(site.k);
    auto vt = head_realize(site.v);
    auto wt = realize_ggml_view(site.r_k); to_bf16(wt);

    auto head_view = [&](const ttnn::Tensor & t) {
        ttprm::View tv = ttprm::view_of(t);
        return tv.slice({ { 0, tv.rows(), 1 }, { 0, tv.cols(), 1 } }).reshape({ hc * nt, hs });
    };
    auto make_output = [&]() {
        return tt::tt_metal::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({
                    (uint32_t) site.root->ne[3],
                    (uint32_t) site.root->ne[2],
                    (uint32_t) site.root->ne[1],
                    (uint32_t) site.root->ne[0],
                }),
                tt::tt_metal::TensorLayout(
                    BF16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            rt->device());
    };
    ttprm::View rv = head_view(*rt);
    ttprm::View kv = head_view(*kt);
    ttprm::View vv = head_view(*vt);
    ttprm::View wv0 = ttprm::view_of(*wt);
    ttprm::View wv  = wv0.slice({ { 0, wv0.rows(), 1 }, { 0, wv0.cols(), 1 } }).reshape({ hc, hs });

    BuiltView                             cur_bv;   // keeps the head-grid chain's tensors alive for `cv`
    std::shared_ptr<ttnn::Tensor> ct;       // legacy flat realize (non-absorb path)
    std::optional<ttprm::View>            cv;
    if (site.absorb_cur) {
        GGML_ASSERT(site.cur_ttprm_view);
        std::unordered_set<const ggml_tensor *> killed(site.kill_requests.begin(), site.kill_requests.end());
        auto is_priv = [&](const ggml_tensor * n) {
            return killed.contains(n);
        };
        cur_bv = build_view_chain(analyze_view_chain(site.cur, hs, hc, nt, is_priv), hs, hc, nt);
        if (cur_bv.ok && cur_bv.view) {
            cv = *cur_bv.view;
        }
    } else {
        ct = realize_ggml_view(site.cur); to_bf16(ct);
        cv = head_view(*ct);
    }

    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    if (cv) {
        auto out = make_output();
        auto ov = head_view(out);
        auto res = ttprm::rk(rv, kv, wv, vv, *cv, ov);
        if (res) {
            ggml_metalium_store_tensor(meta, res.value());
            return true;
        }
    }
    // The absorbed nodes are inert, so fallback recomputes the native result here.
    auto rh = realize_ggml_view(site.r);
    auto kh = realize_ggml_view(site.k);
    auto vh = realize_ggml_view(site.v);
    ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi3, .math_approx_mode = false,
        .fp32_dest_acc_en = true, .packer_l1_acc = true
    };
    auto kr     = ttnn::multiply(*kh, *rh);
    auto kr_rk  = ttnn::multiply(kr, *wt);                       // r_k broadcast over the tokens
    auto rk_red = ttnn::sum(kr_rk, 3, /*keepdim=*/true, std::nullopt, cfg); // sum_rows over head_size
    auto v_rk   = ttnn::multiply(*vh, rk_red);                  // rk broadcast over the head lanes
    auto v_rk_flat = reshape_tt_tensor_into_ggml(v_rk, site.root); // [head_size, head_count, nt] -> [n_embd, nt]
    // cur for the fallback add: legacy path realized it flat (ct); the absorb path already built the
    // head-grid cur (cur_bv.result) so flatten THAT (the cur chain is inert and can't be re-realized). The
    // absorb gate (hc % 32 == 0) guarantees cur_bv built whenever absorb_cur, so one of these always holds.
    std::shared_ptr<ttnn::Tensor> cur_flat;
    if (ct) {
        cur_flat = ct;
    } else if (cur_bv.result) {
        cur_flat = std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*cur_bv.result, site.root));
    } else {
        cur_flat = realize_ggml_view(site.cur); // cur was left live (not absorbed)
    }
    to_bf16(cur_flat);
    ggml_metalium_store_tensor(meta, ttnn::add(*cur_flat, v_rk_flat));
    return true;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool KUpdateLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.root->ne[1];
    const auto    BF16   = tt::tt_metal::DataType::BFLOAT16;

    auto to_bf16 = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != BF16) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, BF16));
        }
    };

    auto kt  = realize_ggml_view(site.k);   to_bf16(kt);
    auto at  = realize_ggml_view(site.a);   to_bf16(at);
    auto kat = realize_ggml_view(site.k_a); to_bf16(kat);

    auto head_flat = [&](const ttnn::Tensor & t) {
        ttprm::View v = ttprm::view_of(t);
        return v.slice({ { 0, v.rows(), 1 }, { 0, v.cols(), 1 } }).reshape({ hc * nt, hs });
    };

    ttprm::View kv  = head_flat(*kt);
    ttprm::View av  = head_flat(*at);
    ttprm::View kav0 = ttprm::view_of(*kat);
    ttprm::View kav = kav0.slice({ { 0, kav0.rows(), 1 }, { 0, kav0.cols(), 1 } }).reshape({ hc, hs });

    auto out = tt::tt_metal::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({
                (uint32_t) site.root->ne[3],
                (uint32_t) site.root->ne[2],
                (uint32_t) site.root->ne[1],
                (uint32_t) site.root->ne[0],
            }),
            tt::tt_metal::TensorLayout(
                BF16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                tt::tt_metal::MemoryConfig{})),
        kt->device());
    ttprm::View ov0 = ttprm::view_of(out);
    ttprm::View ov = ov0.slice({ { 0, ov0.rows(), 1 }, { 0, ov0.cols(), 1 } }).reshape({ hc * nt, hs });

    auto res = ttprm::k_update(kv, av, kav, ov);
    if (res) {
        auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
        ggml_metalium_store_tensor(meta, res.value());
        return true;
    }
    return false;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool ElemwiseViewLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_UNUSED(ctx);
#ifdef GGML_METALIUM_HAVE_TTPRM
    GGML_METALIUM_OP_SANITY_CHECK(site.root);

    const int64_t hs     = site.head_size;
    const int64_t hc     = site.head_count;
    const int64_t nt     = site.op_node->ne[2];
    const auto    BF16   = tt::tt_metal::DataType::BFLOAT16;

    auto to_bf16 = [&](std::shared_ptr<ttnn::Tensor> & t) {
        if (t->dtype() != BF16) {
            t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, BF16));
        }
    };

    std::unordered_set<const ggml_tensor *> killed(site.kill_requests.begin(), site.kill_requests.end());
    auto is_private = [&](const ggml_tensor * n) { return killed.find(n) != killed.end(); };
    BuiltView a = build_view_chain(analyze_view_chain(site.a, hs, hc, nt, is_private, /*is_root=*/false),
                                   hs, hc, nt);
    BuiltView b = build_view_chain(analyze_view_chain(site.b, hs, hc, nt, is_private, /*is_root=*/false),
                                   hs, hc, nt);

    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;
    if (a.ok && b.ok && a.view && b.view) {
        auto store = [&](auto && res) {
            if (!res) {
                return false;
            }
            ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(res.value(), site.root));
            return true;
        };
        switch (site.op) {
            case GGML_OP_ADD:
                if (store(ttprm::add(*a.view, *b.view))) {
                    return true;
                }
                break;
            case GGML_OP_SUB:
                if (store(ttprm::sub(*a.view, *b.view))) {
                    return true;
                }
                break;
            default:
                if (store(ttprm::mul(*a.view, *b.view))) {
                    return true;
                }
                break;
        }
    }
    // The absorbed nodes are inert, so fallback recomputes the native result here.
    auto ah = realize_ggml_view(site.a); to_bf16(ah);
    auto bh = realize_ggml_view(site.b); to_bf16(bh);
    auto out = [&]() {
        switch (site.op) {
            case GGML_OP_ADD: return ttnn::add(*ah, *bh);
            case GGML_OP_SUB: return ttnn::subtract(*ah, *bh);
            default:          return ttnn::multiply(*ah, *bh);
        }
    }();
    ggml_metalium_store_tensor(meta, reshape_tt_tensor_into_ggml(out, site.root));
    return true;
#else
    GGML_UNUSED(site);
    return false;
#endif
}

bool ActLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    auto * meta = (ggml_tensor_extra_metalium *)site.root->extra;

    // Same operand mapping as the backend's MUL_MAT lowering: (b=input, a=weight, transpose_b=true).
    auto b = site.is_linear ? realize_ggml_view(site.input) : realize_ggml_handoff(site.input);
    ttnn::Activation act{ site.act };

    ttnn::Tensor out;
    const auto matmul_boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, site.root, site.input);
    const auto output_dtype = matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
        : matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::BFLOAT16)
            : std::optional<const tt::tt_metal::DataType>{};
    // A DRAM-sharded weight store takes the activation in its program; with a bias in between it keeps this path.
    if (!site.is_linear) {
        if (auto sharded = metalium_dram_sharded_matmul(site.weight, site.input, *b, output_dtype,
                matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32,
                ggml_metalium_matmul_requested_prec(site.matmul), meta->memory_config,
                ttnn::operations::matmul::get_fused_activation(act), metalium_l1_handoff_of(ctx, site.root))) {
            ggml_metalium_store_handoff(ctx, site.root, std::move(*sharded));
            return true;
        }
        if (b->is_sharded()) {
            b = realize_ggml_view(site.input);   // the programs below take the activation from DRAM
        }
    }
    auto a = realize_ggml_view(site.weight);
    const auto compute_config = make_matmul_compute_kernel_config(
        b->device(), a->dtype(), site.weight,
        matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32,
        ggml_metalium_matmul_requested_prec(site.matmul));
    if (site.is_linear) {
        auto bias = realize_ggml_view(site.bias);
        const tt::tt_metal::DataType bias_dtype = output_dtype.value_or(b->dtype());
        if (bias->dtype() != bias_dtype) {
            bias = std::make_shared<ttnn::Tensor>(ttnn::typecast(*bias, bias_dtype));
        }
        out = ttnn::operations::matmul::linear(
            *b, *a, *bias, /*transpose_a*/ false, /*transpose_b*/ true,
            meta->memory_config, output_dtype,
            make_decode_matmul_program_config(*b, *a, output_dtype, bias->dtype(), compute_config, meta->memory_config),
            /*activation*/ act, compute_config);
    } else {
        out = ttnn::operations::matmul::matmul(
            *b, *a, /*transpose_a*/ false, /*transpose_b*/ true,
            meta->memory_config, output_dtype,
            make_decode_matmul_program_config(*b, *a, output_dtype, std::nullopt, compute_config, meta->memory_config),
            /*activation*/ act, compute_config);
    }

    if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
    } else if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::BFLOAT16);
    }

    ggml_metalium_store_tensor(meta, std::move(out));
    return true;
}


// ---------------------------------------------------------------------------------------------------------------
// eltwise_chain: a connected group of elementwise nodes over one output shape as one generated program
// (eltwise_chain.hpp). The group grows from its root (an elementwise node not wholly read by elementwise nodes of its
// shape) through the elementwise producers of the root's shape whose every read is inside the group; anything else the
// group reads is an input, of the root's shape or 1 along any axis (broadcast within the tile). A group of one or two nodes (the pair
// fusions'), more than eltwise_chain_max_inputs inputs or more live values than eltwise_chain_max_registers stays per node.
// GGML_METALIUM_ELTWISE_CHAIN=0 keeps every node on its own lowering.

namespace {

bool eltwise_chain_float(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

// Whether `n` is an elementwise node the chain computes, and its step as source (`a`, `b`: its operands' registers,
// `o`: its result's).
bool eltwise_chain_op(const ggml_tensor * n) {
    if (n == nullptr || n->type != GGML_TYPE_F32 || n->view_src != nullptr || !ggml_is_contiguous(n)) {
        return false;
    }
    // GGML_METALIUM_ELTWISE_CHAIN_SKIP: a comma list of ggml op descriptions (ADD, TANH, ...) the chain leaves alone (a bisection aid)
    static const std::string skip = [] {
        const char * v = std::getenv("GGML_METALIUM_ELTWISE_CHAIN_SKIP");
        return v != nullptr ? "," + std::string(v) + "," : std::string();
    }();
    if (!skip.empty() && skip.find("," + std::string(ggml_op_desc(n)) + ",") != std::string::npos) {
        return false;
    }
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return n->src[0] != nullptr && n->src[1] != nullptr && eltwise_chain_float(n->src[0]->type) &&
                eltwise_chain_float(n->src[1]->type) && ggml_are_same_shape(n, n->src[0]) && ggml_can_repeat(n->src[1], n->src[0]);
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_CLAMP:
            return n->src[0] != nullptr && eltwise_chain_float(n->src[0]->type) && ggml_are_same_shape(n, n->src[0]);
        case GGML_OP_FILL:
            return true;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(n)) {
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_ABS:
                    return n->src[0] != nullptr && eltwise_chain_float(n->src[0]->type) && ggml_are_same_shape(n, n->src[0]);
                default:
                    return false;
            }
        default:
            return false;
    }
}

// The operands whose values a node reads (a FILL reads only its operand's shape).
int eltwise_chain_operands(const ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_FILL:
            return 0;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return 2;
        default:
            return 1;
    }
}

std::string eltwise_chain_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return fmt::format("0x{:08x}u", u);
}

// An input's broadcast within the tile: 1 along ne0 (one column), along ne1 (one row) or both.
const char * eltwise_chain_bcast(const ggml_tensor * leaf, const ggml_tensor * root) {
    const bool col = leaf->ne[0] == 1 && root->ne[0] > 1;
    const bool row = leaf->ne[1] == 1 && root->ne[1] > 1;
    return col && row ? "BroadcastType::SCALAR" : col ? "BroadcastType::COL" : row ? "BroadcastType::ROW" : "BroadcastType::NONE";
}

bool eltwise_chain_input_fits(const ggml_tensor * leaf, const ggml_tensor * root) {
    static const bool no_bcast = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN_NO_BCAST", false);
    if (!eltwise_chain_float(leaf->type) || (no_bcast && !ggml_are_same_shape(leaf, root))) {
        return false;
    }
    for (int d = 0; d < 2; ++d) {
        if (leaf->ne[d] != root->ne[d] && leaf->ne[d] != 1) {
            return false;
        }
    }
    return (leaf->ne[2] == root->ne[2] && leaf->ne[3] == root->ne[3]) || (leaf->ne[2] == 1 && leaf->ne[3] == 1);
}

}  // namespace

namespace {
// reads of `t` by the nodes of `group`, one per operand slot
int eltwise_chain_reads_in(const ggml_tensor * t, const std::vector<ggml_tensor *> & group) {
    int reads = 0;
    for (const ggml_tensor * g : group) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            reads += g->src[s] == t ? 1 : 0;
        }
    }
    return reads;
}

// The group of `root`: the elementwise producers of its shape whose every read is inside the group.
std::vector<ggml_tensor *> eltwise_chain_grow(ggml_tensor * root, const FusionFacts & facts) {
    // grow: a producer of the root's shape joins once every read of it is inside the group
    std::vector<ggml_tensor *> group = {root};
    for (bool grew = true; grew && group.size() < 24;) {
        grew = false;
        for (size_t g = 0; g < group.size() && !grew; ++g) {
            for (int s = 0; s < GGML_MAX_SRC && !grew; ++s) {
                ggml_tensor * p = group[g]->src[s];
                if (p == nullptr || std::find(group.begin(), group.end(), p) != group.end() || !eltwise_chain_op(p) ||
                    !ggml_are_same_shape(p, root) || (p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    eltwise_chain_reads_in(p, group) != facts.readers(p)) {
                    continue;
                }
                group.push_back(p);
                grew = true;
            }
        }
    }
    return group;
}

struct eltwise_chain_code {
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> order;
    std::string body;
    uint32_t out_register = 0;
};

// The steps of `group` (its root `root`) as compute-kernel source, with its inputs in load order, or nullopt where it does
// not fit the registers or the inputs.
std::optional<eltwise_chain_code> eltwise_chain_generate(ggml_tensor * root, const std::vector<ggml_tensor *> & group,
                                                         int registers = static_cast<int>(ttggml::eltwise_chain_max_registers)) {
    // evaluation order: producers first (post-order from the root)
    std::vector<ggml_tensor *> order;
    std::function<void(ggml_tensor *)> visit = [&](ggml_tensor * n) {
        if (std::find(order.begin(), order.end(), n) != order.end()) {
            return;
        }
        for (int s = 0; s < eltwise_chain_operands(n); ++s) {
            if (std::find(group.begin(), group.end(), n->src[s]) != group.end()) {
                visit(n->src[s]);
            }
        }
        order.push_back(n);
    };
    visit(root);
    for (ggml_tensor * n : group) {
        if (std::find(order.begin(), order.end(), n) == order.end()) {
            visit(n);   // a FILL's operand read for its shape only
        }
    }
    eltwise_chain_code code;
    // remaining value reads of each group node inside the group
    std::unordered_map<const ggml_tensor *, int> pending;
    for (ggml_tensor * n : order) {
        for (int s = 0; s < eltwise_chain_operands(n); ++s) {
            pending[n->src[s]]++;
        }
    }
    std::unordered_map<const ggml_tensor *, int> reg;   // a group node's register
    std::array<bool, ttggml::eltwise_chain_max_registers> used{};
    auto take = [&]() -> int {
        for (int r = 0; r < registers; ++r) {
            if (!used[r]) {
                used[r] = true;
                return r;
            }
        }
        return -1;
    };
    std::string body;
    bool fits = true;
    // an operand's register for a read: a group node's (`dies`: this is its last read), or a fresh load of an input
    auto operand = [&](ggml_tensor * t, bool & dies) -> int {
        if (auto it = reg.find(t); it != reg.end()) {
            dies = --pending[t] == 0;
            return it->second;
        }
        if (!eltwise_chain_input_fits(t, root)) {
            fits = false;
            return 0;
        }
        auto in = std::find(code.inputs.begin(), code.inputs.end(), t);
        if (in == code.inputs.end()) {
            code.inputs.push_back(t);
            in = code.inputs.end() - 1;
        }
        const int r = take();
        if (r < 0) {
            fits = false;
            return 0;
        }
        body += fmt::format("load<{}>({}, {}); ", eltwise_chain_bcast(t, root), in - code.inputs.begin(), r);
        dies = true;   // an input is loaded again for each read
        return r;
    };
    auto own = [&](int r, bool dies) -> int {
        if (dies) {
            return r;
        }
        const int o = take();
        if (o < 0) {
            fits = false;
            return 0;
        }
        body += fmt::format("copy_dest_values_init(); copy_dest_values({}, {}); ", r, o);
        return o;
    };
    for (ggml_tensor * n : order) {
        int o = 0;
        if (n->op == GGML_OP_FILL) {
            o = take();
            if (o < 0) {
                fits = false;
                break;
            }
            body += fmt::format("fill_tile_init(); fill_tile({}, bits_f({})); ", o, eltwise_chain_bits(ggml_get_op_params_f32(n, 0)));
        } else if (eltwise_chain_operands(n) == 2) {
            bool da = false, db = false;
            const int a = operand(n->src[0], da);
            const int b = operand(n->src[1], db);
            if (!fits) {
                break;
            }
            o = da ? a : db ? b : take();
            if (o < 0) {
                fits = false;
                break;
            }
            const char * fn = n->op == GGML_OP_ADD ? "add" : n->op == GGML_OP_SUB ? "sub" : n->op == GGML_OP_MUL ? "mul" : "div";
            body += fmt::format("{0}_binary_tile_init(); {0}_binary_tile({1}, {2}, {3}); ", fn, a, b, o);
            if (da && o != a) used[a] = false;
            if (db && o != b && b != a) used[b] = false;
        } else {
            bool da = false;
            const int a = operand(n->src[0], da);
            if (!fits) {
                break;
            }
            o = own(a, da);
            if (!fits) {
                break;
            }
            switch (n->op) {
                case GGML_OP_SCALE: {
                    const float s = ggml_get_op_params_f32(n, 0), b = ggml_get_op_params_f32(n, 1);
                    body += "binop_with_scalar_tile_init(); ";
                    if (s != 1.0f) body += fmt::format("mul_unary_tile({}, {}); ", o, eltwise_chain_bits(s));
                    if (b != 0.0f) body += fmt::format("add_unary_tile({}, {}); ", o, eltwise_chain_bits(b));
                    break;
                }
                case GGML_OP_SQR:   body += fmt::format("square_tile_init(); square_tile({}); ", o); break;
                case GGML_OP_SQRT:  body += fmt::format("sqrt_tile_init(); sqrt_tile({}); ", o); break;
                case GGML_OP_LOG:   body += fmt::format("log_tile_init(); log_tile({}); ", o); break;
                case GGML_OP_CLAMP:
                    body += fmt::format("clamp_tile_init(); clamp_tile({}, {}, {}); ", o, eltwise_chain_bits(ggml_get_op_params_f32(n, 0)),
                                        eltwise_chain_bits(ggml_get_op_params_f32(n, 1)));
                    break;
                default: {
                    const char * fn = nullptr;
                    switch (ggml_get_unary_op(n)) {
                        case GGML_UNARY_OP_TANH: fn = "tanh"; break;
                        case GGML_UNARY_OP_SIGMOID: fn = "sigmoid"; break;
                        case GGML_UNARY_OP_SILU: fn = "silu"; break;
                        case GGML_UNARY_OP_EXP: fn = "exp"; break;
                        case GGML_UNARY_OP_NEG: fn = "negative"; break;
                        default: fn = "abs"; break;
                    }
                    body += fmt::format("{0}_tile_init(); {0}_tile({1}); ", fn, o);
                }
            }
        }
        reg[n] = o;
        if (n != root && pending[n] == 0) {
            used[o] = false;   // read by nothing in the group (a FILL's shape operand)
        }
    }
    if (!fits || code.inputs.empty() || code.inputs.size() > ttggml::eltwise_chain_max_inputs) {
        return std::nullopt;
    }
    code.body = body;
    code.out_register = static_cast<uint32_t>(reg[root]);
    code.order = order;
    return code;
}

}  // namespace

class EltwiseChainLowering final : public FusionLoweringBase {
public:
    struct Site {
        ggml_tensor * root = nullptr;
        std::vector<ggml_tensor *> inputs;
        std::string body;
        uint32_t out_register = 0;
        std::vector<ggml_tensor *> kill_requests;
        // a row reduction folded in (row_reduce_chain): x, the prologue on it, and the group as the epilogue
        bool reduce = false;
        ggml_tensor * reduce_x = nullptr;
        std::string pre_body;
        uint32_t pre_register = 0;
    };

    std::string_view name() const override { return "eltwise_chain"; }
    std::optional<FusionCandidate> matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                               MetaliumFusionSites & sites) const override;
    bool bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const override;
    bool lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                     MetaliumFusionSites & sites) const override;
    std::optional<Site> match(ggml_tensor * node, const FusionFacts & facts) const;
    bool apply(ggml_backend_metalium_context * ctx, const Site & site) const;
};

std::optional<EltwiseChainLowering::Site>
EltwiseChainLowering::match(ggml_tensor * root, const FusionFacts & facts) const {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN", false);
    if (!on || !eltwise_chain_op(root) || root->op == GGML_OP_FILL) {
        return std::nullopt;
    }
    // a node whose every read is by elementwise nodes of its shape is theirs, not a root
    {
        const std::vector<ggml_tensor *> * readers = facts.readers_of(root);
        if (readers != nullptr && !readers->empty() && (root->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            std::all_of(readers->begin(), readers->end(), [&](const ggml_tensor * r) {
                return eltwise_chain_op(r) && ggml_are_same_shape(r, root);
            }) && eltwise_chain_reads_in(root, *readers) == facts.readers(root)) {
            return std::nullopt;
        }
    }
    std::vector<ggml_tensor *> group = eltwise_chain_grow(root, facts);
    std::optional<eltwise_chain_code> code = eltwise_chain_generate(root, group);
    if (!code) {
        return std::nullopt;
    }
    Site site;
    site.root = root;
    site.inputs = code->inputs;
    site.body = code->body;
    site.out_register = code->out_register;
    const std::vector<ggml_tensor *> & order = code->order;
    const std::string & body = code->body;
    // a row reduction feeding the group alone (an L2 or RMS norm's sum of squares): the reduction, its elementwise
    // prologue over the reduced tensor and the group as one row_reduce_chain program
    if (ggml_tensor * sum = site.inputs.size() == 1 ? site.inputs[0] : nullptr;
            sum != nullptr && sum->op == GGML_OP_SUM_ROWS && root->ne[0] == 1 && facts.is_private(sum) &&
            sum->src[0] != nullptr && sum->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(sum->src[0]) &&
            (sum->src[0]->ne[0] + 31) / 32 <= ttggml::row_reduce_chain_max_width_tiles && sum->ne[1] == root->ne[1] &&
            sum->ne[2] == root->ne[2] && sum->ne[3] == root->ne[3]) {
        static const bool reduce_on = ggml_metalium_env_flag("GGML_METALIUM_ROW_REDUCE_CHAIN", false);
        ggml_tensor * x = sum->src[0];
        std::vector<ggml_tensor *> pre;
        std::optional<eltwise_chain_code> pre_code;
        if (eltwise_chain_op(x) && facts.is_private(x)) {
            pre = eltwise_chain_grow(x, facts);
            pre_code = eltwise_chain_generate(x, pre);
            // one input of x's shape, and zero kept zero (the reader zeroes the last tile's columns past the width)
            const bool zero_safe = x->ne[0] % 32 == 0 || std::all_of(pre.begin(), pre.end(), [](const ggml_tensor * n) {
                return n->op == GGML_OP_SQR || n->op == GGML_OP_MUL ||
                    (n->op == GGML_OP_SCALE && ggml_get_op_params_f32(n, 1) == 0.0f) ||
                    (n->op == GGML_OP_UNARY && (ggml_get_unary_op(n) == GGML_UNARY_OP_ABS || ggml_get_unary_op(n) == GGML_UNARY_OP_NEG));
            });
            if (!pre_code || pre_code->inputs.size() != 1 || !ggml_are_same_shape(pre_code->inputs[0], x) || !zero_safe) {
                pre.clear();
                pre_code.reset();
            }
        }
        // GGML_METALIUM_ROW_REDUCE_WIDTHS (bisection): 1 only whole-tile widths, 2 only partial ones
        static const int64_t widths = ggml_metalium_env_int("GGML_METALIUM_ROW_REDUCE_WIDTHS", 0, 0, 2);
        const bool width_ok = widths == 0 || (widths == 1) == (x->ne[0] % 32 == 0);
        // the epilogue runs on DEST with the sums in register 3: it gets registers 0 .. 2
        std::optional<eltwise_chain_code> post_code = eltwise_chain_generate(root, group, 3);
        if (reduce_on && pre_code && width_ok && post_code) {
            site.body = post_code->body;
            site.out_register = post_code->out_register;   // without a prologue the reduce reads x itself: wrong on the device (under debug)
            site.reduce = true;
            site.reduce_x = pre_code ? pre_code->inputs[0] : x;
            site.pre_body = pre_code ? pre_code->body : std::string();
            site.pre_register = pre_code ? pre_code->out_register : 0;
            site.inputs = {site.reduce_x};
            site.kill_requests.push_back(sum);
            for (ggml_tensor * n : pre) {
                site.kill_requests.push_back(n);
            }
        }
    }
    // a pair is the specific two-node fusions' (mac, mul_activation, add_activation, ...)
    if (!site.reduce && group.size() < 3) {
        return std::nullopt;
    }
    std::string ops;
    for (const ggml_tensor * n : order) {
        ops += fmt::format("{}[{},{},{},{}] ", ggml_op_desc(n), n->ne[0], n->ne[1], n->ne[2], n->ne[3]);
    }
    // GGML_METALIUM_ELTWISE_CHAIN_SIG: only groups whose op list ("TANH[2304,1,1,1] MUL[...] ...") holds this text (bisection)
    static const char * sig = std::getenv("GGML_METALIUM_ELTWISE_CHAIN_SIG");
    if (sig != nullptr && *sig != '\0' && ops.find(sig) == std::string::npos) {
        return std::nullopt;
    }
    static const bool log_bodies = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN_LOG", false);
    if (log_bodies) {
        std::string ins;
        for (const ggml_tensor * t : site.inputs) {
            ins += fmt::format("{}:{}[{},{},{},{}] ", t->name, ggml_op_desc(t), t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
        }
        metalium_log_once(fmt::format("eltwise_chain root '{}': {}| inputs {}| out r{} | {}", root->name, ops, ins, site.out_register, body));
    }
    for (ggml_tensor * n : group) {
        if (n != root) {
            site.kill_requests.push_back(n);
        }
    }
    return site;
}

std::optional<FusionCandidate> EltwiseChainLowering::matchFusion(ggml_tensor * node, const FusionFacts & facts,
                                                                 MetaliumFusionSites &) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return std::nullopt;
    }
    FusionCandidate candidate;
    candidate.internal_kill_requests = site->kill_requests;   // their reads are inside the group, checked at the match
    return candidate;
}

bool EltwiseChainLowering::bindFusion(ggml_tensor * node, const FusionFacts & facts, MetaliumFusionSites & sites) const {
    std::optional<Site> site = match(node, facts);
    if (!site) {
        return false;
    }
    sites.bind<Site>(site->root, std::move(*site));
    return true;
}

bool EltwiseChainLowering::lowerFusion(ggml_backend_metalium_context * ctx, ggml_tensor * node, MetaliumFusionSites & sites) const {
    const Site * found = sites.find<Site>(node);
    return found != nullptr && apply(ctx, *found);
}

bool EltwiseChainLowering::apply(ggml_backend_metalium_context * ctx, const Site & site) const {
    GGML_METALIUM_OP_SANITY_CHECK(site.root);
    ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *) site.root->extra;
    const ggml_tensor * root = site.root;
    ttggml::eltwise_chain_device::tensor_args_t args;
    for (const ggml_tensor * leaf : site.inputs) {
        ttnn::Tensor t = *realize_ggml_view(leaf);
        if (t.layout() != tt::tt_metal::Layout::TILE) {
            t = ttnn::to_layout(t, tt::tt_metal::Layout::TILE);
        }
        if (t.is_sharded() || !t.memory_config().is_dram()) {
            t = ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG);
        }
        static const bool all_f32 = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN_F32", false);   // bisection aid
        // the reader takes 32 x 32 tiles only: a decode matmul's tiny-tile result (1 x 32, 16 x 32) is retiled by the cast
        const tt::tt_metal::Tile tile = t.tensor_spec().tile();
        const bool full_tiles = tile.get_height() == 32 && tile.get_width() == 32;
        if (!full_tiles ||
            (t.dtype() != tt::tt_metal::DataType::FLOAT32 && (all_f32 || t.dtype() != tt::tt_metal::DataType::BFLOAT16))) {
            t = ttnn::typecast(t, tt::tt_metal::DataType::FLOAT32);
        }
        static const bool log_inputs = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN_LOG", false);
        if (log_inputs) {
            metalium_log_once(fmt::format("eltwise_chain '{}' input '{}': logical {} padded {} {} {} tile {}x{} (was {}x{})", root->name,
                leaf->name, t.logical_shape(), t.padded_shape(), t.dtype(), t.layout(), t.tensor_spec().tile().get_height(),
                t.tensor_spec().tile().get_width(), tile.get_height(), tile.get_width()));
        }
        const ttnn::Shape shape({(uint32_t) leaf->ne[3], (uint32_t) leaf->ne[2], (uint32_t) leaf->ne[1], (uint32_t) leaf->ne[0]});
        if (t.logical_shape() != shape) {
            t = ttnn::reshape(t, shape);
        }
        args.inputs.push_back(std::move(t));
    }
    // BFLOAT16 and FLOAT32 inputs in one program read wrong (the unpacker keeps one path across CBs): a mixed set is cast to
    // FLOAT32 whole
    const bool any_f32 = std::any_of(args.inputs.begin(), args.inputs.end(), [](const ttnn::Tensor & t) {
        return t.dtype() == tt::tt_metal::DataType::FLOAT32;
    });
    static const bool keep_mixed = ggml_metalium_env_flag("GGML_METALIUM_ELTWISE_CHAIN_MIXED", false);   // the in-kernel reconfig (test)
    for (ttnn::Tensor & t : args.inputs) {
        if (!keep_mixed && any_f32 && t.dtype() != tt::tt_metal::DataType::FLOAT32) {
            t = ttnn::typecast(t, tt::tt_metal::DataType::FLOAT32);
        }
    }
    ttggml::eltwise_chain_device::operation_attributes_t attrs;
    attrs.body = site.body;
    attrs.out_register = site.out_register;
    attrs.out_dtype = meta->swiglu_f32 ? tt::tt_metal::DataType::FLOAT32
        : ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(root, ctx->device->arch())
                                       : ggml2tt_type(root->type, ctx->device->arch());
    if (attrs.out_dtype != tt::tt_metal::DataType::FLOAT32 && attrs.out_dtype != tt::tt_metal::DataType::BFLOAT16) {
        attrs.out_dtype = tt::tt_metal::DataType::FLOAT32;
    }
    attrs.out_shape = ttnn::Shape({(uint32_t) root->ne[3], (uint32_t) root->ne[2], (uint32_t) root->ne[1], (uint32_t) root->ne[0]});
    if (site.reduce) {
        // the epilogue reads the sums from DEST register 3 (the reduce's destination), not input 0
        std::string post = site.body;
        const std::string load0 = "load<BroadcastType::NONE>(0, ";
        for (size_t at = 0; (at = post.find(load0, at)) != std::string::npos;) {
            const size_t end = post.find(");", at);
            const std::string reg = post.substr(at + load0.size(), end - at - load0.size());
            const std::string copy = "copy_dest_values_init(); copy_dest_values(3, " + reg + ")";
            post.replace(at, end + 1 - at, copy);   // through the call's ")", keeping its ";"
            at += copy.size();
        }
        // one format through the program's phases (x, the FLOAT32 prologue tiles and sums)
        ttnn::Tensor x = args.inputs.front();
        if (x.dtype() != tt::tt_metal::DataType::FLOAT32) {
            x = ttnn::typecast(x, tt::tt_metal::DataType::FLOAT32);
        }
        ttggml::row_reduce_chain_device::operation_attributes_t r;
        r.pre = site.pre_body;
        r.pre_register = site.pre_register;
        r.post = post;
        r.post_register = site.out_register;
        r.out_dtype = attrs.out_dtype;
        r.width = static_cast<uint32_t>(site.reduce_x->ne[0]);
        // GGML_METALIUM_ROW_REDUCE_VERIFY=1 (with GGML_METALIUM_TRACE=0): the raw row sums against ttnn's sum of squares, logged
        static const bool verify = ggml_metalium_env_flag("GGML_METALIUM_ROW_REDUCE_VERIFY", false);
        if (verify && r.pre.find("square_tile(") != std::string::npos) {
            ttggml::row_reduce_chain_device::operation_attributes_t raw = r;
            raw.post = "copy_dest_values_init(); copy_dest_values(3, 0); ";
            raw.post_register = 0;
            raw.out_dtype = tt::tt_metal::DataType::FLOAT32;
            const ttnn::Tensor mine = ttggml::row_reduce_chain(raw, ttggml::row_reduce_chain_device::tensor_args_t{x});
            const ttnn::Tensor ref = ttnn::sum(ttnn::square(x), 3, /*keepdim=*/true);
            const std::vector<float> a = ttnn::to_layout(mine, tt::tt_metal::Layout::ROW_MAJOR).cpu().to_vector<float>();
            const std::vector<float> b = ttnn::typecast(ttnn::to_layout(ref, tt::tt_metal::Layout::ROW_MAJOR), tt::tt_metal::DataType::FLOAT32).cpu().to_vector<float>();
            double worst = 0.0;
            size_t at = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                const double d = std::fabs(a[i] - b[i]) / std::max(1e-6, (double) std::fabs(b[i]));
                if (d > worst) { worst = d; at = i; }
            }
            metalium_log(GGML_LOG_LEVEL_WARN, "row_reduce_chain verify '{}' x {}: n {} / {}, worst rel {:.3g} at {} (mine {} ref {}), first mine {} ref {}",
                site.root->name, x.logical_shape(), a.size(), b.size(), worst, at, at < a.size() ? a[at] : 0.f, at < b.size() ? b[at] : 0.f,
                a.empty() ? 0.f : a[0], b.empty() ? 0.f : b[0]);
        }
        ggml_metalium_store_tensor(meta, ttggml::row_reduce_chain(r, ttggml::row_reduce_chain_device::tensor_args_t{x}));
        return true;
    }
    ggml_metalium_store_tensor(meta, ttggml::eltwise_chain(attrs, args));
    return true;
}

MetaliumLoweringSet::MetaliumLoweringSet(const ggml_metalium_admission * admission,
                                         MetaliumSsmScanFusedFacts ssm_scan_fused,
                                         MetaliumGdnStepFusedFacts gdn_step_fused,
                                         ggml_metalium_moe_compute_device_check moe_compute_device) :
    admission_(admission), moe_compute_device_(std::move(moe_compute_device)) {
    // ahead of the scale and elementwise fusions that would claim the router weights' SCALE
    lowerings_.push_back(std::make_unique<TopkMoeLowering>());
    // ahead of every fusion that would claim the slot sum's MUL or ADDs
    lowerings_.push_back(std::make_unique<MoeComputeLowering>());
    // ahead of moe_combine, which would take the slot sum alone
    lowerings_.push_back(std::make_unique<MoeCombineChainLowering>());
    lowerings_.push_back(std::make_unique<MoeCombineLowering>());
    // ahead of any fusion that would claim the GLU or the gate_up views
    // ahead of moe_slab_decode, which would take a one-token GLU over a GGUF-held fused gate_up the slower way
    lowerings_.push_back(std::make_unique<GgufGluLowering>());
    // before moe_glu_groups: a verify step's GLU (2 to 8 tokens) takes the slabs of the rows form in one call
    lowerings_.push_back(std::make_unique<MoeSlabDecodeLowering>());
    lowerings_.push_back(std::make_unique<MoeGluGroupsLowering>());
    // ahead of the scale and activation fusions that would claim the SITU chain's SCALEs, TANHs and SIGMOID
    lowerings_.push_back(std::make_unique<MoeSituLowering>());
    // ahead of the elementwise and view fusions that would claim the bias's SUB, CONTs or the mask's ADD
    // One token's whole attention, ahead of its mask's and its gate's own fusions.
    lowerings_.push_back(std::make_unique<AttnStepLowering>());
    lowerings_.push_back(std::make_unique<RelBiasMaskLowering>());
    lowerings_.push_back(std::make_unique<RelBiasRowsLowering>());
    // one written token's Q, K, V and R together, ahead of the fusions that make each on its own
    lowerings_.push_back(std::make_unique<AttnInputsLowering>(ssm_scan_fused));
    // ahead of the elementwise and row-reduce fusions that would claim the clip's nodes
    lowerings_.push_back(std::make_unique<HeadClipLowering>());
    lowerings_.push_back(std::make_unique<QkvrRowsLowering>());
    // ahead of the norm fusions that would claim a per-head RMS_NORM
    lowerings_.push_back(std::make_unique<HeadRmsKvLowering>());
    // ahead of the norm fusions that would claim the controller's RMS_NORMs
    lowerings_.push_back(std::make_unique<CtrlGateLowering>());
    lowerings_.push_back(std::make_unique<NormConcatLowering>());
    // ahead of the activation, elementwise-chain and matmul fusions that would claim the tail's nodes
    lowerings_.push_back(std::make_unique<MmProbeLowering>());
    lowerings_.push_back(std::make_unique<CtrlTailLowering>());
    // ahead of the norm fusions that would claim the mix's RMS_NORM and of matmul_transposed_src0
    lowerings_.push_back(std::make_unique<DepthMixLowering>());
    lowerings_.push_back(std::make_unique<DepthMixRowsLowering>());
    lowerings_.push_back(std::make_unique<HeadsGateLowering>());
    lowerings_.push_back(std::make_unique<SinkFillLowering>());
    // ahead of the fused scan alone, which it takes with the gate around it
    lowerings_.push_back(std::make_unique<SsmScanGateLowering>(ssm_scan_fused));
    lowerings_.push_back(std::make_unique<SsmScanFusedLowering>(ssm_scan_fused));
    // ahead of the fused step, which it falls back to, and of the norm, gate and activation fusions it subsumes
    lowerings_.push_back(std::make_unique<GdnLayerFusedLowering>(gdn_step_fused));
    // ahead of l2_head_norm, which would claim the q / k L2_NORM
    // ahead of the norm, activation and elementwise fusions that would claim the q / k norms or the SiLU
    lowerings_.push_back(std::make_unique<SsmConvRowsLowering>(gdn_step_fused.prefill_rows_on));
    // after the fused GDN layer, which takes its conv window itself; ahead of the activation and elementwise fusions that
    // would claim the SiLU or the bias ADD
    lowerings_.push_back(std::make_unique<SsmConvStepLowering>(ssm_scan_fused));
    lowerings_.push_back(std::make_unique<ShortConvRowsLowering>(ssm_scan_fused));
    lowerings_.push_back(std::make_unique<GdnChunkRowsLowering>(gdn_step_fused.prefill_rows_on, gdn_step_fused.head_cores,
                                                               gdn_step_fused.heads_norm_on,
                                                               gdn_step_fused.heads_gate_forms_on));
    // ahead of mul_activation and linear, which would claim the root
    lowerings_.push_back(std::make_unique<AttnHeadsJoinLowering>());
    lowerings_.push_back(std::make_unique<MlaHeadsVLowering>());
    // ahead of norm_weight, which would claim the q norm's MUL
    lowerings_.push_back(std::make_unique<AttnHeadsRopeLowering>());
    lowerings_.push_back(std::make_unique<RopeKvWriteLowering>());
    lowerings_.push_back(std::make_unique<KvRotatedWriteLowering>());
    lowerings_.push_back(std::make_unique<RopeNormLowering>());
    lowerings_.push_back(std::make_unique<GdnStepFusedLowering>(std::move(gdn_step_fused)));
    // ahead of the scale and activation fusions that would claim the HC gates' scales and sigmoid; the post gate first,
    // whose sites the scale activation reads
    // ahead of the post gate, whose form it takes with the next module's norm and weight
    lowerings_.push_back(std::make_unique<HcPostNormLowering>());
    lowerings_.push_back(std::make_unique<HcPostGateLowering>());
    lowerings_.push_back(std::make_unique<HcScaleActLowering>());
    lowerings_.push_back(std::make_unique<HcPreFlatGateLowering>());
    lowerings_.push_back(std::make_unique<HcUpMixLowering>());
    lowerings_.push_back(std::make_unique<GatedFfnLowering>());
    lowerings_.push_back(std::make_unique<PrefillGluLowering>());
    lowerings_.push_back(std::make_unique<ActLowering>());
    lowerings_.push_back(std::make_unique<ScaleActLowering>());
    lowerings_.push_back(std::make_unique<UnaryActLowering>());
    lowerings_.push_back(std::make_unique<KUpdateLowering>());
    lowerings_.push_back(std::make_unique<RkGateLowering>());
    lowerings_.push_back(std::make_unique<HeadAffineLowering>());
    lowerings_.push_back(std::make_unique<L2HeadNormLowering>());
    lowerings_.push_back(std::make_unique<HeadNormLowering>());
    lowerings_.push_back(std::make_unique<LerpLowering>());
    lowerings_.push_back(std::make_unique<ConcatChainLowering>());
    lowerings_.push_back(std::make_unique<LinearLowering>());
    lowerings_.push_back(std::make_unique<TtprmNormAffineLowering>());
    lowerings_.push_back(std::make_unique<NormAffineLowering>());
    // ahead of norm_weight, which would claim the norm's MUL
    lowerings_.push_back(std::make_unique<NormResidualLowering>());
    lowerings_.push_back(std::make_unique<HcStreamNormLowering>());
    // ahead of norm_weight, which would claim the norm's MUL of the scale-outside form
    lowerings_.push_back(std::make_unique<RmsNormScaleLowering>());
    lowerings_.push_back(std::make_unique<NormWeightLowering>());
    lowerings_.push_back(std::make_unique<AddRmsNormLowering>());
    // after the specific elementwise fusions; ahead of mac, mul_activation and add_activation, whose pairs a chain subsumes
    lowerings_.push_back(std::make_unique<EltwiseChainLowering>());
    lowerings_.push_back(std::make_unique<MacLowering>());
    lowerings_.push_back(std::make_unique<MulActLowering>());
    // after the fusions that take an activation with its producer or its reader
    lowerings_.push_back(std::make_unique<AddActLowering>());
    lowerings_.push_back(std::make_unique<ElemwiseViewLowering>());
    lowerings_.push_back(std::make_unique<EmbeddingGetRowsLowering>());
    lowerings_.push_back(std::make_unique<MatmulTransposedSrc0Lowering>());
    // after every fusion that would claim either MUL_MAT
    lowerings_.push_back(std::make_unique<SiblingMatmulLowering>());
    lowerings_.push_back(std::make_unique<PrefillSiblingMatmulLowering>());
    lowerings_.push_back(std::make_unique<StreamBlockMatmulLowering>());
}

MetaliumLoweringSet::~MetaliumLoweringSet() = default;

const MetaliumLowering * MetaliumLoweringSet::findLowering(const ggml_tensor * node) const {
    for (const auto & lowering : lowerings_) {
        if (lowering->matchesNode(node)) {
            return lowering.get();
        }
    }
    return nullptr;
}

bool MetaliumLoweringSet::hasLowering(const ggml_tensor * node) const {
    return findLowering(node) != nullptr;
}

const char * MetaliumLoweringSet::loweringName(const ggml_tensor * node) const {
    const MetaliumLowering * lowering = findLowering(node);
    return lowering != nullptr ? lowering->name().data() : nullptr;
}

bool MetaliumGraphCompiler::plannedTakes(ggml_metalium_arch_path path) const {
    for (const auto & [root, taken] : planned_taken_) {
        if (std::find(taken.begin(), taken.end(), path) != taken.end()) {
            return true;
        }
    }
    return false;
}

void MetaliumGraphCompiler::recordPlannedTaken(const ggml_tensor * root) const {
    const auto taken = planned_taken_.find(root);
    if (taken == planned_taken_.end() || lowerings_.admission() == nullptr) {
        return;
    }
    for (ggml_metalium_arch_path path : taken->second) {
        lowerings_.admission()->mark_taken(path);
    }
}

const MetaliumFusionSites * MetaliumGraphCompiler::plannedSites(std::string_view lowering_name) const {
    for (const auto & [lowering, sites] : sites_) {
        if (lowering != nullptr && lowering->name() == lowering_name) {
            return &sites;
        }
    }
    return nullptr;
}

bool MetaliumGraphCompiler::tryLowerNode(ggml_backend_metalium_context * ctx, ggml_tensor * node) {
    auto planned = planned_roots_.find(node);
    if (planned != planned_roots_.end()) {
        if (!planned->second->lowerFusion(ctx, node, sites_[planned->second])) {
            return false;
        }
        recordPlannedTaken(node);
        return true;
    }

    if (const MetaliumLowering * lowering = lowerings_.findLowering(node)) {
        lowering->lowerNode(ctx, node);
        return true;
    }
    return false;
}
