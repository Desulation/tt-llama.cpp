// SPDX-License-Identifier: MIT

#pragma once

// The MoE FFN of a graph, recognised by op structure and shapes (never a tensor or model name), and the two paths that
// claim it: moe_combine (the weighted k-slot sum as one FP32 weighted sum) and moe_compute (the whole FFN as one
// ttnn::experimental::moe_compute call over BFLOAT4_B or GGUF expert weights). Depends on ggml only, so the no-device test
// can build the graphs it matches.

#include "ggml-impl.h"
#include "compute-policy.hpp"
#include "moe-groups-bias.hpp"
#include "moe-situ.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <vector>

// Readers of a tensor in the whole graph (the compiler's use counts): a claimed node read outside its site would lose
// its result.
using ggml_metalium_moe_readers = std::function<int(const ggml_tensor *)>;

// A node a claim makes inert: `readers` readers in the whole graph, all of them inside the site, and no OUTPUT flag.
inline bool ggml_metalium_moe_read_only_inside(const ggml_tensor * node, int readers, const ggml_metalium_moe_readers & uses)
{
    return node != nullptr && uses(node) == readers && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
}

// The k-slot sum: root = VIEW(W, 0) + ... + VIEW(W, k - 1) as any tree of private ADDs (CONT(VIEW(W, 0)) for k == 1),
// W [H, k, T] read by its k slot views only. W = MUL(D, S) with S the F32 [1, k, T] router weights is the weighted form;
// any other W is unweighted (experts == slots, weights == nullptr).
struct ggml_metalium_moe_slot_sum {
    ggml_tensor * root    = nullptr;
    ggml_tensor * slots   = nullptr;   // W
    ggml_tensor * experts = nullptr;   // D, W's unweighted operand
    ggml_tensor * weights = nullptr;   // S
    std::vector<ggml_tensor *> views;  // by slot
    std::vector<ggml_tensor *> adds;   // the ADDs below the root
    int64_t hidden = 0;
    int64_t k      = 0;
    int64_t tokens = 0;
};

inline std::optional<ggml_metalium_moe_slot_sum> ggml_metalium_moe_match_slot_sum(
        ggml_tensor * root, const ggml_metalium_moe_readers & uses)
{
    if (root == nullptr || (root->op != GGML_OP_ADD && root->op != GGML_OP_CONT) || root->type != GGML_TYPE_F32 ||
        root->ne[2] != 1 || root->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_metalium_moe_slot_sum sum;
    sum.root = root;
    sum.hidden = root->ne[0];
    sum.tokens = root->ne[1];
    // the walk does not depend on node order (the views may come before the ADDs or between them)
    std::vector<ggml_tensor *> pending = { root->src[0] };
    if (root->op == GGML_OP_ADD) {
        pending.push_back(root->src[1]);
    }
    std::vector<ggml_tensor *> leaves;
    while (!pending.empty()) {
        ggml_tensor * node = pending.back();
        pending.pop_back();
        if (!ggml_metalium_moe_read_only_inside(node, 1, uses) || !ggml_are_same_shape(node, root) ||
            node->type != GGML_TYPE_F32) {
            return std::nullopt;
        }
        if (node->op == GGML_OP_VIEW) {
            leaves.push_back(node);
        } else if (node->op == GGML_OP_ADD && root->op == GGML_OP_ADD) {
            sum.adds.push_back(node);
            pending.push_back(node->src[0]);
            pending.push_back(node->src[1]);
        } else {
            return std::nullopt;
        }
    }
    ggml_tensor * slots = leaves.front()->view_src;
    if (slots == nullptr || slots->type != GGML_TYPE_F32 || slots->ne[0] != sum.hidden || slots->ne[2] != sum.tokens ||
        slots->ne[3] != 1 || static_cast<int64_t>(leaves.size()) != slots->ne[1] ||
        !ggml_metalium_moe_read_only_inside(slots, static_cast<int>(slots->ne[1]), uses)) {
        return std::nullopt;
    }
    sum.slots = slots;
    sum.experts = slots;
    sum.k = slots->ne[1];
    sum.views.assign(static_cast<size_t>(sum.k), nullptr);
    for (ggml_tensor * view : leaves) {
        if (view->view_src != slots || view->src[0] != slots || view->nb[0] != slots->nb[0] || view->nb[1] != slots->nb[2] ||
            view->view_offs % slots->nb[1] != 0) {
            return std::nullopt;
        }
        const size_t slot = view->view_offs / slots->nb[1];
        if (slot >= sum.views.size() || sum.views[slot] != nullptr) {
            return std::nullopt;
        }
        sum.views[slot] = view;
    }
    if (slots->op == GGML_OP_MUL) {
        for (int w : { 1, 0 }) {
            ggml_tensor * weights = slots->src[w];
            ggml_tensor * experts = slots->src[1 - w];
            if (weights != nullptr && experts != nullptr && weights->type == GGML_TYPE_F32 && weights->ne[0] == 1 &&
                weights->ne[1] == sum.k && weights->ne[2] == sum.tokens && weights->ne[3] == 1 &&
                ggml_is_contiguous(weights) && ggml_are_same_shape(experts, slots)) {
                sum.experts = experts;
                sum.weights = weights;
                break;
            }
        }
    }
    return sum;
}

// One expert projection: MUL_MAT_ID(stack [K, N, E], input, ids), optionally under ADD_ID(., bias [N, E], ids) that
// alone reads it.
struct ggml_metalium_moe_projection {
    ggml_tensor * matmul   = nullptr;
    ggml_tensor * bias_add = nullptr;
    ggml_tensor * stack    = nullptr;
    ggml_tensor * bias     = nullptr;

    ggml_tensor * out() const { return bias_add != nullptr ? bias_add : matmul; }
};

inline std::optional<ggml_metalium_moe_projection> ggml_metalium_moe_match_projection(
        ggml_tensor * node, const ggml_metalium_moe_readers & uses)
{
    ggml_metalium_moe_projection projection;
    if (node != nullptr && node->op == GGML_OP_ADD_ID) {
        projection.bias_add = node;
        projection.bias = node->src[1];
        node = node->src[0];
        if (!ggml_metalium_moe_read_only_inside(node, 1, uses)) {
            return std::nullopt;
        }
    }
    if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID ||
        (projection.bias_add != nullptr && projection.bias_add->src[2] != node->src[2])) {
        return std::nullopt;
    }
    projection.matmul = node;
    projection.stack = node->src[0];
    return projection;
}

// The routed FFN under a slot sum (llama-graph build_moe_ffn): gate and up as two MUL_MAT_IDs or one fused gate_up
// with two VIEW halves, a split GLU, the down MUL_MAT_ID, all on one ids tensor. The router weights scale either the
// down rows (the slot sum's MUL) or, with no MUL there, the FFN input (weights_before_ffn). A shared expert is a dense
// MUL_MAT added after the root, never inside the site. kill lists the nodes a claim makes inert, internal the ones
// read only inside the site by several readers.
struct ggml_metalium_moe_ffn {
    ggml_metalium_moe_slot_sum sum;
    ggml_metalium_moe_projection gate;   // the fused gate_up projection when fused
    ggml_metalium_moe_projection up;     // empty when fused
    ggml_metalium_moe_projection down;
    ggml_tensor * gate_view = nullptr;   // fused: the two halves the GLU reads
    ggml_tensor * up_view   = nullptr;
    ggml_tensor * activation = nullptr;
    ggml_tensor * ids     = nullptr;     // I32 [k, T]
    ggml_tensor * input   = nullptr;     // x [H, 1, T]
    ggml_tensor * weights = nullptr;     // S [1, k, T]
    ggml_tensor * input_weighting = nullptr;   // MUL(REPEAT(x), S) when weights_before_ffn
    ggml_tensor * input_repeat    = nullptr;
    // A tensor-parallel shadow's collective between the down MUL_MAT_ID (one chip's partial sum [H, k, T]) and the slot
    // sum's MUL, which reads the chip's slice of the sum [H / chips, k, T] (ggml_metalium_moe_collective_source)
    ggml_tensor * collective = nullptr;
    ggml_glu_op glu = GGML_GLU_OP_COUNT;
    float glu_alpha = 0.0f;
    float glu_limit = 0.0f;
    // the SITU chain in place of a GLU (moe-situ.hpp, build_moe_ffn's LLM_FFN_SITU): its betas, its nodes between the
    // fused halves and the down projection's input (the input itself is `activation`)
    bool situ = false;
    float situ_beta = 0.0f;
    float situ_linear_beta = 0.0f;
    std::vector<ggml_tensor *> situ_nodes;
    bool fused             = false;
    bool weights_before_ffn = false;
    bool has_bias          = false;      // any ADD_ID in the site
    bool all_biased        = false;      // an ADD_ID on every projection
    int64_t hidden = 0;
    int64_t ff     = 0;
    int64_t experts = 0;
    int64_t k      = 0;
    int64_t tokens = 0;
    ggml_metalium_store gate_store = ggml_metalium_store::bfloat16;   // the fused gate_up's when fused
    ggml_metalium_store up_store   = ggml_metalium_store::bfloat16;
    ggml_metalium_store down_store = ggml_metalium_store::bfloat16;
    // the type of the GGUF records that hold the stack; empty: a block-float stack
    std::optional<ggml_type> gate_records;   // the fused gate_up's when fused
    std::optional<ggml_type> up_records;
    std::optional<ggml_type> down_records;
    std::vector<ggml_tensor *> kill;
    std::vector<ggml_tensor *> internal;
};

// The partial sum a tensor-parallel collective node reduces when `node` is one that leaves each chip a slice of the sum
// along ne[0] (a reduce_scatter), else nullptr. Empty: no collective is seen.
using ggml_metalium_moe_collective_source = std::function<ggml_tensor *(const ggml_tensor *)>;

// The type of the GGUF records that hold an expert stack, or nullopt for a block-float stack.
using ggml_metalium_moe_records_of = std::function<std::optional<ggml_type>(const ggml_tensor *)>;

inline std::optional<ggml_metalium_moe_ffn> ggml_metalium_moe_match_ffn(
        ggml_tensor * root,
        const ggml_metalium_moe_readers & uses,
        const std::function<ggml_metalium_store(const ggml_tensor *)> & store_of,
        const ggml_metalium_moe_collective_source & collective_source = {},
        const ggml_metalium_moe_records_of & records_of = {})
{
    const std::optional<ggml_metalium_moe_slot_sum> sum = ggml_metalium_moe_match_slot_sum(root, uses);
    if (!sum) {
        return std::nullopt;
    }
    ggml_metalium_moe_ffn ffn;
    ffn.sum = *sum;
    ffn.hidden = sum->hidden;
    ffn.k = sum->k;
    ffn.tokens = sum->tokens;
    const bool weighted = sum->weights != nullptr;
    ggml_tensor * experts = sum->experts;
    if (weighted && collective_source) {
        // the slot sum over the chip's slice of a collective's sum of the down projection's partial sums
        ggml_tensor * partial = collective_source(experts);
        if (partial != nullptr) {
            if (!ggml_metalium_moe_read_only_inside(experts, 1, uses) || !ggml_metalium_moe_read_only_inside(partial, 1, uses) ||
                partial->type != GGML_TYPE_F32 || partial->ne[0] <= sum->hidden || partial->ne[0] % sum->hidden != 0 ||
                partial->ne[1] != sum->k || partial->ne[2] != sum->tokens || partial->ne[3] != 1) {
                return std::nullopt;
            }
            ffn.collective = experts;
            ffn.hidden = partial->ne[0];
            experts = partial;
        }
    }
    const std::optional<ggml_metalium_moe_projection> down = ggml_metalium_moe_match_projection(experts, uses);
    if (!down || (weighted && !ggml_metalium_moe_read_only_inside(experts, 1, uses))) {
        return std::nullopt;
    }
    if (ffn.collective != nullptr && down->bias_add != nullptr) {
        return std::nullopt;   // a down bias goes on one chip's slice after the collective: not inside the claim
    }
    ffn.down = *down;
    ffn.ids = down->matmul->src[2];
    ffn.ff = down->stack->ne[0];
    ffn.experts = down->stack->ne[2];
    if (ffn.ids->type != GGML_TYPE_I32 || ffn.ids->ne[0] != ffn.k || ffn.ids->ne[1] != ffn.tokens ||
        down->stack->ne[1] != ffn.hidden || down->stack->ne[3] != 1 ||
        (down->bias != nullptr && (down->bias->ne[0] != ffn.hidden || down->bias->ne[1] != ffn.experts))) {
        return std::nullopt;
    }

    ggml_tensor * act = down->matmul->src[1];
    if (act == nullptr || !ggml_metalium_moe_read_only_inside(act, 1, uses) ||
        act->ne[0] != ffn.ff || act->ne[1] != ffn.k || act->ne[2] != ffn.tokens) {
        return std::nullopt;
    }
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    if (act->op == GGML_OP_GLU && act->src[1] != nullptr) {
        ffn.glu = ggml_get_glu_op(act);
        ffn.glu_alpha = ggml_get_op_params_f32(act, 2);
        ffn.glu_limit = ggml_get_op_params_f32(act, 3);
        // the split form reads src0 as the gate whatever `swapped` says (ggml-cpu ops.cpp)
        gate = act->src[0];
        up = act->src[1];
        if (!ggml_metalium_moe_read_only_inside(gate, 1, uses) || !ggml_metalium_moe_read_only_inside(up, 1, uses)) {
            return std::nullopt;
        }
    } else if (const std::optional<ggml_metalium_moe_situ_site> situ = ggml_metalium_moe_match_situ(act, uses);
               situ && situ->up_tanh && situ->gate_in == 1.0f / situ->gate_out && situ->up_in == 1.0f / situ->up_out &&
               situ->gate_out > 0.0f && situ->up_out > 0.0f) {
        // the betas as the op takes them: tanh(g / b) b sigmoid(g) tanh(u / lb) lb
        ffn.situ = true;
        ffn.situ_beta = situ->gate_out;
        ffn.situ_linear_beta = situ->up_out;
        ffn.situ_nodes = situ->kill;   // the chain below its root, `act`
        gate = situ->gate;
        up = situ->up;
    } else {
        return std::nullopt;
    }
    ffn.activation = act;
    const auto stack_is = [&](const ggml_tensor * stack, int64_t n) {
        return stack->ne[0] == ffn.hidden && stack->ne[1] == n && stack->ne[2] == ffn.experts && stack->ne[3] == 1;
    };
    const auto bias_is = [&](const ggml_metalium_moe_projection & p, int64_t n) {
        return p.bias == nullptr || (p.bias->ne[0] == n && p.bias->ne[1] == ffn.experts);
    };
    if (gate->op == GGML_OP_VIEW && up->op == GGML_OP_VIEW) {
        ggml_tensor * gate_up = gate->view_src;
        const std::optional<ggml_metalium_moe_projection> fused = ggml_metalium_moe_match_projection(gate_up, uses);
        if (!fused || gate->src[0] != gate_up || up->view_src != gate_up || up->src[0] != gate_up ||
            !ggml_metalium_moe_read_only_inside(gate_up, 2, uses) || gate_up->ne[0] != 2 * ffn.ff ||
            gate->view_offs != 0 || up->view_offs != ffn.ff * gate_up->nb[0] ||
            gate->nb[1] != gate_up->nb[1] || gate->nb[2] != gate_up->nb[2] || up->nb[1] != gate_up->nb[1] ||
            up->nb[2] != gate_up->nb[2] || !stack_is(fused->stack, 2 * ffn.ff) || !bias_is(*fused, 2 * ffn.ff)) {
            return std::nullopt;
        }
        ffn.fused = true;
        ffn.gate = *fused;
        ffn.gate_view = gate;
        ffn.up_view = up;
    } else {
        const std::optional<ggml_metalium_moe_projection> g = ggml_metalium_moe_match_projection(gate, uses);
        const std::optional<ggml_metalium_moe_projection> u = ggml_metalium_moe_match_projection(up, uses);
        if (!g || !u || g->matmul->src[1] != u->matmul->src[1] || u->matmul->src[2] != ffn.ids ||
            !stack_is(g->stack, ffn.ff) || !stack_is(u->stack, ffn.ff) || !bias_is(*g, ffn.ff) || !bias_is(*u, ffn.ff)) {
            return std::nullopt;
        }
        ffn.gate = *g;
        ffn.up = *u;
    }
    if (ffn.gate.matmul->src[2] != ffn.ids) {
        return std::nullopt;
    }

    ggml_tensor * x = ffn.gate.matmul->src[1];
    if (weighted) {
        if (x == nullptr || x->ne[0] != ffn.hidden || x->ne[1] != 1 || x->ne[2] != ffn.tokens || x->ne[3] != 1) {
            return std::nullopt;
        }
        ffn.input = x;
        ffn.weights = sum->weights;
    } else {
        // MUL(REPEAT(x [H, 1, T]) [H, k, T], S [1, k, T]): the router weights scale every slot's copy of the input
        ggml_tensor * repeat = x != nullptr && x->op == GGML_OP_MUL ? x->src[0] : nullptr;
        ggml_tensor * weights = x != nullptr && x->op == GGML_OP_MUL ? x->src[1] : nullptr;
        if (repeat == nullptr || repeat->op != GGML_OP_REPEAT || weights == nullptr || weights->type != GGML_TYPE_F32 ||
            weights->ne[0] != 1 || weights->ne[1] != ffn.k || weights->ne[2] != ffn.tokens || !ggml_is_contiguous(weights) ||
            x->ne[0] != ffn.hidden || x->ne[1] != ffn.k || x->ne[2] != ffn.tokens ||
            !ggml_metalium_moe_read_only_inside(x, ffn.fused ? 1 : 2, uses) ||
            !ggml_metalium_moe_read_only_inside(repeat, 1, uses) || repeat->src[0] == nullptr ||
            repeat->src[0]->ne[0] != ffn.hidden || repeat->src[0]->ne[1] != 1 || repeat->src[0]->ne[2] != ffn.tokens) {
            return std::nullopt;
        }
        ffn.weights_before_ffn = true;
        ffn.input = repeat->src[0];
        ffn.weights = weights;
        ffn.input_weighting = x;
        ffn.input_repeat = repeat;
    }

    const ggml_metalium_moe_projection * projections[] = { &ffn.gate, &ffn.up, &ffn.down };
    ffn.all_biased = true;
    for (const ggml_metalium_moe_projection * p : projections) {
        if (p->matmul == nullptr) {
            continue;
        }
        ffn.has_bias = ffn.has_bias || p->bias_add != nullptr;
        ffn.all_biased = ffn.all_biased && p->bias_add != nullptr;
    }
    ffn.gate_store = store_of(ffn.gate.stack);
    ffn.up_store = ffn.fused ? ffn.gate_store : store_of(ffn.up.stack);
    ffn.down_store = store_of(ffn.down.stack);
    if (records_of) {
        ffn.gate_records = records_of(ffn.gate.stack);
        ffn.up_records = ffn.fused ? ffn.gate_records : records_of(ffn.up.stack);
        ffn.down_records = records_of(ffn.down.stack);
    }

    ffn.kill.insert(ffn.kill.end(), sum->views.begin(), sum->views.end());
    ffn.kill.insert(ffn.kill.end(), sum->adds.begin(), sum->adds.end());
    ffn.internal.push_back(sum->slots);
    const auto kill_projection = [&](const ggml_metalium_moe_projection & p, bool out) {
        if (out) {
            ffn.kill.push_back(p.out());
        }
        if (p.bias_add != nullptr) {
            ffn.kill.push_back(p.matmul);
        }
    };
    kill_projection(ffn.down, weighted);
    if (ffn.collective != nullptr) {
        ffn.kill.push_back(ffn.collective);
    }
    ffn.kill.push_back(act);
    ffn.kill.insert(ffn.kill.end(), ffn.situ_nodes.begin(), ffn.situ_nodes.end());
    if (ffn.fused && ffn.situ) {
        // SITU reads the gate half twice (its tanh and its sigmoid, both inside the site)
        ffn.internal.push_back(ffn.gate_view);
        ffn.kill.push_back(ffn.up_view);
        ffn.internal.push_back(ffn.gate.out());
        kill_projection(ffn.gate, false);
    } else if (ffn.fused) {
        ffn.kill.push_back(ffn.gate_view);
        ffn.kill.push_back(ffn.up_view);
        ffn.internal.push_back(ffn.gate.out());
        kill_projection(ffn.gate, false);
    } else {
        kill_projection(ffn.gate, true);
        kill_projection(ffn.up, true);
    }
    if (ffn.weights_before_ffn) {
        ffn.kill.push_back(ffn.input_repeat);
        ffn.internal.push_back(ffn.input_weighting);
    }
    return ffn;
}

// The moe_combine path (GGML_METALIUM_MOE_COMBINE): why a weighted slot sum keeps its MUL and its ADD chain under
// `switch_setting` on this device, or nullptr where it runs as one FP32 weighted sum.
inline const char * ggml_metalium_moe_combine_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::moe_combine, admission,
        "the MoE weighted slot sum is switched off (GGML_METALIUM_MOE_COMBINE=0)", &reason) ? nullptr : reason;
}

// The moe_combine_rows site: a weighted slot sum (ggml_metalium_moe_slot_sum) of several tokens whose rows D [H, k, T]
// are a MUL_MAT_ID read there alone, or MUL(that MUL_MAT_ID, P) with P an F32 [1, k, T] per-slot factor. The claim asks
// the MUL_MAT_ID for its rows in pair order (`matmul`), makes the factor's MUL inert (`scale_mul`) and folds P into the
// weights: out[t] = sum_q S[q, t] P[q, t] D[:, q, t].
struct ggml_metalium_moe_combine_rows {
    ggml_tensor * matmul    = nullptr;
    ggml_tensor * scale_mul = nullptr;   // MUL(matmul, scale), or null
    ggml_tensor * scale     = nullptr;   // P, or null
    ggml_tensor * bias_add  = nullptr;   // ADD_ID(matmul, bias) the sum reads (moe_groups_bias), or null
};

// `see_bias`: D may be ADD_ID(MUL_MAT_ID, bias) (moe-groups-bias.hpp); the MUL_MAT_ID then hands its rows with the bias
// added and the ADD_ID hands them on.
inline std::optional<ggml_metalium_moe_combine_rows> ggml_metalium_moe_match_combine_rows(
        const ggml_metalium_moe_slot_sum & sum, const ggml_metalium_moe_readers & uses, bool see_bias = false)
{
    if (sum.weights == nullptr || sum.tokens <= 1 || sum.experts == nullptr) {
        return std::nullopt;
    }
    ggml_metalium_moe_combine_rows site;
    ggml_tensor * rows = sum.experts;
    if (see_bias && rows->op == GGML_OP_ADD_ID) {
        const std::optional<ggml_metalium_moe_bias_projection> biased = ggml_metalium_moe_match_bias_projection(rows, uses);
        if (!biased || !ggml_metalium_moe_read_only_inside(rows, 1, uses)) {
            return std::nullopt;
        }
        site.bias_add = rows;
        rows = biased->matmul;
    }
    const auto slot_factor = [&](const ggml_tensor * p) {
        return p != nullptr && p->type == GGML_TYPE_F32 && p->ne[0] == 1 && p->ne[1] == sum.k && p->ne[2] == sum.tokens &&
               p->ne[3] == 1 && ggml_is_contiguous(p);
    };
    if (rows->op == GGML_OP_MUL) {
        for (int s : { 1, 0 }) {
            ggml_tensor * matmul = rows->src[1 - s];
            if (matmul != nullptr && matmul->op == GGML_OP_MUL_MAT_ID && slot_factor(rows->src[s]) &&
                ggml_are_same_shape(matmul, rows) && ggml_metalium_moe_read_only_inside(rows, 1, uses)) {
                site.scale_mul = rows;
                site.scale = rows->src[s];
                rows = matmul;
                break;
            }
        }
        if (site.scale_mul == nullptr) {
            return std::nullopt;
        }
    }
    const ggml_tensor * ids = rows->op == GGML_OP_MUL_MAT_ID ? rows->src[2] : nullptr;
    if (ids == nullptr || !ggml_metalium_moe_read_only_inside(rows, 1, uses) || rows->type != GGML_TYPE_F32 ||
        rows->ne[0] != sum.hidden || rows->ne[1] != sum.k || rows->ne[2] != sum.tokens || rows->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != sum.k || ids->ne[1] != sum.tokens) {
        return std::nullopt;
    }
    site.matmul = rows;
    return site;
}

// The moe_combine_rows path (GGML_METALIUM_MOE_COMBINE_ROWS): why a matched site keeps the plain weighted sum under
// `switch_setting`, or nullptr where its MUL_MAT_ID may hand it the rows in pair order. Reads without marking.
inline const char * ggml_metalium_moe_combine_rows_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return "the weighted slot sum over the rows in pair order is switched off (GGML_METALIUM_MOE_COMBINE_ROWS=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::moe_combine_rows, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::moe_combine_rows);
}

// The moe_slot_combine site (GGML_METALIUM_MOE_SLOT_COMBINE): a weighted slot sum (ggml_metalium_moe_slot_sum) of one
// token whose rows D [H, k, 1] (H a multiple of 32, k <= 32) are a MUL_MAT_ID read there alone, or MUL(that MUL_MAT_ID, P)
// with P = GET_ROWS(table [1, E], ids [k]) the per-expert factor (build_lora_mm_id's scale) read by that MUL alone. The
// root runs one program (moe_slot_combine.hpp): out = sum_q S[q] table[ids[q]] D[:, q]; the MUL and the GET_ROWS are inert.
struct ggml_metalium_moe_slot_combine {
    ggml_tensor * matmul    = nullptr;
    ggml_tensor * scale_mul = nullptr;   // MUL(matmul, factor), or null
    ggml_tensor * factor    = nullptr;   // the GET_ROWS, or null
};

inline std::optional<ggml_metalium_moe_slot_combine> ggml_metalium_moe_match_slot_combine(
        const ggml_metalium_moe_slot_sum & sum, const ggml_metalium_moe_readers & uses)
{
    if (sum.weights == nullptr || sum.tokens != 1 || sum.k < 1 || sum.k > 32 || sum.hidden % 32 != 0 || sum.experts == nullptr) {
        return std::nullopt;
    }
    ggml_metalium_moe_slot_combine site;
    ggml_tensor * rows = sum.experts;
    if (rows->op == GGML_OP_MUL) {
        for (int s : { 1, 0 }) {
            ggml_tensor * matmul = rows->src[1 - s];
            ggml_tensor * p = rows->src[s];
            if (matmul == nullptr || matmul->op != GGML_OP_MUL_MAT_ID || p == nullptr || p->op != GGML_OP_GET_ROWS ||
                p->type != GGML_TYPE_F32 || p->ne[0] != 1 || p->ne[1] != sum.k || p->ne[2] != 1 || p->ne[3] != 1 ||
                !ggml_are_same_shape(matmul, rows) || !ggml_metalium_moe_read_only_inside(rows, 1, uses) ||
                !ggml_metalium_moe_read_only_inside(p, 1, uses)) {
                continue;
            }
            const ggml_tensor * table = p->src[0];
            const ggml_tensor * ids = p->src[1];
            if (table == nullptr || ids == nullptr || table->ne[0] != 1 || table->ne[2] != 1 || table->ne[3] != 1 ||
                (table->type != GGML_TYPE_F32 && table->type != GGML_TYPE_BF16) || ids->type != GGML_TYPE_I32 ||
                ids->ne[0] != sum.k || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
                continue;
            }
            site.scale_mul = rows;
            site.factor = p;
            rows = matmul;
            break;
        }
        if (site.scale_mul == nullptr) {
            return std::nullopt;
        }
    }
    if (rows->op != GGML_OP_MUL_MAT_ID || rows->type != GGML_TYPE_F32 || !ggml_metalium_moe_read_only_inside(rows, 1, uses) ||
        rows->ne[0] != sum.hidden || rows->ne[1] != sum.k || rows->ne[2] != 1 || rows->ne[3] != 1) {
        return std::nullopt;
    }
    site.matmul = rows;
    return site;
}

// The moe_glu_groups site: a split GLU (two sources, not swapped) over the gate and up products of a multi-token MoE
// layer, each source an F32 MUL_MAT_ID [N, k, T] or a tile-multiple column range of one (the halves of a fused
// gate_up), same ids and expert count, read by nothing but the GLU; the GLU [n, k, T] is read only by the down
// MUL_MAT_ID of those ids. `reader_of` gives a tensor's one reader in the split, or null.
using ggml_metalium_moe_reader_of = std::function<ggml_tensor *(const ggml_tensor *)>;

struct ggml_metalium_moe_glu_groups {
    ggml_tensor * glu       = nullptr;
    ggml_tensor * gate      = nullptr;   // the MUL_MAT_ID of src[0]
    ggml_tensor * up        = nullptr;   // the MUL_MAT_ID of src[1] (gate itself for a fused gate_up)
    ggml_tensor * gate_view = nullptr;   // src[0] where it is a column range of gate's rows, else null
    ggml_tensor * up_view   = nullptr;
    int64_t gate_column     = 0;         // the first column of each side in its MUL_MAT_ID's rows
    int64_t up_column       = 0;
    ggml_tensor * down      = nullptr;
    ggml_tensor * gate_bias = nullptr;   // src[0] where it is ADD_ID(gate, bias) (moe_groups_bias), else null
    ggml_tensor * up_bias   = nullptr;
};

// `see_bias`: a source may be ADD_ID(MUL_MAT_ID, bias) of separate gate and up projections (moe-groups-bias.hpp).
inline std::optional<ggml_metalium_moe_glu_groups> ggml_metalium_moe_match_glu_groups(
        ggml_tensor * glu, const ggml_metalium_moe_readers & uses, const ggml_metalium_moe_reader_of & reader_of,
        bool see_bias = false)
{
    constexpr int64_t side = 32;
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->type != GGML_TYPE_F32 || glu->ne[2] <= 1 || glu->ne[3] != 1 ||
        glu->ne[0] % side != 0 || !ggml_metalium_moe_read_only_inside(glu, 1, uses)) {
        return std::nullopt;
    }
    ggml_metalium_moe_glu_groups site;
    site.glu = glu;
    // one source: its MUL_MAT_ID, the view over it (or null) and the view's first column
    const auto source = [&](ggml_tensor * t, ggml_tensor *& matmul, ggml_tensor *& view, int64_t & column, ggml_tensor *& bias_add) {
        bias_add = nullptr;
        if (see_bias && t->op == GGML_OP_ADD_ID) {
            const std::optional<ggml_metalium_moe_bias_projection> biased = ggml_metalium_moe_match_bias_projection(t, uses);
            if (!biased || !ggml_metalium_moe_read_only_inside(t, 1, uses)) {
                return false;
            }
            matmul = biased->matmul;
            view = nullptr;
            column = 0;
            bias_add = t;
            return true;
        }
        if (t->op == GGML_OP_VIEW) {
            ggml_tensor * parent = t->view_src;
            if (parent == nullptr || parent != t->src[0] || parent->op != GGML_OP_MUL_MAT_ID || parent->type != GGML_TYPE_F32 ||
                t->nb[0] != parent->nb[0] || t->nb[1] != parent->nb[1] || t->nb[2] != parent->nb[2] ||
                t->ne[1] != parent->ne[1] || t->ne[2] != parent->ne[2] || t->ne[3] != 1 || parent->ne[3] != 1 ||
                t->view_offs % t->nb[0] != 0 || !ggml_metalium_moe_read_only_inside(t, 1, uses)) {
                return false;
            }
            column = static_cast<int64_t>(t->view_offs / t->nb[0]);
            if (column % side != 0 || t->ne[0] % side != 0 || column + t->ne[0] > parent->ne[0]) {
                return false;
            }
            view = t;
            matmul = parent;
            return true;
        }
        if (t->op != GGML_OP_MUL_MAT_ID || t->type != GGML_TYPE_F32 || t->ne[3] != 1) {
            return false;
        }
        matmul = t;
        view = nullptr;
        column = 0;
        return true;
    };
    if (!source(glu->src[0], site.gate, site.gate_view, site.gate_column, site.gate_bias) ||
        !source(glu->src[1], site.up, site.up_view, site.up_column, site.up_bias) ||
        glu->src[0]->ne[0] != glu->ne[0] || glu->src[1]->ne[0] != glu->ne[0] ||
        (site.gate_view == nullptr && site.gate->ne[0] != glu->ne[0]) || (site.up_view == nullptr && site.up->ne[0] != glu->ne[0])) {
        return std::nullopt;
    }
    const ggml_tensor * ids = site.gate->src[2];
    if (ids == nullptr || ids->type != GGML_TYPE_I32 || site.up->src[2] != ids || site.gate->src[0]->ne[2] != site.up->src[0]->ne[2] ||
        ids->ne[0] != glu->ne[1] || ids->ne[1] != glu->ne[2]) {
        return std::nullopt;
    }
    // the products are read inside the site alone: a fused gate_up by its two views, separate ones by the GLU
    if (site.gate == site.up ? !(site.gate_view != nullptr && site.up_view != nullptr && ggml_metalium_moe_read_only_inside(site.gate, 2, uses))
                             : !(ggml_metalium_moe_read_only_inside(site.gate, 1, uses) && ggml_metalium_moe_read_only_inside(site.up, 1, uses))) {
        return std::nullopt;
    }
    ggml_tensor * down = reader_of(glu);
    if (down == nullptr || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || down->src[2] != ids || down->src[0] == nullptr ||
        down->src[0]->ne[0] != glu->ne[0] || down->src[0]->ne[2] != site.gate->src[0]->ne[2]) {
        return std::nullopt;
    }
    site.down = down;
    return site;
}

// The moe_glu_groups path (GGML_METALIUM_MOE_GLU_GROUPS): why a matched GLU site keeps the per-op GLU under
// `switch_setting`, or nullptr where it may run on the groups' tiles. Reads without marking.
inline const char * ggml_metalium_moe_glu_groups_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return "the MoE GLU on the expert groups' tiles is switched off (GGML_METALIUM_MOE_GLU_GROUPS=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::moe_glu_groups, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::moe_glu_groups);
}

// The moe_glu_groups plan of a GLU node (MoeGluGroupsLowering::matchFusion): its site where one matches and the switch
// takes it; else nullopt, with *reason the switch's refusal for a matched site.
inline std::optional<ggml_metalium_moe_glu_groups> ggml_metalium_moe_glu_groups_plan(
        ggml_tensor * glu, const ggml_metalium_moe_readers & uses, const ggml_metalium_moe_reader_of & reader_of,
        ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission, const char ** reason,
        bool see_bias = false)
{
    *reason = nullptr;
    std::optional<ggml_metalium_moe_glu_groups> site = ggml_metalium_moe_match_glu_groups(glu, uses, reader_of, see_bias);
    if (!site) {
        return std::nullopt;
    }
    *reason = ggml_metalium_moe_glu_groups_refusal(switch_setting, admission);
    if (*reason != nullptr) {
        return std::nullopt;
    }
    return site;
}

// The moe_slab_decode site: a split GLU (not swapped) of one token over its k >= 2 slots, each source a projection
// (ggml_metalium_moe_match_projection) or a tile-aligned column range of a fused gate_up, on the same ids and input
// row; read only by the down MUL_MAT_ID of those ids. Products are handed over as the sparse matmul writes them,
// [1, k, 1, N] (one tile row a slot), so nothing is reshaped to [k, N] and back. For T > 1 tokens (up to
// ggml_metalium_moe_slab_tokens_max) the same with split projections and no bias: [1, T k, 1, N].
constexpr int64_t ggml_metalium_moe_slab_tokens_max = 8;

struct ggml_metalium_moe_slab_decode {
    ggml_tensor * glu = nullptr;
    ggml_metalium_moe_projection gate;   // the fused gate_up projection when fused
    ggml_metalium_moe_projection up;     // empty when fused
    ggml_tensor * gate_view = nullptr;   // fused: the two halves the GLU reads
    ggml_tensor * up_view   = nullptr;
    int64_t gate_column     = 0;
    int64_t up_column       = 0;
    ggml_tensor * down      = nullptr;
    std::vector<ggml_tensor *> slabs;    // the MUL_MAT_IDs and ADD_IDs that hand their products in slab form
};

inline std::optional<ggml_metalium_moe_slab_decode> ggml_metalium_moe_match_slab_decode(
        ggml_tensor * glu, const ggml_metalium_moe_readers & uses, const ggml_metalium_moe_reader_of & reader_of)
{
    constexpr int64_t side = 32;
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->type != GGML_TYPE_F32 || glu->ne[1] < 2 || glu->ne[2] < 1 ||
        glu->ne[2] > ggml_metalium_moe_slab_tokens_max || glu->ne[3] != 1 || glu->ne[0] % side != 0 ||
        !ggml_metalium_moe_read_only_inside(glu, 1, uses)) {
        return std::nullopt;
    }
    ggml_metalium_moe_slab_decode site;
    site.glu = glu;
    const auto plain = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] % side == 0 && t->ne[1] == glu->ne[1] && t->ne[2] == glu->ne[2] && t->ne[3] == 1;
    };
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up = glu->src[1];
    if (gate->op == GGML_OP_VIEW && up->op == GGML_OP_VIEW) {
        ggml_tensor * parent = gate->view_src;
        const std::optional<ggml_metalium_moe_projection> fused = ggml_metalium_moe_match_projection(parent, uses);
        const auto half = [&](const ggml_tensor * view, int64_t & column) {
            if (view->view_src != parent || view->src[0] != parent || view->nb[0] != parent->nb[0] || view->nb[1] != parent->nb[1] ||
                view->ne[0] != glu->ne[0] || view->ne[1] != parent->ne[1] || view->ne[2] != 1 || view->ne[3] != 1 ||
                view->view_offs % view->nb[0] != 0 || !ggml_metalium_moe_read_only_inside(view, 1, uses)) {
                return false;
            }
            column = static_cast<int64_t>(view->view_offs / view->nb[0]);
            return column % side == 0 && column + view->ne[0] <= parent->ne[0];
        };
        if (!fused || !plain(parent) || !half(gate, site.gate_column) || !half(up, site.up_column) ||
            !ggml_metalium_moe_read_only_inside(parent, 2, uses)) {
            return std::nullopt;
        }
        site.gate = *fused;
        site.gate_view = gate;
        site.up_view = up;
    } else {
        const std::optional<ggml_metalium_moe_projection> g = ggml_metalium_moe_match_projection(gate, uses);
        const std::optional<ggml_metalium_moe_projection> u = ggml_metalium_moe_match_projection(up, uses);
        if (!g || !u || g->matmul == u->matmul || !plain(gate) || !plain(up) || gate->ne[0] != glu->ne[0] || up->ne[0] != glu->ne[0] ||
            !ggml_metalium_moe_read_only_inside(gate, 1, uses) || !ggml_metalium_moe_read_only_inside(up, 1, uses) ||
            g->matmul->src[1] != u->matmul->src[1] || g->matmul->src[2] != u->matmul->src[2]) {
            return std::nullopt;
        }
        site.gate = *g;
        site.up = *u;
    }
    const ggml_tensor * ids = site.gate.matmul->src[2];
    const ggml_tensor * x = site.gate.matmul->src[1];
    if (ids == nullptr || ids->type != GGML_TYPE_I32 || ids->ne[0] != glu->ne[1] || ids->ne[1] != glu->ne[2] || x == nullptr ||
        x->ne[1] != 1 || x->ne[2] != glu->ne[2] || x->ne[3] != 1) {
        return std::nullopt;
    }
    ggml_tensor * down = reader_of(glu);
    if (down == nullptr || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || down->src[2] != ids || down->src[0] == nullptr ||
        down->src[0]->ne[0] != glu->ne[0] || down->src[0]->ne[2] != site.gate.stack->ne[2]) {
        return std::nullopt;
    }
    if (glu->ne[2] > 1 && (site.gate_view != nullptr || site.gate.bias_add != nullptr || site.up.bias_add != nullptr)) {
        return std::nullopt;
    }
    site.down = down;
    for (const ggml_metalium_moe_projection * p : { &site.gate, &site.up }) {
        for (ggml_tensor * n : { p->matmul, p->bias_add }) {
            if (n != nullptr) {
                site.slabs.push_back(n);
            }
        }
    }
    return site;
}

// The moe_slab_decode path (GGML_METALIUM_MOE_SLAB_DECODE): why a matched one-token GLU site keeps the per-op products
// under `switch_setting`, or nullptr where they stay in slab form. Reads without marking.
inline const char * ggml_metalium_moe_slab_decode_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return "the one-token MoE GLU on the sparse matmul's slabs is switched off (GGML_METALIUM_MOE_SLAB_DECODE=0)";
    }
    return ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::moe_slab_decode, admission)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::moe_slab_decode);
}

// The moe_slab_decode plan of a GLU node (MoeSlabDecodeLowering::matchFusion): its site where one matches and the
// switch takes it; else nullopt, with *reason the switch's refusal for a matched site.
inline std::optional<ggml_metalium_moe_slab_decode> ggml_metalium_moe_slab_decode_plan(
        ggml_tensor * glu, const ggml_metalium_moe_readers & uses, const ggml_metalium_moe_reader_of & reader_of,
        ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission, const char ** reason)
{
    *reason = nullptr;
    std::optional<ggml_metalium_moe_slab_decode> site = ggml_metalium_moe_match_slab_decode(glu, uses, reader_of);
    if (!site) {
        return std::nullopt;
    }
    *reason = ggml_metalium_moe_slab_decode_refusal(switch_setting, admission);
    if (*reason != nullptr) {
        return std::nullopt;
    }
    return site;
}

// --- moe_compute ---------------------------------------------------------------------------------------------------

// The op's activations (moe_compute hostdevcommon/config.hpp MoEActivationFunction): silu(g) * u, the clamped
// (clamp(u, -7, 7) + 1) * min(g, 7) * sigmoid(1.702 * min(g, 7)), gelu_tanh(g) * u.
enum class ggml_metalium_moe_compute_activation : uint8_t {
    silu,
    swiglu,
    gelu,
    situ,
};

// The op's SITU activation (MoEActivationFunction::SITU with situ_beta and situ_linear_beta): CMakeLists.txt probes the
// pinned tt-metal for it (GGML_METALIUM_HAVE_MOE_COMPUTE_SITU). A SITU site is claimed only with it, and only under
// GGML_METALIUM_MOE_COMPUTE_SITU=1 until the path is calibrated.
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_SITU
constexpr bool GGML_METALIUM_MOE_COMPUTE_SITU_LOWERED = true;
#else
constexpr bool GGML_METALIUM_MOE_COMPUTE_SITU_LOWERED = false;
#endif

inline bool ggml_metalium_moe_compute_situ_switch()
{
    static const bool on = [] {
        const char * value = std::getenv("GGML_METALIUM_MOE_COMPUTE_SITU");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return on;
}

// The op's activation that computes the site's GLU, or nullopt: the same function only.
inline std::optional<ggml_metalium_moe_compute_activation> ggml_metalium_moe_compute_activation_of(const ggml_metalium_moe_ffn & site)
{
    if (site.situ) {
        return ggml_metalium_moe_compute_activation::situ;
    }
    switch (site.glu) {
        case GGML_GLU_OP_SWIGLU:     return ggml_metalium_moe_compute_activation::silu;
        case GGML_GLU_OP_GEGLU:      return ggml_metalium_moe_compute_activation::gelu;
        case GGML_GLU_OP_SWIGLU_OAI:
            if (site.glu_alpha == 1.702f && site.glu_limit == 7.0f) {
                return ggml_metalium_moe_compute_activation::swiglu;
            }
            return std::nullopt;
        default:                     return std::nullopt;
    }
}

// The op's matmul ring: one core per DRAM bank, 12 on Wormhole, the live banks (7 or 8) on Blackhole, where the full
// die's 8 is the stricter bound of the shape rule below.
inline uint32_t ggml_metalium_moe_compute_ring(std::string_view architecture)
{
    return architecture == "wormhole_b0" ? 12 : 8;
}

// moe_compute's GGUF weight formats (w2_gguf_dtype, w0_w1_gguf_dtype): CMakeLists.txt probes the pinned tt-metal for them
// (GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES).
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES
constexpr bool GGML_METALIUM_MOE_COMPUTE_GGUF_LOWERED = true;
#else
constexpr bool GGML_METALIUM_MOE_COMPUTE_GGUF_LOWERED = false;
#endif

// Whether an experts file brought BFLOAT8_B stacks and this build's moe_compute reads such tiles
// (GGML_METALIUM_HAVE_MOE_COMPUTE_BFP8): set when the file is opened, before any graph. A model whose types are held as
// BFLOAT8_B without a file keeps its path.
inline std::atomic<bool> ggml_metalium_moe_tiles8{false};

// Why the op does not read a matched FFN's expert stacks as they are held, or nullptr: BFLOAT4_B tiles, with `tiles8` on a
// SITU site without expert biases BFLOAT8_B tiles in all of them, and on a SITU
// site of a build that takes them (`gguf_lowered`) Q4_K or Q5_0 records, of the gate and up only together with the down's
// (the op's own rule). Records anywhere else are judged by their block-float rule, and the device refusal finds them.
inline const char * ggml_metalium_moe_compute_store_refusal(const ggml_metalium_moe_ffn & site, bool gguf_lowered,
                                                            bool tiles8 = ggml_metalium_moe_tiles8)
{
    if (site.situ && gguf_lowered && (site.gate_records || site.up_records || site.down_records)) {
        const auto taken = [](const std::optional<ggml_type> & records, ggml_metalium_store store) {
            return records ? *records == GGML_TYPE_Q4_K || *records == GGML_TYPE_Q5_0 : store == ggml_metalium_store::bfloat4_b;
        };
        if (!taken(site.gate_records, site.gate_store) || !taken(site.up_records, site.up_store) ||
            !taken(site.down_records, site.down_store)) {
            return "an expert weight is neither stored BFLOAT4_B nor held as Q4_K or Q5_0 GGUF records";
        }
        if (site.gate_records != site.up_records) {
            return "the gate and up stacks are not held in one form";
        }
        if (site.gate_records && !site.down_records) {
            return "gate/up as GGUF records needs the down stack as GGUF records";
        }
        return nullptr;
    }
    if (tiles8 && site.situ && !site.has_bias && site.gate_store == ggml_metalium_store::bfloat8_b &&
        site.up_store == ggml_metalium_store::bfloat8_b && site.down_store == ggml_metalium_store::bfloat8_b) {
        return nullptr;
    }
    if (site.gate_store != ggml_metalium_store::bfloat4_b || site.up_store != ggml_metalium_store::bfloat4_b ||
        site.down_store != ggml_metalium_store::bfloat4_b) {
        return "an expert weight is not stored BFLOAT4_B: moe_compute reads BFLOAT4_B weights only";
    }
    return nullptr;
}

// Why a matched FFN is not one moe_compute call, or nullptr: the op reads the stacks as held (above; nothing validates
// the stack's dtype), weights its rows after the experts, takes the expert biases of all three projections or none, and
// needs H and ff as tile multiples, ff / 32 at least one tile per ring core, k within its routing and E within its
// UINT16 ids.
inline const char * ggml_metalium_moe_compute_claim_refusal(const ggml_metalium_moe_ffn & site, uint32_t ring_cores)
{
    if (const char * store = ggml_metalium_moe_compute_store_refusal(site, GGML_METALIUM_MOE_COMPUTE_GGUF_LOWERED)) {
        return store;
    }
    if (site.weights_before_ffn) {
        return "the router weights scale the FFN input: moe_compute weights nothing inside the op";
    }
    if (!ggml_metalium_moe_compute_activation_of(site)) {
        return "the GLU is not one of the op's activations (SWIGLU, GEGLU, SWIGLU_OAI at alpha 1.702 and limit 7)";
    }
    if (site.situ && !GGML_METALIUM_MOE_COMPUTE_SITU_LOWERED) {
        return "the SITU activation: this build's tt-metal moe_compute has no MoEActivationFunction::SITU";
    }
    if (site.situ && !ggml_metalium_moe_compute_situ_switch()) {
        return "the SITU activation is off until calibrated (GGML_METALIUM_MOE_COMPUTE_SITU=1 takes it)";
    }
    if (site.has_bias && !site.all_biased) {
        return "moe_compute takes the expert biases of all three projections or none";
    }
    if (site.hidden % 32 != 0 || site.ff % 32 != 0) {
        return "H and ff are not tile multiples";
    }
    // over a tensor-parallel split of `chips` (the chip's slice of the slot sum is H / chips wide): a chip's share of ff
    // narrower than the ring runs whole experts a chip instead, E / chips of them, over the whole ff
    const int64_t chips = site.collective != nullptr && site.sum.hidden > 0 ? site.hidden / site.sum.hidden : 1;
    if (site.ff / 32 < ring_cores && (chips == 1 || site.experts % chips != 0 || site.ff * chips / 32 < ring_cores)) {
        return "ff has fewer tiles than the op's matmul ring has cores";
    }
    if (site.k > 32 || site.k > site.experts) {
        return "k is past 32 or past E";
    }
    if (site.experts > 65535) {
        return "E is past the op's UINT16 expert ids";
    }
    if (site.input->type != GGML_TYPE_F32) {
        return "the FFN input is not F32";
    }
    return nullptr;
}

// The moe_compute lowering (moe_compute.cpp) needs the op's one-chip local output and its FP32 destination option
// (CMakeLists.txt probes both: GGML_METALIUM_HAVE_MOE_COMPUTE_LOCAL_OUTPUT). A claim without the lowering would leave its
// inert nodes uncomputed, so a build without them never claims.
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_LOCAL_OUTPUT
constexpr bool GGML_METALIUM_MOE_COMPUTE_LOWERED = true;
#else
constexpr bool GGML_METALIUM_MOE_COMPUTE_LOWERED = false;
#endif
constexpr const char * GGML_METALIUM_MOE_COMPUTE_BUILD_REFUSAL =
    "moe_compute keeps the per-op path: this build's tt-metal moe_compute has no one-chip local output (SingleCluster) "
    "and no FP32 destination option";

// The op holds a projection's expert biases as a BFLOAT4_B tile row of its packed weights (one shared exponent per 16
// values), which moved a biased model's logits well past the KL bound in measurement; such a site keeps the per-op path
// unless GGML_METALIUM_MOE_COMPUTE_BIASED is set.
constexpr const char * GGML_METALIUM_MOE_COMPUTE_BIAS_REFUSAL =
    "moe_compute holds the expert biases as BFLOAT4_B tiles, too coarse for them (GGML_METALIUM_MOE_COMPUTE_BIASED=1 takes them)";

// The moe_compute path (GGML_METALIUM_MOE_COMPUTE): why a matched FFN stays per-op under `switch_setting`, or nullptr:
// the switch at 0, then the build, then the claim, then the device's verdict under the unset switch.
inline const char * ggml_metalium_moe_compute_refusal(
        const ggml_metalium_moe_ffn & site,
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        bool build_lowers_moe_compute)
{
    static constexpr const char * off = "moe_compute is switched off (GGML_METALIUM_MOE_COMPUTE=0)";
    if (switch_setting == ggml_metalium_arch_switch::off) {
        return off;
    }
    if (!build_lowers_moe_compute) {
        return GGML_METALIUM_MOE_COMPUTE_BUILD_REFUSAL;
    }
    if (const char * claim = ggml_metalium_moe_compute_claim_refusal(site, ggml_metalium_moe_compute_ring(admission.architecture))) {
        return claim;
    }
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::moe_compute, admission, off, &reason)
        ? nullptr : reason;
}

// moe_combine_rows against moe_compute: a slot sum whose FFN moe_compute claims gets its [H, k, T] rows from
// moe_compute's root, so no MUL_MAT_ID hands them in pair order and the rows request would block the whole sum.
// Returns the reason the refinement is declined for that sum, or nullptr where moe_compute takes no part of it.
inline const char * ggml_metalium_moe_combine_rows_compute_refusal(
        ggml_tensor * root, const ggml_metalium_moe_readers & uses,
        const std::function<ggml_metalium_store(const ggml_tensor *)> & store_of, ggml_metalium_arch_switch compute_switch,
        const ggml_metalium_admission & admission, bool build_lowers_moe_compute,
        const std::function<const char *(const ggml_metalium_moe_ffn &)> & device_refusal = {},
        const ggml_metalium_moe_records_of & records_of = {})
{
    const std::optional<ggml_metalium_moe_ffn> site = ggml_metalium_moe_match_ffn(root, uses, store_of, {}, records_of);
    return site && ggml_metalium_moe_compute_refusal(*site, compute_switch, admission, build_lowers_moe_compute) == nullptr &&
                   (!device_refusal || device_refusal(*site) == nullptr)
        ? "its rows come from a moe_compute site, whose root makes them" : nullptr;
}

// The repack of one claimed layer: the per-op BFLOAT4_B stacks moved tile for tile on the layer's first eager pass
// into the op's packed weights (W0/W1 interleaved from gate and up, W2 from down), which pad K to whole blocks. Layout
// follows moe_ring_common.h (must match moe_ring::w0_w1_bank_blocks_per_expert and w2_core_blocks_per_expert);
// reserve_bytes is the DRAM the load-time budget charges a layer beyond its stacks.
struct ggml_metalium_moe_compute_pack {
    uint64_t w0_w1_tiles = 0;
    uint64_t w2_tiles    = 0;
    uint64_t stack_tiles = 0;

    uint64_t reserve_bytes() const
    {
        const uint64_t packed = w0_w1_tiles + w2_tiles;
        return packed > stack_tiles ? (packed - stack_tiles) * GGML_METALIUM_TILE_BYTES_BFLOAT4_B : 0;
    }
};

inline ggml_metalium_moe_compute_pack ggml_metalium_moe_compute_pack_of(
        int64_t hidden, int64_t ff, int64_t experts, bool bias, uint32_t ring_cores, uint32_t dram_banks)
{
    const auto div_up = [](uint64_t a, uint64_t b) { return (a + b - 1) / b; };
    const auto even_stride = [](uint64_t tiles) { const uint64_t even = (tiles + 1) & ~uint64_t(1); return even < 4 ? 4 : even; };
    const uint64_t ht = static_cast<uint64_t>(hidden) / 32;
    const uint64_t nt = static_cast<uint64_t>(ff) / 32;
    const uint64_t e = static_cast<uint64_t>(experts);
    // a block is 2 DRAM transactions, 4 tiles wide (2 for a half block): 20-tile transactions for the one shape the op
    // takes them at, 14 everywhere else
    const uint64_t txn = ht == 80 && nt == 20 && !bias && ring_cores == 8 ? 20 : 14;
    const uint64_t block_tiles = 2 * txn;
    const uint64_t block_h = block_tiles / 4;
    const uint64_t half_block_h = block_tiles / 2;

    // W0/W1: ring core c stores its own columns where that shortens the busiest core (compact) or the uniform even
    // stride, as 4-wide block-columns plus a half block-column for an odd count; an expert's blocks are cut into
    // dram_banks equal pieces of whole blocks
    const uint64_t k01 = bias ? ht + 1 : ht;
    const uint64_t max_cols = div_up(nt, ring_cores);
    const bool compact = max_cols < even_stride(max_cols);
    uint64_t expert_blocks = 0;
    for (uint64_t c = 0; c < ring_cores; ++c) {
        const uint64_t big = nt % ring_cores;
        const uint64_t own = nt / ring_cores + (big > 0 && (c * big) % ring_cores < big ? 1 : 0);
        const uint64_t cols = compact ? own : even_stride(max_cols);
        expert_blocks += (cols / 2) * div_up(k01, block_h) + (cols % 2) * div_up(k01, half_block_h);
    }
    ggml_metalium_moe_compute_pack pack;
    pack.w0_w1_tiles = dram_banks * e * div_up(expert_blocks, dram_banks) * block_tiles;

    // W2: per ring core ceil(ceil(Ht / ring) / 4) a2a iterations of whole blocks over K (ff, plus a bias tile), the
    // last one half wide when it has 1 or 2 tiles and the transactions are 20 tiles
    const uint64_t k2 = bias ? nt + 1 : nt;
    const uint64_t per_core = div_up(ht, ring_cores);
    const uint64_t iterations = div_up(per_core, 4);
    const uint64_t half = txn != 14 && per_core % 4 != 0 && per_core % 4 <= 2 ? 1 : 0;
    pack.w2_tiles = ring_cores * e * ((iterations - half) * div_up(k2, block_h) + half * div_up(k2, half_block_h)) * block_tiles;
    pack.stack_tiles = 3 * ht * nt * e;
    return pack;
}

// The gguf_glu site (GGML_METALIUM_GGUF_GLU): a split GLU (not swapped; GEGLU, GEGLU_ERF or SWIGLU) whose sources are the
// two column halves of one product read by nothing else, the gate the first half and the up the second, each a whole
// number of tiles: a one-token MUL_MAT_ID [2 n, k, 1] (a fused gate_up expert stack) or a one-row MUL_MAT [2 n, 1]. The
// product then runs as the GGUF op with the GLU epilogue where its weight is held as GGUF records (the lowering checks).
struct ggml_metalium_gguf_glu_site {
    ggml_tensor * glu       = nullptr;
    ggml_tensor * product   = nullptr;   // the MUL_MAT_ID or MUL_MAT
    ggml_tensor * gate_view = nullptr;
    ggml_tensor * up_view   = nullptr;
};

inline std::optional<ggml_metalium_gguf_glu_site> ggml_metalium_match_gguf_glu(ggml_tensor * glu,
                                                                               const ggml_metalium_moe_readers & uses)
{
    constexpr int64_t side = 32;
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->type != GGML_TYPE_F32 || glu->ne[0] % side != 0 || glu->ne[3] != 1) {
        return std::nullopt;
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    if (op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_GEGLU_ERF && op != GGML_GLU_OP_SWIGLU) {
        return std::nullopt;
    }
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up = glu->src[1];
    ggml_tensor * product = gate->view_src;
    if (gate->op != GGML_OP_VIEW || up->op != GGML_OP_VIEW || product == nullptr || up->view_src != product ||
        gate->src[0] != product || up->src[0] != product || product->type != GGML_TYPE_F32 ||
        product->ne[0] != 2 * glu->ne[0] || product->ne[2] != 1 || product->ne[3] != 1 ||
        !ggml_metalium_moe_read_only_inside(product, 2, uses)) {
        return std::nullopt;
    }
    if (product->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = product->src[2];
        if (ids == nullptr || ids->type != GGML_TYPE_I32 || ids->ne[0] != product->ne[1] || ids->ne[1] != 1) {
            return std::nullopt;
        }
    } else if (product->op != GGML_OP_MUL_MAT || product->ne[1] != 1 || product->src[0] == nullptr ||
               product->src[0]->ne[2] != 1 || product->src[0]->ne[3] != 1) {
        return std::nullopt;
    }
    const auto half = [&](const ggml_tensor * view, size_t offset) {
        return view->type == GGML_TYPE_F32 && view->ne[0] == glu->ne[0] && view->ne[1] == product->ne[1] && view->ne[2] == 1 &&
               view->ne[3] == 1 && view->nb[0] == product->nb[0] && view->nb[1] == product->nb[1] && view->view_offs == offset &&
               view->ne[1] == glu->ne[1] && glu->ne[2] == 1 && ggml_metalium_moe_read_only_inside(view, 1, uses);
    };
    if (!half(gate, 0) || !half(up, static_cast<size_t>(glu->ne[0]) * product->nb[0])) {
        return std::nullopt;
    }
    return ggml_metalium_gguf_glu_site{glu, product, gate, up};
}
