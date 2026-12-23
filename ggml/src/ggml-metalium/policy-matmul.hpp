// SPDX-License-Identifier: MIT

#pragma once

#include "policy-router.hpp"

// The index operands the lowering computes FLOAT32: the F32 ADD and MUL nodes of `graph` (not in place) whose every use
// (`uses`: the count in the whole graph) is an index op ordering the node as FLOAT32. BF16 keeps 8 significant bits, so
// scores offset by a common bias (a router's correction bias) would fall on its coarse grid and order by the tie rule.
// A node another op also reads keeps its mapping.
template <typename Uses>
inline std::unordered_set<const ggml_tensor *> ggml_metalium_index_f32_operands(
    const ggml_metalium_router_policy & policy, ggml_cgraph * graph, Uses && uses)
{
    std::unordered_map<const ggml_tensor *, int32_t> index_reads;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        const ggml_tensor * operand = node->src[0];
        if (operand != nullptr && operand->type == GGML_TYPE_F32 && operand->view_src == nullptr &&
            (operand->op == GGML_OP_ADD || operand->op == GGML_OP_MUL) &&
            ggml_metalium_admits_index_op(policy, node) && ggml_metalium_index_op_orders_f32(policy, graph, node)) {
            index_reads[operand]++;
        }
    }
    std::unordered_set<const ggml_tensor *> operands;
    for (const auto & [operand, reads] : index_reads) {
        if (reads == uses(operand)) {
            operands.insert(operand);
        }
    }
    return operands;
}

// Whether a leaf keeps the bytes of its last whole write for get_tensor. A block-quantized leaf is held as a
// block-float store and reading it back re-quantizes with its own block scale, so a block quantized another way (an
// importance-matrix fit) comes back on a moved lattice. An index leaf (I32, I64) keeps its ids (KV write positions are
// decoded from them). A leaf in a model's weights buffer keeps none (the copy would double host memory) except an I64
// weight, a small id table whose SET_ROWS runs on the CPU.
inline bool ggml_metalium_keeps_set_bytes(ggml_type type, bool weights_buffer)
{
    return type == GGML_TYPE_I64 ||
           (!weights_buffer && (ggml_metalium_block_float_type(type) || type == GGML_TYPE_I32));
}

// Whether a tensor of `type` is held FLOAT32. A persistent leaf that is a KV root or a recurrent store held as plain
// memory (`plain_state`) keeps an F32 type's precision, so the state reads back as written. Any other leaf keeps the
// device mapping (F32, F16 and BF16 as BFLOAT16) unless an F32 mark keeps it FLOAT32. In the precise mode every F32 and
// F16 tensor is FLOAT32 (BFLOAT16 keeps 8 of F16's 11 significant bits).
inline bool ggml_metalium_holds_float32(ggml_type type, bool plain_state, bool f32_mark, bool precise = false)
{
    return (type == GGML_TYPE_F32 && (plain_state || f32_mark || precise)) || (type == GGML_TYPE_F16 && precise);
}

// Whether the source of `node` takes the F32 mark: a CPY into `leaf`, an F32 persistent leaf that holds a KV root's or
// recurrent store's state at F32 (`state`: adopted, judged so, or not judged yet), from an F32 leaf outside every
// persistent buffer (`source_persistent` false: the scheduler's copy of a value another backend computed).
inline bool ggml_metalium_marks_f32_write_source(const ggml_tensor * node, const ggml_tensor * leaf, bool state, bool source_persistent)
{
    return node->op == GGML_OP_CPY && leaf != nullptr && leaf->type == GGML_TYPE_F32 && state && !source_persistent &&
        node->src[0]->type == GGML_TYPE_F32 && ggml_metalium_swiglu_f32_storage_leaf(node->src[0]);
}

// set_tensor with a write that covers part of a plain contiguous leaf: the part overlays a host staging copy of the
// whole tensor, which then uploads whole; the first part seeds the copy from the device copy. A block-quantized leaf
// cannot be seeded (the readback requantizes), so that write is refused unless its device copy reads back as its bytes
// (`reads_back_bytes`: GGUF records).
enum class ggml_metalium_partial_write {
    overlay,
    seed_from_device,
    refuse,
};

inline ggml_metalium_partial_write ggml_metalium_partial_write_policy(
    bool staged,
    bool device_holds,
    ggml_type type,
    bool reads_back_bytes = false)
{
    if (staged || !device_holds) {
        return ggml_metalium_partial_write::overlay;
    }
    return ggml_blck_size(type) == 1 || reads_back_bytes
        ? ggml_metalium_partial_write::seed_from_device
        : ggml_metalium_partial_write::refuse;
}

// A value stored into a leaf a captured trace reads at its address (ggml_tensor_extra_metalium::trace_anchor): written
// into the buffer the trace baked when the representation matches (device storage, dtype, layout, logical shape),
// adopted otherwise (the next replay copies it over or captures again). While a capture is open only a graph's in-place
// write into the leaf's own tensor is written, recorded in the trace: an adopted store would make the replays write the
// capture's buffer while the next one reads the anchor. An expert stack takes the upload's transpose.
enum class ggml_metalium_anchor_store {
    adopt,
    write_tensor,
    write_expert_stack,
};

inline ggml_metalium_anchor_store ggml_metalium_anchor_store_policy(
    bool anchored,
    bool capturing,
    bool expert_stack,
    bool same_representation,
    bool in_place)
{
    if (!anchored || !same_representation || (capturing && (!in_place || expert_stack))) {
        return ggml_metalium_anchor_store::adopt;
    }
    return expert_stack
        ? ggml_metalium_anchor_store::write_expert_stack
        : ggml_metalium_anchor_store::write_tensor;
}

// GLU forms the backend lowers as one binary multiply: the gate activation runs on the rhs operand; SWIGLU_CLAMP also
// clamps both operands and SWIGLU_OAI runs its alpha-scaled sigmoid with a shifted up operand. Both run only under the
// F32 contract (an F32 result, where swiglu_f32 is admitted); SWIGLU_OAI additionally needs admissible op_params.
inline bool ggml_metalium_admits_glu_op(ggml_glu_op op, const ggml_metalium_admission & admission, bool is_f32)
{
    switch (op) {
        case GGML_GLU_OP_REGLU:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_GEGLU_ERF:
        case GGML_GLU_OP_GEGLU_QUICK:
            return true;
        case GGML_GLU_OP_SWIGLU_CLAMP:
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_metalium_enable_swiglu_f32(admission, true, is_f32);
        default:
            return false;
    }
}

inline bool ggml_metalium_admits_glu(
    ggml_glu_op op,
    const ggml_metalium_admission & admission,
    bool is_f32,
    float alpha,
    float limit,
    const char ** reason)
{
    if (!ggml_metalium_admits_glu_op(op, admission, is_f32)) {
        if (!ggml_metalium_swiglu_form(op)) {
            *reason = "the GLU form has no device lowering";
        } else if (!is_f32) {
            *reason = "SWIGLU_CLAMP and SWIGLU_OAI run under the F32 GLU contract only: the result is not F32";
        } else {
            *reason = ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::swiglu_f32);
        }
        return false;
    }
    if (op == GGML_GLU_OP_SWIGLU_OAI && !ggml_metalium_admits_swiglu_oai_params(alpha, limit)) {
        *reason = "SWIGLU_OAI runs its gate as silu(alpha x) / alpha: alpha and 1 / alpha must be finite and nonzero, "
                  "limit finite and >= 0";
        return false;
    }
    return true;
}

// The batch dims of MUL_MAT as lowered: ttnn::matmul(src1, src0^T) over the realized [ne3, ne2, ne1, ne0], src0's heads
// repeated to src1's (GQA). ttnn broadcasts in1 only when its whole batch is one matrix; otherwise every batch dim must
// match. A one-stream src0 with heads against several streams has its streams moved into the rows
// (ggml_metalium_matmul_streams_into_rows).
inline bool ggml_metalium_admits_matmul_batches(const ggml_tensor * src0, const ggml_tensor * src1)
{
    return src0->ne[0] == src1->ne[0] && src0->ne[2] != 0 && src1->ne[2] % src0->ne[2] == 0 &&
        (src0->ne[3] == src1->ne[3] || src0->ne[3] == 1);
}

// A one-stream src0 with heads against src1 [K, T, H, S] of several streams (MLA's absorbed kqv): src1 runs as [1, H, S
// T, K], one batched product over the heads, its result [1, H, S T, N] put back as [S, H, T, N].
inline bool ggml_metalium_matmul_streams_into_rows(const ggml_tensor * src0, const ggml_tensor * src1)
{
    return src0->ne[3] == 1 && src0->ne[2] > 1 && src1->ne[3] > 1;
}

// Batched-head/GQA matmul (attention kq/kqv, heads on ne[2]) runs single-stream (ne[3] == 1); the multi-stream form is
// the attention of a several-stream KV cache and runs with that cache's writer on the kv_general path.
inline bool ggml_metalium_enable_batched_head_matmul(bool batched_head, bool single_stream, bool multi_stream_admitted)
{
    return !batched_head || single_stream || multi_stream_admitted;
}

// The batch fold (mul_mat_batch_fold, GGML_METALIUM_MUL_MAT_BATCH_FOLD): a MUL_MAT over a one-matrix weight leaf whose
// src1 [K, ne11, ne12, ne13] carries rows on ne[2] / ne[3] runs as one 2-D product over [K, ne11 x ne12 x ne13] on the
// weight's decode programs, reshaped back to dst; otherwise ne[2] is taken for heads and the weight repeated to them.
// Marked taken where the node folds; `reason` is set where the switch or verdict keeps it batched.
inline bool ggml_metalium_admits_mul_mat_batch_fold(
    ggml_metalium_arch_switch switch_setting,
    const ggml_metalium_admission & admission,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const char ** reason)
{
    const bool one_matrix_weight = src0->op == GGML_OP_NONE && src0->view_src == nullptr && src0->ne[2] == 1 && src0->ne[3] == 1;
    const bool row_run = src1->nb[2] == src1->ne[1] * src1->nb[1] && src1->nb[3] == src1->ne[2] * src1->nb[2];
    return one_matrix_weight && src1->ne[2] * src1->ne[3] > 1 && row_run &&
        ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::mul_mat_batch_fold, admission,
            "the MUL_MAT batch fold is switched off (GGML_METALIUM_MUL_MAT_BATCH_FOLD=0)", reason);
}

// The L1 fit of a dense weight's native GGUF store, from the decode op's buffers at a 32-row and a 16-row activation
// block: 32 rows fit, or the gguf_rows16 path holds it where 16 rows fit (GGML_METALIUM_GGUF_ROWS16: unset verdict, 1
// on, 0 off; a call of 17 to 32 rows then runs as two of 16). A refusal names its cause.
inline bool ggml_metalium_dense_gguf_l1_fits(
    ggml_metalium_arch_switch switch_setting,
    const ggml_metalium_admission & admission,
    uint64_t bytes_32_rows,
    uint64_t bytes_16_rows,
    uint64_t l1_budget,
    const char ** reason)
{
    if (bytes_32_rows <= l1_budget) {
        return true;
    }
    if (bytes_16_rows > l1_budget) {
        *reason = "its 16-row activation block exceeds the native op's L1 budget";
        return false;
    }
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gguf_rows16, admission,
        "its 32-row activation block exceeds the native op's L1 budget and the 16-row form is switched off "
        "(GGML_METALIUM_GGUF_ROWS16=0)", reason);
}

// The dense GGUF op's collector share (gguf_collector_share): where the writer prepares the scale blocks, the plan gives
// the activation collector a lighter (N tile, group) share (GGML_METALIUM_GGUF_COLLECTOR_SHARE: unset verdict, 1 on, 0
// off; off is the even split).
inline bool ggml_metalium_gguf_collector_share_admits(
    ggml_metalium_arch_switch switch_setting,
    const ggml_metalium_admission & admission,
    const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gguf_collector_share, admission,
        "the dense GGUF op's collector share is switched off (GGML_METALIUM_GGUF_COLLECTOR_SHARE=0)", reason);
}

// The dense GGUF op's split scale preparation (gguf_prep_split): where the writer prepares the scale blocks, the reader
// prepares every other group's itself (GGML_METALIUM_GGUF_PREP_SPLIT: unset verdict, 1 on, 0 off; off is the writer alone).
inline bool ggml_metalium_gguf_prep_split_admits(
    ggml_metalium_arch_switch switch_setting,
    const ggml_metalium_admission & admission,
    const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gguf_prep_split, admission,
        "the dense GGUF op's split scale preparation is switched off (GGML_METALIUM_GGUF_PREP_SPLIT=0)", reason);
}

inline ggml_metalium_swiglu_matmul_boundary ggml_metalium_swiglu_matmul_boundary_policy(
    const ggml_metalium_admission & admission,
    bool marked_output,
    bool marked_input,
    bool output_is_f32)
{
    if ((!marked_output && !marked_input) || !ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::swiglu_f32)) {
        return ggml_metalium_swiglu_matmul_boundary::ordinary;
    }
    if (marked_output) {
        return ggml_metalium_swiglu_matmul_boundary::producer_f32;
    }
    if (marked_input && output_is_f32) {
        return ggml_metalium_swiglu_matmul_boundary::consumer_bf16;
    }
    return ggml_metalium_swiglu_matmul_boundary::ordinary;
}

inline ggml_prec ggml_metalium_matmul_requested_prec(const ggml_tensor * matmul)
{
    GGML_ASSERT(matmul != nullptr && (matmul->op == GGML_OP_MUL_MAT || matmul->op == GGML_OP_MUL_MAT_ID));
    return static_cast<ggml_prec>(matmul->op_params[0]);
}

inline bool ggml_metalium_admits_matmul_prec(ggml_prec prec)
{
    return prec == GGML_PREC_DEFAULT || prec == GGML_PREC_F32;
}

// GGML_METALIUM_PREC_F32: what a GGML_PREC_F32 request (ggml_mul_mat_set_prec: llama.cpp's kq on the unfused attention
// path, glm4's ffn_down / wo, the sqrt_softplus router logits) runs as. Unset takes the prec_f32_matmul verdict; 0
// keeps the default matmul policy; 1 honours it at the architecture's fidelity; HiFi3 and HiFi4 honour it at that
// fidelity; any other value aborts.
enum class ggml_metalium_prec_f32_switch : uint8_t {
    arch_default,
    off,
    on,
    hifi3,
    hifi4,
};

// GGML_METALIUM_PREC_F32's values: 1 or 0 (any on / off spelling), HiFi3 or HiFi4.
inline std::optional<ggml_metalium_prec_f32_switch> ggml_metalium_parse_prec_f32(std::string_view value)
{
    if (value == "HiFi3") {
        return ggml_metalium_prec_f32_switch::hifi3;
    }
    if (value == "HiFi4") {
        return ggml_metalium_prec_f32_switch::hifi4;
    }
    if (const std::optional<bool> on = ggml_metalium_parse_flag(value)) {
        return *on ? ggml_metalium_prec_f32_switch::on : ggml_metalium_prec_f32_switch::off;
    }
    return std::nullopt;
}

struct ggml_metalium_prec_f32_default {
    bool on;
    ggml_metalium_matmul_fidelity fidelity;
    const char * evidence;
};

inline ggml_metalium_prec_f32_default ggml_metalium_prec_f32_default_for(const ggml_metalium_admission & admission)
{
    return {admission.admits(ggml_metalium_arch_path::prec_f32_matmul),
            admission.admits(ggml_metalium_arch_path::prec_f32_matmul_hifi3)
                ? ggml_metalium_matmul_fidelity::hifi3
                : ggml_metalium_matmul_fidelity::hifi4,
            ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::prec_f32_matmul)};
}

struct ggml_metalium_prec_f32_resolution {
    bool honoured;
    ggml_metalium_matmul_fidelity fidelity;
    const char * reason;
};

inline ggml_metalium_prec_f32_resolution ggml_metalium_prec_f32_resolution_for(
    ggml_metalium_prec_f32_switch switch_setting,
    const ggml_metalium_admission & admission)
{
    const ggml_metalium_prec_f32_default verdict = ggml_metalium_prec_f32_default_for(admission);
    ggml_metalium_prec_f32_resolution resolution{false, ggml_metalium_matmul_fidelity::hifi4, "unknown GGML_METALIUM_PREC_F32 value"};
    switch (switch_setting) {
        case ggml_metalium_prec_f32_switch::on:
            resolution = {true, verdict.fidelity, nullptr};
            break;
        case ggml_metalium_prec_f32_switch::hifi3:
            resolution = {true, ggml_metalium_matmul_fidelity::hifi3, nullptr};
            break;
        case ggml_metalium_prec_f32_switch::hifi4:
            resolution = {true, ggml_metalium_matmul_fidelity::hifi4, nullptr};
            break;
        case ggml_metalium_prec_f32_switch::off:
            resolution = {false, verdict.fidelity, "the GGML_PREC_F32 request is switched off (GGML_METALIUM_PREC_F32=0)"};
            break;
        case ggml_metalium_prec_f32_switch::arch_default:
            resolution = {verdict.on, verdict.fidelity, verdict.on ? nullptr : verdict.evidence};
            break;
    }
    return resolution;
}

inline ggml_metalium_prec_f32_resolution ggml_metalium_prec_f32_resolve(
    ggml_metalium_prec_f32_switch switch_setting,
    const ggml_metalium_admission & admission)
{
    const ggml_metalium_prec_f32_resolution resolution = ggml_metalium_prec_f32_resolution_for(switch_setting, admission);
    if (resolution.honoured) {
        admission.mark_taken(ggml_metalium_arch_path::prec_f32_matmul);
        if (resolution.fidelity == ggml_metalium_matmul_fidelity::hifi3) {
            admission.mark_taken(ggml_metalium_arch_path::prec_f32_matmul_hifi3);
        }
    }
    return resolution;
}

struct ggml_metalium_store_fidelity_path {
    ggml_metalium_arch_path path;
    ggml_metalium_matmul_fidelity fidelity;
};

constexpr ggml_metalium_store_fidelity_path GGML_METALIUM_BF4_STORE_FIDELITY{ggml_metalium_arch_path::bf4_matmul_lofi,
                                                                            ggml_metalium_matmul_fidelity::lofi};
constexpr ggml_metalium_store_fidelity_path GGML_METALIUM_BF8_STORE_FIDELITY{ggml_metalium_arch_path::bf8_matmul_hifi2,
                                                                            ggml_metalium_matmul_fidelity::hifi2};

inline ggml_metalium_matmul_fidelity ggml_metalium_store_fidelity_for(
    std::optional<ggml_metalium_matmul_fidelity> switch_setting,
    const ggml_metalium_store_fidelity_path & store,
    const ggml_metalium_admission & admission)
{
    return switch_setting.value_or(
        ggml_metalium_dense_decode_blocker(admission, store.path).has_value() ? ggml_metalium_matmul_fidelity::hifi4
                                                                               : store.fidelity);
}

inline ggml_metalium_matmul_fidelity ggml_metalium_store_fidelity_resolve(
    std::optional<ggml_metalium_matmul_fidelity> switch_setting,
    const ggml_metalium_store_fidelity_path & store,
    const ggml_metalium_admission & admission)
{
    const ggml_metalium_matmul_fidelity fidelity = ggml_metalium_store_fidelity_for(switch_setting, store, admission);
    if (fidelity == store.fidelity) {
        admission.mark_taken(store.path);
    }
    return fidelity;
}

// Compute configuration for one matmul. contract_weight: the weight runs under the FP32 accumulation contract. The
// reduction size is deliberately not an input: under FP32 accumulation the BFLOAT8_B error bound holds at every K, so
// shape must not become a policy key. A GGML_PREC_F32 request takes the FP32 destination and FP32 L1 partials whatever
// the weight type, at the calibrated fidelity (HiFi3 on Wormhole, HiFi4 on Blackhole), where the table admits it or
// GGML_METALIUM_PREC_F32 says so. Every other matmul runs at HiFi4, or at store_fidelity, its block-float weight
// store's fidelity.
inline ggml_metalium_matmul_compute_policy ggml_metalium_matmul_policy(
    const ggml_metalium_admission & admission,
    bool contract_weight,
    bool swiglu_f32_producer,
    ggml_metalium_bf8_matmul_accumulation bf8_accumulation,
    ggml_prec prec,
    ggml_metalium_prec_f32_switch prec_f32_switch,
    std::optional<ggml_metalium_matmul_fidelity> store_fidelity)
{
    const ggml_metalium_prec_f32_resolution request = prec == GGML_PREC_F32
        ? ggml_metalium_prec_f32_resolve(prec_f32_switch, admission)
        : ggml_metalium_prec_f32_resolution{false, ggml_metalium_matmul_fidelity::hifi4, nullptr};
    const bool honoured_request = prec == GGML_PREC_F32 && request.honoured;
    const bool use_fp32_partials =
        (contract_weight && bf8_accumulation == ggml_metalium_bf8_matmul_accumulation::fp32_destination) ||
        honoured_request;
    const bool use_fp32_destination =
        ggml_metalium_swiglu_matmul_boundary_policy(
            admission, swiglu_f32_producer, false, true) ==
        ggml_metalium_swiglu_matmul_boundary::producer_f32;
    return {use_fp32_destination || use_fp32_partials, use_fp32_partials,
            honoured_request ? request.fidelity : store_fidelity.value_or(ggml_metalium_matmul_fidelity::hifi4)};
}

// A matmul under the FP32 accumulation contract (a BFLOAT8_B weight, a BFLOAT16-stored weight leaf where its path
// admits it) is admitted only under the qualified FP32 mode, independent of weight type, K or N: the BF16 destination's
// error grows with K on both architectures.
inline bool ggml_metalium_admits_bf8_matmul(
    ggml_metalium_bf8_matmul_accumulation bf8_accumulation)
{
    return bf8_accumulation == ggml_metalium_bf8_matmul_accumulation::fp32_destination;
}

// OUT_PROD: dst[i0, i1, i2, i3] = sum_k src0[i0, k, i2 / dps2, i3 / dps3] * src1[i1, k, i2, i3] with dps_d = ne_d /
// ne0_d: per batch the [N, M] product of src1^T [N, K] and src0 [K, M], one batched ttnn matmul with src0 repeated
// group-contiguously to src1's batch. Refused: an empty operand (ttnn::matmul requires M, N and K > 0) and a BFLOAT8_B
// operand outside the qualified FP32 accumulation mode. Operand types are admitted by the caller.
inline bool ggml_metalium_admits_out_prod(
    bool contract_weight,
    ggml_metalium_bf8_matmul_accumulation bf8_accumulation,
    const ggml_tensor * tensor,
    const char ** reason)
{
    const char * why = nullptr;
    const ggml_tensor * src0 = tensor != nullptr ? tensor->src[0] : nullptr;
    const ggml_tensor * src1 = tensor != nullptr ? tensor->src[1] : nullptr;
    if (tensor == nullptr || tensor->op != GGML_OP_OUT_PROD || src0 == nullptr || src1 == nullptr) {
        why = "not an OUT_PROD of two operands";
    } else if (ggml_nelements(src0) == 0 || ggml_nelements(src1) == 0 || ggml_nelements(tensor) == 0) {
        why = "an empty operand (the matmul needs M, N and K > 0)";
    } else if (src0->ne[1] != src1->ne[1]) {
        why = "the reduction lengths ne[1] of src0 and src1 differ";
    } else if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        why = "src1's batch (ne[2], ne[3]) is not a multiple of src0's";
    } else if (tensor->ne[0] != src0->ne[0] || tensor->ne[1] != src1->ne[0] ||
               tensor->ne[2] != src1->ne[2] || tensor->ne[3] != src1->ne[3]) {
        why = "the result shape is not [src0.ne0, src1.ne0, src1.ne2, src1.ne3]";
    } else if (contract_weight && !ggml_metalium_admits_bf8_matmul(bf8_accumulation)) {
        why = "a BFLOAT8_B operand outside the FP32 accumulation contract";
    }
    if (reason != nullptr) {
        *reason = why;
    }
    return why == nullptr;
}

// K-block and N-block of a one-tile-high matmul (decode: the padded M is one tile) over interleaved DRAM tensors.
// ttnn's own choice is the 1D in0-multicast program with one N block per core and a 2-tile K block; its weight reader
// waits for the DRAM round trip after every block, so the weight stream sits idle. Keep ttnn's core count and take a K
// block of up to 32 tiles (a full column in one block is slower: the next block's reads do not overlap the current
// compute), reduced to the largest divisor of K tiles whose circular buffers fit the budget. The budget is the L1 bank
// less its live tenants: tt-metal lays a program's circular buffers upward from the allocator base and refuses the
// program when that region reaches the lowest L1 buffer live at launch; L1 buffers are allocated downward from the top
// of the bank in lock-step on every core, so a shard on one core costs every core the same span. l1_reserve_bytes is
// that span when the matmul is issued (0 with none). nullopt: the shape is not one tile high, or the block that fits is
// ttnn's own or smaller.
inline uint32_t ggml_metalium_l1_budget_above_tenants(uint32_t l1_bank_bytes, uint32_t l1_reserve_bytes)
{
    return l1_reserve_bytes < l1_bank_bytes ? l1_bank_bytes - l1_reserve_bytes : 0u;
}

// The upload's tilize (ttnn::tilize_with_zero_padding) stages one padded tile-row per core in two circular buffers,
// tiles_per_row x (in + out) bytes. A row that does not fit goes to ttnn's block-interleaved factory, which leaves its
// staging buffer out of its block size, so at some widths the program aborts. The upload therefore tilizes a wider row
// in column pieces and joins them on the device (ttnn::concat along the row). The width in tiles a piece may take: the
// whole row when its buffers stay below the budget (ttnn's strict compare), else the largest count that does; 0 when
// even one tile column does not fit.
inline uint64_t ggml_metalium_tilize_row_cb_bytes(uint32_t tiles_per_row, uint32_t in_tile_bytes, uint32_t out_tile_bytes)
{
    // 64-bit: a whole row's buffers are compared with the budget, and a row of millions of tiles passes 4 GB.
    return static_cast<uint64_t>(tiles_per_row) * (in_tile_bytes + out_tile_bytes);
}

inline uint32_t ggml_metalium_tilize_piece_tiles(
    uint32_t tiles_per_row,
    uint32_t in_tile_bytes,
    uint32_t out_tile_bytes,
    uint32_t l1_budget_bytes)
{
    const uint32_t per_tile = in_tile_bytes + out_tile_bytes;
    if (tiles_per_row == 0 || per_tile == 0 || l1_budget_bytes <= per_tile) {
        return 0;
    }
    // Strictly below the budget: ttnn's is_enough_space is max_l1_space > cb bytes, and a piece that equals it would
    // go to the block factory this rule exists to avoid.
    const uint32_t fit = (l1_budget_bytes - 1) / per_tile;
    return fit >= tiles_per_row ? tiles_per_row : fit;
}

// GGML_METALIUM_INPUT_DEVICE_TILIZE (input_device_tilize.cpp): the smallest step input, in bytes of its own dtype, that
// a write in place into a captured trace's tile tensor tilizes on the device (the host tilize is slow for large
// inputs).
constexpr size_t ggml_metalium_input_device_tilize_min_bytes = 64 * 1024;

inline bool ggml_metalium_input_device_tilize_admits(size_t bytes)
{
    return bytes >= ggml_metalium_input_device_tilize_min_bytes;
}

inline uint32_t ggml_metalium_tilize_piece_count(uint32_t tiles_per_row, uint32_t piece_tiles)
{
    return piece_tiles == 0 ? 0 : (tiles_per_row + piece_tiles - 1) / piece_tiles;
}

struct ggml_metalium_decode_matmul_blocks {
    uint32_t in0_block_w;
    uint32_t per_core_N;
    uint32_t out_subblock_w;
};

enum class ggml_metalium_decode_matmul_blocks_mode {
    arch_default,
    l1_fit,
    ttnn_default,
};

inline uint64_t ggml_metalium_decode_matmul_cb_bytes(
    uint32_t per_core_N,
    uint32_t in0_block_w,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    uint32_t bias_tile_bytes,
    bool fp32_dest_acc,
    uint32_t m_tiles = 1)
{
    const uint64_t interm_tile_bytes = fp32_dest_acc ? 4096 : 2048;
    return (uint64_t) per_core_N * ((uint64_t) m_tiles * (out_tile_bytes + interm_tile_bytes) + bias_tile_bytes) +
        (uint64_t) in0_block_w * (2ull * m_tiles * act_tile_bytes + 2ull * per_core_N * weight_tile_bytes);
}

inline uint32_t ggml_metalium_decode_matmul_k_block_fit(
    uint32_t k_tiles,
    uint32_t per_core_N,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    uint32_t bias_tile_bytes,
    bool fp32_dest_acc,
    uint64_t l1_budget_bytes,
    uint32_t m_tiles = 1)
{
    constexpr uint32_t k_block_cap_tiles = 32;
    uint32_t in0_block_w = 0;
    for (uint32_t w = 1; w <= k_tiles && w <= k_block_cap_tiles; ++w) {
        if (k_tiles % w == 0 &&
            ggml_metalium_decode_matmul_cb_bytes(per_core_N, w, act_tile_bytes, weight_tile_bytes, out_tile_bytes,
                                                 bias_tile_bytes, fp32_dest_acc, m_tiles) <= l1_budget_bytes) {
            in0_block_w = w;
        }
    }
    return in0_block_w;
}

inline uint32_t ggml_metalium_decode_matmul_out_subblock_w(uint32_t per_core_N, bool fp32_dest_acc)
{
    uint32_t out_subblock_w = 1;
    for (uint32_t w = 1; w <= (fp32_dest_acc ? 4u : 8u); ++w) {
        if (per_core_N % w == 0) {
            out_subblock_w = w;
        }
    }
    return out_subblock_w;
}

inline std::optional<ggml_metalium_decode_matmul_blocks> ggml_metalium_decode_matmul_blocks_policy(
    const ggml_metalium_admission & admission,
    ggml_metalium_decode_matmul_blocks_mode mode,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t grid_cores,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    uint32_t bias_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes)
{
    if (mode == ggml_metalium_decode_matmul_blocks_mode::ttnn_default ||
        m_tiles != 1 || k_tiles == 0 || n_tiles == 0 || grid_cores == 0 ||
        (mode == ggml_metalium_decode_matmul_blocks_mode::arch_default &&
         !admission.admits(ggml_metalium_arch_path::decode_matmul_l1_blocks))) {
        return std::nullopt;
    }
    const uint32_t l1_budget_bytes = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const uint32_t per_core_N = (n_tiles + grid_cores - 1) / grid_cores;
    const uint32_t in0_block_w = ggml_metalium_decode_matmul_k_block_fit(
        k_tiles, per_core_N, act_tile_bytes, weight_tile_bytes, out_tile_bytes, bias_tile_bytes, fp32_dest_acc, l1_budget_bytes);
    if (in0_block_w <= 2) {
        return std::nullopt;
    }
    admission.mark_taken(ggml_metalium_arch_path::decode_matmul_l1_blocks);
    return ggml_metalium_decode_matmul_blocks{
        in0_block_w, per_core_N, ggml_metalium_decode_matmul_out_subblock_w(per_core_N, fp32_dest_acc)};
}

// GGML_METALIUM_DECODE_MATMUL_DRAM_SHARDED: a weight leaf stored [K, N] in transposed tiles, width-sharded over the
// DRAM banks, shard_tiles columns a bank; a one-tile-high matmul reads it with ttnn's DRAM-sharded program:
// readers_per_bank workers a bank, the activation width-sharded in L1 over in0_rows x in0_cols cores, the result
// width-sharded at per_core_N tiles a core.
struct ggml_metalium_dram_sharded_plan {
    uint32_t readers_per_bank;
    uint32_t shard_tiles;
    uint32_t in0_rows;
    uint32_t in0_cols;
    uint32_t in0_block_w;
    uint32_t per_core_N;
};

inline uint64_t ggml_metalium_dram_sharded_l1_bytes(
    uint32_t per_reader_N,
    uint32_t in0_shard_tiles,
    uint32_t in0_block_w,
    uint32_t per_core_N,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc)
{
    const uint64_t compute_N = per_reader_N + (fp32_dest_acc ? 3u : 7u);
    const uint64_t interm_tile_bytes = fp32_dest_acc ? 4096 : 2048;
    return 2ull * in0_block_w * act_tile_bytes + 3ull * per_reader_N * in0_block_w * weight_tile_bytes +
        compute_N * (out_tile_bytes + interm_tile_bytes) +
        (uint64_t) in0_shard_tiles * act_tile_bytes + (uint64_t) per_core_N * out_tile_bytes;
}

inline bool ggml_metalium_dram_sharded_readers_split(uint32_t n_tiles, uint32_t banks, uint32_t readers, uint32_t shard_tiles = 0)
{
    const uint32_t shard = shard_tiles != 0 ? shard_tiles : (n_tiles + banks - 1) / banks;
    if (shard == 0 || readers == 0 || (uint64_t) banks * shard < n_tiles) {
        return false;
    }
    const uint32_t banks_used = banks - (banks * shard - n_tiles) / shard;
    const uint32_t per_reader = (n_tiles + banks_used * readers - 1) / (banks_used * readers);
    return shard % readers == 0 && per_reader * readers == shard && (banks_used * readers - 1) * per_reader < n_tiles;
}

// The tiles a chip's share of a split weight width is padded to so that its DRAM-sharded store has whole bank shards
// that 2 to max_readers readers split: `tiles` itself when some count already splits ceil(tiles / banks), else the
// narrowest multiple of `banks` above it, up to tiles + banks x max_readers, that one does. The padding is zero
// columns.
inline int64_t ggml_metalium_tp_bank_padded_tiles(int64_t tiles, uint32_t banks, uint32_t max_readers)
{
    const auto splits = [&](int64_t n) {
        for (uint32_t readers = max_readers; readers >= 2; --readers) {
            if (ggml_metalium_dram_sharded_readers_split(static_cast<uint32_t>(n), banks, readers)) {
                return true;
            }
        }
        return false;
    };
    if (tiles <= 0 || banks == 0 || max_readers < 2 || splits(tiles)) {
        return tiles;
    }
    for (int64_t n = (tiles + banks - 1) / banks * banks; n <= tiles + static_cast<int64_t>(banks) * max_readers; n += banks) {
        if (n > tiles && splits(n)) {
            return n;
        }
    }
    return tiles;
}

struct ggml_metalium_dram_sharded_in0_grid {
    uint32_t rows;
    uint32_t cols;
};

inline std::vector<ggml_metalium_dram_sharded_in0_grid> ggml_metalium_dram_sharded_in0_grids(
    uint32_t k_tiles,
    uint32_t grid_x,
    uint32_t grid_y)
{
    std::vector<std::pair<std::array<uint32_t, 3>, ggml_metalium_dram_sharded_in0_grid>> ranked;
    for (uint32_t cores = 1; cores <= grid_x * grid_y && k_tiles > 0; ++cores) {
        uint32_t rows = 0;
        for (uint32_t r = 1; r <= grid_y && rows == 0 && k_tiles % cores == 0; ++r) {
            if (cores % r == 0 && cores / r <= grid_x) {
                rows = r;
            }
        }
        if (rows == 0) {
            continue;
        }
        const uint32_t shard = k_tiles / cores, lo = std::min(k_tiles, 4u), hi = 16;
        ranked.push_back({{shard < lo ? lo - shard : shard > hi ? shard - hi : 0u, cores > 32 ? cores - 32 : 32 - cores,
                           std::numeric_limits<uint32_t>::max() - cores},
                          {rows, cores / rows}});
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    std::vector<ggml_metalium_dram_sharded_in0_grid> grids;
    for (const auto & entry : ranked) {
        grids.push_back(entry.second);
    }
    return grids;
}

inline uint32_t ggml_metalium_dram_sharded_in0_block(
    uint32_t in0_shard,
    uint32_t k_tiles,
    const std::function<bool(uint32_t)> & fits)
{
    for (uint32_t w = in0_shard; w >= 1; --w) {
        if (in0_shard % w == 0 && k_tiles / w >= std::min(k_tiles, 2u) && fits(w)) {
            return w;
        }
    }
    return 0;
}

// nullopt: no plan fits. A bank holds ceil(N tiles / banks) columns; the readers per bank are the most of
// max_readers_per_bank (3 on Blackhole, 1 elsewhere) that split that shard. The activation takes the first of
// ggml_metalium_dram_sharded_in0_grids with an in0 block that fits the bank above the live buffers; the result takes
// ceil(N / activation cores) tiles a core, or out_shard_given when its reader takes it in place (an L1 handoff).
inline std::optional<ggml_metalium_dram_sharded_plan> ggml_metalium_dram_sharded_matmul_plan(
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t banks,
    uint32_t max_readers_per_bank,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    uint32_t out_shard_given = 0,
    uint32_t shard_given = 0)
{
    if (k_tiles == 0 || n_tiles == 0 || banks == 0 || grid_x == 0 || grid_y == 0 ||
        (out_shard_given != 0 && (n_tiles + out_shard_given - 1) / out_shard_given > grid_x * grid_y)) {
        return std::nullopt;
    }
    const uint32_t shard = shard_given != 0 ? shard_given : (n_tiles + banks - 1) / banks;
    const uint32_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const std::vector<ggml_metalium_dram_sharded_in0_grid> grids = ggml_metalium_dram_sharded_in0_grids(k_tiles, grid_x, grid_y);
    for (uint32_t readers = std::max(max_readers_per_bank, 1u); readers >= 1; --readers) {
        if (!ggml_metalium_dram_sharded_readers_split(n_tiles, banks, readers, shard)) {
            continue;
        }
        const uint32_t per_reader = shard / readers;
        for (const ggml_metalium_dram_sharded_in0_grid & grid : grids) {
            const uint32_t cores = grid.rows * grid.cols, in0_shard = k_tiles / cores;
            const uint32_t per_core_N = out_shard_given != 0 ? out_shard_given : (n_tiles + cores - 1) / cores;
            const uint32_t w = ggml_metalium_dram_sharded_in0_block(in0_shard, k_tiles, [&](uint32_t block) {
                return ggml_metalium_dram_sharded_l1_bytes(per_reader, in0_shard, block, per_core_N, act_tile_bytes,
                                                           weight_tile_bytes, out_tile_bytes, fp32_dest_acc) <= budget;
            });
            if (w != 0) {
                return ggml_metalium_dram_sharded_plan{readers, shard, grid.rows, grid.cols, w, per_core_N};
            }
        }
    }
    return std::nullopt;
}

// ttnn's multi-core DRAM-sharded pipeline (use_multicore_pipeline) at one tile row: `workers` cores next to each bank
// split the shard's columns with no divisibility rule (or its K rows where they outnumber the columns), stream the
// weight on both data-movement RISCs on Blackhole and keep a column pass's whole K in the destination. Same store,
// activation and result layouts as the single-reader plan.
struct ggml_metalium_dram_sharded_pipeline_plan {
    uint32_t workers_per_bank;
    uint32_t k_block;
};

// The L1 a pipeline core spends at one tile row: the factory's dataflow buffers (the activation's whole K share,
// `depth` weight blocks a stream, the core's result columns, the accumulator without an FP32 destination, the K-group
// partials) plus the activation and result shards. nullopt: the factory refuses the split (K groups with more than one
// column pass, or fewer columns a core than passes).
inline std::optional<uint64_t> ggml_metalium_dram_sharded_pipeline_l1_bytes(
    uint32_t k_tiles,
    uint32_t shard_tiles,
    uint32_t workers,
    uint32_t k_block,
    bool two_streams,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t in0_shard_tiles,
    uint32_t per_core_N)
{
    constexpr uint32_t dst_tiles = 8;
    if (k_tiles == 0 || shard_tiles == 0 || workers == 0 || k_block == 0) {
        return std::nullopt;
    }
    const uint32_t column_groups = std::min(workers, shard_tiles);
    const uint32_t k_groups = workers > shard_tiles ? std::min(workers / shard_tiles, k_tiles) : 1;
    const uint32_t columns = (shard_tiles + column_groups - 1) / column_groups;
    const uint32_t passes = (columns + dst_tiles - 1) / dst_tiles;
    const uint32_t pass_columns = (columns + passes - 1) / passes;
    if ((k_groups > 1 && passes > 1) || shard_tiles / column_groups < passes) {
        return std::nullopt;
    }
    const uint32_t rows = (k_tiles + k_groups - 1) / k_groups;
    const uint32_t block = std::min(k_block, rows);
    const uint32_t blocks = (rows + block - 1) / block;
    const uint32_t owned = (columns + k_groups - 1) / k_groups;
    const uint64_t partial_tile_bytes = fp32_dest_acc ? 4096 : 2048;
    const uint64_t weight_page_bytes = (weight_tile_bytes + 63) / 64 * 64;
    uint64_t bytes = (uint64_t) blocks * block * act_tile_bytes +
        (two_streams ? 2ull : 1ull) * (two_streams ? 3u : 5u) * block * pass_columns * weight_page_bytes +
        (uint64_t) owned * out_tile_bytes;
    if (!fp32_dest_acc && k_groups == 1) {
        bytes += owned * partial_tile_bytes;
    }
    if (k_groups > 1) {
        bytes += (uint64_t) pass_columns * partial_tile_bytes + (uint64_t) k_groups * owned * partial_tile_bytes;
    }
    return bytes + (uint64_t) in0_shard_tiles * act_tile_bytes + (uint64_t) per_core_N * out_tile_bytes;
}

// nullopt: fewer than 2 workers, more work items than the grid or the factory's role table holds, or no fit in the L1
// above the live buffers. The K block is 4 tiles (ttnn's tuned decode block for the pipeline); the activation and
// result layouts are the single-reader plan's, so an L1 handoff lands in place either way.
inline std::optional<ggml_metalium_dram_sharded_pipeline_plan> ggml_metalium_dram_sharded_pipeline_plan_for(
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t banks,
    uint32_t workers_per_bank,
    bool two_streams,
    uint32_t grid_cores,
    uint32_t in0_shard_tiles,
    uint32_t per_core_N,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes)
{
    constexpr uint32_t k_block = 4;
    if (workers_per_bank < 2 || banks == 0 || n_tiles == 0) {
        return std::nullopt;
    }
    const uint32_t shard = (n_tiles + banks - 1) / banks;
    const uint32_t banks_used = (n_tiles + shard - 1) / shard;
    if ((uint64_t) workers_per_bank * banks_used > grid_cores || workers_per_bank * banks_used >= 256) {
        return std::nullopt;
    }
    const auto bytes = ggml_metalium_dram_sharded_pipeline_l1_bytes(k_tiles, shard, workers_per_bank, k_block, two_streams,
        act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_dest_acc, in0_shard_tiles, per_core_N);
    if (!bytes.has_value() || *bytes > ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes)) {
        return std::nullopt;
    }
    return ggml_metalium_dram_sharded_pipeline_plan{workers_per_bank, k_block};
}

// GGML_METALIUM_DECODE_SHARD_TUNE: the one-tile-row DRAM-sharded plan picked from the shape (K, N, the store's tile, the
// activation's arriving layout) instead of the 32-core, 32-K-block plan; it also takes the weights the store otherwise
// leaves interleaved (N no wider than the grid) or on the bank-stream program (too few K blocks). Measured on Blackhole
// (8 banks, 11x10): two readers a bank where the bank shard splits evenly; a narrow result (N <= 4 tiles a bank) or one of
// at most 128 tiles whose activation arrives width-sharded in L1 reads it in place; any other activation is copied onto the
// widest rectangular grid of at most 80 cores, not two rows, whose shard keeps 4 or more K tiles a core (any shard when
// N >= 160 tiles);
// a K block of at most twice the activation shard, at most 8 tiles (32 for a narrow result; 12 put Qwen3-8B's BF4 down
// on a bimodal 64/68 µs) and 80 KiB of weight a worker per block, with at least 16 K blocks (4 for a narrow result).
// Refused (the default plan keeps the weight), from profiled decode tokens: a narrow result of fewer than 4 tiles a bank
// (Qwen3.6-35B-A3B's 512-wide k/v/shared-expert and 32-wide alpha: the store's activation and result copies cost more than
// the 1D program, +6 to +80 µs a token each); any other result no wider than the grid (GLM-4.7-Flash's and Qwen3.6's
// attention output: the 1D program keeps the residual add fused, the store adds it and two copies back, +105 / +116 µs);
// K and N both under 128 tiles (GLM-4.7-Flash's shared expert ran 20-45 % slower than the 1D program).
struct ggml_metalium_decode_shard_plan {
    ggml_metalium_dram_sharded_plan plan;
    bool in_place;   // the activation's arriving layout is the plan's (in0_rows / in0_cols then describe nothing)
};

// The rows of a `cores` grid laid out row-major from (0, 0) (the fewest that fit the grid's width), or 0.
inline uint32_t ggml_metalium_decode_shard_rows(uint32_t cores, uint32_t grid_x, uint32_t grid_y)
{
    for (uint32_t r = 1; r <= grid_y; r++) {
        if (cores % r == 0 && cores / r <= grid_x) {
            return r;
        }
    }
    return 0;
}

inline std::optional<ggml_metalium_decode_shard_plan> ggml_metalium_decode_shard_plan_for(
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t banks,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t arrived_cores,   // cores of a width-sharded L1 activation (K / its shard width), 0 when it arrives otherwise
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    uint32_t out_shard_given = 0)
{
    constexpr uint32_t max_cores = 80, block_bytes_max = 80 * 1024, narrow_tiles_a_bank = 4, in_place_max_n = 128;
    if (k_tiles == 0 || n_tiles == 0 || banks == 0 || grid_x == 0 || grid_y == 0 ||
        (out_shard_given != 0 && (n_tiles + out_shard_given - 1) / out_shard_given > grid_x * grid_y)) {
        return std::nullopt;
    }
    const uint32_t shard = (n_tiles + banks - 1) / banks;
    const uint32_t readers = shard % 2 == 0 && ggml_metalium_dram_sharded_readers_split(n_tiles, banks, 2, shard) ? 2u : 1u;
    if (!ggml_metalium_dram_sharded_readers_split(n_tiles, banks, readers, shard)) {
        return std::nullopt;
    }
    const uint32_t per_reader = shard / readers;
    const bool narrow = shard <= narrow_tiles_a_bank;
    if (narrow ? shard < narrow_tiles_a_bank : (n_tiles <= grid_x * grid_y || (k_tiles < 128 && n_tiles < 128))) {
        return std::nullopt;
    }
    const bool arrived = arrived_cores != 0 && k_tiles % arrived_cores == 0 && arrived_cores <= grid_x * grid_y;
    uint32_t cores = 0;
    bool in_place = false;
    if (arrived && (narrow || n_tiles <= in_place_max_n)) {
        cores = arrived_cores;
        in_place = true;
    } else if (narrow) {
        for (uint32_t c = std::min(grid_x, k_tiles); c >= 1 && cores == 0; --c) {
            if (k_tiles % c == 0) {
                cores = c;
            }
        }
    } else {
        for (uint32_t c = std::min(max_cores, grid_x * grid_y); c >= 1 && cores == 0; --c) {
            const uint32_t r = ggml_metalium_decode_shard_rows(c, grid_x, grid_y);
            // two-row grids (16, 20 cores) measured 10-30 % slower than one row or four and more
            if (k_tiles % c == 0 && r != 0 && r != 2 && (k_tiles / c >= 4 || n_tiles >= 160)) {
                cores = c;
            }
        }
    }
    const uint32_t rows = in_place ? 1u : ggml_metalium_decode_shard_rows(cores, grid_x, grid_y);
    if (cores == 0 || rows == 0) {
        return std::nullopt;
    }
    const uint32_t in0_shard = k_tiles / cores;
    const uint32_t min_blocks = narrow ? 4u : 16u;
    const uint32_t per_core_N = out_shard_given != 0 ? out_shard_given : (n_tiles + cores - 1) / cores;
    const uint32_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    for (uint32_t w = std::min({2 * in0_shard, narrow ? 32u : 8u, k_tiles}); w >= 1; --w) {
        if (k_tiles % w != 0 || (in0_shard % w != 0 && w % in0_shard != 0) || k_tiles / w < std::min(min_blocks, k_tiles) ||
            (w > 1 && (uint64_t) per_reader * w * weight_tile_bytes > block_bytes_max) ||
            ggml_metalium_dram_sharded_l1_bytes(per_reader, in0_shard, w, per_core_N, act_tile_bytes, weight_tile_bytes,
                                                out_tile_bytes, fp32_dest_acc) > budget) {
            continue;
        }
        // a 1-tile K block reads too little a block to pay (measured 1.7-4x slower); only a narrow result takes it
        if (w == 1 && !narrow) {
            return std::nullopt;
        }
        return ggml_metalium_decode_shard_plan{{readers, shard, rows, cores / rows, w, per_core_N}, in_place};
    }
    return std::nullopt;
}

// A result handed to the next width-sharded L1 program stays in L1 (the decode_l1_handoffs path) instead of a DRAM
// round trip; it is laid out for one reader kind, and a reader of another layout copies it once.
enum class ggml_metalium_handoff_reader : uint8_t {
    norm,     // the sharded norm's plan (ggml_metalium_norm_shard_plan_for), row-major from core (0, 0)
    matmul,   // the DRAM-sharded matmul's first activation grid: as many cores row-major from core (0, 0) for a matmul's
              // result, the grid itself for an elementwise one (DRAM where its operands are in another L1 layout)
};

inline uint32_t ggml_metalium_handoff_shard_tiles(
    ggml_metalium_handoff_reader reader,
    uint32_t width_tiles,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t norm_max_cores)
{
    if (reader == ggml_metalium_handoff_reader::norm) {
        const auto plan = ggml_metalium_norm_shard_plan_for(1, width_tiles, false, grid_x, grid_y, norm_max_cores, 2048, 2048, 0,
                                                            0, true, std::numeric_limits<uint32_t>::max());
        return plan.has_value() ? plan->block_w : 0;
    }
    const auto grids = ggml_metalium_dram_sharded_in0_grids(width_tiles, grid_x, grid_y);
    return grids.empty() ? 0 : width_tiles / (grids.front().rows * grids.front().cols);
}

struct ggml_metalium_l1_handoff_plan {
    std::unordered_map<const ggml_tensor *, ggml_metalium_handoff_reader> producers;
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> release_after;
    bool gguf_reads = false;   // a handoff is read in place by a GGUF op (norm_gguf_handoff)
    // the producers norm_gguf_handoff makes: read in place by a GGUF op, or live across one (dropped without it)
    std::unordered_set<const ggml_tensor *> gguf_kept;
    bool narrow_reads = false; // a norm handoff is read in place by a narrow DRAM-sharded store (norm_narrow_handoff)
    // the producers norm_narrow_handoff makes: norm results read in place by a narrow store
    std::unordered_set<const ggml_tensor *> narrow_kept;
};

inline bool ggml_metalium_reads_activation_from_dram(const ggml_tensor * node,
                                                     const std::function<bool(const ggml_tensor *)> & holds_gguf)
{
    return (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] != nullptr &&
        holds_gguf(node->src[0]);
}

// A producer is a computed one-tile-row node stored whole (no input or output flag, no view, every use inside this
// graph) whose lowering can leave its result sharded, read in place by a matmul activation, an RMS norm, or an ADD or
// split GLU that is itself a producer. The layout is its first reader's and its last reader ends the handoff; nodes are
// decided last to first. A matmul weight counts only where the store takes it by width. dram_reader consumers read from
// DRAM in any layout: no handoff stays live across one. With gguf_reads (norm_gguf_handoff) a DRAM reader is a GGUF op
// whose collector reads its activation through any accessor layout: a norm result is read in place by it (in the norm's
// own shards) and handoffs stay live across such readers, the op's buffers taking the L1 below them (or the handoffs giving
// way at run time). With narrow_reads (norm_narrow_handoff) a norm result is read in place, in the norm's own shards, by a
// matmul over a weight no wider than the grid (the narrow DRAM-sharded store reads an arrived width-sharded activation on
// its cores); where the store does not take it at run time the matmul reads the handoff's one DRAM copy.
inline ggml_metalium_l1_handoff_plan ggml_metalium_plan_l1_handoffs(
    const ggml_cgraph * graph,
    bool matmul_reads,
    bool norm_reads,
    uint32_t grid_cores,
    const std::function<bool(const ggml_tensor *)> & inert,
    const std::function<const char *(const ggml_tensor *)> & planned_lowering,
    const std::function<int32_t(const ggml_tensor *)> & global_uses,
    const std::function<bool(const ggml_tensor *)> & dram_reader = {},
    bool gguf_reads = false,
    bool narrow_reads = false,
    const std::function<void(const ggml_tensor *, const char *)> & why = {})
{
    ggml_metalium_l1_handoff_plan plan;
    if (!matmul_reads && !norm_reads) {
        return plan;
    }
    ggml_cgraph * nodes = const_cast<ggml_cgraph *>(graph);   // the graph API takes a mutable graph; nothing is written
    const int n_nodes = ggml_graph_n_nodes(nodes);
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<const ggml_tensor *, int>>> readers;   // (reader, source slot)
    std::unordered_set<const ggml_tensor *> viewed;
    const auto from_dram = [&](const ggml_tensor * t) { return dram_reader && dram_reader(t); };
    std::unordered_map<const ggml_tensor *, int> position;
    std::vector<int> dram_readers_before(n_nodes + 1, 0);   // the DRAM readers among nodes [0, i)
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node(nodes, i);
        position[node] = i;
        dram_readers_before[i + 1] = dram_readers_before[i] +
            (ggml_metalium_node_computes(node) && !inert(node) && from_dram(node) ? 1 : 0);
        if (node->view_src != nullptr) {
            viewed.insert(node->view_src);
        }
        const bool alias = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                readers[node->src[j]].emplace_back(node, j);
                if (alias) {
                    viewed.insert(node->src[j]);
                }
            }
        }
    }
    // one tile row (32 rows) at most; a weight leaf of whole 32 x 32 tiles wider than the grid takes the DRAM-sharded
    // store
    const auto one_row = [](const ggml_tensor * t) { return t->ne[1] <= 32 && t->ne[2] == 1 && t->ne[3] == 1; };
    const auto weight_leaf = [grid_cores](const ggml_tensor * w) {
        return w != nullptr && w->op == GGML_OP_NONE && w->view_src == nullptr && w->ne[0] % 32 == 0 && w->ne[1] % 32 == 0 &&
            w->ne[2] == 1 && w->ne[3] == 1 && w->ne[1] / 32 > grid_cores;
    };
    const auto lowered_as = [&](const ggml_tensor * t, const char * name) {
        const char * lowering = planned_lowering(t);
        return name == nullptr ? lowering == nullptr : lowering != nullptr && std::strcmp(lowering, name) == 0;
    };
    const auto equal_add = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_ADD && !inert(t) && ggml_are_same_shape(t->src[0], t->src[1]) &&
            (lowered_as(t, nullptr) || (matmul_reads && lowered_as(t, "linear") &&
                                        ((t->src[0]->op == GGML_OP_MUL_MAT && weight_leaf(t->src[0]->src[0])) ||
                                         (t->src[1]->op == GGML_OP_MUL_MAT && weight_leaf(t->src[1]->src[0])))));
    };
    const auto split_glu = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_GLU && t->src[1] != nullptr && !inert(t) && lowered_as(t, nullptr);
    };
    const auto rms = [](const ggml_tensor * t) { return t != nullptr && t->op == GGML_OP_RMS_NORM; };
    const auto stores_sharded = [&](const ggml_tensor * t) {
        switch (t->op) {
            case GGML_OP_MUL_MAT:
                return matmul_reads && (lowered_as(t, nullptr) || lowered_as(t, "gated_ffn_l1")) && weight_leaf(t->src[0]) &&
                    !from_dram(t);
            case GGML_OP_UNARY:
                return matmul_reads && lowered_as(t, "activation") && t->src[0]->op == GGML_OP_MUL_MAT &&
                    weight_leaf(t->src[0]->src[0]);
            case GGML_OP_RMS_NORM:
                return norm_reads && lowered_as(t, nullptr);
            case GGML_OP_MUL:
                return (norm_reads && lowered_as(t, "norm_weight") && (rms(t->src[0]) || rms(t->src[1]))) ||
                    (matmul_reads && lowered_as(t, "mul_activation") && ggml_are_same_shape(t->src[0], t->src[1]));
            case GGML_OP_ADD:
                return equal_add(t) || (norm_reads && (lowered_as(t, "norm_affine") || lowered_as(t, "norm_residual")) &&
                                        ((t->src[0]->op == GGML_OP_MUL && (rms(t->src[0]->src[0]) || rms(t->src[0]->src[1]))) ||
                                         (t->src[1]->op == GGML_OP_MUL && (rms(t->src[1]->src[0]) || rms(t->src[1]->src[1])))));
            case GGML_OP_GLU:
                return split_glu(t);
            default:
                return false;
        }
    };
    const auto only_reader = [&](const ggml_tensor * t) -> const ggml_tensor * {
        const auto it = readers.find(t);
        return it == readers.end() || it->second.size() != 1 ? nullptr : it->second.front().first;
    };
    const auto matmul_in_place = [&](const ggml_tensor * mm) {
        if (mm->op != GGML_OP_MUL_MAT || !matmul_reads || !weight_leaf(mm->src[0]) || !one_row(mm) || from_dram(mm)) {
            return false;
        }
        if (!inert(mm)) {
            return true;
        }
        const ggml_tensor * root = only_reader(mm);
        if (root != nullptr && root->op == GGML_OP_GLU && inert(root)) {
            root = only_reader(root);
            return root != nullptr && lowered_as(root, "gated_ffn_l1");
        }
        return root != nullptr && (lowered_as(root, "linear") || lowered_as(root, "gated_ffn_l1") ||
                                   (root->op == GGML_OP_UNARY && root->src[0] == mm && lowered_as(root, "activation")));
    };
    // a norm's result (the norm, its weight MUL, its affine or residual ADD), kept in the norm's shards
    const auto norm_result = [&](const ggml_tensor * t) {
        return norm_reads && ((t->op == GGML_OP_RMS_NORM && lowered_as(t, nullptr)) ||
                              (t->op == GGML_OP_MUL && lowered_as(t, "norm_weight")) ||
                              (t->op == GGML_OP_ADD && (lowered_as(t, "norm_affine") || lowered_as(t, "norm_residual"))));
    };
    const auto gguf_in_place = [&](const ggml_tensor * mm) {
        return gguf_reads && mm->op == GGML_OP_MUL_MAT && one_row(mm) && from_dram(mm) && !inert(mm);
    };
    // a weight leaf of whole tiles no wider than the grid: the narrow DRAM-sharded store's
    const auto narrow_in_place = [&](const ggml_tensor * mm) {
        const ggml_tensor * w = mm->src[0];
        return narrow_reads && mm->op == GGML_OP_MUL_MAT && one_row(mm) && !from_dram(mm) && !inert(mm) &&
            lowered_as(mm, nullptr) && w != nullptr && w->op == GGML_OP_NONE && w->view_src == nullptr && w->ne[0] % 32 == 0 &&
            w->ne[1] % 32 == 0 && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[1] / 32 <= grid_cores;
    };
    const auto last_readers = ggml_metalium_release_last_readers(graph, inert);
    const auto dram_reader_while_live = [&](const ggml_tensor * node, int index) {
        const auto last = last_readers.find(node);
        if (last == last_readers.end()) {
            return false;
        }
        const auto end = position.find(last->second);
        return end != position.end() && end->second > index &&
            dram_readers_before[end->second + 1] - dram_readers_before[index + 1] > 0;
    };
    for (int i = n_nodes - 1; i >= 0; i--) {
        const ggml_tensor * node = ggml_graph_node(nodes, i);
        const auto found = readers.find(node);
        // `why` (diagnosis): each computed one-row node that is no producer, with the first condition that refused it
        const auto refuse = [&](const char * reason) { if (why) why(node, reason); };
        if (!ggml_metalium_node_computes(node) || inert(node) || !one_row(node) || found == readers.end()) {
            continue;
        }
        if ((node->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) != 0 || node->view_src != nullptr || viewed.count(node) != 0) {
            refuse("an input, output, view or viewed tensor");
            continue;
        }
        if (global_uses(node) != static_cast<int32_t>(found->second.size())) {
            refuse("read outside this graph");
            continue;
        }
        if (!stores_sharded(node)) {
            refuse("its lowering does not store sharded");
            continue;
        }
        if (!gguf_reads && dram_reader_while_live(node, i)) {
            refuse("a DRAM (GGUF) reader runs while it would be live");
            continue;
        }
        bool by_gguf = gguf_reads && dram_reader_while_live(node, i);
        bool by_narrow = false;
        std::optional<ggml_metalium_handoff_reader> layout;
        for (const auto & [reader, slot] : found->second) {
            if (slot == 1 && matmul_in_place(reader)) {
                layout = ggml_metalium_handoff_reader::matmul;
            } else if (slot == 1 && gguf_in_place(reader) && norm_result(node)) {
                layout = ggml_metalium_handoff_reader::norm;
                plan.gguf_reads = true;
                by_gguf = true;
            } else if (slot == 1 && narrow_in_place(reader) && norm_result(node)) {
                layout = ggml_metalium_handoff_reader::norm;
                plan.narrow_reads = true;
                by_narrow = true;
            } else if (reader->op == GGML_OP_RMS_NORM && norm_reads) {
                layout = ggml_metalium_handoff_reader::norm;
            } else if (const auto passed = plan.producers.find(reader);
                       passed != plan.producers.end() && (equal_add(reader) || split_glu(reader))) {
                layout = passed->second;
            }
            if (layout.has_value()) {
                plan.producers.emplace(node, *layout);
                if (by_gguf) {
                    plan.gguf_kept.insert(node);
                }
                if (by_narrow) {
                    plan.narrow_kept.insert(node);
                }
                break;
            }
        }
        if (!layout.has_value()) {
            refuse("no reader takes it in place");
        }
    }
    std::unordered_map<const ggml_tensor *, ggml_metalium_handoff_reader> ended;
    for (const auto & [producer, reader] : last_readers) {
        if (const auto it = plan.producers.find(producer); it != plan.producers.end()) {
            plan.release_after[reader].push_back(producer);
            ended.insert(*it);
        }
    }
    plan.producers = std::move(ended);
    return plan;
}

inline bool ggml_metalium_glu_row_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::glu_row, admission,
        "the one-row SWIGLU program is switched off (GGML_METALIUM_GLU_ROW=0)", reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_depth_mix_inplace_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::depth_mix_inplace, admission,
        "the depth mix reading its states in place is switched off (GGML_METALIUM_DEPTH_MIX_INPLACE=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_depth_mix_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::depth_mix_rows, admission,
        "the prompt-chunk depth mix program is switched off (GGML_METALIUM_DEPTH_MIX_ROWS=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_rel_bias_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rel_bias_rows, admission,
        "the prompt-chunk relative-position mask program is switched off (GGML_METALIUM_REL_BIAS_ROWS=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_short_conv_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::short_conv_rows, admission,
        "the prompt-chunk short convolution program is switched off (GGML_METALIUM_SHORT_CONV_ROWS=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_qkvr_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::qkvr_rows, admission,
        "the prompt-chunk attention input program is switched off (GGML_METALIUM_QKVR_ROWS=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_attn_step_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attn_step, admission,
        "the one-token attention program is switched off (GGML_METALIUM_ATTN_STEP=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_attn_inputs_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    const char * unused = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attn_inputs, admission,
        "the one-token attention input program is switched off (GGML_METALIUM_ATTN_INPUTS=0)",
        reason != nullptr ? reason : &unused);
}

inline bool ggml_metalium_norm_narrow_handoff_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::norm_narrow_handoff, admission,
        "norm results read by narrow DRAM-sharded stores are copied to DRAM (GGML_METALIUM_NORM_NARROW_HANDOFF=0)", reason);
}

inline bool ggml_metalium_norm_gguf_handoff_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::norm_gguf_handoff, admission,
        "norm results read by GGUF ops are stored in DRAM (GGML_METALIUM_NORM_GGUF_HANDOFF=0)", reason);
}

inline bool ggml_metalium_l1_handoffs_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_l1_handoffs, admission,
        "the one-row decode results are stored in DRAM (GGML_METALIUM_L1_HANDOFFS=0)", reason);
}

// The store replaces the decode 1D program, so it needs that program's decode_matmul_l1_blocks verdict too. A weight no
// wider than the grid already has a core per column in the 1D program.
inline bool ggml_metalium_dram_sharded_store_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        uint32_t n_tiles,
        uint32_t grid_cores,
        const char ** reason)
{
    if (n_tiles <= grid_cores) {
        *reason = "the weight is no wider than the grid: the 1D program gives each of its columns a core";
        return false;
    }
    if (!ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::decode_matmul_l1_blocks)) {
        *reason = ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::decode_matmul_l1_blocks);
        return false;
    }
    return ggml_metalium_dense_decode_switch_admits(switch_setting, ggml_metalium_arch_path::decode_matmul_dram_sharded, admission,
        "the DRAM-sharded weight store is switched off (GGML_METALIUM_DECODE_MATMUL_DRAM_SHARDED=0)", reason);
}

// GGML_METALIUM_DECODE_MATMUL_SPLIT_K: a weight of a few tile columns stored as S K-groups [1, S, N, K / S], read by
// one batched matmul whose batch s takes K-group s on its own core; the S FP32 partials are then summed. The 1D program
// is bound by one core multicasting the whole activation.
struct ggml_metalium_split_k_plan {
    uint32_t groups;
    uint32_t in0_block_w;
    uint32_t out_subblock_w;
};

constexpr uint32_t GGML_METALIUM_SPLIT_K_PARTIAL_TILE_BYTES = 4096;   // FLOAT32 partials

// Only a weight of a few columns split into more groups than it has columns gains; from 4 columns the 1D program's
// column cores already share the read.
constexpr uint32_t GGML_METALIUM_SPLIT_K_MAX_N_TILES = 3;

inline uint64_t ggml_metalium_split_k_l1_bytes(
    uint32_t n_tiles, uint32_t in0_block_w, uint32_t act_tile_bytes, uint32_t weight_tile_bytes)
{
    return 2ull * in0_block_w * (act_tile_bytes + (uint64_t) n_tiles * weight_tile_bytes) +
        2ull * n_tiles * GGML_METALIUM_SPLIT_K_PARTIAL_TILE_BYTES;
}

// nullopt: the matmul keeps its other programs. S: the largest divisor of the K tiles with N tiles < S <= grid_cores,
// at least 4 K tiles a group, FP32 partials of at most a quarter of the weight's bytes. K block: the widest divisor of
// a group's K that leaves two blocks and fits the L1 budget.
inline std::optional<ggml_metalium_split_k_plan> ggml_metalium_split_k_matmul_plan(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t grid_cores,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_budget_bytes,
    uint32_t max_n_tiles = GGML_METALIUM_SPLIT_K_MAX_N_TILES)
{
    if (m_tiles != 1 || n_tiles == 0 || n_tiles > std::min(max_n_tiles, grid_cores) ||
        act_tile_bytes < weight_tile_bytes) {
        return std::nullopt;
    }
    for (uint32_t groups = std::min(grid_cores, k_tiles / 4); groups > n_tiles; --groups) {
        if (k_tiles % groups != 0 ||
            4ull * groups * GGML_METALIUM_SPLIT_K_PARTIAL_TILE_BYTES > (uint64_t) k_tiles * weight_tile_bytes) {
            continue;
        }
        const uint32_t group_k = k_tiles / groups;
        for (uint32_t w = group_k / 2; w >= 1; --w) {
            if (group_k % w == 0 &&
                ggml_metalium_split_k_l1_bytes(n_tiles, w, act_tile_bytes, weight_tile_bytes) <= l1_budget_bytes) {
                return ggml_metalium_split_k_plan{groups, w, ggml_metalium_decode_matmul_out_subblock_w(n_tiles, fp32_dest_acc)};
            }
        }
        return std::nullopt;   // the one-tile K block does not fit: no group count changes that
    }
    return std::nullopt;
}

inline bool ggml_metalium_split_k_store_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_matmul_split_k, admission,
        "the split-K weight store is switched off (GGML_METALIUM_DECODE_MATMUL_SPLIT_K=0)", reason);
}

// gdn_ab_split_k (GGML_METALIUM_GDN_AB_SPLIT_K): the fused GDN layer's merged alpha / b store [2 P, K] (a few tile columns)
// as S K-groups [1, S, 2 P, K / S], read by one batched matmul whose batch s takes group s on its own core; the S FLOAT32
// partials are then summed. Unlike the general split-K store no column cap (4 tiles at H_v 48): S is `groups` where it
// divides the K tiles within the grid, else the largest divisor with at least GGML_METALIUM_GDN_AB_SPLIT_K_GROUP_K K tiles
// a group. K block: the widest divisor of a group's K that leaves two blocks and fits the L1 budget.
constexpr uint32_t GGML_METALIUM_GDN_AB_SPLIT_K_GROUP_K = 8;

inline std::optional<ggml_metalium_split_k_plan> ggml_metalium_gdn_ab_split_k_plan(
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t grid_cores,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    bool fp32_dest_acc,
    uint32_t l1_budget_bytes,
    uint32_t groups)
{
    if (n_tiles == 0 || n_tiles > 8 || k_tiles < 2) {
        return std::nullopt;
    }
    if (groups != 0 && (groups < 2 || groups > grid_cores || k_tiles % groups != 0)) {
        groups = 0;
    }
    for (uint32_t g = std::min(grid_cores, k_tiles / GGML_METALIUM_GDN_AB_SPLIT_K_GROUP_K); groups == 0 && g >= 2; --g) {
        if (k_tiles % g == 0) {
            groups = g;
        }
    }
    if (groups == 0) {
        return std::nullopt;
    }
    const uint32_t group_k = k_tiles / groups;
    for (uint32_t w = std::max<uint32_t>(group_k / 2, 1); w >= 1; --w) {
        if (group_k % w == 0 &&
            ggml_metalium_split_k_l1_bytes(n_tiles, w, act_tile_bytes, weight_tile_bytes) <= l1_budget_bytes) {
            return ggml_metalium_split_k_plan{groups, w, ggml_metalium_decode_matmul_out_subblock_w(n_tiles, fp32_dest_acc)};
        }
    }
    return std::nullopt;
}

inline bool ggml_metalium_gdn_ab_split_k_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_ab_split_k, admission,
        "the fused GDN layer's split-K alpha / b matmul is switched off (GGML_METALIUM_GDN_AB_SPLIT_K=0)", reason);
}

inline const char * ggml_metalium_hc_gate_fold_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_gate_fold, admission,
        "the hyper-connection gate folds are switched off (GGML_METALIUM_HC_GATE_FOLD=0)", &reason) ? nullptr : reason;
}

inline bool ggml_metalium_rms_norm_scale_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rms_norm_scale, admission,
        "the scale folded into the RMS norm's weight is switched off (GGML_METALIUM_RMS_NORM_SCALE=0)", reason);
}

inline bool ggml_metalium_add_activation_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::add_activation, admission,
        "the activation folded into its ADD is switched off (GGML_METALIUM_ADD_ACTIVATION=0)", reason);
}

inline bool ggml_metalium_moe_combine_chain_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::moe_combine_chain, admission,
        "the ADD after the slot sum is kept apart (GGML_METALIUM_MOE_COMBINE_CHAIN=0)", reason);
}

inline const char * ggml_metalium_sibling_matmul_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::sibling_matmul_merge, admission,
        "the sibling matmul merge is switched off (GGML_METALIUM_SIBLING_MATMUL_MERGE=0)", &reason) ? nullptr : reason;
}

// wide, narrow: 2-D weight leaves of one K, activation at most one tile row, wide weight whole tiles of N, narrow at
// most one tile of N.
inline const char * ggml_metalium_sibling_matmul_shape_refusal(const ggml_tensor * wide, const ggml_tensor * narrow)
{
    constexpr int64_t tile = 32;
    if (wide == nullptr || narrow == nullptr || wide == narrow || wide->op != GGML_OP_MUL_MAT || narrow->op != GGML_OP_MUL_MAT) {
        return "not two MUL_MATs";
    }
    const ggml_tensor * x = wide->src[1];
    if (x == nullptr || narrow->src[1] != x) {
        return "the MUL_MATs read different activations";
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] > tile || x->ne[0] % tile != 0) {
        return "the activation is more than one tile row or not whole tiles of K";
    }
    for (const ggml_tensor * w : { wide->src[0], narrow->src[0] }) {
        if (w == nullptr || w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0]) {
            return "a weight is not a 2-D leaf over the activation's K";
        }
    }
    if (wide->src[0]->ne[1] % tile != 0 || narrow->src[0]->ne[1] > tile) {
        return "the wide weight is not whole tiles of N or the narrow one is wider than a tile";
    }
    return nullptr;
}

inline const char * ggml_metalium_hc_stream_weight_tiles_refusal(ggml_metalium_arch_switch switch_setting,
                                                                 const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_stream_weight_tiles, admission,
        "the per-stream weight tiles are switched off (GGML_METALIUM_HC_STREAM_WEIGHT_TILES=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_stream_norm_weight_refusal(ggml_metalium_arch_switch switch_setting,
                                                                const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_stream_norm_weight, admission,
        "the one-program stream norm and weight are switched off (GGML_METALIUM_HC_STREAM_NORM_WEIGHT=0)", &reason) ? nullptr
                                                                                                                  : reason;
}

inline const char * ggml_metalium_hc_stream_norm_split_refusal(ggml_metalium_arch_switch switch_setting,
                                                               const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_stream_norm_split, admission,
        "the split stream norm is switched off (GGML_METALIUM_HC_STREAM_NORM_SPLIT=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_stream_post_refusal(ggml_metalium_arch_switch switch_setting,
                                                         const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_stream_post, admission,
        "the one-program stream post is switched off (GGML_METALIUM_HC_STREAM_POST=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_up_mix_refusal(ggml_metalium_arch_switch switch_setting,
                                                    const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_up_mix, admission,
        "the up projection folded into the stream mix is switched off (GGML_METALIUM_HC_UP_MIX=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_up_mix_balance_refusal(ggml_metalium_arch_switch switch_setting,
                                                            const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_up_mix_balance, admission,
        "hc_up_mix's balanced split is switched off (GGML_METALIUM_HC_UP_MIX_BALANCE=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_stream_mix_refusal(ggml_metalium_arch_switch switch_setting,
                                                        const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_stream_mix, admission,
        "the one-program stream mix is switched off (GGML_METALIUM_HC_STREAM_MIX=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_prefill_sibling_matmul_refusal(ggml_metalium_arch_switch switch_setting,
                                                                 const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sibling_matmul, admission,
        "the prefill sibling matmul merge is switched off (GGML_METALIUM_PREFILL_SIBLING_MATMUL=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_prefill_sibling_matmul_shape_refusal(const ggml_tensor * wide, const ggml_tensor * narrow)
{
    constexpr int64_t tile = 32;
    if (wide == nullptr || narrow == nullptr || wide == narrow || wide->op != GGML_OP_MUL_MAT || narrow->op != GGML_OP_MUL_MAT) {
        return "not two MUL_MATs";
    }
    const ggml_tensor * x = wide->src[1];
    if (x == nullptr || narrow->src[1] != x) {
        return "the MUL_MATs read different activations";
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] <= tile || x->ne[0] % tile != 0) {
        return "the activation is not 2-D rows of more than one tile row in whole tiles of K";
    }
    for (const ggml_tensor * w : { wide->src[0], narrow->src[0] }) {
        if (w == nullptr || w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0]) {
            return "a weight is not a 2-D leaf over the activation's K";
        }
    }
    if (wide->src[0]->ne[1] % tile != 0 || narrow->src[0]->ne[1] > tile) {
        return "the wide weight is not whole tiles of N or the narrow one is wider than a tile";
    }
    return nullptr;
}

inline const char * ggml_metalium_stream_block_matmul_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::stream_block_matmul, admission,
        "the stream-block matmul is switched off (GGML_METALIUM_STREAM_BLOCK_MATMUL=0)", &reason) ? nullptr : reason;
}

// Stream count S of a MUL_MAT whose activation is a RESHAPE to [K, 1] of a contiguous [K / S, S] tensor, 2 <= S <= 32
// (rows share one tile row), K / S whole tiles, weight a 2-D leaf over K; 0 otherwise. Row s meets only K-group s of
// the weight.
inline int64_t ggml_metalium_stream_block_groups(const ggml_tensor * mul_mat)
{
    constexpr int64_t tile = 32;
    if (mul_mat == nullptr || mul_mat->op != GGML_OP_MUL_MAT || mul_mat->src[0] == nullptr || mul_mat->src[1] == nullptr) {
        return 0;
    }
    const ggml_tensor * w = mul_mat->src[0];
    const ggml_tensor * x = mul_mat->src[1];
    const ggml_tensor * rows = x->src[0];
    if (x->op != GGML_OP_RESHAPE || rows == nullptr || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        !ggml_is_contiguous(rows) || rows->ne[2] != 1 || rows->ne[3] != 1 || rows->ne[0] * rows->ne[1] != x->ne[0]) {
        return 0;
    }
    const int64_t groups = rows->ne[1];
    if (groups < 2 || groups > tile || rows->ne[0] % tile != 0 || w->op != GGML_OP_NONE || w->view_src != nullptr ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0]) {
        return 0;
    }
    return groups;
}

// GGML_METALIUM_STREAM_BLOCK_MAX_N: the widest weight (N, its ne[1]) the stream-block matmul takes; 0 takes any width.
inline constexpr int64_t ggml_metalium_stream_block_max_n_default = 1024;

// Whether a stream-block MUL_MAT's weight is too wide for the path: its product is S tile rows of FLOAT32 per output
// column, written and read back by the fold, which for a wide N (gemma-4's attn_output over its 16 heads, N 2560-5376)
// moves more bytes than the weight itself; the plain one-row matmul reads the weight once. The hyper-connection down and
// inject projections it serves are N 4 and 640.
inline const char * ggml_metalium_stream_block_width_refusal(const ggml_tensor * mul_mat, int64_t max_n)
{
    if (max_n > 0 && mul_mat != nullptr && mul_mat->src[0] != nullptr && mul_mat->src[0]->ne[1] > max_n) {
        return "the weight is wider than GGML_METALIUM_STREAM_BLOCK_MAX_N";
    }
    return nullptr;
}

inline const char * ggml_metalium_hc_pre_flat_gate_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_pre_flat_gate, admission,
        "the flat-gate stream mix is switched off (GGML_METALIUM_HC_PRE_FLAT_GATE=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_rows_held_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_rows_held, admission,
        "the token-row hyper-connection layout is switched off (GGML_METALIUM_HC_ROWS_HELD=0)", &reason) ? nullptr : reason;
}

// Stream s of the gate is columns [s x n_embd, (s + 1) x n_embd) of one contiguous row of hc x n_embd values (2 <= hc
// <= 32, n_embd whole tiles); nullptr for any other node.
inline const ggml_tensor * ggml_metalium_hc_pre_flat_gate_source(const ggml_tensor * pre)
{
    constexpr int64_t tile = 32;
    if (!ggml_metalium_admits_dsv4_hc(pre) || pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 ||
        pre->src[0] == nullptr || pre->src[1] == nullptr) {
        return nullptr;
    }
    const ggml_tensor * x = pre->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc = x->ne[1];
    if (x->ne[2] != 1 || x->ne[3] != 1 || hc < 2 || hc > tile || n_embd % tile != 0 || pre->ne[0] != n_embd ||
        pre->ne[1] != 1 || x->type != GGML_TYPE_F32) {
        return nullptr;
    }
    const ggml_tensor * gate = pre->src[1];
    if (gate->op != GGML_OP_RESHAPE || gate->ne[0] != n_embd || gate->ne[1] != hc || gate->ne[2] != 1 || gate->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * source = gate;
    while (source->op == GGML_OP_RESHAPE && source->src[0] != nullptr) {
        source = source->src[0];
    }
    if (source == gate || source->type != GGML_TYPE_F32 || !ggml_is_contiguous(source) || source->ne[0] != hc * n_embd ||
        source->ne[1] != 1 || source->ne[2] != 1 || source->ne[3] != 1) {
        return nullptr;
    }
    return source;
}

inline const char * ggml_metalium_gated_ffn_l1_refusal(ggml_metalium_arch_switch switch_setting, const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_gated_ffn_l1, admission,
        "the gated FFN in L1 is switched off (GGML_METALIUM_GATED_FFN_L1=0)", &reason) ? nullptr : reason;
}

// A die's DRAM peak in bytes per 1000 core cycles: Blackhole 512 GB/s at 1.35 GHz, Wormhole 288 GB/s at 1 GHz.
constexpr uint64_t GGML_METALIUM_BLACKHOLE_DRAM_BYTES_PER_KILOCYCLE = 512000000ull / 1350;
constexpr uint64_t GGML_METALIUM_WORMHOLE_DRAM_BYTES_PER_KILOCYCLE = 288000ull;

// Each reader of a bank multiplies the one-tile-high activation into every weight tile it reads (16 matrix-engine
// cycles a tile and fidelity phase) while the bank serves it at its share of the peak (`dram_bytes_per_kilocycle`);
// where the math is slower than the reads, the 1D program spreads it over the grid.
inline bool ggml_metalium_dram_sharded_reaches_dram(
    uint32_t readers_per_bank,
    uint32_t weight_tile_bytes,
    uint32_t banks,
    uint32_t fidelity_phases,
    uint64_t dram_bytes_per_kilocycle)
{
    return 16ull * fidelity_phases * dram_bytes_per_kilocycle <= 1000ull * readers_per_bank * weight_tile_bytes * banks;
}

// The fewest K blocks (K tiles / in0_block_w) at which the store beats the decode 1D program, by the weight's tile: a
// call pays the first block's read, the last block's math and the result's trip, a share that falls with more blocks.
// BFLOAT4_B wins from fewer.
constexpr uint32_t GGML_METALIUM_DRAM_SHARDED_MIN_K_BLOCKS_BFLOAT4_B = 8;
constexpr uint32_t GGML_METALIUM_DRAM_SHARDED_MIN_K_BLOCKS_WIDER = 24;

inline uint32_t ggml_metalium_dram_sharded_min_k_blocks(uint32_t weight_tile_bytes)
{
    return weight_tile_bytes <= GGML_METALIUM_TILE_BYTES_BFLOAT4_B ? GGML_METALIUM_DRAM_SHARDED_MIN_K_BLOCKS_BFLOAT4_B
                                                                   : GGML_METALIUM_DRAM_SHARDED_MIN_K_BLOCKS_WIDER;
}

inline bool ggml_metalium_dram_sharded_pays(const ggml_metalium_dram_sharded_plan & plan, uint32_t k_tiles, uint32_t weight_tile_bytes)
{
    return plan.in0_block_w != 0 && k_tiles / plan.in0_block_w >= ggml_metalium_dram_sharded_min_k_blocks(weight_tile_bytes);
}

// The bank-stream program's default readers a bank on Blackhole (GGML_METALIUM_BANK_STREAM_READERS).
constexpr uint32_t GGML_METALIUM_BANK_STREAM_BLACKHOLE_READERS = 2;
constexpr uint32_t GGML_METALIUM_BANK_STREAM_BLACKHOLE_WIDE_READERS = 3;

// The default readers a bank on Blackhole for a store of `store_bytes` (all banks): 3 from `wide_bytes` on, else 2.
inline uint32_t ggml_metalium_bank_stream_blackhole_readers(uint64_t store_bytes, uint64_t wide_bytes)
{
    return wide_bytes > 0 && store_bytes >= wide_bytes ? GGML_METALIUM_BANK_STREAM_BLACKHOLE_WIDE_READERS
                                                       : GGML_METALIUM_BANK_STREAM_BLACKHOLE_READERS;
}

struct ggml_metalium_bank_stream_plan {
    uint32_t readers_per_bank;
    uint32_t k_block;   // K rows a block; a reader keeps two blocks in flight
    uint32_t chunk;     // weight columns a read and a destination pass
    uint32_t rows;      // activation tile rows a pass over the weight
};

// nullopt: no reader, or the activation rows and the weight ring overflow the L1 above the live buffers. Two tile rows
// a pass where M is even and they fit, else one; a chunk is the half-sync destination's tiles, at most one NoC burst.
inline std::optional<ggml_metalium_bank_stream_plan> ggml_metalium_bank_stream_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t readers_per_bank,
    uint32_t act_tile_bytes,
    uint32_t weight_page_bytes,
    uint32_t out_tile_bytes,
    bool fp32_dest_acc,
    uint32_t max_read_bytes,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes)
{
    // The most reads a bank keeps in flight over its readers before it slows (K block = the largest divisor of K within
    // it).
    constexpr uint32_t bank_reads_in_flight = 208;
    if (m_tiles == 0 || k_tiles == 0 || readers_per_bank == 0 || weight_page_bytes == 0) {
        return std::nullopt;
    }
    const uint32_t chunk = std::min(fp32_dest_acc ? 4u : 8u, max_read_bytes / weight_page_bytes);
    if (chunk == 0) {
        return std::nullopt;
    }
    uint32_t k_block = std::max(std::min(k_tiles, bank_reads_in_flight / (2 * readers_per_bank)), 1u);
    while (k_tiles % k_block != 0) {
        --k_block;
    }
    const uint32_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    for (uint32_t rows = m_tiles % 2 == 0 ? 2 : 1; rows >= 1; --rows) {
        const uint64_t l1 = (uint64_t) rows * k_tiles * act_tile_bytes + 3ull * k_block * chunk * weight_page_bytes +
            2ull * rows * chunk * out_tile_bytes;
        if (l1 <= budget) {
            return ggml_metalium_bank_stream_plan{readers_per_bank, k_block, chunk, rows};
        }
    }
    return std::nullopt;
}

inline bool ggml_metalium_bank_stream_admitted(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::bank_stream_matmul, admission,
        "the bank-stream program is switched off (GGML_METALIUM_BANK_STREAM_MATMUL=0)", reason);
}

// GGML_METALIUM_DECODE_SHORT_K_BANK_STREAM: on stores a weight wider than the grid DRAM-sharded even when its plan
// streams too few K blocks to pay, where a bank-stream plan fits; off keeps it interleaved.
inline bool ggml_metalium_short_k_bank_stream_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_short_k_bank_stream, admission,
        "the short-K bank-stream store is switched off (GGML_METALIUM_DECODE_SHORT_K_BANK_STREAM=0)", reason);
}

// ttnn's 2D multicast program for more than one tile row over a DRAM-sharded store (IN1_DRAM_WIDTH_SHARDED): columns x
// per_core_N cover N, rows x per_core_M cover M. per_core_N is the shard width (one in1 sender column a bank) except on
// the wide grid.
struct ggml_metalium_dram_sharded_prefill_plan {
    uint32_t columns;
    uint32_t rows;
    uint32_t per_core_M;
    uint32_t out_block_h;
    uint32_t in0_block_w;
    uint32_t out_subblock_h;
    uint32_t out_subblock_w;
    uint32_t per_core_N;
};

// The 2D factory's circular buffers at one output block: in0 and in1 double-buffered per K tile, the output block, and
// a FLOAT32 intermediate under FP32 accumulation into a narrower output.
inline uint64_t ggml_metalium_matmul_2d_cb_bytes(
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t in0_block_w,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc)
{
    const uint64_t interm_tile_bytes = fp32_dest_acc && !fp32_output ? 4096 : 0;
    return 2ull * out_block_h * in0_block_w * act_tile_bytes + 2ull * in0_block_w * out_block_w * weight_tile_bytes +
        (uint64_t) out_block_h * out_block_w * (out_tile_bytes + interm_tile_bytes);
}

// The tallest output block dividing per_core_M whose buffers fit `budget` at the widest K block of 2 to 8 tiles. A
// `k_block_floor` above 2 replaces a plan whose K block is below min(K, floor) with the tallest block reaching it, if
// that keeps at least half the height.
inline std::optional<ggml_metalium_dram_sharded_prefill_plan> ggml_metalium_dram_sharded_prefill_plan_at(
    uint32_t m_tiles,
    uint32_t per_core_M,
    uint32_t k_tiles,
    uint32_t columns,
    uint32_t shard_tiles,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc,
    uint32_t budget,
    uint32_t k_block_floor = 2)
{
    const uint32_t dest_tiles = fp32_dest_acc ? 4 : 8;
    const auto tallest = [&](uint32_t k_min) -> std::optional<ggml_metalium_dram_sharded_prefill_plan> {
        for (uint32_t out_block_h = per_core_M; out_block_h >= 1; --out_block_h) {
            for (uint32_t w = std::min(k_tiles, 8u); w >= k_min && per_core_M % out_block_h == 0; --w) {
                if (k_tiles % w != 0 ||
                    ggml_metalium_matmul_2d_cb_bytes(out_block_h, shard_tiles, w, act_tile_bytes, weight_tile_bytes, out_tile_bytes,
                                                     fp32_output, fp32_dest_acc) > budget) {
                    continue;
                }
                uint32_t sub_h = 1, sub_w = 1;
                for (uint32_t h = 1; h <= out_block_h && h <= dest_tiles; ++h) {
                    for (uint32_t sw = 1; h * sw <= dest_tiles; ++sw) {
                        if (out_block_h % h == 0 && shard_tiles % sw == 0 && h * sw > sub_h * sub_w) {
                            sub_h = h;
                            sub_w = sw;
                        }
                    }
                }
                return ggml_metalium_dram_sharded_prefill_plan{columns, (m_tiles + per_core_M - 1) / per_core_M, per_core_M,
                                                               out_block_h, w, sub_h, sub_w, shard_tiles};
            }
        }
        return std::nullopt;
    };
    const auto plan = tallest(std::min(k_tiles, 2u));
    const uint32_t k_floor = std::min(k_tiles, k_block_floor);
    if (plan.has_value() && plan->in0_block_w < k_floor) {
        const auto floored = tallest(k_floor);
        if (floored.has_value() && 2 * floored->out_block_h >= plan->out_block_h) {
            return floored;
        }
    }
    return plan;
}

// nullopt: no block fits, or more shards than grid columns. One column a shard, min(M tiles, grid rows) rows. A
// one-tile K block handshakes per K tile, so it is refused unless K is one tile. The plan at two tile rows exists
// exactly where one exists at every taller M (a device with more banks than grid columns has none).
inline std::optional<ggml_metalium_dram_sharded_prefill_plan> ggml_metalium_dram_sharded_prefill_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t shard_tiles,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    uint32_t k_block_floor = 2)
{
    const uint32_t columns = shard_tiles == 0 ? 0 : (n_tiles + shard_tiles - 1) / shard_tiles;
    if (m_tiles == 0 || k_tiles == 0 || columns == 0 || columns > grid_x || grid_y == 0) {
        return std::nullopt;
    }
    const uint32_t rows = std::min(m_tiles, grid_y);
    return ggml_metalium_dram_sharded_prefill_plan_at(m_tiles, (m_tiles + rows - 1) / rows, k_tiles, columns, shard_tiles,
        act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_output, fp32_dest_acc,
        ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes), k_block_floor);
}

// Row-blocks plan: the plan above at each per_core_M from the even split up to a quarter above, with the least estimate
// per_core_M x (h + 2) / h (a block of h rows streams the shard per_core_M / h times; a pass costs about two output
// rows' math). The even split wins ties.
inline std::optional<ggml_metalium_dram_sharded_prefill_plan> ggml_metalium_dram_sharded_prefill_row_blocks_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t shard_tiles,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    uint32_t k_block_floor = 2)
{
    std::optional<ggml_metalium_dram_sharded_prefill_plan> best = ggml_metalium_dram_sharded_prefill_plan_for(
        m_tiles, k_tiles, n_tiles, shard_tiles, grid_x, grid_y, act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_output,
        fp32_dest_acc, l1_bank_bytes, l1_reserve_bytes, k_block_floor);
    if (!best.has_value()) {
        return best;
    }
    const uint32_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const uint32_t even_M = best->per_core_M;
    const auto cheaper = [](const ggml_metalium_dram_sharded_prefill_plan & a, const ggml_metalium_dram_sharded_prefill_plan & b) {
        return (uint64_t) a.per_core_M * (a.out_block_h + 2) * b.out_block_h <
            (uint64_t) b.per_core_M * (b.out_block_h + 2) * a.out_block_h;
    };
    for (uint32_t per_core_M = even_M + 1; per_core_M <= std::min(m_tiles, even_M + even_M / 4); ++per_core_M) {
        const auto plan = ggml_metalium_dram_sharded_prefill_plan_at(m_tiles, per_core_M, k_tiles, best->columns, shard_tiles,
            act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_output, fp32_dest_acc, budget, k_block_floor);
        if (plan.has_value() && cheaper(*plan, *best)) {
            best = plan;
        }
    }
    return best;
}

// The (per_core_N, columns) extents of a 2D program over a store of `shard_tiles` columns a bank: one column a shard,
// and with `wide` each distinct ceil(N / c) for c up to the grid columns, rounded up to gcd(shard_tiles, 4).
// DramWidthShardWalker assumes shard width ceil(N / banks), so `wide` adds nothing for a store of another width.
inline std::vector<std::pair<uint32_t, uint32_t>> ggml_metalium_dram_sharded_store_column_extents(
    uint32_t n_tiles,
    uint32_t shard_tiles,
    uint32_t banks,
    uint32_t grid_x,
    bool wide)
{
    std::vector<std::pair<uint32_t, uint32_t>> extents;
    const uint32_t columns = shard_tiles == 0 ? 0 : (n_tiles + shard_tiles - 1) / shard_tiles;
    if (columns == 0 || columns > grid_x) {
        return extents;
    }
    extents.push_back({shard_tiles, columns});
    if (!wide || banks == 0 || shard_tiles != (n_tiles + banks - 1) / banks) {
        return extents;
    }
    const uint32_t align = std::gcd(shard_tiles, 4u);
    for (uint32_t c = columns + 1; c <= std::min(grid_x, n_tiles); ++c) {
        const uint32_t per_core_N = ((n_tiles + c - 1) / c + align - 1) / align * align;
        const uint32_t used = (n_tiles + per_core_N - 1) / per_core_N;
        if (per_core_N < extents.back().first) {
            extents.push_back({per_core_N, used});
        }
    }
    return extents;
}

// Wide-grid plan: the plan over the shard columns (row-blocks where `row_blocks`, else the even split), then at each
// wider column extent the per_core_M from the even split up to a quarter above, with the least estimate per_core_M x
// per_core_N x (h + 2) / h. The shard columns' plan wins ties.
inline std::optional<ggml_metalium_dram_sharded_prefill_plan> ggml_metalium_dram_sharded_prefill_wide_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t shard_tiles,
    uint32_t banks,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    bool row_blocks,
    uint32_t k_block_floor = 2)
{
    std::optional<ggml_metalium_dram_sharded_prefill_plan> best = (row_blocks ? ggml_metalium_dram_sharded_prefill_row_blocks_plan_for
                                                                              : ggml_metalium_dram_sharded_prefill_plan_for)(
        m_tiles, k_tiles, n_tiles, shard_tiles, grid_x, grid_y, act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_output,
        fp32_dest_acc, l1_bank_bytes, l1_reserve_bytes, k_block_floor);
    if (!best.has_value() || grid_y == 0) {
        return best;
    }
    const uint32_t budget = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const auto cheaper = [](const ggml_metalium_dram_sharded_prefill_plan & a, const ggml_metalium_dram_sharded_prefill_plan & b) {
        return (uint64_t) a.per_core_M * a.per_core_N * (a.out_block_h + 2) * b.out_block_h <
            (uint64_t) b.per_core_M * b.per_core_N * (b.out_block_h + 2) * a.out_block_h;
    };
    const uint32_t rows = std::min(m_tiles, grid_y);
    const uint32_t even_M = (m_tiles + rows - 1) / rows;
    const auto extents = ggml_metalium_dram_sharded_store_column_extents(n_tiles, shard_tiles, banks, grid_x, true);
    for (size_t e = 1; e < extents.size(); ++e) {
        for (uint32_t per_core_M = even_M; per_core_M <= std::min(m_tiles, even_M + even_M / 4); ++per_core_M) {
            const auto plan = ggml_metalium_dram_sharded_prefill_plan_at(m_tiles, per_core_M, k_tiles, extents[e].second,
                extents[e].first, act_tile_bytes, weight_tile_bytes, out_tile_bytes, fp32_output, fp32_dest_acc, budget,
                k_block_floor);
            if (plan.has_value() && cheaper(*plan, *best)) {
                best = plan;
            }
        }
    }
    return best;
}

// ttnn's 2D multicast program over the whole grid for two or more tile rows over interleaved DRAM operands: rows x
// per_core_M cover M, columns x per_core_N cover N. ttnn's own generator takes a K block of Kt / grid columns or 1 and,
// where the output block does not fit L1, one output tile row per block.
struct ggml_metalium_prefill_matmul_plan {
    uint32_t columns;
    uint32_t rows;
    uint32_t per_core_M;
    uint32_t per_core_N;
    uint32_t out_block_h;
    uint32_t out_block_w;
    uint32_t in0_block_w;
    uint32_t out_subblock_h;
    uint32_t out_subblock_w;
};

constexpr uint32_t ggml_metalium_prefill_matmul_deep_k_min_rows = 64;

// nullopt: fewer than two tile rows, or no block fits. Extents run from the even split up to an eighth above, with the
// output block and the K block (a divisor of K, 2 to 8 tiles, or K itself below 2). Ranking: buffers fit the L1 above
// the live buffers with a subblock of at least 4 tiles where one exists, then least DRAM traffic per core, then widest
// K block, then largest output block. `deep_k` allows K blocks up to 16 tiles among the blocks within a quarter of the
// least traffic reachable at a K block of at most 8, ranking widest K block, then subblock, then traffic.
inline std::optional<ggml_metalium_prefill_matmul_plan> ggml_metalium_prefill_matmul_plan_for(
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t act_tile_bytes,
    uint32_t weight_tile_bytes,
    uint32_t out_tile_bytes,
    bool fp32_output,
    bool fp32_dest_acc,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    bool deep_k = false)
{
    if (m_tiles < 2 || k_tiles == 0 || n_tiles == 0 || grid_x == 0 || grid_y == 0) {
        return std::nullopt;
    }
    deep_k = deep_k && m_tiles >= ggml_metalium_prefill_matmul_deep_k_min_rows;
    const uint32_t max_k_block = deep_k ? 16u : 8u;
    // the factory's small buffers (the bias, the padding CB) and the CB alignment sit in the margin
    constexpr uint32_t margin_bytes = 64 * 1024;
    const uint32_t above = ggml_metalium_l1_budget_above_tenants(l1_bank_bytes, l1_reserve_bytes);
    const uint32_t budget = above > margin_bytes ? above - margin_bytes : 0u;
    const uint32_t even_M = (m_tiles + std::min(m_tiles, grid_y) - 1) / std::min(m_tiles, grid_y);
    const uint32_t even_N = (n_tiles + std::min(n_tiles, grid_x) - 1) / std::min(n_tiles, grid_x);
    const uint32_t dest_tiles = fp32_dest_acc ? 4 : 8;
    const auto traffic_of = [&](uint32_t per_core_M, uint32_t per_core_N, uint32_t h, uint32_t w) {
        return (uint64_t) per_core_M * k_tiles * act_tile_bytes * (per_core_N / w) +
            (uint64_t) per_core_N * k_tiles * weight_tile_bytes * (per_core_M / h);
    };
    const auto fits = [&](uint32_t h, uint32_t w, uint32_t kw) {
        return k_tiles % kw == 0 && ggml_metalium_matmul_2d_cb_bytes(h, w, kw, act_tile_bytes, weight_tile_bytes, out_tile_bytes,
                                                                    fp32_output, fp32_dest_acc) <= budget;
    };
    // deep_k: the least traffic a block reaches at the widest K block of at most 8 tiles; a deep-K plan may cost a
    // quarter more
    uint64_t least_traffic = UINT64_MAX;
    uint32_t k_floor = 1;
    for (uint32_t kw = 1; kw <= std::min(k_tiles, 8u); ++kw) {
        if (k_tiles % kw == 0) {
            k_floor = kw;
        }
    }
    if (deep_k) {
        for (uint32_t per_core_M = even_M; per_core_M <= std::min(m_tiles, even_M + even_M / 8); ++per_core_M) {
            for (uint32_t per_core_N = even_N; per_core_N <= std::min(n_tiles, even_N + even_N / 8); ++per_core_N) {
                for (uint32_t h = 1; h <= per_core_M; ++h) {
                    for (uint32_t w = 1; w <= per_core_N; ++w) {
                        if (per_core_M % h == 0 && per_core_N % w == 0 && fits(h, w, k_floor)) {
                            least_traffic = std::min(least_traffic, traffic_of(per_core_M, per_core_N, h, w));
                        }
                    }
                }
            }
        }
    }
    std::optional<ggml_metalium_prefill_matmul_plan> best;
    std::array<uint64_t, 4> best_score{};
    for (uint32_t per_core_M = even_M; per_core_M <= std::min(m_tiles, even_M + even_M / 8); ++per_core_M) {
        for (uint32_t per_core_N = even_N; per_core_N <= std::min(n_tiles, even_N + even_N / 8); ++per_core_N) {
            for (uint32_t h = 1; h <= per_core_M; ++h) {
                for (uint32_t w = 1; w <= per_core_N; ++w) {
                    if (per_core_M % h != 0 || per_core_N % w != 0) {
                        continue;
                    }
                    const uint64_t traffic = traffic_of(per_core_M, per_core_N, h, w);
                    if (deep_k && least_traffic != UINT64_MAX && traffic > least_traffic + least_traffic / 4) {
                        continue;
                    }
                    for (uint32_t kw = std::min(k_tiles, max_k_block); kw >= std::min(k_tiles, 2u); --kw) {
                        if (!fits(h, w, kw)) {
                            continue;
                        }
                        uint32_t sub_h = 1, sub_w = 1;
                        for (uint32_t sh = 1; sh <= h && sh <= dest_tiles; ++sh) {
                            for (uint32_t sw = 1; sh * sw <= dest_tiles && sw <= w; ++sw) {
                                if (h % sh == 0 && w % sw == 0 && sh * sw > sub_h * sub_w) {
                                    sub_h = sh;
                                    sub_w = sw;
                                }
                            }
                        }
                        const std::array<uint64_t, 4> score = deep_k
                            ? std::array<uint64_t, 4>{kw, std::min<uint64_t>(sub_h * sub_w, 4), UINT64_MAX - traffic, (uint64_t) h * w}
                            : std::array<uint64_t, 4>{std::min<uint64_t>(sub_h * sub_w, 4), UINT64_MAX - traffic, kw, (uint64_t) h * w};
                        if (!best.has_value() || score > best_score) {
                            best = ggml_metalium_prefill_matmul_plan{(n_tiles + per_core_N - 1) / per_core_N,
                                (m_tiles + per_core_M - 1) / per_core_M, per_core_M, per_core_N, h, w, kw, sub_h, sub_w};
                            best_score = score;
                        }
                        break;
                    }
                }
            }
        }
    }
    return best;
}

inline ggml_metalium_matmul_candidate ggml_metalium_matmul_candidate_of(const ggml_metalium_prefill_matmul_plan & p)
{
    ggml_metalium_matmul_candidate c;
    c.read = ggml_metalium_matmul_read::interleaved;
    c.columns = p.columns; c.rows = p.rows; c.per_core_M = p.per_core_M; c.per_core_N = p.per_core_N;
    c.out_block_h = p.out_block_h; c.out_block_w = p.out_block_w; c.in0_block_w = p.in0_block_w;
    c.out_subblock_h = p.out_subblock_h; c.out_subblock_w = p.out_subblock_w;
    return c;
}

inline ggml_metalium_matmul_candidate ggml_metalium_matmul_candidate_of(const ggml_metalium_dram_sharded_prefill_plan & p)
{
    ggml_metalium_matmul_candidate c;
    c.read = ggml_metalium_matmul_read::sharded;
    c.columns = p.columns; c.rows = p.rows; c.per_core_M = p.per_core_M; c.per_core_N = p.per_core_N;
    c.out_block_h = p.out_block_h; c.out_block_w = p.per_core_N; c.in0_block_w = p.in0_block_w;
    c.out_subblock_h = p.out_subblock_h; c.out_subblock_w = p.out_subblock_w;
    return c;
}

struct ggml_metalium_store_rules {
    bool row_blocks = false;   // prefill_sharded_row_blocks
    bool wide_grid = false;    // prefill_sharded_wide_grid
    bool view = false;         // prefill_store_view
    uint32_t k_block_floor = 2; // prefill_store_k_block (store-k-block.hpp)
};

// Plan of a matmul of two or more tile rows over a DRAM-sharded store of `banks` banks (p.shard_tiles columns a bank),
// in order:
// 1. in place over the bank shards: wide-grid where `wide_grid`, else row-blocks where `row_blocks`, else even split;
// 2. the interleaved rule's plan over the store's page view where `view` and the in-place plan re-reads the shards or
// none
// fits (ggml_metalium_store_view_takes_fixed). nullopt: no plan fits (the bank-stream program or the transient copy
// runs).
inline std::optional<ggml_metalium_matmul_candidate> ggml_metalium_store_fixed_plan(
    const ggml_metalium_matmul_problem & p,
    uint32_t banks,
    uint32_t l1_bank_bytes,
    uint32_t l1_reserve_bytes,
    const ggml_metalium_store_rules & rules)
{
    if (p.m_tiles < 2 || p.shard_tiles == 0) {
        return std::nullopt;
    }
    const auto in_place = rules.wide_grid
        ? ggml_metalium_dram_sharded_prefill_wide_plan_for(p.m_tiles, p.k_tiles, p.n_tiles, p.shard_tiles, banks, p.grid_x, p.grid_y,
              p.act_tile_bytes, p.weight_tile_bytes, p.out_tile_bytes, p.fp32_output, p.fp32_dest_acc, l1_bank_bytes,
              l1_reserve_bytes, rules.row_blocks, rules.k_block_floor)
        : (rules.row_blocks ? ggml_metalium_dram_sharded_prefill_row_blocks_plan_for : ggml_metalium_dram_sharded_prefill_plan_for)(
              p.m_tiles, p.k_tiles, p.n_tiles, p.shard_tiles, p.grid_x, p.grid_y, p.act_tile_bytes, p.weight_tile_bytes,
              p.out_tile_bytes, p.fp32_output, p.fp32_dest_acc, l1_bank_bytes, l1_reserve_bytes, rules.k_block_floor);
    if (rules.view && ggml_metalium_store_view_takes_fixed(in_place.has_value(), in_place.has_value() ? in_place->out_block_h : 0,
                                                           in_place.has_value() ? in_place->per_core_M : 0)) {
        if (const auto rule = ggml_metalium_prefill_matmul_plan_for(p.m_tiles, p.k_tiles, p.n_tiles, p.grid_x, p.grid_y,
                p.act_tile_bytes, p.weight_tile_bytes, p.out_tile_bytes, p.fp32_output, p.fp32_dest_acc, l1_bank_bytes,
                l1_reserve_bytes)) {
            ggml_metalium_matmul_candidate c = ggml_metalium_matmul_candidate_of(*rule);
            c.read = ggml_metalium_matmul_read::sharded_view;
            return c;
        }
    }
    if (!in_place.has_value()) {
        return std::nullopt;
    }
    return ggml_metalium_matmul_candidate_of(*in_place);
}

inline bool ggml_metalium_prefill_matmul_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_matmul_2d, admission,
        "the prefill matmul program is switched off (GGML_METALIUM_PREFILL_MATMUL=0)", reason);
}

inline bool ggml_metalium_matmul_model_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_matmul_model, admission,
        "the matmul cost model is switched off (GGML_METALIUM_MATMUL_MODEL=0)", reason);
}

inline bool ggml_metalium_prefill_store_view_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_store_view, admission,
        "the store's page view is switched off (GGML_METALIUM_PREFILL_STORE_VIEW=0)", reason);
}

// Asked by the TP planner, so it marks nothing: a collective of a late-reduced plan marks tp_late_reduce, and of a split
// gate chain tp_split_gates.
inline bool ggml_metalium_tp_late_reduce_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    *reason = ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::tp_late_reduce, admission,
        "the late reduce of tensor-parallel partial sums is switched off (GGML_METALIUM_TP_LATE_REDUCE=0)");
    return *reason == nullptr;
}

// GGML_METALIUM_TP_SPLIT_GATES: on splits a TP delta-net step's gate and beta chains by value head; off makes them
// whole and reads each chip's slice at the step.
inline bool ggml_metalium_tp_split_gates_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    *reason = ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::tp_split_gates, admission,
        "the split of tensor-parallel delta-net gate chains is switched off (GGML_METALIUM_TP_SPLIT_GATES=0)");
    return *reason == nullptr;
}

// GGML_METALIUM_TP_GATE_VECTORS: on splits a TP delta-net mixer's dt_bias and A in the value blocks at upload
// (weight-placement.hpp); off keeps them whole.
inline bool ggml_metalium_tp_gate_vectors_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::tp_gate_vectors, admission,
        "the upload split of tensor-parallel delta-net gate vectors is switched off (GGML_METALIUM_TP_GATE_VECTORS=0)", reason);
}

// GGML_METALIUM_TP_SELECT_PARTITION: on runs a TP partition in pieces of a BFLOAT16 tile tensor's last dim as one
// matmul by a per-chip selection matrix (tp_select.hpp); off as the row-major slice.
inline bool ggml_metalium_tp_select_partition_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::tp_select_partition, admission,
        "the selection-matmul partition is switched off (GGML_METALIUM_TP_SELECT_PARTITION=0)", reason);
}

// GGML_METALIUM_TP_BANK_PAD: on pads a TP dense FFN projection's chip share to whole DRAM bank shards that 2 or more
// readers split; off keeps the even share.
inline bool ggml_metalium_tp_bank_pad_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::tp_bank_pad, admission,
        "the bank-shard padding of tensor-parallel FFN shares is switched off (GGML_METALIUM_TP_BANK_PAD=0)", reason);
}

inline bool ggml_metalium_head_split_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::head_split_tiles, admission,
        "the head split through tile pages is switched off (GGML_METALIUM_HEAD_SPLIT=0)", reason);
}

inline bool ggml_metalium_head_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_head_rows, admission,
        "the decode head split through rows is switched off (GGML_METALIUM_HEAD_ROWS=0)", reason);
}

inline bool ggml_metalium_gdn_prefill_rows_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_prefill_rows, admission,
        "the token-major GDN prefill is switched off (GGML_METALIUM_GDN_PREFILL_ROWS=0)", reason);
}

inline bool ggml_metalium_decode_matmul_pipeline_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_matmul_pipeline, admission,
        "the multi-core DRAM-sharded pipeline is switched off (GGML_METALIUM_DECODE_MATMUL_PIPELINE=0)", reason);
}

inline bool ggml_metalium_decode_swiglu_bf16_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::decode_swiglu_bf16, admission,
        "the decode SWIGLU keeps the FLOAT32 contract (GGML_METALIUM_DECODE_SWIGLU_BF16=0)", reason);
}

// A SWIGLU outside the swiglu_f32 contract: the split form over at most one tile row of tokens whose gate and up are
// each a MUL_MAT (through storage views). The projections write BFLOAT16 and the down projection reads it: half the
// bytes, so a 544-tile K fits the multi-core DRAM-sharded pipeline's L1. Expert (MUL_MAT_ID) SWIGLUs keep the contract.
inline bool ggml_metalium_decode_swiglu_bf16_form(const ggml_tensor * glu)
{
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr ||
            glu->ne[1] * glu->ne[2] * glu->ne[3] > 32) {
        return false;
    }
    for (const ggml_tensor * src : {glu->src[0], glu->src[1]}) {
        const ggml_tensor * stored = ggml_metalium_swiglu_f32_operand_storage(src);
        if (stored == nullptr || stored->op != GGML_OP_MUL_MAT) {
            return false;
        }
    }
    return true;
}

inline bool ggml_metalium_ssm_conv_tiles_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::ssm_conv_tiles, admission,
        "the conv window's tile program is switched off (GGML_METALIUM_SSM_CONV_TILES=0)", reason);
}

inline bool ggml_metalium_gdn_heads_norm_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_heads_norm, admission,
        "the head-major GDN gated norm is switched off (GGML_METALIUM_GDN_HEADS_NORM=0)", reason);
}

inline bool ggml_metalium_gdn_prefill_io_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_prefill_io, admission,
        "the GDN prefill operand and state I/O is switched off (GGML_METALIUM_GDN_PREFILL_IO=0)", reason);
}

inline const char * ggml_metalium_gdn_prefill_fused_refusal(ggml_metalium_arch_switch switch_setting,
                                                            const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_prefill_fused, admission,
        "the fused GDN chunk program is switched off (GGML_METALIUM_GDN_PREFILL_FUSED=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_gdn_gated_norm_refusal(ggml_metalium_arch_switch switch_setting,
                                                         const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_gated_norm, admission,
        "the one-program GDN gated norm is switched off (GGML_METALIUM_GDN_GATED_NORM=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_gdn_wy_solve_refusal(ggml_metalium_arch_switch switch_setting,
                                                       const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_wy_solve, admission,
        "the forward-substitution WY inverse is switched off (GGML_METALIUM_GDN_WY_SOLVE=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_gdn_heads_sigmoid_gate_refusal(ggml_metalium_arch_switch switch_setting,
                                                                 const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_heads_sigmoid_gate, admission,
        "the head-major GDN gated norm's sigmoid and view forms are switched off (GGML_METALIUM_GDN_HEADS_SIGMOID_GATE=0)",
        &reason) ? nullptr : reason;
}

// Marks nothing: the head-major RoPE table a capture owns marks trace_own_held.
inline bool ggml_metalium_trace_own_held_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    *reason = ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::trace_own_held, admission,
        "the trace state's ownership of held results is switched off (GGML_METALIUM_TRACE_OWN_HELD=0)");
    return *reason == nullptr;
}

inline bool ggml_metalium_trace_release_views_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::trace_release_views, admission,
        "released views are held by a capture (GGML_METALIUM_TRACE_RELEASE_VIEWS=0)", reason);
}

inline bool ggml_metalium_input_device_tilize_path_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::input_device_tilize, admission,
        "step inputs written in place are tilized on the host (GGML_METALIUM_INPUT_DEVICE_TILIZE=0)", reason);
}

inline bool ggml_metalium_prefill_matmul_deep_k_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_matmul_deep_k, admission,
        "the deep-K interleaved prefill plan is switched off (GGML_METALIUM_PREFILL_MATMUL_DEEP_K=0)", reason);
}

inline bool ggml_metalium_prefill_norm_wide_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_norm_wide, admission,
        "the 2D-grid RMS norm is switched off (GGML_METALIUM_PREFILL_NORM_WIDE=0)", reason);
}

// Column chunks of a wide RMS norm row (rms_norm_wide.hpp): enough that the units (a tile row's chunk) fill the grid,
// at most 32 tiles a chunk (one chunk's squares in L1).
inline uint32_t ggml_metalium_prefill_norm_wide_chunks(uint32_t row_tiles, uint32_t width_tiles, uint32_t cores)
{
    if (row_tiles == 0 || width_tiles == 0) {
        return 1;
    }
    const uint32_t fill = std::max<uint32_t>(1, cores / row_tiles);
    return std::min(width_tiles, std::max((width_tiles + 31) / 32, fill));
}

// nullptr where the wide norm runs on at least twice as many of the `cores` cores as ttnn's one-core-a-tile-row
// program.
inline const char * ggml_metalium_prefill_norm_wide_refusal(uint32_t row_tiles, uint32_t width_tiles, uint32_t cores)
{
    if (row_tiles < 2 || width_tiles < 2) {
        return "fewer than two tile rows or tile columns";
    }
    const uint32_t interleaved = std::min(row_tiles, cores);
    const uint32_t wide = std::min(row_tiles * ggml_metalium_prefill_norm_wide_chunks(row_tiles, width_tiles, cores), cores);
    if (wide < 2 * interleaved) {
        return "the wide norm would not double the interleaved program's cores";
    }
    return nullptr;
}

inline bool ggml_metalium_gdn_prefill_glue_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gdn_prefill_glue, admission,
        "the GDN prefill conv-state moves are switched off (GGML_METALIUM_GDN_PREFILL_GLUE=0)", reason);
}

inline bool ggml_metalium_attn_heads_join_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attn_heads_join, admission,
        "the attention head join from the head-major result is switched off (GGML_METALIUM_ATTN_HEADS_JOIN=0)", reason);
}

inline bool ggml_metalium_rope_stream_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rope_tile_stream, admission,
        "the streamed RoPE program is switched off (GGML_METALIUM_ROPE_STREAM=0)", reason);
}

inline bool ggml_metalium_mla_heads_v_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::mla_heads_v, admission,
        "the head-major MLA attention through its v_b absorption is switched off (GGML_METALIUM_MLA_HEADS_V=0)", reason);
}

inline bool ggml_metalium_one_row_heads_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::one_row_heads, admission,
        "the one-tile-row head split by a view or a tile-run gather is switched off (GGML_METALIUM_ONE_ROW_HEADS=0)", reason);
}

inline bool ggml_metalium_mla_decode_heads_v_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::mla_decode_heads_v, admission,
        "the one-token MLA v_b join by a view is switched off (GGML_METALIUM_MLA_DECODE_HEADS_V=0)", reason);
}

inline bool ggml_metalium_rope_heads_norm_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rope_heads_norm, admission,
        "the fused prefill q / k norm + RoPE is switched off (GGML_METALIUM_ROPE_HEADS_NORM=0)", reason);
}

inline bool ggml_metalium_attn_heads_rope_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attn_heads_rope, admission,
        "the head-major attention query is switched off (GGML_METALIUM_ATTN_HEADS_ROPE=0)", reason);
}

inline bool ggml_metalium_attn_heads_kv_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::attn_heads_kv, admission,
        "the head-major attention K / V write is switched off (GGML_METALIUM_ATTN_HEADS_KV=0)", reason);
}

inline bool ggml_metalium_rope_kv_write_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rope_kv_write, admission,
        "the RoPE written into the KV cache is switched off (GGML_METALIUM_ROPE_KV=0)", reason);
}

inline const char * ggml_metalium_gguf_rows_kpair_refusal(ggml_metalium_arch_switch switch_setting,
                                                         const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::gguf_rows_kpair, admission,
        "the K-paired GGUF rows form is switched off (GGML_METALIUM_GGUF_ROWS_KPAIR=0)", &reason) ? nullptr : reason;
}

// The norm_row0 paths: per head (norm_row0), and one per row width (norm_row0_w<D>, w2816s the row times a constant).
inline const char * ggml_metalium_norm_row0_refusal(ggml_metalium_arch_switch switch_setting, ggml_metalium_arch_path path,
                                                   const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, path, admission,
        "the row-0 decode norm of this shape is switched off (GGML_METALIUM_NORM_ROW0[_W<D>]=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_pre_rows_refusal(ggml_metalium_arch_switch switch_setting,
                                                     const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_pre_rows, admission,
        "the one-program flat-gate stream mix is switched off (GGML_METALIUM_HC_PRE_ROWS=0)", &reason) ? nullptr : reason;
}

inline const char * ggml_metalium_hc_post_norm_refusal(ggml_metalium_arch_switch switch_setting,
                                                      const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::hc_post_norm, admission,
        "the one-token post, norm and weight as one program are switched off (GGML_METALIUM_HC_POST_NORM=0)", &reason) ? nullptr
                                                                                                                     : reason;
}

inline bool ggml_metalium_rope_decode_norm_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rope_decode_norm, admission,
        "the one-token q / K norm + RoPE over the heads as rows is switched off (GGML_METALIUM_ROPE_DECODE_NORM=0)", reason);
}

inline bool ggml_metalium_rope_norm_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::rope_norm, admission,
        "the RoPE with its norm inside is switched off (GGML_METALIUM_ROPE_NORM=0)", reason);
}

inline bool ggml_metalium_norm_residual_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::norm_residual, admission,
        "the norm with its residual as the bias row is switched off (GGML_METALIUM_NORM_RESIDUAL=0)", reason);
}

// Why ADD(MUL_MAT(w, input), residual) over a one-matrix GGUF weight of `weight_n` columns does not take the gguf_residual
// fold (the row added inside the native op); nullptr where it does. Reads without marking: the fold marks where it runs.
inline const char * ggml_metalium_gguf_residual_refusal(ggml_metalium_arch_switch switch_setting,
                                                        const ggml_metalium_admission & admission, const ggml_tensor * input,
                                                        const ggml_tensor * residual, const ggml_tensor * root, int64_t weight_n,
                                                        uint32_t experts)
{
    if (experts != 1 || input->ne[1] * input->ne[2] * input->ne[3] != 1) {
        return "not one row over a one-matrix GGUF weight";
    }
    if (residual->ne[0] != weight_n || root->ne[0] != weight_n ||
        (residual->type != GGML_TYPE_F32 && residual->type != GGML_TYPE_BF16 && residual->type != GGML_TYPE_F16)) {
        return "the added row is not a float row of the weight's width";
    }
    return ggml_metalium_arch_switch_refusal(switch_setting, ggml_metalium_arch_path::gguf_residual, admission,
        "the residual add folded into the GGUF op is switched off (GGML_METALIUM_GGUF_RESIDUAL=0)");
}

inline bool ggml_metalium_prefill_sdpa_causal_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sdpa_causal, admission,
        "the prefill SDPA mask skip is switched off (GGML_METALIUM_PREFILL_SDPA_CAUSAL=0)", reason);
}

inline bool ggml_metalium_prefill_sdpa_chunks_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sdpa_chunks, admission,
        "the tuned prefill SDPA chunks are switched off (GGML_METALIUM_PREFILL_SDPA_CHUNKS=0)", reason);
}

inline bool ggml_metalium_prefill_sdpa_streaming_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sdpa_streaming, admission,
        "the streaming prefill SDPA is switched off (GGML_METALIUM_PREFILL_SDPA_STREAMING=0)", reason);
}

// A FLASH_ATTN_EXT whose K and V heads are both 512 wide (Gemma 4's global layers; MLA's K 576 / V 512 is not one).
inline bool ggml_metalium_attention_is_head_dim_512(int64_t head_dim_k, int64_t head_dim_v)
{
    return head_dim_k == 512 && head_dim_v == 512;
}

// On Blackhole the device verdict refuses the streaming program for every prefill SDPA of a graph holding a head_dim
// 512 attention: its BF16 destination costs those models accuracy on their 256-wide layers as well. The env switch
// still wins.
inline bool ggml_metalium_prefill_sdpa_streaming_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        bool graph_has_head_dim_512,
        const char ** reason)
{
    if (switch_setting == ggml_metalium_arch_switch::arch_default && admission.architecture == "blackhole" && graph_has_head_dim_512) {
        *reason = "graph has head_dim 512 attention (Gemma 4): the streaming program's BF16 destination costs accuracy";
        return false;
    }
    return ggml_metalium_prefill_sdpa_streaming_admits(switch_setting, admission, reason);
}

inline bool ggml_metalium_prefill_sdpa_bf8_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sdpa_bf8, admission,
        "the BFLOAT8_B prefill SDPA operands are switched off (GGML_METALIUM_PREFILL_SDPA_BF8=0)", reason);
}

inline bool ggml_metalium_prefill_sharded_blocks_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sharded_row_blocks, admission,
        "the row-blocks plan over the DRAM-sharded store is switched off (GGML_METALIUM_PREFILL_SHARDED_BLOCKS=0)", reason);
}

inline bool ggml_metalium_prefill_sharded_grid_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_sharded_wide_grid, admission,
        "the wide grid over the DRAM-sharded store is switched off (GGML_METALIUM_PREFILL_SHARDED_GRID=0)", reason);
}

inline bool ggml_metalium_prefill_act_bf8_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_act_bf8, admission,
        "BFLOAT8_B prefill activations are switched off (GGML_METALIUM_PREFILL_ACT_BF8=0)", reason);
}

inline bool ggml_metalium_prefill_glu_bf16_admits(
        ggml_metalium_arch_switch switch_setting,
        const ggml_metalium_admission & admission,
        const char ** reason)
{
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_glu_bf16, admission,
        "the BFLOAT16 prefill GLU is switched off (GGML_METALIUM_PREFILL_GLU_BF16=0)", reason);
}

// The gate activation a GLU's gate matmul can fuse (the 2D factory's SFPU op on each output tile before packing):
// REGLU, GEGLU (tanh), GEGLU_ERF, SWIGLU; none for other forms.
enum class ggml_metalium_glu_gate_act : uint8_t { none, relu, gelu_tanh, gelu_erf, silu };

inline ggml_metalium_glu_gate_act ggml_metalium_glu_matmul_activation(ggml_glu_op op)
{
    switch (op) {
        case GGML_GLU_OP_REGLU:     return ggml_metalium_glu_gate_act::relu;
        case GGML_GLU_OP_GEGLU:     return ggml_metalium_glu_gate_act::gelu_tanh;
        case GGML_GLU_OP_GEGLU_ERF: return ggml_metalium_glu_gate_act::gelu_erf;
        case GGML_GLU_OP_SWIGLU:    return ggml_metalium_glu_gate_act::silu;
        default:                    return ggml_metalium_glu_gate_act::none;
    }
}

inline const char * ggml_metalium_prefill_glu_act_multiply_refusal(ggml_metalium_arch_switch switch_setting,
                                                                   const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_glu_act_multiply, admission,
        "the GLU gate activation in the multiply is switched off (GGML_METALIUM_PREFILL_GLU_ACT_MULTIPLY=0)", &reason)
        ? nullptr : reason;
}

inline const char * ggml_metalium_prefill_norm_wide_fused_refusal(ggml_metalium_arch_switch switch_setting,
                                                                  const ggml_metalium_admission & admission)
{
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(switch_setting, ggml_metalium_arch_path::prefill_norm_wide_fused, admission,
        "the one-pass wide RMS norm is switched off (GGML_METALIUM_PREFILL_NORM_WIDE_FUSED=0)", &reason)
        ? nullptr : reason;
}

// Where a prefill_glu_bf16 GLU runs its gate activation. The matmul epilogue is SFPU work on cores that are otherwise
// matrix-bound; the multiply is bound by DRAM traffic, so the same SFPU work overlaps its reads there.
enum class ggml_metalium_glu_act_site : uint8_t { none, gate_matmul, multiply };

inline ggml_metalium_glu_act_site ggml_metalium_prefill_glu_act_site(ggml_glu_op op, bool act_multiply)
{
    if (ggml_metalium_glu_matmul_activation(op) == ggml_metalium_glu_gate_act::none) {
        return ggml_metalium_glu_act_site::none;
    }
    return act_multiply ? ggml_metalium_glu_act_site::multiply : ggml_metalium_glu_act_site::gate_matmul;
}

// Split form of two MUL_MAT operands over more than 32 rows whose form has a matmul gate activation. It keeps BFLOAT16
// operands and result (the swiglu_f32 mark skips it); its gate matmul runs the activation where the GLU and both
// projections are private. Decode GLUs keep the swiglu_f32 contract.
inline bool ggml_metalium_prefill_glu_form(const ggml_tensor * glu)
{
    return glu != nullptr && glu->op == GGML_OP_GLU && glu->src[0] != nullptr && glu->src[1] != nullptr &&
        glu->src[0]->op == GGML_OP_MUL_MAT && glu->src[1]->op == GGML_OP_MUL_MAT && ggml_nrows(glu) > 32 &&
        ggml_metalium_glu_matmul_activation(ggml_get_glu_op(glu)) != ggml_metalium_glu_gate_act::none;
}
