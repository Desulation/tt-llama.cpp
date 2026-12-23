// SPDX-License-Identifier: MIT

// The attn_step fusion's run (compiler.cpp AttnStepLowering): one token's attention of a matched site (attn-step.hpp) as one attn_step program,
// or as the mask, the attention and the gate on their own where the program does not take the operands.

#include "attn-step.hpp"
#include "attn_step.hpp"
#include "heads_gate.hpp"
#include "rel_bias_mask.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>

// Runs the program and returns nullptr, or why it did not.
static const char * attn_step_try(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_step_site & site)
{
    // GGML_METALIUM_TEST_ATTN_STEP_REFUSE=1: every site takes the separate steps
    static const bool refuse = ggml_metalium_env_flag("GGML_METALIUM_TEST_ATTN_STEP_REFUSE", false);
    if (refuse) {
        return "GGML_METALIUM_TEST_ATTN_STEP_REFUSE is set";
    }
    const ggml_tensor * fa = site.mask.fa;
    // the caches held as BFLOAT16 tiles on this device
    if (!ggml_metalium_head_mask_decode_takes(ctx, fa)) {
        return "the K/V caches are not ones the head-mask decode route reads";
    }
    const uint32_t H = static_cast<uint32_t>(site.gate.heads->ne[1]), D = static_cast<uint32_t>(site.gate.heads->ne[0]);
    const uint32_t n_kv = static_cast<uint32_t>(site.mask.picks);
    // the operands in their 4-D form, as held where that is already it (no program)
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const ggml_tensor * fold_w = site.mask.fold_w;
    const uint32_t K = static_cast<uint32_t>(fold_w->ne[0]);
    const ttnn::Tensor q = shaped(fa->src[0]->src[0], ttnn::Shape({1, 1, H, D}));
    const ttnn::Tensor r = shaped(site.mask.fold_r, ttnn::Shape({1, 1, H, K}));
    const ttnn::Tensor t = shaped(site.mask.sinks, ttnn::Shape({1, 1, 1, H}));
    const ttnn::Tensor w = shaped(fold_w, ttnn::Shape({1, 1, static_cast<uint32_t>(fold_w->ne[1]), K}));
    const ttnn::Tensor ids = shaped(site.mask.ids, ttnn::Shape({1, 1, 1, n_kv}));
    const ttnn::Tensor mask = shaped(site.mask.mask, ttnn::Shape({1, 1, 1, n_kv}));
    const ttnn::Tensor gate = shaped(site.gate.gate, ttnn::Shape({1, 1, 1, H * D}));
    const ttnn::Tensor & k = *metalium_kv_state(fa->src[1])->cache;
    const ttnn::Tensor & v = *metalium_kv_state(fa->src[2])->cache;
    const ttggml::attn_step_inputs in{q, r, t, w, ids, mask, k, v, gate};
    const uint32_t l1_room = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device), metalium_l1_live_reserve(ctx->device));
    if (const char * refusal = ttggml::attn_step_refusal(in, n_kv, l1_room)) {
        return refusal;
    }
    const float scale = ggml_get_op_params_f32(fa, 0);
    // the program does not read this layout, but a graph is captured only once its attentions' sinks have one (metalium_graph_lacks_sink_layout)
    if (!g_metalium_trace_capturing) {
        metalium_attention_sink(fa->src[4], scale, /*decode=*/true);
    }
    const ttnn::Tensor out = ttggml::attn_step(in, n_kv, scale);
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) site.gate.root->extra, reshape_tt_tensor_into_ggml(out, site.gate.root));
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::attn_step);
    metalium_log_once(fmt::format("attn_step: one program, {} heads, {} cells of {}, q {} r {} w {} mask {} ids {}", H, n_kv, k.logical_shape()[2],
                                  q.dtype(), r.dtype(), w.dtype(), mask.dtype(), ids.layout()));
    return nullptr;
}

void ggml_metalium_attn_step_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_step_site & site)
{
    const char * reason = attn_step_try(ctx, site);
    if (reason == nullptr) {
        return;
    }
    metalium_log_once(fmt::format("attn_step: not run, {}; the mask, the attention and the gate run on their own", reason));
    ggml_metalium_rel_bias_mask_run(ctx, site.mask);
    ggml_backend_metalium_flash_attn(ctx, site.mask.fa);
    ggml_metalium_heads_gate_run(ctx, site.gate);
    // inert nodes: no release is scheduled for what the steps stored in them
    for (const ggml_tensor * node : { site.mask.table_mm, site.mask.root, site.mask.cast, site.mask.fa }) {
        ((ggml_tensor_extra_metalium *) node->extra)->tensor.reset();
    }
}
