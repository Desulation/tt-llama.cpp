// SPDX-License-Identifier: MIT

// The attn_step fusion's run (compiler.cpp AttnStepLowering): one token's attention of a matched site (attn-step.hpp) as one attn_step program.

#include "attn-step.hpp"
#include "attn_step.hpp"
#include "rel_bias_mask.hpp"
#include "ggml-metalium-internal.hpp"

#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>

void ggml_metalium_attn_step_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_step_site & site)
{
    const ggml_tensor * fa = site.mask.fa;
    const uint32_t H = static_cast<uint32_t>(site.gate.heads->ne[1]), D = static_cast<uint32_t>(site.gate.heads->ne[0]);
    const uint32_t n_kv = static_cast<uint32_t>(site.mask.picks);
    // the operands in their 4-D form, as held where that is already it (no program)
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    // the caches as BFLOAT16 tiles on this device, q read through its head permute
    if (!ggml_metalium_head_mask_decode_takes(ctx, fa)) {
        GGML_ABORT("attn_step: the K/V caches are not ones the one-token attention reads in place");
    }
    const ttnn::Tensor q = shaped(fa->src[0]->src[0], ttnn::Shape({1, 1, H, D}));
    const ttnn::Tensor r = shaped(site.mask.fold_r, ttnn::Shape({1, 1, H, static_cast<uint32_t>(site.mask.fold_r->ne[0])}));
    const ttnn::Tensor t = shaped(site.mask.sinks, ttnn::Shape({1, 1, 1, H}));
    const ttnn::Tensor w = shaped(site.mask.fold_w, ttnn::Shape({1, 1, static_cast<uint32_t>(site.mask.fold_w->ne[1]),
                                                                 static_cast<uint32_t>(site.mask.fold_w->ne[0])}));
    const ttnn::Tensor ids = shaped(site.mask.ids, ttnn::Shape({1, 1, 1, n_kv}));
    const ttnn::Tensor mask = shaped(site.mask.mask, ttnn::Shape({1, 1, 1, n_kv}));
    const ttnn::Tensor gate = shaped(site.gate.gate, ttnn::Shape({1, 1, 1, H * D}));
    const ttnn::Tensor & k = *metalium_kv_state(fa->src[1])->cache;
    const ttnn::Tensor & v = *metalium_kv_state(fa->src[2])->cache;
    const ttggml::attn_step_inputs in{q, r, t, w, ids, mask, k, v, gate};
    if (const char * refusal = ttggml::attn_step_refusal(in, n_kv, UINT64_MAX)) {
        GGML_ABORT("attn_step: %s", refusal);
    }
    const ttnn::Tensor out = ttggml::attn_step(in, n_kv, ggml_get_op_params_f32(fa, 0));
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::attn_step);
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) site.gate.root->extra, reshape_tt_tensor_into_ggml(out, site.gate.root));
    metalium_log_once(fmt::format("attn_step: one program, {} heads, {} cells of {}, q {} r {} w {} mask {} ids {}", H, n_kv, k.logical_shape()[2],
                                  q.dtype(), r.dtype(), w.dtype(), mask.dtype(), ids.layout()));
}
