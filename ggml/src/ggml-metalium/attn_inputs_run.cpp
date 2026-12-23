// SPDX-License-Identifier: MIT

// The attn_inputs fusion's run (compiler.cpp AttnInputsLowering): Q, R, the K and V cache rows and the saved tokens of a matched site
// (attn-inputs.hpp) by one attn_inputs program, or by the convolutions, the clips, the norm and the cache writes on their own where the program does
// not take the operands.

#include "attn-inputs.hpp"
#include "attn_inputs.hpp"
#include "head_clip.hpp"
#include "ggml-metalium-internal.hpp"

#include <stdexcept>

#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>

namespace {

// A convolution's weight [4, 1024] in the program's order (attn_inputs.hpp taps_k), made once from its bytes and kept on the leaf; nullptr for a leaf
// of another form, or while a trace is captured before the copy is there.
std::shared_ptr<ttnn::Tensor> conv_taps(const ggml_tensor * weight, ttnn::MeshDevice * mesh)
{
    constexpr int64_t taps = 4, heads = 8, head_dim = 128;
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(weight->extra);
    if (meta == nullptr || weight->buffer == nullptr || weight->view_src != nullptr || weight->op != GGML_OP_NONE || weight->type != GGML_TYPE_F32 ||
        weight->ne[0] != taps || weight->ne[1] != heads * head_dim || !ggml_is_contiguous(weight)) {
        return nullptr;
    }
    if (meta->attn_conv_taps != nullptr || g_metalium_trace_capturing) {
        return meta->attn_conv_taps;
    }
    std::vector<float> w(static_cast<size_t>(ggml_nelements(weight)));
    ggml_backend_metalium_buffer_get_tensor_impl(weight->buffer, weight, w.data(), 0, ggml_nbytes(weight));
    std::vector<float> copy(w.size());
    for (int64_t c = 0; c < heads * head_dim; ++c) {
        const int64_t in_head = c % head_dim, block = in_head / 32, column = in_head % 32;
        for (int64_t lag = 0; lag < taps; ++lag) {
            copy[c / head_dim * taps * head_dim + 128 * lag + column / 16 * 64 + block * 16 + column % 16] = w[c * taps + taps - 1 - lag];
        }
    }
    const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, 1, heads, taps * head_dim}), tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32,
        tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    meta->attn_conv_taps = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::move(copy), spec, mesh));
    return meta->attn_conv_taps;
}

// The cache a write goes to and the page with its row, where the write is one row of one BFLOAT16 cache; else nullptr.
const MetaliumKvCacheState * row_write(const ggml_backend_metalium_context * ctx, const ggml_tensor * set_rows, const ttnn::Tensor ** position)
{
    ggml_metalium_kv_update update{};
    const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_update_of(set_rows, &update) ? metalium_kv_state(set_rows) : nullptr;
    const auto * index = static_cast<const ggml_tensor_extra_metalium *>(set_rows->src[1]->extra);
    const auto * node = static_cast<const ggml_tensor_extra_metalium *>(set_rows->extra);
    const MetaliumKvPositionInput * input = index != nullptr ? index->kv_position.get() : nullptr;
    if (state == nullptr || state->cache == nullptr || input == nullptr || input->tensor == nullptr || state->owning_device != ctx->device ||
        state->decode_position != index->kv_position || update.tokens != 1 || input->stream_count != 1 || input->writer.steps != 1 ||
        input->writer.users != 1 || (node != nullptr && node->kv_fused != nullptr)) {
        return nullptr;
    }
    *position = input->tensor.get();
    return state.get();   // the leaf holds it
}

// Runs the program and returns nullptr, or why it did not.
const char * attn_inputs_try(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_inputs_bound & bound)
{
    // GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE=1: every site takes the separate steps
    static const bool refuse = ggml_metalium_env_flag("GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE", false);
    if (refuse) {
        return "GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE is set";
    }
    if (!g_metalium_trace_capturing && *bound.done != 0) {
        return "a separate step has run in this pass";
    }
    const ggml_metalium_attn_inputs_site & site = bound.site;
    const ttnn::Tensor * pos_k = nullptr, * pos_v = nullptr;
    const MetaliumKvCacheState * k_state = row_write(ctx, site.k.set_rows, &pos_k), * v_state = row_write(ctx, site.v.set_rows, &pos_v);
    if (k_state == nullptr || v_state == nullptr) {
        return "a cache write is not one row of one BFLOAT16 cache";
    }
    ggml_tensor_extra_metalium * store = ggml_metalium_resolve_folded(bound.conv_k.store);
    if (store == nullptr || !store->is_row_folded()) {
        return "the saved tokens are not held as a row fold";
    }
    ttnn::MeshDevice * mesh = store->row_folded->device();
    const std::shared_ptr<ttnn::Tensor> taps_k = conv_taps(bound.conv_k.kernel, mesh), taps_v = conv_taps(bound.conv_v.kernel, mesh);
    if (taps_k == nullptr || taps_v == nullptr) {
        return "the convolutions' weights have no copy in the program's order";
    }
    // the operands in their 4-D form, as held where that is already it (no program)
    const auto shaped = [](const ggml_tensor * node, const ttnn::Shape & shape) {
        const std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(node);
        return t->logical_shape() == shape ? *t : ttnn::reshape(*t, shape);
    };
    const auto row = [&](const ggml_tensor * node) {
        const ggml_tensor * flat = node->op == GGML_OP_RESHAPE ? node->src[0] : node;
        return shaped(flat, ttnn::Shape({1, 1, 1, static_cast<uint32_t>(ggml_nelements(flat))}));
    };
    const auto plane = [&](const ggml_tensor * node) {
        return shaped(node, ttnn::Shape({1, 1, static_cast<uint32_t>(node->ne[1]), static_cast<uint32_t>(node->ne[0])}));
    };
    const ttnn::Tensor q = row(site.clip_q.cur), k = row(bound.conv_k.x), v = row(bound.conv_v.x), r = row(site.clip_r.cur);
    const ttnn::Tensor scale_q = plane(site.clip_q.scale), scale_r = plane(site.clip_r.scale);
    std::optional<ttnn::Tensor> dyn_k, dyn_v, tau;
    if (site.tau != nullptr) {
        dyn_k = row(bound.conv_k.dyn);
        dyn_v = row(bound.conv_v.dyn);
        tau = shaped(site.tau, ttnn::Shape({1, 1, 1, 1}));
    }
    const ttggml::attn_inputs_operands in{q, k, v, r, scale_q, scale_r, *taps_k, *taps_v, *store->row_folded, *k_state->cache, *v_state->cache, *pos_k,
                                          *pos_v, dyn_k, dyn_v, tau};
    const ttggml::attn_inputs_params params{bound.conv_k.scale, site.clip_q.threshold, site.clip_r.threshold, site.clip_q.eps, site.norm_v.eps,
                                            site.clip_r.eps, bound.conv_k.segment, bound.conv_v.segment};
    if (site.clip_k.eps != site.clip_q.eps) {
        return "the clips of Q and K differ in their epsilon";
    }
    const uint32_t l1_room = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device), metalium_l1_live_reserve(ctx->device));
    if (const char * refusal = ttggml::attn_inputs_refusal(in, params, l1_room)) {
        return refusal;
    }
    const std::vector<ttnn::Tensor> out = ttggml::attn_inputs(in, params);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.q->extra), reshape_tt_tensor_into_ggml(out[0], site.q));
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(site.root->extra), reshape_tt_tensor_into_ggml(out[1], site.root));
    for (const ggml_tensor * write : { site.k.set_rows, site.v.set_rows }) {   // read through its cache
        static_cast<ggml_tensor_extra_metalium *>(write->extra)->tensor.reset();
    }
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::attn_inputs);
    metalium_log_once(fmt::format("attn_inputs: one program, {}, q {} k {} r {} scales {} {} tau {}, cache {} cells", tau ? "whole context" : "sliding",
                                  q.dtype(), k.dtype(), r.dtype(), scale_q.dtype(), scale_r.dtype(), tau ? fmt::format("{}", tau->dtype()) : "none",
                                  k_state->cache->logical_shape()[-2]));
    return nullptr;
}

struct injected_fault : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The separate steps in the order of the graph. A second convolution of the same token would move the saved tokens on twice, so a finished step is
// remembered until the pass ends (`bound.done`) and not run again after a fault. A captured pass that faults has run nothing and starts over.
void attn_inputs_steps(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_inputs_bound & bound, bool fault)
{
    const ggml_metalium_attn_inputs_site & site = bound.site;
    uint32_t step = 0;
    const auto run = [&](const auto & body) {
        const uint32_t bit = 1u << step++;
        if (g_metalium_trace_capturing) {
            body();
            return;
        }
        if ((*bound.done & bit) != 0) {
            return;
        }
        body();
        *bound.done |= bit;
        if (fault) {
            throw injected_fault("GGML_METALIUM_TEST_ATTN_INPUTS_THROW");
        }
    };
    run([&] { ggml_metalium_ssm_conv_step(bound.conv_k); });
    run([&] { ggml_metalium_head_clip_run(ctx, site.clip_k); });
    run([&] { ggml_metalium_ssm_conv_step(bound.conv_v); });
    run([&] { ggml_metalium_head_norm_run(ctx, site.norm_v); });
    run([&] { GGML_ASSERT(metalium_execute_kv_update(ctx, site.k.set_rows)); });
    run([&] { GGML_ASSERT(metalium_execute_kv_update(ctx, site.v.set_rows)); });
    run([&] { ggml_metalium_head_clip_run(ctx, site.clip_q); });
    if (site.tau != nullptr) {
        run([&] { ggml_metalium_run_binary(ctx, site.q); });
    }
    run([&] { ggml_metalium_head_clip_run(ctx, site.clip_r); });
    if (site.tau != nullptr) {
        run([&] { ggml_metalium_run_binary(ctx, site.root); });
    }
}

} // namespace

void ggml_metalium_attn_inputs_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_inputs_bound & bound)
{
    // GGML_METALIUM_TEST_ATTN_INPUTS_THROW=1: a fault after each of them, the root run again as the node loop does after one it can recover from
    static const bool fault = ggml_metalium_env_flag("GGML_METALIUM_TEST_ATTN_INPUTS_THROW", false);
    const ggml_metalium_attn_inputs_site & site = bound.site;
    // the node loop does this for the nodes it runs, and these are inert
    for (ggml_tensor * write : { bound.cpy_k, bound.cpy_v, site.k.set_rows, site.v.set_rows }) {
        metalium_drop_host_copies(write);
    }
    const char * reason = attn_inputs_try(ctx, bound);
    if (reason == nullptr) {
        return;
    }
    metalium_log_once(fmt::format("attn_inputs: not run, {}; the separate steps run", reason));
    if (fault && !g_metalium_trace_capturing) {
        metalium_log_once("attn_inputs: thrown after each step (GGML_METALIUM_TEST_ATTN_INPUTS_THROW)");
    }
    for (bool finished = false; !finished;) {
        try {
            attn_inputs_steps(ctx, bound, fault);
            finished = true;
        } catch (const injected_fault &) {
        }
    }
    // inert nodes: no release is scheduled for what the steps stored in them
    for (const ggml_tensor * node : { site.k.conv, site.v.conv, site.clip_k.root, site.norm_v.root, site.tau != nullptr ? site.clip_q.root : nullptr,
                                      site.tau != nullptr ? site.clip_r.root : nullptr }) {
        if (node != nullptr) {
            static_cast<ggml_tensor_extra_metalium *>(node->extra)->tensor.reset();
        }
    }
}
