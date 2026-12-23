// SPDX-License-Identifier: MIT

// The attn_inputs fusion's run (compiler.cpp AttnInputsLowering): Q, R, the K and V cache rows and the saved tokens of a matched site
// (attn-inputs.hpp), by the convolutions, the clips, the norm and the cache writes on their own.

#include "attn-inputs.hpp"
#include "attn_inputs.hpp"
#include "head_clip.hpp"
#include "ggml-metalium-internal.hpp"

#include <stdexcept>

namespace {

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
    // GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE=1: every site takes the separate steps
    static const bool refuse = ggml_metalium_env_flag("GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE", false);
    // GGML_METALIUM_TEST_ATTN_INPUTS_THROW=1: a fault after each of them, the root run again as the node loop does after one it can recover from
    static const bool fault = ggml_metalium_env_flag("GGML_METALIUM_TEST_ATTN_INPUTS_THROW", false);
    const ggml_metalium_attn_inputs_site & site = bound.site;
    // the node loop does this for the nodes it runs, and these are inert
    for (ggml_tensor * write : { bound.cpy_k, bound.cpy_v, site.k.set_rows, site.v.set_rows }) {
        metalium_drop_host_copies(write);
    }
    const char * reason = refuse ? "GGML_METALIUM_TEST_ATTN_INPUTS_REFUSE is set" : "there is no program yet";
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
