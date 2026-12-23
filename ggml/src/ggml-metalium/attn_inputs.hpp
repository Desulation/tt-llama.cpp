// SPDX-License-Identifier: MIT

#pragma once

#include "attn-inputs.hpp"
#include "ggml-metalium-internal.hpp"

#include <cstdint>
#include <memory>

// A site of the attn_inputs fusion bound for one pass (compiler.cpp AttnInputsLowering)
struct ggml_metalium_attn_inputs_bound {
    ggml_metalium_attn_inputs_site site;
    ggml_metalium_ssm_conv_step_operands conv_k, conv_v;
    ggml_tensor * cpy_k = nullptr, * cpy_v = nullptr;     // the writes of the saved tokens
    std::shared_ptr<uint32_t> done;                       // the separate steps finished in this pass
};

// attn_inputs_run.cpp
void ggml_metalium_attn_inputs_run(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_inputs_bound & bound);
