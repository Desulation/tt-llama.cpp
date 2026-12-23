// SPDX-License-Identifier: MIT

#pragma once

// Path admission. A device path whose verdict differs between architectures, or has to be calibrated before it
// runs by default, is a ggml_metalium_arch_path. Verdicts per architecture are recorded by the maintainers' calibration
// runs in ggml/src/ggml-metalium/admission/admission.json, which CMake turns into the built-in row table. A path without
// a verdict is uncalibrated and refused.
// Precedence: the path's GGML_METALIUM_<X> switch, then GGML_METALIUM_ADMIT, then the rows
// (GGML_METALIUM_ADMISSION=<file> replaces the built-in rows), else uncalibrated. A path with its own variable has a
// tri-state switch (compute-policy.hpp): unset uses the rows, 1 forces on, 0 forces off. Recurrent consumers (the
// SSM_SCAN lowering, the GDN core, the WKV7 recurrence, the SSM_CONV chain) are capabilities, not paths: a node
// predicate in code plus per-architecture op tests.

#include "../ggml-impl.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

enum class ggml_metalium_arch_path : uint8_t {
    swiglu_f32,                    // SWIGLU F32 residency contract (FLOAT32 operands, producer_f32 matmuls)
    concat_untilize_fallback,      // tile-padded axis-0/1 CONCAT through ttnn's untilize fallback (GDN conv_input)
    layer_norm_ttprm,              // ttprm::layer_norm for GGML_OP_NORM
    float_weight_leaf,             // F16 / BF16 weight leaf stored BFLOAT16 on the device
    float_weight_fp32_accumulation, // matmul of a BFLOAT16 weight leaf with FP32 accumulation
    prec_f32_matmul,               // GGML_PREC_F32 matmul with FP32 destination and partials
    prec_f32_matmul_hifi3,         // the GGML_PREC_F32 matmul at HiFi3 instead of HiFi4
    decode_matmul_l1_blocks,       // decode matmul K block sized to the L1 budget
    l2_norm_without_gdn,           // L2_NORM on its own ttnn path, outside the GDN core
    attention_softcap_default,     // stock-op softcap lowering by default
    mul_mat_id_sparse,             // MUL_MAT_ID through the indexed ttnn::sparse_matmul
    router_family,                 // gated members of the MoE router family
    decode_attention_default,      // one-token decode attention routes
    decode_window_default,         // sliding window and sinks on the explicit-mask decode lowering
    attention_mla_default,         // MLA attention with V as a dim-prefix window of K
    kv_fused_default,              // multi-token K/V pair as one indexed_fused_update_cache program
    float16_activation,            // 16-bit float activation (not a weight or KV lineage) stored BFLOAT16
    block_float_operand,           // block-float tensor read outside the matmul weight and gather roles
    fusion_lowerings_extended,     // compiler fusions outside the ten every model graph runs
    kv_general,                    // general K/V writer forms (several streams, odd head_dim) and multi-stream matmul
    add_id,                        // ADD_ID (per-expert bias rows) on the device
    moe_groups,                    // grouped router FILL and group mask, kept-group multi-column GET_ROWS
    top_k_wide,                    // TOP_K rows past the single-core sort via ttnn::sort's cross-core programs
    mul_mat_id_k_fold,             // one-tile-wide MUL_MAT_ID with K folded into N
    moe_combine,                   // MoE weighted k-slot sum as one FP32 weighted sum (moe-ffn.hpp)
    moe_compute,                   // routed FFN with BFLOAT4_B experts as moe_compute calls on one chip (moe_compute.cpp)
    decode_explicit_streams,       // explicit-mask decode lowering over a multi-stream cache
    attention_streams,             // attention over a multi-stream cache (causal decode, masked prefill)
    soft_max_fp32,                 // SOFT_MAX in FP32 on the accurate SFPU programs instead of ttnn::softmax
    ssm_scan_fused,                // one-token SSM_SCAN step as one fused program
    ssm_scan_fused_loop,           // token loop of the fused SSM_SCAN program (several tokens or sequences)
    rms_norm_sharded,              // one-tile-row RMS norm on the width-sharded layernorm program
    bf4_matmul_lofi,               // matmul over a BFLOAT4_B weight store at LoFi
    bf8_matmul_hifi2,              // matmul over a BFLOAT8_B weight store at HiFi2
    decode_matmul_dram_sharded,    // wide weight leaf moved to its DRAM-sharded store (DRAM-sharded and 2D programs)
    mul_mat_batch_fold,            // MUL_MAT with src1's batch dims folded into rows over a one-matrix weight
    gdn_fused_step,                // one-token GATED_DELTA_NET step and q / k L2_NORM as one program
    gdn_fused_layer,               // one-token GDN layer between its projections as one program
    mul_mat_id_expert_groups,      // multi-token MUL_MAT_ID run expert-major in 32-row groups
    moe_combine_rows,              // multi-token slot sum over expert-groups rows kept in pair order (moe-ffn.hpp)
    mul_mat_id_groups_inverse,     // expert-groups rows tiled from a per-pass pair map (compute-policy.hpp)
    moe_glu_groups,                // split GLU run on the expert-groups product tiles (moe-ffn.hpp)
    decode_matmul_split_k,         // narrow weight leaf on its K-group store, one batched matmul plus tile sum
    bank_stream_matmul,            // matmul over a DRAM-sharded store on the bank-stream program (LM heads)
    decode_gated_ffn_l1,           // one-tile-row gated FFN over three DRAM-sharded stores with x in L1
    decode_l1_handoffs,            // one-tile-row results handed between width-sharded programs in L1
    prefill_matmul_2d,             // multi-tile-row matmul on the 2D program over the whole grid, sized to L1
    head_split_tiles,              // RESHAPE between [S, H x D] and [S, H, D] as a tile-page copy plus transpose
    topk_moe,                      // MoE router as one FLOAT32 data-movement program with exact picks (moe-router.hpp)
    gdn_prefill_rows,              // token-major recurrent conv window and GDN chunk core
    decode_matmul_pipeline,        // one-tile-row matmul on ttnn's multi-core DRAM-sharded pipeline
    decode_swiglu_bf16,            // split SWIGLU at one tile row in BFLOAT16 instead of the swiglu_f32 contract
    gdn_snapshot_rows,             // fused GDN layer writing each token's snapshot rows itself
    gdn_dest_chain,                // one-token fused GDN chain kept in DEST between packs
    gdn_reader_rows,               // fused GDN reader building tiles by face rows
    gdn_slot_copies,               // fused GDN snapshot form over conv windows written as one CPY per rollback slot
    ssm_conv_tiles,                // token-major conv window as one program over the projection's tiles
    gdn_heads_norm,                // head-major GDN core output kept through its gated norm
    attn_heads_join,               // prefill attention head join from the SDPA's head-major result
    rope_tile_stream,              // ROPE program streaming whole partner tiles with L1-resident coefficients
    attn_heads_rope,               // prefill q head-major through its RMS norm and RoPE into the SDPA
    attn_heads_kv,                 // prefill K and V head-major into the paired KV cache writer
    prefill_sdpa_causal,           // prefill SDPA on ttnn's causal program, other masks with a block map
    prefill_sdpa_chunks,           // tuned prefill SDPA q / k chunk sizes (ggml_metalium_prefill_sdpa_chunks_tuned_for)
    prefill_sdpa_streaming,        // prefill SDPA on ttnn's streaming program (BF16 destination)
    prefill_sdpa_bf8,              // prefill SDPA with q, k and v as BFLOAT8_B
    attention_rows,                // FLASH_ATTN_EXT over per-slice K/V rows (paged decode, prefill SDPA)
    prefill_sharded_row_blocks,    // multi-tile-row matmul over a DRAM-sharded store on the row-blocks plan
    prefill_glu_bf16,              // prefill GLU in BFLOAT16 instead of the swiglu_f32 FLOAT32 operands
    prefill_act_bf8,               // multi-tile-row weight matmul reading its activation as BFLOAT8_B
    prefill_sharded_wide_grid,     // multi-tile-row matmul over a DRAM-sharded store on the wide grid plan
    prefill_matmul_model,          // multi-tile-row matmul on the cost model's plan (matmul-plan.hpp)
    prefill_store_view,            // multi-tile-row matmul reading a DRAM-sharded store in place as an ND-sharded view
    rope_kv_write,                 // one-token K RoPE written straight into the KV cache rows
    rope_norm,                     // one-token ROPE(MUL(RMS_NORM(x), w)) as one RoPE program
    norm_residual,                 // one-row RMS norm and weight with the residual as its bias row
    decode_head_rows,              // head split and join of a sub-tile-row activation as one row-moving program
    moe_slab_decode,               // one-token MoE GLU kept in the sparse matmul's [1, k, 1, N] slab form (moe-ffn.hpp)
    hc_gate_fold,                  // hyper-connection stream weights folded into DSV4_HC_POST's broadcast multiply
    rms_norm_scale,                // scalar SCALE between an RMS norm and its weight folded into the weight
    add_activation,                // activation of a private ADD as the add's post activation
    moe_combine_chain,             // ADD after a MoE slot sum added in the program that rounds it
    sibling_matmul_merge,          // two one-tile-row MUL_MATs of one activation as one matmul over a merged store
    stream_block_matmul,           // one-row MUL_MAT over a flattened S x K / S activation on the stream-block store
    hc_pre_flat_gate,              // gated one-token DSV4_HC_PRE whose gate is the reshape of one row
    gdn_prefill_io,                // gdn_prefill_rows prep and state relayout in the neighbours' layouts
    prefill_store_k_block,         // multi-tile-row matmul over a DRAM-sharded store keeping a K block of 4+ tiles
    trace_own_held,                // captured trace owning held-form results and per-pass RoPE tables
    hc_rows_held,                  // prefill hyper-connection streams held as token rows [1, 1, T, hc x n_embd]
    prefill_sibling_matmul,        // two multi-tile-row MUL_MATs of one activation as one matmul over a merged store
    hc_stream_weight_tiles,        // per-stream weight of held streams as rows repeated over a tile in L1
    trace_release_views,           // released view results freed as pass temporaries instead of held by the capture
    input_device_tilize,           // step input of 64 KiB or more tilized on the device
    moe_groups_bias,               // per-expert bias added inside the expert-groups sparse matmul (moe-groups-bias.hpp)
    moe_groups_tall,               // expert-groups form in A batches of up to four groups (moe-groups-tall.hpp)
    tp_late_reduce,                // tensor-parallel partial sums reduced once at the first non-linear reader
    hc_stream_mix,                 // gated DSV4_HC_PRE over token rows as one FP32-destination program
    hc_stream_norm_weight,         // MUL(RMS_NORM(x), w) over held hc token rows as one program
    hc_stream_post,                // identity-comb DSV4_HC_POST over held token rows as one program
    prefill_matmul_deep_k,         // prefill 2D plan ranking deep K blocks (up to 16 tiles) first
    prefill_norm_wide,             // few-tile-row RMS norm on ttnn's 2D pre- and post-all-gather programs
    moe_decode_bias,               // one-token per-expert bias inside the indexed sparse matmul (moe-decode-bias.hpp)
    gdn_prefill_glue,              // conv window history read from and written back to the store's row fold
    gdn_prefill_fused,             // gdn_prefill_io core as ttnn's fused chunk program
    gdn_gated_norm,                // head-major GDN gated norm as one program
    gdn_wy_solve,                  // chunked GDN per-chunk WY inverses by the SFPU forward-substitution solve
    hc_up_mix,                     // gated DSV4_HC_PRE whose gate is a weight leaf's MUL_MAT, as one program
    tp_split_gates,                // TP delta-net gate and beta chains split by value head (placement-plan.hpp)
    tp_gate_vectors,               // TP delta-net per-value-head vectors split at upload (weight-placement.hpp)
    tp_select_partition,           // tensor-parallel last-dim partition as one 0/1 selection matmul (tp_select.hpp)
    tp_bank_pad,                   // TP dense FFN share padded to whole DRAM bank shards (weight-placement.hpp)
    decode_short_k_bank_stream,    // one-row matmul too short in K for the DRAM-sharded program, on bank-stream
    prefill_glu_act_multiply,      // prefill_glu_bf16 with the gate activation in the multiply's program
    hc_up_mix_balance,             // hc_up_mix output tiles split over the grid in whole tile-row groups
    hc_stream_norm_split,          // hc_stream_norm_weight spread by stream and column chunk
    gdn_heads_sigmoid_gate,        // head-major GDN gated norm for a SIGMOID gate or z through a contiguous VIEW
    prefill_norm_wide_fused,       // residual ADD and the wide RMS norm as one program
    kv_pair_write,                 // multi-token K/V pair as one kv_pair_write program over all its rows
    row_bucket,                    // prefill graph of R tokens run as its shadow at 32-row buckets (row-bucket-plan.hpp)
    kv_bucket,                     // the shadow's attention over K/V cells in fixed steps past n_kv, the extra cells masked
    rope_heads_norm,               // prefill q / k norm + RoPE as one program reading the flat projection rows
    row_bucket_warmup,             // the first short graph run at every first-turn bucket before its own pass (eager, capture)
    mla_heads_v,                   // MLA prefill attention head-major through the v_b absorption into one join for wo
    rope_decode_norm,              // one-token q / K norm + RoPE as one program, the heads the rows of one row block
    gdn_fast_feed,                 // one-token fused GDN layer reader: head reads first, unit reads behind the head tiles
    hc_post_norm,                  // one-token gated DSV4_HC_POST and the next per-stream RMS norm and weight as one program
    hc_pre_rows,                   // one-token gated DSV4_HC_PRE of a flat gate row as one program
    gdn_ab_merge,                  // one-token fused GDN layer: alpha and b projections as one matmul over a merged store
    ssm_conv_step,                 // one-token SSM_CONV window over a held conv store: conv, bias, SiLU and window roll as one program
    ssm_scan_gate,                 // one-token fused SSM_SCAN with Mamba-2's D skip and SiLU(z) gate in the same program
    gdn_lean_tail,                // one-token fused GDN layer: output gate inputs ahead of the sums exchange, lean scale
    gdn_qk_relay,                 // one-token fused GDN layer: q / k tap tiles built once a key head and relayed to its other cores
    gdn_lean_norm,                // one-token fused GDN layer: q / k L2 norms over the rows that carry them
    gdn_unit_fused,               // one-token fused GDN layer: the unit chain as fused SFPU passes over rep tiles in half-sync sections
    gdn_kda_step,                  // one-token fused GDN step: the per-key-column (KDA) gate
    gdn_ab_split_k,               // one-token fused GDN layer: the merged alpha / b matmul over K groups on many cores, partials summed
    norm_gguf_handoff,            // a decode norm result read in place (L1 shards) by GGUF ops, handoffs live across GGUF ops
    glu_row,                      // one-row decode SWIGLU as one program, the SiLU over row 0 only
    gguf_residual,                 // one-row MUL_MAT over a GGUF weight with its residual row added in the native op
    kernel_config_ring,           // the device opened with twice the kernel config ring (Blackhole): a large program is written beside the running ones
    gguf_rows16,                   // dense native GGUF weight held where its 16-row activation block fits L1 (32 rows do not)
    norm_narrow_handoff,          // a decode norm result read in place (L1 shards) by narrow DRAM-sharded stores
    depth_mix_inplace,            // one-token depth mix reading its states in place, the CONCAT chain inert
    gguf_rows_kpair,               // prefill GGUF rows op, K-blocked: K halves on the grid's halves, a sender a block
    gguf_collector_share,          // dense GGUF op: the activation collector takes a lighter share under writer scale prep
    gguf_prep_split,               // dense GGUF op: writer scale prep split with the reader, alternate groups
    mla_decode_heads_v,            // one-token MLA v_b result read by wo as a view of its head-major pages
    one_row_heads,                 // one-tile-row head split head-major by a view or one tile-run gather (no transpose)
    norm_row0,                    // one-token per-head RMS norm of a projection row as one program reading row 0 of x's tiles
    norm_row0_w512,               // one-token RMS norm of one row of 512 as one program reading row 0 of x's tiles
    norm_row0_w768,               // one-token RMS norm of one row of 768 as one program reading row 0 of x's tiles
    norm_row0_w2048,              // one-token RMS norm of one row of 2048 as one program reading row 0 of x's tiles
    norm_row0_w2304,              // one-token RMS norm of one row of 2304 as one program reading row 0 of x's tiles
    norm_row0_w2816s,             // one-token RMS norm of one row of 2816 times a constant as one program reading row 0 of x's tiles
    depth_mix_rows,               // prompt-chunk depth mix as one program over 32-token row blocks, the CONCAT chain and the op chain inert
    rel_bias_rows,                // prompt-chunk relative-position attention mask as one program from w, r, the sinks, the ids and the mask
    short_conv_rows,              // prompt-chunk short convolution as one program: saved tokens, taps, residual, scale and the new saved tokens
    qkvr_rows,                    // a prompt chunk's attention inputs (per-head clip or norm) as one program each
    attn_step,                    // one token's attention with a relative-position bias, sinks and gate as one program over the caches in place
    attn_inputs,                  // one token's Q, K, V and R from the raw products to the attention's inputs and the cache rows as one program
    COUNT,
};

constexpr std::array<const char *, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> GGML_METALIUM_ARCH_PATH_NAMES = {
    "swiglu_f32", "concat_untilize_fallback", "layer_norm_ttprm", "float_weight_leaf",
    "float_weight_fp32_accumulation", "prec_f32_matmul", "prec_f32_matmul_hifi3", "decode_matmul_l1_blocks",
    "l2_norm_without_gdn",
    "attention_softcap_default", "mul_mat_id_sparse", "router_family",
    "decode_attention_default", "decode_window_default", "attention_mla_default", "kv_fused_default",
    "float16_activation", "block_float_operand", "fusion_lowerings_extended", "kv_general", "add_id", "moe_groups",
    "top_k_wide", "mul_mat_id_k_fold", "moe_combine", "moe_compute", "decode_explicit_streams", "attention_streams",
    "soft_max_fp32", "ssm_scan_fused", "ssm_scan_fused_loop",
    "rms_norm_sharded", "bf4_matmul_lofi", "bf8_matmul_hifi2", "decode_matmul_dram_sharded",
    "mul_mat_batch_fold", "gdn_fused_step", "gdn_fused_layer", "mul_mat_id_expert_groups",
    "moe_combine_rows", "mul_mat_id_groups_inverse", "moe_glu_groups",
    "decode_matmul_split_k", "bank_stream_matmul", "decode_gated_ffn_l1", "decode_l1_handoffs", "prefill_matmul_2d",
    "head_split_tiles", "topk_moe", "gdn_prefill_rows", "decode_matmul_pipeline", "decode_swiglu_bf16",
    "gdn_snapshot_rows", "gdn_dest_chain", "gdn_reader_rows", "gdn_slot_copies", "ssm_conv_tiles", "gdn_heads_norm",
    "attn_heads_join", "rope_tile_stream", "attn_heads_rope", "attn_heads_kv", "prefill_sdpa_causal",
    "prefill_sdpa_chunks", "prefill_sdpa_streaming", "prefill_sdpa_bf8", "attention_rows", "prefill_sharded_row_blocks", "prefill_glu_bf16", "prefill_act_bf8", "prefill_sharded_wide_grid",
    "prefill_matmul_model", "prefill_store_view",
    "rope_kv_write",
    "rope_norm",
    "norm_residual",
    "decode_head_rows",
    "moe_slab_decode",
    "hc_gate_fold",
    "rms_norm_scale",
    "add_activation",
    "moe_combine_chain",
    "sibling_matmul_merge",
    "stream_block_matmul",
    "hc_pre_flat_gate",
    "gdn_prefill_io",
    "prefill_store_k_block",
    "trace_own_held",
    "hc_rows_held",
    "prefill_sibling_matmul",
    "hc_stream_weight_tiles",
    "trace_release_views",
    "input_device_tilize",
    "moe_groups_bias",
    "moe_groups_tall",
    "tp_late_reduce",
    "hc_stream_mix",
    "hc_stream_norm_weight",
    "hc_stream_post",
    "prefill_matmul_deep_k",
    "prefill_norm_wide",
    "moe_decode_bias",
    "gdn_prefill_glue",
    "gdn_prefill_fused",
    "gdn_gated_norm",
    "gdn_wy_solve",
    "hc_up_mix",
    "tp_split_gates",
    "tp_gate_vectors",
    "tp_select_partition",
    "tp_bank_pad",
    "decode_short_k_bank_stream",
    "prefill_glu_act_multiply",
    "hc_up_mix_balance",
    "hc_stream_norm_split",
    "gdn_heads_sigmoid_gate",
    "prefill_norm_wide_fused",
    "kv_pair_write",
    "row_bucket",
    "kv_bucket",
    "rope_heads_norm",
    "row_bucket_warmup",
    "mla_heads_v",
    "rope_decode_norm",
    "gdn_fast_feed",
    "hc_post_norm",
    "hc_pre_rows",
    "gdn_ab_merge",
    "ssm_conv_step",
    "ssm_scan_gate",
    "gdn_lean_tail",
    "gdn_qk_relay",
    "gdn_lean_norm",
    "gdn_unit_fused",
    "gdn_kda_step",
    "gdn_ab_split_k",
    "norm_gguf_handoff",
    "glu_row",
    "gguf_residual",
    "kernel_config_ring",
    "gguf_rows16",
    "norm_narrow_handoff",
    "depth_mix_inplace",
    "gguf_rows_kpair",
    "gguf_collector_share",
    "gguf_prep_split",
    "mla_decode_heads_v",
    "one_row_heads",
    "norm_row0",
    "norm_row0_w512",
    "norm_row0_w768",
    "norm_row0_w2048",
    "norm_row0_w2304",
    "norm_row0_w2816s",
    "depth_mix_rows",
    "rel_bias_rows",
    "short_conv_rows",
    "qkvr_rows",
    "attn_step",
    "attn_inputs",
};

constexpr const char * ggml_metalium_arch_path_name(ggml_metalium_arch_path path)
{
    return path < ggml_metalium_arch_path::COUNT ? GGML_METALIUM_ARCH_PATH_NAMES[static_cast<size_t>(path)] : "COUNT";
}

constexpr bool ggml_metalium_arch_path_from_name(std::string_view name, ggml_metalium_arch_path * path)
{
    for (size_t index = 0; index < GGML_METALIUM_ARCH_PATH_NAMES.size(); ++index) {
        if (name == GGML_METALIUM_ARCH_PATH_NAMES[index]) {
            *path = static_cast<ggml_metalium_arch_path>(index);
            return true;
        }
    }
    return false;
}

// The fusion lowerings the fusion_lowerings_extended path gates; every other fusion runs where its op runs.
constexpr bool ggml_metalium_fusion_lowering_extended(std::string_view name)
{
    return name == "mac" || name == "lerp" || name == "head_norm" || name == "head_affine" || name == "rk_gate" ||
        name == "k_update" || name == "l2_head_norm" || name == "ttprm_norm_affine";
}

enum class ggml_metalium_admission_verdict : uint8_t {
    admitted,      // a calibration run measured every row of the path's plan on this architecture and every rule held
    refused,       // a calibration run measured every row and a rule failed (decided_by names it with its numbers)
    uncalibrated,  // no calibration run, or a row missing: refused until one lands
};

constexpr const char * ggml_metalium_admission_verdict_name(ggml_metalium_admission_verdict verdict)
{
    switch (verdict) {
        case ggml_metalium_admission_verdict::admitted:     return "admitted";
        case ggml_metalium_admission_verdict::refused:      return "refused";
        case ggml_metalium_admission_verdict::uncalibrated: return "uncalibrated";
    }
    return "unknown";
}

// One (path, architecture) row: the generated built-in table (cmake/admission_table.cmake from admission.json) or
// an override file. architecture is "blackhole" or "wormhole_b0" (the attestation's names); die_classes lists the
// measured classes the verdict is the worst of; run_id is empty where no run decided.
struct ggml_metalium_admission_row {
    ggml_metalium_arch_path path;
    const char * architecture;
    ggml_metalium_admission_verdict verdict;
    const char * run_id;
    const char * decided_by;
    const char * die_classes;
};

struct ggml_metalium_admission_entry {
    ggml_metalium_admission_verdict verdict = ggml_metalium_admission_verdict::uncalibrated;
    std::string reason;   // one line: path, verdict, die class, rule, run id
};

// A path's taken mark counts only inside the dispatch of a computed graph node (ggml_metalium_node_dispatch_scope), so
// `Metalium: path <p> taken` says a program of the path was built or run. Elsewhere a predicate is a pure question; a
// fusion's bind collects its site's marks (ggml_metalium_taken_collector_scope) for the compiler to record at lowering.
struct ggml_metalium_taken_context {
    int dispatch_depth = 0;
    std::vector<ggml_metalium_arch_path> * collector = nullptr;
};

inline ggml_metalium_taken_context & ggml_metalium_taken_context_here()
{
    thread_local ggml_metalium_taken_context context;
    return context;
}

struct ggml_metalium_node_dispatch_scope {
    ggml_metalium_node_dispatch_scope() { ++ggml_metalium_taken_context_here().dispatch_depth; }
    ~ggml_metalium_node_dispatch_scope() { --ggml_metalium_taken_context_here().dispatch_depth; }
    ggml_metalium_node_dispatch_scope(const ggml_metalium_node_dispatch_scope &) = delete;
    ggml_metalium_node_dispatch_scope & operator=(const ggml_metalium_node_dispatch_scope &) = delete;
};

struct ggml_metalium_taken_collector_scope {
    explicit ggml_metalium_taken_collector_scope(std::vector<ggml_metalium_arch_path> & marks)
        : previous(ggml_metalium_taken_context_here().collector)
    {
        ggml_metalium_taken_context_here().collector = &marks;
    }
    ~ggml_metalium_taken_collector_scope() { ggml_metalium_taken_context_here().collector = previous; }
    ggml_metalium_taken_collector_scope(const ggml_metalium_taken_collector_scope &) = delete;
    ggml_metalium_taken_collector_scope & operator=(const ggml_metalium_taken_collector_scope &) = delete;

    std::vector<ggml_metalium_arch_path> * previous;
};

// A plan-time phase (op support, fusion matching, a graph's FLOAT32 operand marks): the predicates it asks mark nothing, not
// even a dropped mark. A bind inside it collects its own marks (the innermost collector wins).
struct ggml_metalium_plan_query_scope {
    std::vector<ggml_metalium_arch_path> discarded{};
    ggml_metalium_taken_collector_scope quiet{discarded};
};

// The resolved admission of one device: a verdict and a one-line reason per path, built once at device open by
// ggml_metalium_admission_resolve. The only later mutations are the once-per-process "path taken" and dropped-mark latches.
struct ggml_metalium_admission {
    std::string architecture;
    std::string die_class;
    std::string source;   // "built-in admission.json sha256 <12 hex>" or the override file's path
    std::array<ggml_metalium_admission_entry, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> paths{};
    bool print_taken = false;
    mutable std::array<bool, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> taken{};
    // a mark made outside any node's dispatch, where it cannot count (mark_taken); reported at teardown when never counted
    mutable std::array<bool, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> dropped{};
    // node dispatches that would take an admitted path this build cannot run (a tt-metal feature the pin lacks): counted, so a
    // pin change shows in a gate's census, not only in one log line (mark_build_refused)
    mutable std::array<uint64_t, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> build_refused{};

    bool admits(ggml_metalium_arch_path path) const
    {
        return path < ggml_metalium_arch_path::COUNT &&
            paths[static_cast<size_t>(path)].verdict == ggml_metalium_admission_verdict::admitted;
    }

    ggml_metalium_admission_verdict verdict(ggml_metalium_arch_path path) const
    {
        return path < ggml_metalium_arch_path::COUNT ? paths[static_cast<size_t>(path)].verdict
                                                     : ggml_metalium_admission_verdict::uncalibrated;
    }

    const char * reason(ggml_metalium_arch_path path) const
    {
        return path < ggml_metalium_arch_path::COUNT ? paths[static_cast<size_t>(path)].reason.c_str() : "no such path";
    }

    // A node's program took the path: one line per process per path under GGML_METALIUM_PRINT_REJECTED_OPS.
    void mark_taken(ggml_metalium_arch_path path) const
    {
        ggml_metalium_taken_context & here = ggml_metalium_taken_context_here();
        if (path >= ggml_metalium_arch_path::COUNT) {
            return;
        }
        if (here.collector != nullptr) {
            here.collector->push_back(path);
            return;
        }
        if (here.dispatch_depth == 0) {
            dropped[static_cast<size_t>(path)] = true;
            return;
        }
        if (taken[static_cast<size_t>(path)]) {
            return;
        }
        taken[static_cast<size_t>(path)] = true;
        if (print_taken) {
            // straight to stderr under GGML_METALIUM_PRINT_REJECTED_OPS: a host's log callback may drop INFO (the admission
            // runner's census and KL rows read these lines from llama-completion and llama-perplexity)
            fprintf(stderr, "Metalium: path %s taken (%s)\n", ggml_metalium_arch_path_name(path), die_class.c_str());
        }
    }

    // A node's dispatch would take the admitted path, but this build cannot run it (`why`: the missing feature). Counted only
    // inside a node's dispatch, like a taken mark; the first one prints a line under GGML_METALIUM_PRINT_REJECTED_OPS and the
    // teardown prints the count (build_refused_report).
    void mark_build_refused(ggml_metalium_arch_path path, const char * why) const
    {
        const ggml_metalium_taken_context & here = ggml_metalium_taken_context_here();
        if (path >= ggml_metalium_arch_path::COUNT || here.collector != nullptr || here.dispatch_depth == 0) {
            return;
        }
        if (build_refused[static_cast<size_t>(path)]++ == 0 && print_taken) {
            fprintf(stderr, "Metalium: path %s refused by the build (%s): %s\n", ggml_metalium_arch_path_name(path),
                    die_class.c_str(), why);
        }
    }

    // "<path> <dispatches>, ..." over the paths the build refused at a node's dispatch; empty when none.
    std::string build_refused_report() const
    {
        std::string text;
        for (size_t i = 0; i < build_refused.size(); ++i) {
            if (build_refused[i] != 0) {
                text += (text.empty() ? "" : ", ") + std::string(ggml_metalium_arch_path_name(static_cast<ggml_metalium_arch_path>(i))) +
                    " " + std::to_string(build_refused[i]);
            }
        }
        return text;
    }

    // Paths marked only outside a node's dispatch (every mark dropped, none counted): their census never sees them although
    // a predicate asked for them. Empty when every dropped path was also counted under a dispatch.
    std::string dropped_only() const
    {
        std::string names;
        for (size_t i = 0; i < dropped.size(); ++i) {
            if (dropped[i] && !taken[i]) {
                names += (names.empty() ? "" : ", ") + std::string(ggml_metalium_arch_path_name(static_cast<ggml_metalium_arch_path>(i)));
            }
        }
        return names;
    }

    size_t count(ggml_metalium_admission_verdict which) const
    {
        size_t total = 0;
        for (const ggml_metalium_admission_entry & entry : paths) {
            total += entry.verdict == which ? 1 : 0;
        }
        return total;
    }
};

// GGML_METALIUM_ADMIT=<path>=on|off[,<path>=on|off...] over the enum names. Fills overrides with +1 (on) / -1 (off);
// returns nullptr, or the token that does not parse (the backend aborts on it).
inline const char * ggml_metalium_admit_overrides(
        const char * value,
        std::array<int8_t, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> & overrides)
{
    overrides.fill(0);
    if (value == nullptr) {
        return nullptr;
    }
    std::string_view rest(value);
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        std::string_view token = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        while (!token.empty() && token.front() == ' ') token.remove_prefix(1);
        while (!token.empty() && token.back() == ' ') token.remove_suffix(1);
        if (token.empty()) {
            continue;
        }
        const size_t equals = token.find('=');
        ggml_metalium_arch_path path{};
        if (equals == std::string_view::npos || !ggml_metalium_arch_path_from_name(token.substr(0, equals), &path)) {
            return token.data();
        }
        const std::string_view setting = token.substr(equals + 1);
        if (setting == "on" || setting == "1") {
            overrides[static_cast<size_t>(path)] = 1;
        } else if (setting == "off" || setting == "0") {
            overrides[static_cast<size_t>(path)] = -1;
        } else {
            return token.data();
        }
    }
    return nullptr;
}

// The state of one device from its rows: per path, GGML_METALIUM_ADMIT's setting, else the row for this architecture,
// else uncalibrated. The reason names the path, verdict, die class, rule and run, or the calibrating command.
inline ggml_metalium_admission ggml_metalium_admission_resolve(
        std::string_view architecture,
        std::string_view die_class,
        const ggml_metalium_admission_row * rows,
        size_t row_count,
        std::string_view source,
        const char * admit_environment,
        bool print_taken = false)
{
    ggml_metalium_admission state;
    state.architecture = std::string(architecture);
    state.die_class = std::string(die_class);
    state.source = std::string(source);
    state.print_taken = print_taken;
    std::array<int8_t, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> overrides{};
    ggml_metalium_admit_overrides(admit_environment, overrides);
    for (size_t index = 0; index < static_cast<size_t>(ggml_metalium_arch_path::COUNT); ++index) {
        const auto path = static_cast<ggml_metalium_arch_path>(index);
        ggml_metalium_admission_entry & entry = state.paths[index];
        const std::string head = std::string(ggml_metalium_arch_path_name(path));
        if (overrides[index] != 0) {
            entry.verdict = overrides[index] > 0 ? ggml_metalium_admission_verdict::admitted
                                                 : ggml_metalium_admission_verdict::refused;
            entry.reason = head + (overrides[index] > 0 ? " admitted" : " refused") + " on " + state.die_class +
                ": GGML_METALIUM_ADMIT=" + head + (overrides[index] > 0 ? "=on" : "=off");
            continue;
        }
        const ggml_metalium_admission_row * row = nullptr;
        for (size_t r = 0; r < row_count; ++r) {
            if (rows[r].path == path && architecture == rows[r].architecture) {
                row = &rows[r];
                break;
            }
        }
        if (row == nullptr || row->verdict == ggml_metalium_admission_verdict::uncalibrated) {
            const std::string decided = row == nullptr || row->decided_by == nullptr || row->decided_by[0] == '\0'
                ? std::string("no row") : std::string(row->decided_by);
            entry.verdict = ggml_metalium_admission_verdict::uncalibrated;
            entry.reason = head + " uncalibrated on " + state.die_class + ": " + decided +
                " (no verdict from the maintainers' calibration runs)";
            continue;
        }
        entry.verdict = row->verdict;
        entry.reason = head + " " + ggml_metalium_admission_verdict_name(row->verdict) + " on " + state.die_class + ": " +
            row->decided_by + " (run " + row->run_id + (row->die_classes != nullptr && row->die_classes[0] != '\0'
                                                             ? std::string(", measured on ") + row->die_classes
                                                             : std::string()) + ")";
    }
    return state;
}

// Test fixtures: every path at one verdict, or the named paths admitted and the rest uncalibrated.
inline ggml_metalium_admission ggml_metalium_admission_all(
        std::string_view architecture,
        ggml_metalium_admission_verdict verdict)
{
    ggml_metalium_admission state = ggml_metalium_admission_resolve(architecture, std::string(architecture) + "-test",
                                                                   nullptr, 0, "test fixture", nullptr);
    if (verdict == ggml_metalium_admission_verdict::uncalibrated) {
        return state;   // the resolver's own uncalibrated lines, naming the calibrating command
    }
    for (size_t index = 0; index < state.paths.size(); ++index) {
        state.paths[index].verdict = verdict;
        state.paths[index].reason = std::string(ggml_metalium_arch_path_name(static_cast<ggml_metalium_arch_path>(index))) +
            " " + ggml_metalium_admission_verdict_name(verdict) + " on " + state.die_class + ": test fixture";
    }
    return state;
}

inline ggml_metalium_admission ggml_metalium_admission_admitting(
        std::string_view architecture,
        std::initializer_list<ggml_metalium_arch_path> admitted)
{
    ggml_metalium_admission state = ggml_metalium_admission_all(architecture, ggml_metalium_admission_verdict::uncalibrated);
    for (ggml_metalium_arch_path path : admitted) {
        state.paths[static_cast<size_t>(path)].verdict = ggml_metalium_admission_verdict::admitted;
        state.paths[static_cast<size_t>(path)].reason =
            std::string(ggml_metalium_arch_path_name(path)) + " admitted on " + state.die_class + ": test fixture";
    }
    return state;
}

// The two hubs every predicate reads the state through. Asked inside a node's dispatch (ggml_metalium_taken_context)
// an admission marks the path taken, so predicates check the node's shape first; asked elsewhere it marks nothing.
inline bool ggml_metalium_arch_admits(const ggml_metalium_admission & admission, ggml_metalium_arch_path path)
{
    if (!admission.admits(path)) {
        return false;
    }
    admission.mark_taken(path);
    return true;
}

// The reason a refused path prints (one line); the state's line for an admitted path as well.
inline const char * ggml_metalium_arch_evidence(const ggml_metalium_admission & admission, ggml_metalium_arch_path path)
{
    return admission.reason(path);
}

// The resolved admission of an opened Metalium device (defined in ggml-metalium.cpp; the hardware tests read the
// device's state through it). Aborts for a device of another backend.
struct ggml_backend_device;
const ggml_metalium_admission & ggml_backend_metalium_device_admission(ggml_backend_device * dev);
