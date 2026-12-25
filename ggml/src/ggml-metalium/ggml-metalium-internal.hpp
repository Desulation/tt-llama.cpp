// SPDX-License-Identifier: MIT

#pragma once

// Backend internals shared between ggml-metalium.cpp and the graph compiler.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <tuple>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config_types.hpp>
#include <ttnn/operations/data_movement/narrow/narrow.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/trace.hpp>

#include "compiler.hpp"
#include "compute-policy.hpp"
#include "experts-file.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "kv-cache.hpp"
#include "kv-cache-plan.hpp"
#include "metalium-log.hpp"
#include "moe-compute-pack.hpp"
#include "moe-router.hpp"
#include "norm_row0.hpp"
#include "placement-plan.hpp"
#include "row-bucket-plan.hpp"
#include "rope-lowering.hpp"
#include "tp_select.hpp"
#include "swiglu-view-lineage.hpp"
#include "weight-placement.hpp"

struct MetaliumBackendRuntime;
namespace tt::tt_metal::distributed {
class MeshDevice;
}

// ttnn::PadValue by structure; pinned to fill_implicit_tile_padding's parameter by test-metalium-kv-cache-contracts
using ggml_metalium_pad_value = std::variant<uint32_t, float>;

// Ids of KV writes decoded at graph entry; `tensor` is an INT32 [steps, users] table (-1 skips the user).
struct MetaliumKvPositionInput {
    ggml_metalium_kv_update update{};
    std::vector<int32_t> positions;
    std::vector<uint32_t> streams;
    uint32_t stream_count = 0;
    ggml_metalium_kv_writer_plan writer;
    std::shared_ptr<ttnn::Tensor> tensor;
    // Fused writer index pages: rows stream * capacity + position, [1, n] INT32 ROW_MAJOR, at most 256 rows each.
    std::vector<std::shared_ptr<ttnn::Tensor>> rows;
    // The quantized writer's index page: [1, n] INT32 rows stream * capacity + position of every token.
    std::shared_ptr<ttnn::Tensor> all_rows;
    bool all_rows_current = false;
};

// A layer's K and V multi-token SET_ROWS nodes bound to one indexed_fused_update_cache call per chunk of rows.
struct MetaliumKvFusedWrite {
    const ggml_tensor * first = nullptr;
    const ggml_tensor * second = nullptr;
    uint32_t rows = 0;
    uint32_t chunks = 0;
    uint32_t chunk_rows = 0;   // rows a call: GGML_METALIUM_KV_FUSED_CHUNK_ROWS, or all of them on the kv_pair_write path
    std::shared_ptr<ttnn::Tensor> first_update;
    const char * first_source = nullptr;
    bool first_head_major = false;   // first_update is [1, heads, T, head_dim], not [1, T, heads, head_dim]
};

// The device allocation behind an adopted KV root, canonical [S, H, T, D] whatever the ggml view.
struct MetaliumKvQuantScratch {
    std::array<std::shared_ptr<ttnn::Tensor>, 2> slots;
    uint32_t next = 0;
};

struct MetaliumKvCacheState {
    std::shared_ptr<ttnn::Tensor> cache;
    // A Q8_0 / Q4_0 root holds its bytes as decoder records (kv_quant.hpp) instead of `cache`, which stays null.
    ggml_type type = GGML_TYPE_F16;
    std::shared_ptr<ttnn::Tensor> records;
    // Its BFLOAT16 [S, H, capacity, head_dim] form, two of them shared by the device's caches of this shape and taken in
    // turn by the readers (an attention's K and V).
    std::shared_ptr<MetaliumKvQuantScratch> scratch;
    // `geometry`: the cache each chip holds; `image`: the root's own. They differ where `placement` splits by KV head.
    ggml_metalium_kv_root_geometry geometry{};
    ggml_metalium_kv_root_geometry image{};
    ggml_metalium_split_state placement{};
    ttnn::IDevice * owning_device = nullptr;
    uint64_t update_count = 0;   // graph writes since the last whole upload or clear
    // Decode writer input and its allocation epoch; null after a multi-row write, a whole upload or a clear.
    std::shared_ptr<MetaliumKvPositionInput> decode_position;
    uint64_t decode_allocation_epoch = 0;
    // [1, users] INT32 position page the decode routes read; never moved, so a captured reader keeps its address.
    std::shared_ptr<ttnn::Tensor> decode_positions;
    std::vector<bool> valid_rows;
    // Per stream s, rows [0, valid_prefix[s]) are all set; empty until the graph-entry proof reads one.
    std::vector<uint32_t> valid_prefix;
    // Token-major host image for byte-ranged state IO of a transposed V root; flushed by metalium_kv_flush_pending.
    std::vector<bfloat16> mirror;
    bool mirror_dirty = false;
    tt::tt_metal::distributed::MeshDevice * mirror_device = nullptr;
    std::vector<std::pair<uint32_t, std::vector<bfloat16>>> staged_rows;
    bool pending_tracked = false;
};

// What metalium_kv_prepare_graph reads from a graph's structure alone; reused for later passes of equal graphs.
struct MetaliumKvGraphPlan {
    struct writer {
        int node;
        ggml_metalium_kv_update update;
        const ggml_tensor * heads;   // head tensor the write reads, null for a lazy alias
        // One user, one token, producer honors memory_config: the writer's shard, and the readers of the head tensor.
        std::optional<tt::tt_metal::MemoryConfig> placement;
        int32_t direct_uses;
        int32_t readers;
    };
    struct attention_node {
        int node;
        ggml_metalium_attention_signature signature;   // residency and device facts are set per pass
    };
    std::vector<writer> writers;
    std::vector<attention_node> attention_nodes;
};

// Nodes whose dispatch honors extra->memory_config as output placement (a non-in-place RoPE); others write DRAM.
inline bool metalium_honors_memory_config(const ggml_tensor * node) {
    return node->op == GGML_OP_ROPE && node->view_src == nullptr;
}

// How one pass runs a decode FLASH_ATTN_EXT node, chosen by the graph-entry proof from the mask values.
enum class ggml_metalium_decode_pass : uint8_t {
    causal,
    explicit_mask,
    explicit_static,
    host,
    device_mask,
};

// How one pass runs a FLASH_ATTN_EXT over per-slice K/V rows: plain node, paged decode, prefill SDPA by run or mask.
enum class ggml_metalium_rows_pass : uint8_t {
    none,
    dense,
    paged,
    run,
    dense_mask,
};

struct ggml_metalium_decode_lowering {
    ggml_metalium_decode_pass pass = ggml_metalium_decode_pass::causal;
    uint32_t window = 0;
    ggml_metalium_rows_pass rows = ggml_metalium_rows_pass::none;
    uint32_t rows_param = 0;
    bool operator==(const ggml_metalium_decode_lowering & other) const {
        return pass == other.pass && window == other.window && rows == other.rows && rows_param == other.rows_param;
    }
};

namespace ttggml {
struct gguf_linear_plan;
struct gguf_linear_weight;
}

// A MUL_MAT_ID result read by a moe_combine_rows claim: rows in pair order [1, 1, Tpad k, N] TILE, plus its selectors.
struct ggml_metalium_slot_rows {
    std::shared_ptr<ttnn::Tensor> rows;
    std::shared_ptr<ttnn::Tensor> expand;
    std::shared_ptr<ttnn::Tensor> mask;
    uint32_t tokens = 0;
    uint32_t k = 0;
};

// A MUL_MAT_ID's products (or a GLU's results) in expert-group order: one [1, per_call, 32, width] TILE tensor/call.
struct ggml_metalium_group_rows {
    std::vector<ttnn::Tensor> slabs;
    const ggml_tensor * ids = nullptr;
    uint32_t calls = 0;
    uint32_t per_call = 0;
    uint32_t width = 0;
    uint32_t tokens = 0;
    uint32_t k = 0;
    std::shared_ptr<ttnn::Tensor> pair_rows;
    ggml_metalium_mul_mat_id_groups_split split{};
    uint32_t height = 1;
};

// A MoE layer's expert weights in the layout ttnn::experimental::moe_compute reads (moe_compute.cpp), shared by the leaves
// of its gate (or gate_up), up and down stacks: W0/W1 from the gate and up stacks with their bias rows, W2 from the down
// stack with its bias row, both BFLOAT4_B or BFLOAT8_B tiles or the stacks' GGUF records, height-sharded over the DRAM banks
// (on a mesh each chip's own, from its shard of a tensor-parallel split), and the op's expert mapping (every expert on every
// chip). Built on the layer's first eager moe_compute pass from the stacks' tiles, which then drops the stacks (the packed
// weights hold every tile of them); a reader of a stack outside the claim gets it back from the packed tiles
// (ggml_metalium_moe_compute_restore). Built again when a stack or a bias was uploaded since (`from`); released with the
// leaves.
struct ggml_metalium_moe_compute_weights {
    std::shared_ptr<ttnn::Tensor> w0_w1;
    std::shared_ptr<ttnn::Tensor> w2;
    std::shared_ptr<ttnn::Tensor> mapping;
    // the stacks and biases packed: gate (or gate_up), up, down, gate bias, up bias, down bias
    std::array<std::weak_ptr<ttnn::Tensor>, 6> from;
    // the layer's stack leaves (up null for a fused gate_up stack) and the packed geometry, to give the stacks back
    std::array<const ggml_tensor *, 3> stacks{};
    // the experts file's scale factors of the layer on the device ([1, 1, 1, 2 E]: moe_compute's expert_scales), or null
    std::shared_ptr<ttnn::Tensor> scales;
    // the stacks' mesh placements (a tensor-parallel split holds each chip's shard), which a stack given back takes
    std::array<std::optional<tt::tt_metal::TensorTopology>, 3> topology;
    ggml_metalium_store tiles = ggml_metalium_store::bfloat4_b;   // the format of the packed tiles
    // the stacks packed from GGUF records, by the records' type; empty: from tiles
    std::array<std::optional<ggml_type>, 3> records;
    std::array<std::shared_ptr<const ttggml::gguf_linear_plan>, 3> record_plans;   // where a stack given back places them
    ggml_metalium_moe_pack_shape shape;
    bool fused = false;
    // over a tensor-parallel split: whole experts a chip (shape.experts of all_experts, joined from the chips' slices of
    // share_tiles each), else each chip's slice of every expert (shape.ff_tiles == share_tiles)
    bool ep = false;
    uint32_t share_tiles = 0;
    uint32_t all_experts = 0;
    // GGML_METALIUM_MOE_RESTORE_CHECK=1: each chip's packed stack words, to compare with what a give-back rebuilds
    std::vector<std::array<std::vector<uint32_t>, 3>> check_words;
};

struct ggml_tensor_extra_metalium {
    std::shared_ptr<ttnn::Tensor> tensor;
    // Set when the release schedule dropped this result; a later readback is a schedule error.
    bool released = false;
    // SWIGLU's F32 contract is tensor-local: SWIGLU inputs/results (and an ARGMAX operand's F32 leaf) keep FLOAT32.
    bool swiglu_f32 = false;

    // Result held as [1, 1, rows, width] FLOAT32, ggml's flat order folded by rows and rotated by held_rotation rows.
    bool row_held = false;
    int64_t held_rotation = 0;
    // State was written into the recurrent store in place: the rows hold y alone and the write-back CPY is inert.
    bool state_in_store = false;
    std::shared_ptr<ttnn::Tensor> gdn_heads;
    // A GDN conv kernel leaf's q / k taps copy for the fused layer's fast feed (metalium_gdn_conv_taps).
    std::shared_ptr<ttnn::Tensor> gdn_conv_taps;
    // A short convolution's weight in the attn_inputs program's order (attn_inputs_run.cpp).
    std::shared_ptr<ttnn::Tensor> attn_conv_taps;
    // An alpha weight leaf's store merged with its layer's b weight (gdn_ab_merge): [1, 1, 2 P, K], b from row P.
    std::shared_ptr<ttnn::Tensor> gdn_ab_merged;
    // That merged store as K-groups [1, S, 2 P, K / S] (gdn_ab_split_k).
    std::shared_ptr<ttnn::Tensor> gdn_ab_split;
    bool output_rows_unwritten = false;
    // ROPE or qkvr_rows result held head-major [1, H, T, D]; any read but PERMUTE(0, 2, 1, 3) and the paired KV writer's converts it into `tensor`.
    std::shared_ptr<ttnn::Tensor> heads_major;
    // The attention scale heads_major is multiplied by (metalium_heads_gain), 0 without one.
    float heads_gain = 0.0f;
    std::shared_ptr<ttnn::Tensor> streams_rows;
    uint32_t streams_hc = 0;

    std::shared_ptr<ttnn::Tensor> row_folded;

    std::shared_ptr<ggml_metalium_slot_rows> slot_rows;

    std::shared_ptr<ggml_metalium_group_rows> group_rows;
    // A depth mix whose every reader's rows its lowering wrote (depth_mix_rows): the node itself holds no tensor.
    bool readers_hold_rows = false;
    bool groups_bias_added = false;
    bool decode_bias_added = false;
    bool expert_slab = false;

    // Expert stack of a MUL_MAT_ID weight, [1, E, K, N] TILE in the storage dtype (ttnn::sparse_matmul's B). Others are
    // built from the canonical [1, E, N, K] upload on the first eager pass, which drops `tensor`.
    std::shared_ptr<ttnn::Tensor> expert_stack;
    std::shared_ptr<ttnn::Tensor> expert_sparsity;
    std::map<std::array<int64_t, 4>, std::shared_ptr<ttnn::Tensor>> expert_token_constants;
    // A router ARGSORT's ids as [1, 1, T, k] UINT16 ROW_MAJOR (topk_moe, for a moe_compute site that reads them) and the
    // ids tensor of the same pass; valid while `tensor` is that one. The site takes it (moe_compute.cpp), so it does not
    // outlive the pass.
    std::shared_ptr<ttnn::Tensor> ids_rows_u16;
    std::weak_ptr<ttnn::Tensor> ids_rows_u16_of;
    // The packed weights of the MoE layer whose expert stack this leaf is (moe_compute.cpp); with `expert_stack` null the
    // stack's tiles live only there.
    std::shared_ptr<ggml_metalium_moe_compute_weights> moe_compute;
    std::map<std::array<int64_t, 4>, std::pair<std::weak_ptr<ttnn::Tensor>, std::shared_ptr<ttnn::Tensor>>> kept_tiles;

    std::shared_ptr<const ttggml::gguf_linear_weight> gguf;
    // TQ1_0 held as TQ2_0 records, not ggml's TQ1_0 bytes: the records cannot give them back.
    bool gguf_tq1_0_inexact = false;

    // DRAM-sharded store of a matmul weight leaf, [1, 1, K, N] transposed tiles width-sharded over the DRAM banks;
    // built on the first eager one-tile-high matmul, which drops `tensor`.
    std::shared_ptr<ttnn::Tensor> dram_sharded;
    std::shared_ptr<ttnn::Tensor> split_k;
    std::shared_ptr<ttnn::Tensor> sibling_merged;
    std::weak_ptr<ttnn::Tensor> sibling_merged_from[2];
    // Stream-block store [1, 1, S x Np, K / S] (K-group s of every row, group-major) and its fold [1, 1, 1, S x 32].
    std::shared_ptr<ttnn::Tensor> stream_block;
    std::shared_ptr<ttnn::Tensor> stream_block_fold;
    std::weak_ptr<ttnn::Tensor> stream_block_from[2];
    // Store generation of the last DRAM-sharded/split-K build or drop; 0 while the leaf keeps its upload form.
    uint64_t store_generation = 0;

    std::shared_ptr<ttnn::Tensor> l1_handoff;
    std::vector<std::shared_ptr<ttnn::Tensor>> l1_handoff_copies;

    std::optional<tt::tt_metal::MemoryConfig> memory_config;

    // A captured trace reads `tensor` at its address: a new value is written into that buffer instead of replacing it.
    bool trace_anchor = false;
    std::vector<uint64_t> anchor_runtimes;

    ggml_metalium_tp_upload tp_upload;
    std::optional<ggml_metalium_tp_root> tp_root;
    int64_t tp_extra_charge = 0;

    std::vector<std::byte> staged_host_bytes;
    // A graph input only unselected ggml_build_forward_select branches read (no GGML_TENSOR_FLAG_COMPUTE reader) at the last
    // graph compute: a whole upload waits here as host bytes until a graph reads it (metalium_settle_unread_inputs).
    bool unread_input = false;
    std::vector<std::byte> deferred_input;
    // A graph output of one tile row: its rows ROW_MAJOR, copied in the pass that computed `readback_rows_of` (the tensor
    // they were copied from), so a readback reads them without an untilize.
    std::shared_ptr<ttnn::Tensor> readback_rows;
    const ttnn::Tensor * readback_rows_of = nullptr;
    ggml_metalium_leaf_kind leaf_kind = ggml_metalium_leaf_kind::plain;
    std::optional<ggml_metalium_leaf_kind> shown_kind;
    std::vector<std::byte> set_bytes;

    std::shared_ptr<MetaliumKvCacheState> kv_cache;
    std::shared_ptr<MetaliumKvPositionInput> kv_position;
    // Fused K/V write this SET_ROWS shares with its partner; null when it writes alone on the per-token writer.
    std::shared_ptr<MetaliumKvFusedWrite> kv_fused;

    // FLASH_ATTN_EXT mask input: keeps its last upload as float for the graph-entry proof, which records how this pass
    // runs the node. `decode_mask_readback`: the values are unknown before the pass, so the node reads the mask back.
    bool attention_mask = false;
    std::vector<float> attention_mask_shadow;
    ggml_metalium_decode_pass decode_pass = ggml_metalium_decode_pass::causal;
    uint32_t decode_window = 0;
    const char * decode_host_reason = nullptr;
    int32_t decode_host_stream = -1;
    bool decode_mask_readback = false;
    bool prefill_attention_mask = false;
    ggml_metalium_prefill_mask_form prefill_mask_form;
    std::shared_ptr<ttnn::Tensor> prefill_mask_block_map;
    std::pair<uint32_t, uint32_t> prefill_mask_block_map_chunks{0, 0};
    // Nodes over K/V rows: this pass's run form, plus the paged call's page tables and mask rows, rewritten in place.
    // `rows_read`: those the pass reads in proof order, for trace pinning.
    ggml_metalium_rows_pass rows_pass = ggml_metalium_rows_pass::none;
    uint32_t rows_param = 0;
    std::map<std::array<uint32_t, 4>, std::shared_ptr<ttnn::Tensor>> rows_page_tables;
    std::map<std::array<uint32_t, 2>, std::shared_ptr<ttnn::Tensor>> rows_masks;
    std::vector<std::pair<bool, std::array<uint32_t, 4>>> rows_read;   // {is mask, key}

    std::shared_ptr<ttnn::Tensor> * rows_read_slot(size_t i) {
        if (i >= rows_read.size()) {
            return nullptr;
        }
        const auto & [mask, key] = rows_read[i];
        if (mask) {
            const auto it = rows_masks.find({key[0], key[3]});
            return it != rows_masks.end() ? &it->second : nullptr;
        }
        const auto it = rows_page_tables.find(key);
        return it != rows_page_tables.end() ? &it->second : nullptr;
    }

    // F32 vector (norms, biases, sinks, rope factors): last whole upload; sink layouts are rewritten in place.
    std::vector<float> f32_vector_shadow;
    std::shared_ptr<ttnn::Tensor> attention_sink_prefill;
    std::shared_ptr<ttnn::Tensor> attention_sink_decode;
    float attention_sink_scale = 0.0f;
    // A per-head attention mask written by rel_bias_mask in the decode SDPA's form for its one reader (flash-attn.cpp
    // head-mask decode): [1, 1, NQ, n_kv] BFLOAT16, divided by the softmax scale, masked entries finite.
    bool head_mask_prescaled = false;
    std::shared_ptr<ttnn::Tensor> f32_vector_exact;

    int64_t topk_prefix = 0;

    bool is_row_folded() const { return row_folded != nullptr; }
    bool is_expert_stack() const { return expert_stack != nullptr; }
    bool is_dram_sharded() const { return dram_sharded != nullptr; }
    bool is_split_k() const { return split_k != nullptr; }
    bool is_kv_cache() const { return leaf_kind == ggml_metalium_leaf_kind::kv; }
    bool is_tp_split() const { return tp_upload.state != ggml_metalium_split_state{}; }
    bool is_kv_position() const { return kv_position != nullptr; }
    bool holds_device_storage_alone() const {
        const auto alone = [](const auto & handle) { return handle != nullptr && handle.use_count() == 1; };
        return alone(tensor) || alone(heads_major) || alone(streams_rows) || alone(row_folded) || (slot_rows != nullptr && alone(slot_rows->rows)) ||
               (group_rows != nullptr && group_rows.use_count() == 1 && !group_rows->slabs.empty()) || alone(expert_stack) ||
               alone(expert_sparsity) || alone(dram_sharded) || alone(split_k) ||
               alone(attention_sink_prefill) || alone(attention_sink_decode) || alone(f32_vector_exact) || alone(kv_cache) ||
               alone(kv_position) ||
               (alone(kv_fused) && kv_fused->first_update != nullptr) ||
               std::any_of(expert_token_constants.begin(), expert_token_constants.end(),
                           [&](const auto & entry) { return alone(entry.second); }) ||
               std::any_of(kept_tiles.begin(), kept_tiles.end(), [&](const auto & entry) { return alone(entry.second.second); }) ||
               std::any_of(rows_page_tables.begin(), rows_page_tables.end(), [&](const auto & entry) { return alone(entry.second); }) ||
               std::any_of(rows_masks.begin(), rows_masks.end(), [&](const auto & entry) { return alone(entry.second); });
    }
};

// Whether the root of `tensor` is a weight held as GGUF records; only the native MUL_MAT reads it.
inline bool ggml_metalium_holds_gguf(const ggml_tensor * tensor)
{
    while (tensor != nullptr && tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    return tensor != nullptr && tensor->extra != nullptr &&
        static_cast<const ggml_tensor_extra_metalium *>(tensor->extra)->gguf != nullptr;
}

inline bool ggml_metalium_is_swiglu_f32_tensor(const ggml_tensor * tensor) {
    return ggml_metalium_swiglu_f32_view_lineage(
        tensor,
        [](const ggml_tensor * current) {
            return current->extra != nullptr &&
                ((const ggml_tensor_extra_metalium *) current->extra)->swiglu_f32;
        });
}

// One opened device (a chip or a mesh), shared by every backend and buffer made on it. Its admission and lowering set
// are resolved once at open; per-graph state lives in each backend context's MetaliumGraphCompiler.
struct ggml_backend_metalium_device_context {
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device = nullptr;
    int device_id = -1;
    std::string name;
    std::string description;
    ggml_metalium_admission admission;              // path verdicts of this device
    bool kernel_config_ring = false;                // opened with the wider kernel config ring (kernel_config_ring)
    bool ordered_writes = false;                    // GGML_METALIUM_ORDERED_WRITES, where the writes are (policy-trace.hpp)
    std::optional<MetaliumLoweringSet> lowerings;   // unset under GGML_METALIUM_DISABLE_GRAPH_COMPILER
};

// The admission of an opened device, for code that holds only the device; aborts for a device that is not open here.
// Code that holds a backend or buffer context reads its device context instead.
const ggml_metalium_admission & metalium_device_admission(const ttnn::IDevice * device);
// Whether dense GGUF weights on this device are placed with the collector share (path gguf_collector_share).
bool metalium_gguf_collector_share(const ttnn::IDevice * device);
// Whether dense GGUF weights on this device split their scale preparation (path gguf_prep_split).
bool metalium_gguf_prep_split(const ttnn::IDevice * device);

inline ggml_metalium_swiglu_matmul_boundary ggml_metalium_swiglu_matmul_boundary_for(
        const ggml_metalium_admission & admission,
        const ggml_tensor * output,
        const ggml_tensor * input) {
    return ggml_metalium_swiglu_matmul_boundary_policy(
        admission,
        ggml_metalium_is_swiglu_f32_tensor(output),
        ggml_metalium_is_swiglu_f32_tensor(input),
        output != nullptr && output->type == GGML_TYPE_F32);
}

struct ggml_backend_metalium_context {
    ttnn::IDevice* device = nullptr;
    ggml_backend_dev_t dev = nullptr;
    const ggml_backend_metalium_device_context * dev_ctx = nullptr;
    int device_id = 0;
    std::string name;
    std::unique_ptr<MetaliumGraphCompiler> compiler;
    MetaliumBackendRuntime * runtime = nullptr;
    // Per graph pass (compute-policy.hpp): ARGSORT prefix widths, FLOAT32 index operands, shared ids and window masks.
    std::unordered_map<const ggml_tensor *, int64_t> argsort_prefix;
    std::unordered_set<const ggml_tensor *> index_f32_operands;
    ggml_metalium_mul_mat_id_ids_pass<ttnn::Tensor> mul_mat_id_ids;
    ggml_metalium_decode_mask_pass<ttnn::Tensor> decode_masks;
    const std::unordered_set<const ggml_tensor *> * tp_f32_results = nullptr;
    ggml_metalium_l1_handoff_plan l1_handoff;
    bool has_head_dim_512_attention = false;
};

inline std::optional<ggml_metalium_handoff_reader> metalium_l1_handoff_of(const ggml_backend_metalium_context * ctx,
                                                                          const ggml_tensor * node) {
    const auto it = ctx->l1_handoff.producers.find(node);
    return it == ctx->l1_handoff.producers.end() ? std::nullopt : std::optional<ggml_metalium_handoff_reader>(it->second);
}

// L1 a program may take on one core: the bank less the allocator base (firmware, kernel binaries, mailboxes).
inline uint32_t metalium_l1_budget_bytes(const ttnn::IDevice & device) {
    return device.l1_size_per_core() -
        static_cast<uint32_t>(device.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
}

inline ggml_metalium_device_facts metalium_device_facts(const ggml_backend_metalium_device_context & dev) {
    const ttnn::IDevice & device = *dev.device;
    const auto grid = device.compute_with_storage_grid_size();
    return {static_cast<uint32_t>(grid.x * grid.y), metalium_l1_budget_bytes(device),
        static_cast<uint64_t>(device.num_dram_channels()) * device.dram_size_per_channel(), &dev.admission};
}

// A host ROW_MAJOR rank-4 tensor to a TILE device tensor of final_type. `hosts`: one tensor for every chip, or one per
// mesh coordinate (row-major) split along ttnn dim `shard_dim`.
ttnn::Tensor metalium_upload_tilized(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts,
                                     tt::tt_metal::DataType final_type, int32_t shard_dim = 0);

// A host INT32 ROW_MAJOR page into `slot`: written in place under tracing (a trace reads the address), else copied.
void metalium_upload_index_page(ttnn::MeshDevice * device, std::vector<int32_t> values, const ttnn::Shape & shape,
                                std::shared_ptr<ttnn::Tensor> & slot);
void metalium_upload_bf16_rows(ttnn::MeshDevice * device, std::vector<bfloat16> values, const ttnn::Shape & shape,
                               std::shared_ptr<ttnn::Tensor> & slot);
// A FLOAT32 host tensor to a block-float TILE device tensor, packed on the host; no device program.
ttnn::Tensor metalium_upload_packed(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts,
                                    tt::tt_metal::DataType final_type, int32_t shard_dim = 0);

ttnn::Tensor metalium_device_shard(const ttnn::Tensor & tensor, std::array<uint32_t, 2> coord);

std::shared_ptr<ttnn::Tensor> realize_ggml_view(const ggml_tensor* tensor);
std::shared_ptr<ttnn::Tensor> realize_ggml_handoff(const ggml_tensor* tensor);
std::shared_ptr<ttnn::Tensor> realize_ggml_handoff_as(const ggml_tensor* tensor, const tt::tt_metal::MemoryConfig& layout);
ttnn::Tensor metalium_in_handoff_layout(const ttnn::Tensor & operand, const tt::tt_metal::MemoryConfig & layout);
// Layout an elementwise program over a and b writes a DRAM-sharded matmul's one-tile-row K-tile activation in: the L1
// layout the matmul reads, or DRAM where an operand is held in L1 in another layout; nullopt: no grid.
std::optional<tt::tt_metal::MemoryConfig> metalium_matmul_handoff_layout(ttnn::IDevice * device, uint32_t k_tiles,
                                                                         const ttnn::Tensor & a, const ttnn::Tensor & b);

void metalium_widen_mixed_float_pair(std::shared_ptr<ttnn::Tensor> & a, std::shared_ptr<ttnn::Tensor> & b);

// One log line per distinct message, for a lowering that took its general path; key it on the case (op and shape).
void metalium_log_once(const std::string & message);

// Fused SSM_SCAN with state in `state`: the store's row fold updated in place in row store_row, or a plain state.
// With gate_z and gate_d (the gate form): the output is y = (y + D x) SiLU(z) (ssm_scan_fused.hpp).
ttnn::Tensor ggml_metalium_ssm_scan_fused(ggml_backend_metalium_context * ctx, const ggml_tensor * node,
                                          const ttnn::Tensor & state, ggml_metalium_ssm_scan_state_form form,
                                          uint32_t store_row, const ggml_tensor * gate_z = nullptr,
                                          const ggml_tensor * gate_d = nullptr);

// A GDN q / k head normalization: x / max(sqrt(|x|^2 + root_eps), clamp_eps). ggml_l2_norm(x, eps) is {clamp eps,
// root 0}; x * rsqrt(|x|^2 + eps) is {clamp 0, root eps}. `input` is x.
struct ggml_metalium_gdn_qk_norm {
    const ggml_tensor * input = nullptr;
    float clamp_eps = 0.0f;
    float root_eps = 0.0f;
};

ttnn::Tensor ggml_metalium_gdn_step_fused(const ggml_tensor * node, const ggml_metalium_gdn_qk_norm & q,
                                          const ggml_metalium_gdn_qk_norm & k, const ttnn::Tensor & store, uint32_t store_row);

struct ggml_metalium_gdn_layer_operands {
    const ggml_tensor * root;
    const ggml_tensor * gdn;
    const ggml_tensor * x;
    const ggml_tensor * conv_kernel;
    const ggml_tensor * alpha;
    const ggml_tensor * dt_bias;
    const ggml_tensor * neg_exp_a;
    const ggml_tensor * b;
    const ggml_tensor * z;
    const ggml_tensor * norm_weight;
    float norm_eps;
    ggml_unary_op gate;
    ggml_metalium_gdn_qk_norm q;
    ggml_metalium_gdn_qk_norm k;
    // gdn_ab_merge: alpha and b computed here as one matmul of this one-row activation over the weights' merged store
    const ggml_tensor * ab_activation = nullptr;
    const ggml_tensor * alpha_weight = nullptr;
    const ggml_tensor * b_weight = nullptr;
};

// The fused GDN layer for `token` over the conv and state stores' row folds, updated in conv_row and state_row.
// With `loop`: tokens from `token` as one program; state_rows[t], windows[i] name the rows of state_out / window_out.
constexpr uint32_t ggml_metalium_gdn_layer_loop_none = 0xffffffff;   // a token whose state no row takes
struct ggml_metalium_gdn_layer_loop {
    uint32_t tokens = 1;
    std::vector<uint32_t> state_rows;
    std::vector<std::pair<uint32_t, uint32_t>> windows;
    const ttnn::Tensor * window_out = nullptr;
    const ttnn::Tensor * state_out = nullptr;
};
struct ggml_metalium_gdn_layer_rows_out {
    const ttnn::Tensor * conv = nullptr;
    uint32_t conv_row = 0;
    const ttnn::Tensor * state = nullptr;
    uint32_t state_row = 0;
};
ttnn::Tensor ggml_metalium_gdn_layer_fused(const ggml_metalium_gdn_layer_operands & layer, const ttnn::Tensor & conv_store,
                                           uint32_t conv_row, const ttnn::Tensor & state_store, uint32_t state_row,
                                           uint32_t token = 0, const ggml_metalium_gdn_layer_loop * loop = nullptr,
                                           const ggml_metalium_gdn_layer_rows_out * out = nullptr);

ttnn::Tensor ggml_metalium_gdn_layer_gathered_row(const ggml_tensor * gather);
void ggml_metalium_gdn_layer_write_store_row(const ggml_tensor * store, const ttnn::Tensor & row, uint32_t store_row);
const ttnn::Tensor * ggml_metalium_gdn_layer_store_rows(const ggml_tensor * store);
ttnn::Tensor ggml_metalium_gdn_layer_window_rows(const ttnn::Tensor & row, uint32_t windows);
void ggml_metalium_gdn_layer_keep_window(const ttnn::Tensor & row, ttnn::Tensor & windows, uint32_t window);
void ggml_metalium_gdn_layer_write_windows(ggml_tensor * set_rows, const ttnn::Tensor & windows);
void ggml_metalium_gdn_layer_write_conv_rows(const ggml_tensor * store, const ttnn::Tensor & rows,
                                             const std::vector<std::pair<uint32_t, uint32_t>> & pairs);

// The one-token SSM_CONV window of the ssm_conv_step fusion: root = act([ADD(]SSM_CONV[, bias)]) over CONCAT(history,
// TRANSPOSE(x), 0), the history the `segment` of row `store_row` of the one-row store `store`, written back rolled.
struct ggml_metalium_ssm_conv_step_operands {
    ggml_tensor * root = nullptr;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * kernel = nullptr;
    const ggml_tensor * bias = nullptr;   // none without the ADD
    const ggml_tensor * store = nullptr;
    uint32_t store_row = 0;
    uint32_t segment = 0;
    uint32_t taps = 0;
    uint32_t channels = 0;
    bool silu = false;
    // Inkling 2's convolution (ssm_conv_step.hpp): per-head dynamic taps [taps dyn_heads], the token added back, a scale
    const ggml_tensor * dyn = nullptr;
    uint32_t dyn_heads = 0;
    bool residual = false;
    float scale = 1.0f;
};
void ggml_metalium_ssm_conv_step(const ggml_metalium_ssm_conv_step_operands & op);

// A multi-token SSM_CONV over CONCAT(history, TRANSPOSE(x), 0), token-major; `root` is the SILU over the conv.
struct ggml_metalium_ssm_conv_rows_operands {
    ggml_tensor * root;
    const ggml_tensor * x;
    const ggml_tensor * history;
    const ggml_tensor * last;
    ggml_tensor * write_back;
};

void ggml_metalium_ssm_conv_rows(ggml_backend_metalium_context * ctx, const ggml_metalium_ssm_conv_rows_operands & op);

// A multi-token GATED_DELTA_NET on token-major chunk-kernel inputs: q, k, v column ranges of SILU(conv) [C, T, B];
// g and beta logits [H_v, T, B]. `heads_root`: gated-norm root reading the output head-major (output rows not written).
struct ggml_metalium_gdn_chunk_rows_operands {
    ggml_tensor * gdn;
    const ggml_tensor * conv;
    const ggml_tensor * gate;
    const ggml_tensor * beta_logits;
    const ggml_tensor * heads_root = nullptr;
};

void ggml_metalium_gdn_chunk_rows(ggml_backend_metalium_context * ctx, const ggml_metalium_gdn_chunk_rows_operands & op);

// The gated norm of a chunked GDN output head-major, joined to [1, 1, T, H_v S] and handed to `root` as `joined`.
struct ggml_metalium_gdn_heads_norm_operands {
    ggml_tensor * root;
    const ggml_tensor * gdn;
    const ggml_tensor * view;
    const ggml_tensor * norm;
    const ggml_tensor * weight;
    const ggml_tensor * z;
    const ggml_tensor * joined;
    ggml_unary_op gate = GGML_UNARY_OP_SILU;
    bool gate_forms = false;
};

void ggml_metalium_gdn_heads_norm(ggml_backend_metalium_context * ctx, const ggml_metalium_gdn_heads_norm_operands & op);

// A prefill attention read through its head join: the head-major SDPA result [1, n_head, T, Dv] is joined to `joined`'s
// rows; `root` is the out-proj MUL_MAT, or a MUL of the rows and `other` with `other_activations` applied.
struct ggml_metalium_attn_heads_join_operands {
    ggml_tensor * root;
    ggml_tensor * attention;
    const ggml_tensor * joined;
    const ggml_tensor * other;
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> other_activations;
    bool joined_first;
    const ggml_tensor * rotation = nullptr;   // llama's attention rotation between the attention and the join, or null
};

void ggml_metalium_attn_heads_join(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_heads_join_operands & op);

// An MLA prefill attention read through its v_b absorption and head join into wo (MlaHeadsVLowering):
//   root = MUL_MAT(wo, RESHAPE(CONT(PERMUTE(v = MUL_MAT(wv_b, PERMUTE(attention, 0, 2, 1, 3)), 0, 2, 1, 3))))
// The attention stays head-major [1, H, T, Dv] into v's head-batched matmul (handed as attention_perm), v's head-major
// result [1, H, T, Dh] is joined to rows [1, 1, T, H Dh] by one tile-page copy (a view of the same pages for T within one
// tile row), and the root runs over the rows.
// With q_absorbed: the attention's q is PERMUTE([VIEW(]CONCAT(PERMUTE(q_absorbed, 0, 2, 1, 3), q_pe, 0)[)], 0, 2, 1, 3), read
// head-major as the last-dim concat of q_absorbed's result [1, H, T, Dn] and q_pe's heads (handed as q), the CONCAT inert.
struct ggml_metalium_mla_heads_v_operands {
    ggml_tensor * root;
    ggml_tensor * attention;
    const ggml_tensor * attention_perm;
    ggml_tensor * v;
    const ggml_tensor * q = nullptr;            // the attention's q operand (handed)
    const ggml_tensor * q_absorbed = nullptr;   // MUL_MAT(wk_b, q_nope) [Dn, T, H]
    const ggml_tensor * q_pe = nullptr;         // the roped [Dr, H, T]
};

void ggml_metalium_mla_heads_v(ggml_backend_metalium_context * ctx, const ggml_metalium_mla_heads_v_operands & op);

// A prefill attention's q RoPE: rope = ROPE([MUL(] norm [, weight)]) or ROPE(heads), norm = RMS_NORM(heads), read by a
// PERMUTE(0, 2, 1, 3). Norm and RoPE run head-major [1, H, T, D]; rope holds the result; norm and MUL are inert.
struct ggml_metalium_attn_heads_rope_operands {
    const ggml_tensor * rope;
    const ggml_tensor * norm;     // null: no norm
    const ggml_tensor * weight;   // the norm's MUL weight [D], or null
    const ggml_tensor * heads;    // [D, H, T]: a per-head view of a fused projection, a reshape of [H D, T]
    bool kv = false;              // a K RoPE the KV writer reads (attn_heads_kv), not a q
    const ggml_tensor * rotation = nullptr;   // llama's attention rotation the q permute reads it through, which holds it
};

void ggml_metalium_attn_heads_rope(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_heads_rope_operands & op);

// llama's attention rotation (`rotation`, ggml_metalium_attn_rotation) of rows [1, 1, R, W]: each row times the block-diagonal
// rotation of width W.
ttnn::Tensor metalium_rotate_rows(ggml_backend_metalium_context * ctx, const ttnn::Tensor & rows, const ggml_tensor * rotation);

// The K RoPE a one-token KV write writes (ROPE of [D, H, 1], not in place, whole-alias views); else null.
const ggml_tensor * ggml_metalium_rope_kv_source(const ggml_tensor * set_rows);

bool ggml_metalium_rope_norm_source(const ggml_tensor * rope, const ggml_tensor ** norm, const ggml_tensor ** weight);

void ggml_metalium_rope_norm(ggml_backend_metalium_context * ctx, ggml_tensor * rope, const ggml_tensor * norm,
                             const ggml_tensor * weight);

// Whether GGML_METALIUM_ROPE_DECODE_NORM and the device's rope_decode_norm verdict run a one-token q / K norm + RoPE as
// rope_rows_norm, and whether that program takes this ROPE's lowering (ggml_metalium_rope_norm and ggml_metalium_rope_kv_write
// run it where the source fits, the rope_norm program otherwise).
bool ggml_metalium_rope_decode_norm_on(const ggml_metalium_admission & admission);
bool ggml_metalium_rope_decode_norm_fits(const ggml_tensor * rope);

void ggml_metalium_rope_kv_write(ggml_backend_metalium_context * ctx, ggml_tensor * set_rows, ggml_tensor * rope,
                                 const ggml_tensor * norm = nullptr, const ggml_tensor * weight = nullptr);

// A KV write's head tensor as [1, H, T, D] head-major TILE for the paired writer; nullopt for token-major rows.
std::optional<ttnn::Tensor> ggml_metalium_kv_heads_head_major(const ggml_tensor * heads);

// llama's attention rotation of x (llama_mul_mat_hadamard): `back`, a RESHAPE to x's shape of MUL_MAT(rot, RESHAPE(x)) hinted
// GGML_HINT_SRC0_IS_HADAMARD, rot an F32 [n, n] with n a multiple of 32 dividing x's rows. The MUL_MAT, else null.
inline const ggml_tensor * ggml_metalium_attn_rotation(const ggml_tensor * back, const ggml_tensor * x)
{
    const ggml_tensor * m = back != nullptr && back->op == GGML_OP_RESHAPE ? back->src[0] : nullptr;
    if(m == nullptr || m->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(m, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
       !ggml_are_same_shape(back, x) || m->src[1]->op != GGML_OP_RESHAPE || m->src[1]->src[0] != x) {
        return nullptr;
    }
    const ggml_tensor * rot = m->src[0];
    const int64_t n = rot->ne[0];
    return rot->type == GGML_TYPE_F32 && rot->ne[1] == n && ggml_n_dims(rot) == 2 && n % 32 == 0 && x->ne[0] % n == 0 ? m : nullptr;
}

inline const ggml_tensor * ggml_metalium_attn_heads_rope_source(const ggml_tensor * t)
{
    const ggml_tensor * src = t->view_src;
    if(t->op != GGML_OP_VIEW || src == nullptr || t->src[0] != src || t->view_offs != 0 || !ggml_are_same_shape(t, src)) {
        return t;
    }
    for(int i = 0; i < 3; i++) {
        if(t->nb[i] != src->nb[i]) {
            return t;
        }
    }
    return src;
}

// The node holding a q RoPE's head-major result for a q permute of `t`: the RoPE (ggml_metalium_attn_heads_rope_source),
// or the attention rotation it went through when `t` is the rotation's reshape back.
inline const ggml_tensor * ggml_metalium_attn_heads_holder(const ggml_tensor * t)
{
    const ggml_tensor * src = ggml_metalium_attn_heads_rope_source(t);
    // build_attn_mha's single-stream view of the reshape back: the whole of it
    if(src->op == GGML_OP_VIEW && src->src[0] != nullptr && src->src[0]->op == GGML_OP_RESHAPE && src->view_offs == 0 &&
       ggml_are_same_shape(src, src->src[0]) && src->nb[1] == src->src[0]->nb[1] && src->nb[2] == src->src[0]->nb[2]) {
        src = src->src[0];
    }
    if(src->op == GGML_OP_RESHAPE && src->src[0]->op == GGML_OP_MUL_MAT && src->src[0]->src[1]->op == GGML_OP_RESHAPE &&
       ggml_metalium_attn_rotation(src, src->src[0]->src[1]->src[0]) != nullptr) {
        return src->src[0];
    }
    return src;
}

ttnn::Tensor metalium_attention_kernel_operand(ttnn::Tensor operand, const char * role, const ggml_tensor * source);

// Route inputs of a FLASH_ATTN_EXT node: the adopted K/V roots, or with `predict` the ones the node shows.
ggml_metalium_attention_signature ggml_backend_metalium_attention_signature(
    const ggml_tensor * fa,
    ggml_backend_dev_t dev,
    bool predict = false);

void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, ttnn::Tensor value, bool in_place = false);
void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, std::shared_ptr<ttnn::Tensor> value);
void ggml_metalium_store_handoff(const ggml_backend_metalium_context * ctx, const ggml_tensor * node, ttnn::Tensor value);
std::shared_ptr<ttnn::Tensor> ggml_metalium_index_f32_operand(const ggml_tensor * source, std::shared_ptr<ttnn::Tensor> realized);
ggml_metalium_store ggml_metalium_tensor_store(const ggml_tensor * tensor);
// The type of the GGUF records that hold an expert stack, on the device or in its layer's packed weights; nullopt: a
// block-float stack.
std::optional<ggml_type> ggml_metalium_expert_records(const ggml_tensor * stack);
// Whether an expert stack lives only in its layer's packed moe_compute weights: the leaf holds no tiles and no records.
inline bool ggml_metalium_stack_only_packed(const ggml_tensor_extra_metalium * meta)
{
    return meta != nullptr && meta->moe_compute != nullptr && meta->expert_stack == nullptr && meta->gguf == nullptr;
}

// The stack that the experts file (GGML_METALIUM_EXPERTS_FILE) has for a tensor, or for the leaf it is a view of, else nullptr. The
// file is opened at the first call; one that cannot be used ends the process.
const ggml_metalium_experts_stack * metalium_file_stack(const ggml_tensor * tensor);
// A model's bytes of a stack that the file covers were handed over, and the file's tiles went to the device in their place.
void metalium_file_stack_uploaded(const ggml_metalium_experts_stack & stack);
// Ends the process if the file does not belong to the model's tensor.
void metalium_file_stack_check(const ggml_tensor * tensor, const ggml_metalium_experts_stack & stack, const void * data, size_t size);
// At the first graph: one line about the file, and the end of the process if stacks of it did not go to the device.
void metalium_file_report();
// Only the fused expert step applies a stack's scale factors. Any other reader ends the process: it would compute with wrong values,
// and a failed pass is not enough, as llama.cpp's warm-up ignores one.
[[noreturn]] void metalium_file_stack_abort(const ggml_tensor * stack, const char * why);
// metalium_file_stack_abort if `tensor` is such a stack or a view of one, with the reason its layer has no fused step.
void metalium_scaled_stack_guard(const ggml_tensor * tensor, const char * reader);
// The layer of a stack from the file has no fused step: kept for that reason, or a warning where other steps read the stack rightly.
void metalium_file_stack_refused(const ggml_tensor * stack, const char * why);
// A failure of the fused step over a layer of the file that no other program takes (scale factors, BFLOAT8_B tiles) and that has not
// run yet, with the text of the exception it stands for.
struct metalium_file_stack_error : std::runtime_error {
    const ggml_tensor * stack;
    metalium_file_stack_error(const ggml_tensor * stack, const char * what) : std::runtime_error(what), stack(stack) {}
};

ttnn::Tensor reshape_tt_tensor_into_ggml(const ttnn::Tensor& tensor, const struct ggml_tensor * node);

// The weighted k-slot sum over a MUL_MAT_ID's rows in pair order: out[t] = sum_q c[t, q] D[t k + q]; `bias`: one token.
ttnn::Tensor ggml_metalium_moe_combine_slot_rows(const ggml_metalium_slot_rows & slot_rows, const ttnn::Tensor & coefficients,
                                                 tt::tt_metal::DataType dtype,
                                                 const std::optional<ttnn::Tensor> & bias = std::nullopt);
// GGML_METALIUM_INPUT_DEVICE_TILIZE=1: tilize `host` into `device` on the device; false when off or not eligible.
bool ggml_metalium_write_input_tilized_on_device(const ttnn::Tensor & host, ttnn::Tensor & device,
                                                 tt::tt_metal::DataType final_type);
ttnn::Tensor ggml_metalium_moe_slot_coefficients(const ggml_tensor * weights, const ggml_tensor * factor);
void ggml_metalium_run_binary(ggml_backend_metalium_context * ctx, struct ggml_tensor * node);
void ggml_metalium_run_get_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * node);
bool ggml_metalium_trace_capturing();
// The footprint of the last pass a capture planned on this process (its planned DRAM bytes a chip, its largest single
// allocation a chip): 0, 0 before any plan judged the room.
void ggml_metalium_last_pass_footprint(size_t * planned_bytes, size_t * largest_bytes);
// moe_compute's zeroed [k, tokens, hidden] BFLOAT16 ROW_MAJOR rows on the context's mesh (one per shape, owned by the
// backend runtime and given back with its traces), which a call over whole experts a chip copies its output from. Made on
// an eager pass; a missing one under capture throws, and the capture is redone eagerly.
const ttnn::Tensor & ggml_metalium_moe_zero_rows(ggml_backend_metalium_context * ctx, uint32_t k, uint32_t tokens, uint32_t hidden);
// A FILL node's result made once per (shape, dtype, value) and kept (sink_fill, compiler.cpp); under capture without it, made
// for the pass.
ttnn::Tensor ggml_metalium_fill_constant(ggml_backend_metalium_context * ctx, const ggml_tensor * fill);
// The [1, 1, 1, n] FLOAT32 TILE row of c a weight-less scaled RMS norm reads; nullptr while capturing before it exists.
std::shared_ptr<ttnn::Tensor> ggml_metalium_rms_norm_scale_row(tt::tt_metal::distributed::MeshDevice * device, uint32_t n, float c);
ttnn::Tensor ggml_metalium_group_rows_tensor(const ggml_metalium_group_rows & rows);
ttnn::Tensor ggml_metalium_group_rows_columns(const ttnn::Tensor & slab, uint32_t column, uint32_t width);
ttnn::Tensor ggml_metalium_glu_of(const ggml_metalium_admission & admission, const struct ggml_tensor * glu, const ttnn::Tensor & gate,
                                  const ttnn::Tensor & up);
void ggml_metalium_store_expert_slab(ggml_tensor_extra_metalium * meta, ttnn::Tensor slab);
void ggml_metalium_run_glu(ggml_backend_metalium_context * ctx, struct ggml_tensor * node);
// The gguf_glu site's product with the GLU epilogue, stored as the GLU's result: nullptr, else why it did not run (mul-mat-id.cpp).
const char * ggml_metalium_gguf_glu_run(ggml_backend_metalium_context * ctx, ggml_tensor * glu, ggml_tensor * product);

// Identity of a cgraph: a hash over every node (tensor, op, type, shape, strides, params, flags, data slot), its
// sources and its readers as built. Keys the trace layer and the compiler's fusion-plan cache.
uint64_t metalium_graph_key(const ggml_cgraph* cgraph);

// Why the trace machinery runs a pass of this graph eagerly (null: it may key, capture and replay). Read after
// metalium_kv_prepare_graph ran under `plan`. `unchanged`: the graph equals a captured content.
const char * metalium_trace_exclusion_reason(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan, bool unchanged);

// The matmul math-fidelity config for GEMMs; fusions that emit their own matmul reuse it. `weight`: ggml src0 or null.
ttnn::DeviceComputeKernelConfig make_matmul_compute_kernel_config(
    ttnn::IDevice* device,
    tt::tt_metal::DataType weight_dtype,
    const ggml_tensor * weight,
    bool swiglu_f32_producer,
    ggml_prec prec);

ggml_metalium_bf8_matmul_accumulation ggml_metalium_bf8_matmul_accumulation_policy();

// Program config for a decode-shaped matmul of interleaved DRAM operands (K-block contract); nullopt leaves it to ttnn.
std::optional<ttnn::operations::matmul::MatmulProgramConfig> make_decode_matmul_program_config(
    const ttnn::Tensor& activation,
    const ttnn::Tensor& weight,
    std::optional<tt::tt_metal::DataType> output_dtype,
    std::optional<tt::tt_metal::DataType> bias_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_config,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config);

// The row-0 decode norm (norm_row0.hpp) where the norm_row0 path is on and the shape is a tested one; weight is the norm's
// weight as stored (packed once). nullopt where it does not run.
std::optional<ttnn::Tensor> metalium_norm_row0(ttnn::IDevice * device, const ttnn::Tensor & x, const ttnn::Tensor * weight,
                                               const ttggml::norm_row0_args & args, const tt::tt_metal::MemoryConfig & out);
struct metalium_norm_row0_heads {
    const ggml_tensor * row;
    uint32_t offset;
    uint32_t stride;
};
// x of a per-head norm as norm_row0 reads it: the one-token projection row, head h at offset + h * stride.
std::optional<metalium_norm_row0_heads> metalium_norm_row0_heads_of(const ggml_tensor * x);

// The RMS norm the direct op and the norm fusions issue (FP32 destination, exact rsqrt), interleaved or width-sharded.
// x may be an L1 handoff, read in place. The result is DRAM interleaved, or L1 shards when keep_sharded.
// stored_weight: the weight as stored where `weight` is a per-call typecast of it; norm_row0 packs and keys that one.
ttnn::Tensor metalium_rms_norm(
    ttnn::IDevice* device,
    const ttnn::Tensor& x,
    float eps,
    const std::optional<const ttnn::Tensor>& weight,
    const std::optional<const ttnn::Tensor>& bias,
    bool keep_sharded,
    const ttnn::Tensor* stored_weight = nullptr);

std::optional<ttnn::operations::unary::EltwiseUnaryWithParam> ggml_unary_to_tt_activation(const ggml_tensor * u);

// input x weight^T over the DRAM-sharded store of the weight leaf: the DRAM-sharded program at one tile row, the 2D
// program at more rows. nullopt when the path does not apply. The bias is the caller's; `handoff`: result in L1.
std::optional<ttnn::Tensor> metalium_dram_sharded_matmul(
    const ggml_tensor * weight,
    const ggml_tensor * input_node,
    const ttnn::Tensor & input,
    std::optional<tt::tt_metal::DataType> output_dtype,
    bool swiglu_f32_producer,
    ggml_prec prec,
    const std::optional<tt::tt_metal::MemoryConfig> & output_memory_config,
    const std::optional<ttnn::operations::unary::UnaryWithParam> & fused_activation,
    std::optional<ggml_metalium_handoff_reader> handoff,
    std::optional<ttnn::Tensor> * in0_read = nullptr);

// DSV4_HC_POST (identity comb, < 32 tokens) with stream weights outer x sigmoid(inner x rows[first, first + hc)).
void ggml_metalium_dsv4_hc_post_gated(ggml_tensor * dst, const ggml_tensor * rows, uint32_t first, float inner, float outer);
// The hc_post_norm path (hc_post_norm.cpp): a one-token gated DSV4_HC_POST and MUL(RMS_NORM(post), gamma) as one program,
// writing both the post and the MUL; the three nodes apart where the operands do not fit.
const char * ggml_metalium_hc_post_norm_path_refusal(const ggml_metalium_admission & admission);
void ggml_metalium_hc_post_norm(ggml_backend_metalium_context * ctx, ggml_tensor * post, const ggml_tensor * rows, uint32_t first,
                                float inner, float outer, ggml_tensor * norm, ggml_tensor * mul, const ggml_tensor * gamma);

// MUL_MATs `wide` and `narrow` of one activation as one matmul over the merged store (wide's sibling_merged).
void ggml_metalium_sibling_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow);
// MUL_MAT `wide` (and its narrow sibling, or nullptr) whose activation is the one-row flatten of a contiguous
// [K / S, S] tensor, as one matmul of the S rows over the stream-block store; else the sibling matmul or own lowering.
void ggml_metalium_stream_block_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow);
// The held streams' per-stream weight multiply: `streams` [T / 32, hc, 32, n_embd] times the weight leaf's rows
// repeated over a tile, in L1; nullopt where the path is off or the weight's tiles do not exist yet under a capture.
std::optional<ttnn::Tensor> ggml_metalium_hc_stream_weight_product(ggml_backend_metalium_context * ctx, const ggml_tensor * weight,
                                                                   const ttnn::Tensor & streams, uint32_t hc, uint32_t n_embd);
void ggml_metalium_hc_streams_store(ggml_tensor * node, ttnn::Tensor rows);
void ggml_metalium_run_norm(ggml_backend_metalium_context * ctx, ggml_tensor * node);
// MUL(RMS_NORM(x), weight [n_embd, hc]) as one program where x is held as token rows; else the norm and MUL run alone.
void ggml_metalium_hc_stream_norm_weight(ggml_backend_metalium_context * ctx, ggml_tensor * mul, ggml_tensor * norm,
                                         const ggml_tensor * weight);
// Identity-comb DSV4_HC_POST over token rows: residual [1, 1, T, hc x n_embd] plus x times stream s's weight column of
// w [1, 1, T, hc] in stream s's columns; nullopt where the path is off or the operands do not fit.
std::optional<ttnn::Tensor> ggml_metalium_hc_stream_post(ggml_backend_metalium_context * ctx, const ttnn::Tensor & x,
                                                         const ttnn::Tensor & weights, const ttnn::Tensor & residual, uint32_t hc);
// A gated DSV4_HC_PRE `pre` over held rows whose gate is the MUL_MAT `up`: one program, else both run alone.
void ggml_metalium_hc_up_mix(ggml_backend_metalium_context * ctx, ggml_tensor * pre, ggml_tensor * up);
// A contiguous tensor's values as [1, 1, rows, width]: the held hc token rows, else its stored tensor.
ttnn::Tensor ggml_metalium_token_rows_of(const ggml_tensor * tensor, uint32_t rows, uint32_t width);
// Gated DSV4_HC_PRE over token rows: scale x sum over streams of x times sigmoid(gate); nullopt where the path is off.
std::optional<ttnn::Tensor> ggml_metalium_hc_stream_mix(ggml_backend_metalium_context * ctx, const ttnn::Tensor & x,
                                                        const ttnn::Tensor & gate, uint32_t hc, float scale,
                                                        tt::tt_metal::DataType mix_dtype);
void ggml_metalium_prefill_sibling_matmul(ggml_backend_metalium_context * ctx, ggml_tensor * wide, ggml_tensor * narrow);
std::optional<ttnn::operations::matmul::MatmulProgramConfig> ggml_metalium_prefill_matmul_program_config(
    const ttnn::Tensor& activation,
    const ttnn::Tensor& weight,
    std::optional<tt::tt_metal::DataType> output_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_config,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config);
const std::shared_ptr<ttnn::Tensor> * ggml_metalium_sibling_upload(const ggml_tensor * weight);
int ggml_metalium_sibling_dtype_rank(tt::tt_metal::DataType dtype);
ttnn::Tensor ggml_metalium_sibling_build_store(const ttnn::Tensor & wide, const ttnn::Tensor & narrow);
// DSV4_HC_PRE (gated, one token) whose gate is the reshape of one row `gate_row`; streams picked by small matmuls.
void ggml_metalium_hc_pre_flat_gate(ggml_backend_metalium_context * ctx, ggml_tensor * dst, const ggml_tensor * gate_row);

// hc_rows_held layout: a prefill's hyper-connection streams [n_embd, hc, T] held as token rows [1, 1, T, hc x n_embd],
// read in place by DSV4_HC_PRE. Each lowering returns false where it does not apply.
bool ggml_metalium_hc_streams_post(ggml_backend_metalium_context * ctx, ggml_tensor * dst);
bool ggml_metalium_hc_streams_norm(ggml_backend_metalium_context * ctx, ggml_tensor * dst);
bool ggml_metalium_hc_streams_mul(ggml_backend_metalium_context * ctx, ggml_tensor * dst);
bool ggml_metalium_hc_streams_pre(ggml_backend_metalium_context * ctx, ggml_tensor * dst);
std::shared_ptr<ttnn::Tensor> ggml_metalium_hc_streams_of(const ggml_tensor * tensor);
std::optional<ttnn::Tensor> ggml_metalium_hc_streams_rows(const ggml_tensor * source, uint32_t rows, uint32_t width);
void ggml_metalium_run_dsv4_hc_pre(ggml_backend_metalium_context * ctx, ggml_tensor * node);
void ggml_metalium_run_mul_mat(ggml_backend_metalium_context * ctx, ggml_tensor * node);
uint64_t ggml_metalium_next_store_generation();
// The latest store generation: a fusion plan built at an older one may claim on stored forms that changed since.
uint64_t ggml_metalium_store_generation_now();
// Weight buffers whose leaves' device storage moved under a captured trace (moe_compute packing an expert stack or giving
// it back): every captured trace reading them is released at the next graph compute's start, before any replay.
struct ggml_backend_metalium_buffer_context;
extern std::vector<const ggml_backend_metalium_buffer_context *> g_metalium_moved_weight_buffers;

void ggml_metalium_gated_ffn(ggml_backend_metalium_context * ctx, ggml_tensor * down);

bool ggml_metalium_prefill_glu_bf16_takes(const ggml_metalium_admission & admission, const ggml_tensor * glu);

void ggml_metalium_prefill_glu(ggml_backend_metalium_context * ctx, ggml_tensor * glu);

std::optional<ttnn::Tensor> ggml_metalium_prefill_act_bf8(const ttnn::Tensor & activation);

// Left by a residual ADD on the wide norm for the norm that reads its sum: the sum and its statistics or normed result.
struct ggml_metalium_rms_norm_wide_pending {
    std::optional<ttnn::Tensor> sum;
    std::optional<ttnn::Tensor> partials;
    uint32_t chunks = 0;
    std::optional<ttnn::Tensor> normed;
    float eps = 0.0f;
    std::optional<ttnn::Tensor> weight;

    void clear() { *this = {}; }
};

class ggml_metalium_rms_norm_wide_graph_scope {
public:
    explicit ggml_metalium_rms_norm_wide_graph_scope(ggml_metalium_rms_norm_wide_pending & pending);
    ~ggml_metalium_rms_norm_wide_graph_scope();
    ggml_metalium_rms_norm_wide_graph_scope(const ggml_metalium_rms_norm_wide_graph_scope &) = delete;
    ggml_metalium_rms_norm_wide_graph_scope & operator=(const ggml_metalium_rms_norm_wide_graph_scope &) = delete;

private:
    ggml_metalium_rms_norm_wide_pending & pending_;
    ggml_metalium_rms_norm_wide_pending * outer_;
};

std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide(ttnn::IDevice * device, const ttnn::Tensor & x, float eps,
                                                        const std::optional<const ttnn::Tensor> & weight);
std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide_add(ttnn::IDevice * device, const ttnn::Tensor & a, const ttnn::Tensor & b);
// One-pass residual ADD and norm (s = a + b, norm of s) in one program; nullopt where the path is off or has no form.
std::optional<ttnn::Tensor> ggml_metalium_rms_norm_wide_add_norm(ttnn::IDevice * device, const ttnn::Tensor & a,
                                                                 const ttnn::Tensor & b, float eps,
                                                                 const std::optional<const ttnn::Tensor> & weight);

std::optional<ttnn::Tensor> metalium_split_k_matmul(
    const ggml_tensor * weight,
    const ttnn::Tensor & input,
    std::optional<tt::tt_metal::DataType> output_dtype,
    bool swiglu_f32_producer,
    ggml_prec prec,
    const std::optional<tt::tt_metal::MemoryConfig> & output_memory_config);


inline void ggml_metalium_op_src_sanity_check(const ggml_tensor * node, int idx) {
    GGML_ASSERT(node->src[idx] != NULL);
    GGML_ASSERT(node->src[idx]->extra != NULL);
    auto* meta = (ggml_tensor_extra_metalium*)(node->src[idx]->extra);
    if(meta->tensor != NULL) {
        GGML_ASSERT(meta->tensor->storage_type() == ttnn::StorageType::DEVICE);
        GGML_ASSERT(meta->tensor->layout() == tt::tt_metal::Layout::TILE);
    }
}

#define GGML_METALIUM_OP_SANITY_CHECK(_node) \
    GGML_ASSERT((_node)->extra != NULL);
#define GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, _idx) ggml_metalium_op_src_sanity_check(_node, _idx);
#define GGML_METALIUM_OP_SRC0_SANITY_CHECK(_node) GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, 0)
#define GGML_METALIUM_OP_SRC1_SANITY_CHECK(_node) GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, 1)

// ggml-metalium.cpp
// A RoPE node's host-built constants on the device: the FLOAT32 coefficient tile row and the UINT32 plan words.
struct MetaliumRopeTables {
    ttnn::Tensor coefficients;
    ttnn::Tensor plan;
};

// Debug flags that can be enabled at runtime, for faster iteration than recompiling.
struct ggml_backend_metalium_debug_flags {
    bool print_rejected_ops = false;        // Print ops that the backend rejects
    bool disable_program_cache = false;     // Disables the program cache
    bool disable_graph_compiler = false;    // Skip the graph compiler entirely; fall back to native per-op dispatch
    bool print_trace_mem = false;           // DRAM attribution under tracing: pinned intermediates vs IO vs trace cmd buffers
    bool release_activations = false;       // Release intermediate device tensors after their last effective read
    bool print_reorder_mem = false;         // Print modeled DRAM pressure before/after graph reordering
    bool no_reorder = false;                // GGML_METALIUM_REORDER=0: keep the release schedule, skip the split reorder
    bool trace_verify = false;              // GGML_METALIUM_TRACE_VERIFY: after a replay, rerun eagerly and report nodes that differ
    uint64_t trace_verify_every = 1;        // GGML_METALIUM_TRACE_VERIFY_EVERY: check a key's 1st replay and every Nth after
    bool print_trace_stats = false;         // One line per traced graph pass: eager, capture or replay, input copies and writes
    bool print_fit = false;                 // Every buffer's fit a chip, and each weight's store and bytes at its upload
};
extern const ggml_backend_metalium_debug_flags g_debug_flags;

struct ggml_backend_metalium_buffer_context {

    size_t ggml_buffer_size_bytes = 0;
    std::string name;
    std::shared_ptr<ttnn::MeshDevice> device = nullptr;
    const ggml_backend_metalium_device_context * dev_ctx = nullptr;
    size_t base_offset = 0;
    // Bumped by every reset (the scheduler allocating a graph): extras of everything computed in this buffer are gone.
    // A compute buffer reset in place keeps the traces that read it; a reset of any other buffer releases them.
    uint64_t generation = 0;
    bool reset_in_place = false;

    // The extras made here, by the tensor each was made for. A tensor initialized again replaces its extra; a replaced
    // extra that alone holds device storage waits in metadata_replaced while a captured trace may replay into it.
    std::unordered_map<const ggml_tensor *, std::unique_ptr<ggml_tensor_extra_metalium>> metadata_to_free;
    std::vector<std::unique_ptr<ggml_tensor_extra_metalium>> metadata_replaced;

    // GGML_METALIUM_TP: bytes a KV root or recurrent store split by head takes off ggml_buffer_size_bytes, by root.
    std::unordered_map<const ggml_tensor *, int64_t> tp_root_credit;

    // Buffer initialization happens before callers upload inputs, so the SWIGLU producer/result set lives here and
    // GLU graphs can mark tensors before any F32 upload.
    std::unordered_set<const ggml_tensor *> swiglu_f32_tensors;

    // Allocated with expert stacks: its other block-float weights take the dense store beside them.
    bool holds_expert_stacks = false;

    // A block-quantized KV root held here that the device cannot write; while the buffer lives, the device allocates
    // no further buffer, so the context that holds it fails to reserve.
    std::string unwritable_kv_root;
};

// Under GGML_METALIUM_TRACE_STATS: where the host's time goes between two graph computes (one decode step): inside
// graph_compute, the uploads, the readbacks and the synchronizes. The rest of the period is the caller's.
struct metalium_host_ledger {
    using clock = std::chrono::steady_clock;
    struct span_total {
        uint64_t calls = 0, bytes = 0;
        clock::duration time{};
    };
    // One upload of the period: its tensor, bytes and host time.
    struct upload_entry {
        std::string name;
        uint64_t bytes;
        clock::duration time;
    };
    // How far into graph_compute each step of its preparation ended, before the replay's enqueue.
    static constexpr std::array<const char *, 4> mark_names = {"setup", "recognise", "kv_prepare", "release_plan"};
    std::mutex mutex;
    clock::time_point period_start{}, compute_start{};
    clock::duration replay_enqueued{};
    std::array<clock::duration, mark_names.size()> marks{};
    span_total compute, upload, readback, sync;
    std::vector<upload_entry> uploads;
    // Each synchronize of the period: when it began after the period's start, and its host time.
    std::vector<std::pair<clock::duration, clock::duration>> syncs;

    // At a graph compute's entry: prints the period that ends here and starts the next.
    void next_period() {
        const clock::time_point now = clock::now();
        std::lock_guard<std::mutex> lock(mutex);
        if (period_start != clock::time_point{}) {
            const auto us = [](clock::duration d) { return (long long) std::chrono::duration_cast<std::chrono::microseconds>(d).count(); };
            const clock::duration period = now - period_start;
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[host ledger    ] period_us={} compute_us={} replay_enqueued_at_us={} uploads={} upload_us={} "
                "upload_bytes={} readbacks={} readback_us={} readback_bytes={} syncs={} sync_us={} caller_us={}",
                us(period), us(compute.time), us(replay_enqueued), upload.calls, us(upload.time), upload.bytes, readback.calls,
                us(readback.time), readback.bytes, sync.calls, us(sync.time),
                us(period - compute.time - upload.time - readback.time - sync.time));
            std::string detail;
            for (const upload_entry & e : uploads) {
                detail += fmt::format(" {}={}B/{}us", e.name, e.bytes, us(e.time));
            }
            std::string prep;
            for (size_t i = 0; i < marks.size(); i++) {
                prep += fmt::format(" {}_at_us={}", mark_names[i], us(marks[i]));
            }
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[host uploads   ]{} |{}", detail, prep);
            std::string waits;
            for (const auto & [at, took] : syncs) {
                waits += fmt::format(" {}+{}", us(at), us(took));
            }
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[host syncs     ] at_us+us:{}", waits);
        }
        compute = upload = readback = sync = {};
        replay_enqueued = {};
        marks = {};
        uploads.clear();
        syncs.clear();
        period_start = compute_start = now;
    }
    void replay_enqueued_now() {
        std::lock_guard<std::mutex> lock(mutex);
        replay_enqueued = clock::now() - compute_start;
    }
    void mark(size_t i) {
        std::lock_guard<std::mutex> lock(mutex);
        marks[i] = clock::now() - compute_start;
    }
};
extern metalium_host_ledger g_metalium_host_ledger;

// One call's host time and bytes, added to a total of the ledger under GGML_METALIUM_TRACE_STATS.
class metalium_host_span {
public:
    explicit metalium_host_span(metalium_host_ledger::span_total metalium_host_ledger::* total, uint64_t bytes = 0)
        : total_(g_debug_flags.print_trace_stats ? total : nullptr), bytes_(bytes), start_(metalium_host_ledger::clock::now()) {}
    ~metalium_host_span() {
        if (total_ == nullptr) {
            return;
        }
        const metalium_host_ledger::clock::duration took = metalium_host_ledger::clock::now() - start_;
        std::lock_guard<std::mutex> lock(g_metalium_host_ledger.mutex);
        metalium_host_ledger::span_total & total = g_metalium_host_ledger.*total_;
        total.calls++;
        total.bytes += bytes_;
        total.time += took;
    }
    metalium_host_span(const metalium_host_span &) = delete;
    metalium_host_span & operator=(const metalium_host_span &) = delete;
private:
    metalium_host_ledger::span_total metalium_host_ledger::* total_;
    uint64_t bytes_;
    metalium_host_ledger::clock::time_point start_;
};

// GGML_METALIUM_TRACE_STATS host times: the host time of a graph pass in this backend, and the calls into this backend
// between two passes, so a gap splits into this backend's share and its caller's.
struct metalium_host_times {
    using clock = std::chrono::steady_clock;
    enum call { set, get, sync, supports, optimize, calls };
    clock::time_point enter{}, prelude{}, kv{}, release{}, last_line{};
    std::atomic<uint64_t> ns[calls]{}, count[calls]{};
};
extern metalium_host_times g_metalium_host_times;

struct metalium_host_call_timer {
    metalium_host_times::call kind;
    metalium_host_times::clock::time_point start;
    explicit metalium_host_call_timer(metalium_host_times::call kind) : kind(kind) {
        if(g_debug_flags.print_trace_stats) start = metalium_host_times::clock::now();
    }
    ~metalium_host_call_timer() {
        if(!g_debug_flags.print_trace_stats) return;
        g_metalium_host_times.ns[kind] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            metalium_host_times::clock::now() - start).count();
        g_metalium_host_times.count[kind]++;
    }
};

// GGML_METALIUM_TRACE_STATS: the host time of a step outside the device's work, on each replay's stats line: from the last
// graph's return to this graph, the uploads and readbacks in that time, and this graph's own work before its trace is
// queued.
struct metalium_host_phases {
    using clock = std::chrono::steady_clock;
    clock::time_point returned{}, entered{};
    int64_t upload_ns = 0, readback_ns = 0;
    // the staged output rows' read (metalium_stage_output_rows): waiting for the device, copy_to_host, the host BF16 widen
    int64_t rows_wait_ns = 0, rows_copy_ns = 0, rows_widen_ns = 0;
    static int64_t ns(clock::time_point a, clock::time_point b) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    }
};
extern metalium_host_phases g_metalium_host_phases;

// GGML_METALIUM_TRACE_STATS: named steps of graph_compute's host work before a replay is queued, each the time since the
// previous step (or the compute's entry), printed on the replay's stats line ("steps us:") and then cleared. A step taken
// after the line (the replay's host-copy drop) prints on the next one.
struct metalium_host_steps {
    using clock = std::chrono::steady_clock;
    clock::time_point last{};
    std::vector<std::pair<const char *, int64_t>> steps;
    void start() {
        last = clock::now();
        if(steps.size() > 64) steps.clear();   // eager passes print no steps
    }
    void step(const char * name) {
        const clock::time_point now = clock::now();
        steps.emplace_back(name, std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count());
        last = now;
    }
    std::string take_fields() {
        std::string out = " | steps us:";
        for(const auto & [name, ns] : steps) out += fmt::format(" {}={}", name, ns / 1000);
        steps.clear();
        return out;
    }
};
extern metalium_host_steps g_metalium_host_steps;
// GGML_METALIUM_OP_NAMES=1 (trace.cpp): one stderr line per executed node with each of its programs' open ttnn functions.
bool ggml_metalium_op_names_on();
void ggml_metalium_op_names_node_begin();
void ggml_metalium_op_names_node_pop();
// The recorder pushed for one node's compute (also when it throws), popped before anything else pops a processor.
struct ggml_metalium_op_names_scope {
    const bool on = ggml_metalium_op_names_on();
    ggml_metalium_op_names_scope() { if(on) ggml_metalium_op_names_node_begin(); }
    ~ggml_metalium_op_names_scope() { if(on) ggml_metalium_op_names_node_pop(); }
    ggml_metalium_op_names_scope(const ggml_metalium_op_names_scope &) = delete;
    ggml_metalium_op_names_scope & operator=(const ggml_metalium_op_names_scope &) = delete;
};
void ggml_metalium_op_names_node_end(const ggml_tensor * node, int index, bool capturing);
bool ggml_metalium_profile_programs_on();
void ggml_metalium_profile_programs_dump(ttnn::MeshDevice & mesh, int n_nodes);
inline void metalium_host_step(const char * name) {
    if(g_debug_flags.print_trace_stats) g_metalium_host_steps.step(name);
}

extern std::atomic<int> g_metalium_device_calls;
extern std::atomic<bool> g_metalium_process_exiting;
extern thread_local int t_metalium_device_calls;
// The backend calls that may have queued device work, counted; and the count a completed synchronize covered. A synchronize
// with nothing counted since then returns at once (GGML_METALIUM_SYNC_SKIP_IDLE=0: every synchronize waits).
extern std::atomic<uint64_t> g_metalium_queue_serial;
extern std::atomic<uint64_t> g_metalium_queue_drained;
inline uint64_t metalium_queue_touch() { return g_metalium_queue_serial.fetch_add(1, std::memory_order_acq_rel) + 1; }
// A call counted as `serial` that queued nothing: a queue drained before it stays drained.
inline void metalium_queue_untouched(uint64_t serial) {
    uint64_t before = serial - 1;
    g_metalium_queue_drained.compare_exchange_strong(before, serial, std::memory_order_acq_rel);
}
struct metalium_device_call {
    const uint64_t serial = metalium_queue_touch();
    metalium_device_call() { ++t_metalium_device_calls; g_metalium_device_calls.fetch_add(1); }
    ~metalium_device_call() { g_metalium_device_calls.fetch_sub(1); --t_metalium_device_calls; }
    metalium_device_call(const metalium_device_call &) = delete;
    metalium_device_call & operator=(const metalium_device_call &) = delete;
    bool process_exiting() const { return g_metalium_process_exiting.load(); }
};

template <typename SliceVec>
ttnn::Tensor ggml_metalium_narrow_or_slice(const ttnn::Tensor & tensor, uint32_t dim, uint32_t start, uint32_t length,
                                           const SliceVec & slice_begins, const SliceVec & slice_ends, const SliceVec & slice_step);
template <typename SrcType>
void copy_tt_tensor_to_host_pointer(const ttnn::Tensor& tensor, void* dst, ggml_type dst_ggtype,
                                    std::array<uint32_t, 2> coord = {0, 0});
uint32_t metalium_l1_live_reserve(ttnn::IDevice* device);
ttnn::DeviceComputeKernelConfig make_attention_compute_kernel_config(ttnn::IDevice* device);
extern const ggml_metalium_attention_switches g_attention_switches;
extern uint64_t g_metalium_host_attention_passes;
extern thread_local bool g_metalium_trace_capturing;
void metalium_l1_handoffs_give_way(ggml_backend_metalium_context * ctx, const char * program,
                                   const std::function<bool()> & fits);
ggml_metalium_leaf_form metalium_leaf_seen(const ggml_tensor * tensor, const ggml_tensor * node, ggml_backend_dev_t device);
bool metalium_soft_max_fp32(const ggml_tensor * node, ttnn::IDevice & device);
ttnn::Tensor metalium_hosts_to_device(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts, int32_t shard_dim);
void metalium_read_split_leaf(const ggml_tensor * tensor, void * data, size_t offset, size_t size);
bool ggml_backend_metalium_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);
bool metalium_tt_shape_is(const ttnn::Tensor & ttensor, const std::array<int64_t, GGML_MAX_DIMS> & ne);
bool ggml_tt_tensors_shape_equal(const ggml_tensor* ggtensor, const ttnn::Tensor& ttensor);
const char * metalium_mul_mat_id_refusal(const ggml_metalium_admission & admission);
const char * metalium_mul_mat_id_fold_refusal(const ggml_metalium_admission & admission);
extern const bool g_tp_switch;
ggml_metalium_tp_policy metalium_tp_policy(const ttnn::IDevice * device);
ggml_metalium_tp_upload metalium_tp_upload(const ttnn::MeshDevice * mesh, const ggml_tensor * tensor);
ggml_metalium_router_policy metalium_router_policy(ttnn::IDevice & device);

// An attention mask as the SDPA programs take it: BFLOAT16 (a FLOAT32 mask, F16 in the precise mode, narrows).
inline ttnn::Tensor metalium_sdpa_mask(const ttnn::Tensor & mask)
{
    return mask.dtype() == tt::tt_metal::DataType::FLOAT32 ? ttnn::typecast(mask, tt::tt_metal::DataType::BFLOAT16) : mask;
}
extern bool g_metalium_trace_enabled;
void metalium_count_foreign_call();
extern std::mutex g_metalium_device_lifetime_mutex;
extern std::unordered_set<ggml_backend_metalium_buffer_context *> g_metalium_buffers;
std::optional<ggml_type> metalium_gguf_records(ggml_type type, bool blackhole);
// The GGUF records `tensor` is held as on a Blackhole device or another: its type's (metalium_gguf_records), else its own
// type's for a dense weight under the dense rule (policy-footprint.hpp ggml_metalium_gguf_dense_rule), else none.
std::optional<ggml_type> metalium_tensor_gguf_records(const ggml_tensor * tensor, bool blackhole);
bool metalium_gguf_store(const ggml_tensor * tensor, ttnn::IDevice & device, const ggml_metalium_tp_upload & upload);
bool metalium_gguf_store(const ggml_tensor * tensor, ttnn::IDevice & device);
const ttggml::gguf_linear_weight * metalium_gguf_weight(const ggml_tensor * tensor);
// One-row MUL_MAT over a GGUF weight plus a row of its shape, added inside the native op (ggml-metalium.cpp).
bool ggml_metalium_gguf_linear_residual(ggml_backend_metalium_context * ctx, ggml_tensor * root, const ggml_tensor * weight,
                                        const ggml_tensor * input, const ggml_tensor * residual);
ggml_metalium_store metalium_block_float_store(ggml_type type, bool dense_beside_expert_stacks = false);
bool metalium_resident_leaf(const ggml_tensor * tensor);
bool metalium_dense_beside_expert_stacks(const ggml_tensor * tensor);
// The store an expert stack has for moe_compute whatever its type's is: the experts file's, or BFLOAT4_B for Q6_K
// (GGML_METALIUM_MOE_COMPUTE_EXPERTS_BF4); else nullopt.
std::optional<ggml_metalium_store> metalium_expert_stack_store(const ggml_tensor * tensor);
tt::tt_metal::DataType ggml2tt_type_for_tensor(
        const ggml_tensor * tensor, tt::ARCH arch);
ggml_from_float_t metalium_from_float(ggml_type type);
void metalium_floats_to_ggml_rows(ggml_type type, const float * src, void * dst, int64_t rows, int64_t width);
ttnn::Tensor metalium_readback_interleaved(const ttnn::Tensor & tensor);
bool metalium_block_float_dtype(tt::tt_metal::DataType dtype);
ttnn::Shape metalium_expert_stack_shape(ttnn::Shape shape, bool fold_on_device);
ttnn::Tensor metalium_dram_sharded_upload(const ttnn::Tensor & store);
bool metalium_write_into_trace_anchor(ggml_tensor_extra_metalium* meta, const ttnn::Tensor& value, bool stack_order,
                                      bool in_place);
ttnn::Tensor metalium_keep_leaf_float32(const ggml_tensor * tensor, ttnn::Tensor value);
bool ggml_metalium_can_narrow_dram_interleaved(
        const ttnn::Tensor& tensor,
        uint32_t dim,
        uint32_t start,
        uint32_t length);
std::shared_ptr<ttnn::Tensor> metalium_row_held_rows(const ggml_tensor * tensor);
void metalium_heads_major_materialize(ggml_tensor_extra_metalium * meta);
// Stores a result [1, H, T, D] head-major alone; for a trace anchor in ggml's order, which takes no gain.
void metalium_store_heads_major(ggml_tensor_extra_metalium * meta, ttnn::Tensor heads, float gain = 0.0f);
// The attention scale a query held head-major already carries (qkvr_rows), or 0. Its one reader, the attention, then runs with a
// scale of 1; anything else must not read it.
inline float metalium_heads_gain(const ggml_tensor_extra_metalium * meta)
{
    return meta != nullptr && meta->heads_major != nullptr ? meta->heads_gain : 0.0f;
}
std::shared_ptr<ttnn::Tensor> realize_ggml_view_impl(const ggml_tensor* tensor);
const ggml_tensor * metalium_persistent_leaf(const ggml_tensor * tensor);
void ggml_metalium_rs_write_rows(ggml_tensor_extra_metalium * store, const ggml_metalium_rs_row_plan & plan,
        const ttnn::Tensor & rows);
void metalium_f32_vector_exact_fill(ggml_tensor_extra_metalium * meta, const ttnn::Tensor & stored);
size_t metalium_trace_bytes_bound(ttnn::IDevice & device);
bool metalium_device_closed_locked(const char * path);
void metalium_dram_holders_report_locked(ttnn::MeshDevice * mesh, const char * when);
// A host transfer the DRAM allocator refused while traces are retained: the scheduler's copies between backends run outside any
// graph compute, so they recover the way the node loop does: the refused request is read off the exception, retained traces
// are evicted least recently used first until it fits the largest free block, and the transfer runs again while a round evicts
// something. Any other fault, or a refusal nothing retained can make room for, propagates.
bool metalium_transfer_recover_oom(ggml_backend_metalium_buffer_context * bufctx, const std::exception & e,
                                   const char * what, const ggml_tensor * tensor, size_t round);
void metalium_transfer_make_room_for_window(ggml_backend_metalium_buffer_context * bufctx, const ggml_tensor * tensor);
// Release every captured trace that recorded this buffer (a freed buffer); a reset keeps the traces of a compute buffer
// and releases the rest.
void metalium_trace_release_buffer(const ggml_backend_metalium_buffer_context * bufctx);
void metalium_trace_reset_buffer(const ggml_backend_metalium_buffer_context * bufctx, enum ggml_backend_buffer_usage usage);
ggml_metalium_arch_switch metalium_decode_swiglu_bf16_switch();
bool metalium_is_swiglu_node(const ggml_tensor * tensor);

// Mark the bounded affine producer closure of a SWIGLU operand into `marked`: storage views, ADD/MUL nodes, their F32
// leaves, and the output of a terminal compute node such as MUL_MAT. `visit` sees every tensor reached.
template <typename Visit>
static void metalium_mark_swiglu_f32_closure(
        std::unordered_set<const ggml_tensor *> & marked,
        ggml_tensor * tensor,
        Visit && visit) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_F32) {
        return;
    }
    const bool first_visit = marked.insert(tensor).second;
    visit(tensor);
    if (!first_visit) {
        return;
    }
    for (ggml_tensor * source : ggml_metalium_swiglu_f32_producer_sources(tensor)) {
        metalium_mark_swiglu_f32_closure(marked, source, visit);
    }
}

// The tensors a node's allocation keeps FLOAT32: SWIGLU closures, F32 index-op leaves, the copy that writes back into a
// KV root or recurrent store, and the logits and selection bias of a router the topk_moe path may take.
template <typename Visit>
static void metalium_mark_f32_operands(
        const ggml_metalium_admission & admission,
        const ggml_metalium_router_policy & policy,
        ggml_tensor * tensor,
        std::unordered_set<const ggml_tensor *> & marked,
        Visit && visit) {
    // asked at allocation and by a graph's footprint: the node's dispatch marks the paths it takes
    const ggml_metalium_plan_query_scope planning;
    const char * swiglu_bf16_refusal = nullptr;
    const bool decode_bf16 = ggml_metalium_decode_swiglu_bf16_form(tensor) &&
        ggml_metalium_decode_swiglu_bf16_admits(metalium_decode_swiglu_bf16_switch(), admission, &swiglu_bf16_refusal);
    if (!decode_bf16 &&
            ggml_metalium_enable_swiglu_f32(admission, metalium_is_swiglu_node(tensor), tensor->type == GGML_TYPE_F32) &&
            !ggml_metalium_prefill_glu_bf16_takes(admission, tensor)) {
        metalium_mark_swiglu_f32_closure(marked, tensor, visit);
        metalium_mark_swiglu_f32_closure(marked, tensor->src[0], visit);
        metalium_mark_swiglu_f32_closure(marked, tensor->src[1], visit);
    }
    const ggml_tensor * leaf = metalium_persistent_leaf(tensor);
    if (ggml_metalium_index_op_keeps_f32_leaf(policy, tensor) ||
        ggml_metalium_marks_f32_write_source(tensor, leaf, leaf != nullptr && metalium_leaf_holds_state(leaf),
                                             tensor->src[0] != nullptr && metalium_persistent_leaf(tensor->src[0]) != nullptr)) {
        metalium_mark_swiglu_f32_closure(marked, tensor->src[0], visit);
    }
    if (tensor->op == GGML_OP_ARGSORT && ggml_metalium_arch_switch_on(metalium_topk_moe_switch(), ggml_metalium_arch_path::topk_moe, admission)) {
        if (const std::optional<ggml_metalium_topk_moe_head> head = ggml_metalium_topk_moe_match_head(tensor)) {
            metalium_mark_swiglu_f32_closure(marked, head->logits, visit);
            metalium_mark_swiglu_f32_closure(marked, head->bias, visit);
        }
    }
}
extern std::array<std::atomic<size_t>, 4> g_l1_handoff_counts;
ggml_metalium_arch_switch metalium_mul_mat_id_groups_switch();
tt::tt_metal::DataType ggml2tt_type(ggml_type ggtype, tt::ARCH arch);
bool is_view(const ggml_tensor* tensor);
bool metalium_head_rows_taken(const ttnn::Tensor & src);
// ttnn::concat, or one-row operands at one token along the rows as a tile concat and a row join (ggml-metalium.cpp).
ttnn::Tensor metalium_concat(const std::vector<ttnn::Tensor> & parts, int32_t axis);
ttnn::Tensor metalium_transpose_expert_stack(const ttnn::Tensor & source, const ttnn::Shape & shape,
                                             tt::tt_metal::DataType dtype, bool into_stack);
extern std::array<std::atomic<size_t>, 4> g_dram_sharded_counts;
ttnn::Tensor metalium_split_k_upload(const ttnn::Tensor & store);
ttnn::Tensor ggml_metalium_row_unfold(const ttnn::Tensor& folded);

// pad_value fills the tile padding of a sliced end that is neither tile-aligned nor the full extent; without it
// ttnn::slice leaves neighbouring storage elements in those lanes.
template<typename SliceVec>
static ttnn::Tensor ggml_metalium_narrow_single_dim_or_slice(
        const ttnn::Tensor& tensor,
        const SliceVec& slice_begins,
        const SliceVec& slice_ends,
        const SliceVec& slice_step,
        const std::optional<float>& pad_value = std::nullopt) {
    const auto shape = tensor.logical_shape();
    if(slice_begins.size() == shape.rank()) {
        int32_t narrow_dim = -1;
        for(uint32_t i = 0; i < shape.rank(); ++i) {
            if(slice_step[i] != 1 || slice_begins[i] > slice_ends[i] || slice_ends[i] > shape[i]) {
                narrow_dim = -2;
                break;
            }
            if(slice_begins[i] == 0 && slice_ends[i] == shape[i]) {
                continue;
            }
            if(narrow_dim != -1) {
                narrow_dim = -2;
                break;
            }
            narrow_dim = (int32_t)i;
        }
        if(narrow_dim == -1) {
            return tensor;
        }
        if(narrow_dim >= 0) {
            const uint32_t dim = (uint32_t)narrow_dim;
            const uint32_t start = slice_begins[dim];
            const uint32_t length = slice_ends[dim] - slice_begins[dim];
            if(ggml_metalium_can_narrow_dram_interleaved(tensor, dim, start, length)) {
                return ttnn::narrow(tensor, narrow_dim, (int32_t)start, length);
            }
        }
    }
    return ttnn::slice(tensor, slice_begins, slice_ends, slice_step, std::nullopt, std::nullopt, pad_value);
}
extern std::atomic<bool> g_metalium_devices_closed;
uint64_t metalium_storage_channels(tt::ARCH arch);
tt::tt_metal::DataType ggml2tt_type_internal(ggml_type ggtype, tt::ARCH arch);
extern std::atomic<uint64_t> g_metalium_readback_sharded;
ggml_tensor_extra_metalium* ggml_metalium_resolve_folded(const ggml_tensor* t);
ggml_metalium_rope_params metalium_rope_node_params(const ggml_tensor * node, const ggml_metalium_kv_root_geometry * root);
ggml_metalium_rope_params metalium_rope_node_params(const ggml_tensor * node);
uint64_t metalium_estimated_device_bytes(const ggml_tensor * tensor, uint64_t bank_count, tt::tt_metal::DataType type);
uint64_t metalium_reorder_estimated_device_bytes(const ggml_tensor * tensor, tt::ARCH arch, uint64_t bank_count);
uint64_t metalium_reorder_bank_span_bytes(const ggml_tensor * tensor, tt::ARCH arch, uint64_t bank_count);
bool metalium_reorder_materializes(const ggml_tensor * node, MetaliumGraphCompiler * compiler);
bool ggml_backend_is_metalium(ggml_backend_t backend);
ggml_metalium_expert_stack_geometry metalium_mul_mat_id_geometry(const ttnn::IDevice * device, const ggml_tensor * node);

// A constant tensor a traced graph reads (the SSM_CONV selectors, the GDN chunk kernel's tiles, the SSM_SCAN tril and iota tiles),
// by key. Written from the host by `build`, which tt-metal refuses under trace capture: written on an eager pass and reused from
// the trace state, which owns it (`owned`); the states alive at once share one copy through the runtime's weak map (`shared`);
// a pass without a state gets a temporary.
template <typename Build>
static ttnn::Tensor metalium_trace_constant(
        std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> * owned,
        std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> & shared,
        std::array<int64_t, 3> key, Build build)
{
    if(owned != nullptr) {
        if(const auto it = owned->find(key); it != owned->end()) {
            return *it->second;
        }
    }
    std::shared_ptr<ttnn::Tensor> constant = shared[key].lock();
    if(constant == nullptr) {
        GGML_ASSERT(!g_metalium_trace_capturing && "trace constants are written outside trace capture");
        constant = std::make_shared<ttnn::Tensor>(build());
        for(auto it = shared.begin(); it != shared.end(); ) {
            it = it->second.expired() ? shared.erase(it) : std::next(it);
        }
        shared[key] = constant;
    }
    if(owned != nullptr) {
        owned->emplace(key, constant);
    }
    return *constant;
}

// A [1, 1, rows, columns] TILE constant in DRAM from its row-major values.
template <typename T>
static ttnn::Tensor metalium_constant_tiles(ggml_backend_metalium_context * ctx, std::vector<T> values, uint32_t rows,
        uint32_t columns, tt::tt_metal::DataType dtype)
{
    const tt::tt_metal::TensorSpec spec(ttnn::Shape({1u, 1u, rows, columns}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return ttnn::Tensor::from_vector(std::move(values), spec, ctx->device->get_mesh_device().get());
}
bool is_integer_type(ggml_type type);
bool metalium_release_activations_enabled(
        const ggml_cgraph * cgraph,
        uint64_t l1_size_per_core);

// flash-attn.cpp
bool ggml_backend_metalium_can_flash_attn(const struct ggml_tensor * dst, ggml_backend_dev_t device);
void metalium_attention_sink_refresh(ggml_tensor_extra_metalium * meta, tt::tt_metal::distributed::MeshDevice * device);
const std::vector<float> & metalium_f32_vector_values(const ggml_tensor * vector);
void metalium_drop_host_copies(ggml_tensor * node);
// Whether metalium_drop_host_copies clears anything for `node`: its op, view_src and the written tensor's extra decide it.
bool metalium_drop_host_copies_clears(const ggml_tensor * node);
const ttnn::Tensor & metalium_attention_sink(const ggml_tensor * sinks, float scale, bool decode);
bool metalium_graph_lacks_sink_layout(const ggml_cgraph * cgraph, ttnn::IDevice & device);
void ggml_backend_metalium_prefill_sdpa_counts(size_t * counts);
// With `heads`, a prefill SDPA hands its result there instead of storing it: head-major [1, H, T, Dv], or with `joined` the
// heads side by side as [1, 1, T, H * Dv] where the SDPA writes that layout itself (*joined set true).
void ggml_backend_metalium_flash_attn(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst,
                                      std::shared_ptr<ttnn::Tensor> * heads = nullptr, bool * joined = nullptr);

// buffer.cpp
struct ggml_backend_metalium_buffer_type_context {
    std::shared_ptr<ttnn::MeshDevice> device = nullptr;
    std::string name;
};

struct MetaliumReleaseScheduler;
extern std::mutex g_metalium_copy_out_mutex;
extern std::unordered_map<const ggml_tensor *, MetaliumReleaseScheduler *> g_metalium_copy_out;

struct MetaliumReleaseScheduler {
    bool finalized = false;
    ggml_tensor ** graph_keys = nullptr;
    ggml_bitset_t * graph_used = nullptr;
    std::unordered_map<ggml_tensor *, ggml_tensor *> last_reader;
    std::unordered_map<ggml_tensor *, ggml_tensor *> release_reader;
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> release_at;
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> final_release_at;
    std::unordered_map<ggml_tensor *, int32_t> metalium_direct_uses;
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> views_by_source;
    std::unordered_set<ggml_tensor *> input_copies;   // releasable scheduler copies of another backend's results
    // A result one node of another backend reads goes once the scheduler copied it out for that node and its last reader here ran.
    // Under g_metalium_copy_out_mutex: by last reader here (nullptr: none), the data of the copies the other backend's splits
    // read, and this pass's state.
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> copy_out_at;
    std::unordered_set<const void *> copy_targets;
    std::unordered_set<const ggml_tensor *> copied_out;
    std::unordered_set<ggml_tensor *> read_out;
    // What the last node of an eval callback's part released: the callback reads that node and its sources after the part, so
    // they go when the next part of the step begins.
    std::vector<ggml_tensor *> deferred;

    ~MetaliumReleaseScheduler() { reset(); }

    void reset() {
        {
            std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
            for(const auto & item : copy_out_at) {
                for(ggml_tensor * result : item.second) g_metalium_copy_out.erase(result);
            }
            copy_out_at.clear();
            copy_targets.clear();
            copied_out.clear();
            read_out.clear();
        }
        input_copies.clear();
        deferred.clear();
        last_reader.clear();
        release_reader.clear();
        release_at.clear();
        final_release_at.clear();
        metalium_direct_uses.clear();
        views_by_source.clear();
        finalized = false;
        graph_keys = nullptr;
        graph_used = nullptr;
    }
};

// `tensor`'s placement at upload on `mesh` under GGML_METALIUM_TP: a weight leaf's by its role name and its layer's heads,
// taken from the per-head tensors its own weight buffer holds. No heads before the weight is allocated (llama sizes a
// weight before its layer's later tensors exist, and on the zero-size placeholder buffer of the no_alloc pass): the even
// tile share. With the switch off, no mesh, or any other tensor, whole.
// A leaf this backend holds: allocated in one of its buffers and initialized there (the loader's placement probe attaches
// an empty buffer of this type to a tensor it never initializes).
const char * ggml_backend_metalium_buffer_type_name(ggml_backend_buffer_type_t buft);
// One chip's device bytes of a weight placed as `upload`: its GGUF records' (never below the shard's GGML bytes) where
// metalium_gguf_store holds it so, else get_alloc_size's rule.
size_t metalium_alloc_bytes(const ggml_tensor * tensor, const std::array<int64_t, GGML_MAX_DIMS> & ne,
                            bool dense_beside_expert_stacks);
void ggml_backend_metalium_get_tensor_folded(const ggml_tensor *tensor, ggml_tensor_extra_metalium * meta,
                                                void *data, size_t offset, size_t size);
bool metalium_trace_release_views_on(const ttnn::IDevice * device, bool take);
bool metalium_trace_own_held_on(const ttnn::IDevice * device);
extern uint64_t g_metalium_input_in_place_writes;
std::optional<std::array<int64_t, 2>> metalium_weight_store_held(const ggml_tensor_extra_metalium * meta, int64_t ne0,
                                                                 int64_t ne1);
void ggml_backend_metalium_buffer_set_tensor_impl(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size);
extern std::atomic<uint64_t> g_metalium_readback_device_routes;
extern std::atomic<uint64_t> g_metalium_readback_page_fallbacks;
const char * metalium_gguf_readback_refusal(const ggml_tensor_extra_metalium * meta);
// fn(i) for i in [0, count) over the host threads of an upload.
void metalium_host_parallel_each(size_t count, const std::function<void(size_t)> & fn);
void ggml_backend_metalium_buffer_get_tensor_impl(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size);
extern std::atomic<uint64_t> g_metalium_unexpected_ooms;
size_t metalium_dram_bytes(ttnn::IDevice & device);
size_t metalium_buffer_capacity_bytes(ttnn::MeshDevice & device);
size_t metalium_buffer_bytes_held_locked(const ttnn::MeshDevice * device);
ggml_backend_buffer_type_t ggml_backend_metalium_buffer_type(ggml_backend_dev_t dev);

// At a graph compute's entry: marks the graph inputs only nodes without GGML_TENSOR_FLAG_COMPUTE read (their next whole
// upload waits on the host), and uploads the waiting bytes of those a node of this graph computes from.
struct metalium_graph_seen;
void metalium_settle_unread_inputs(const ggml_cgraph * graph, metalium_graph_seen * seen = nullptr);


// The step's inputs whose whole uploads wait on the host (graph_optimize marks them): those only an unselected select
// branch reads, and the inputs of the bucketed graphs (GGML_METALIUM_ROW_BUCKET), whose bytes the compute pads to B rows
// into their twins; metalium_row_bucket_write_inputs returns false, nothing written, when an input's bytes are not all
// waiting: the graph then runs as it is and settles them.
extern std::unordered_set<const ggml_tensor *> g_metalium_held_inputs;
bool metalium_row_bucket_write_inputs(const ggml_metalium_row_bucket_binding & binding);
// The process's bucket passes that ran their shadow and those refused (run as the graph itself); printed at the runtime's
// release under GGML_METALIUM_TRACE_STATS ("Metalium row bucket summary").
extern std::atomic<uint64_t> g_metalium_row_bucket_passes;
extern std::atomic<uint64_t> g_metalium_row_bucket_refused;
// After the shadow's pass: each output of the graph holds its twin's result.
void metalium_row_bucket_bind_outputs(const ggml_metalium_row_bucket_binding & binding);

// view-realize.cpp
ttnn::Tensor metalium_first_columns(const ttnn::Tensor& rows, int64_t k);
ttnn::Tensor metalium_tile_movable(const ttnn::Tensor & t);
extern std::unordered_map<const ggml_tensor *, std::shared_ptr<ttnn::Tensor>> g_realize_handed;
std::optional<ttnn::Tensor> metalium_head_split_reshape(const ttnn::Tensor & src, const ggml_tensor * tensor,
                                                        bool head_major = false);
std::optional<ttnn::Tensor> metalium_head_split_view(const ttnn::Tensor & src, const MetaliumPackedViewPlan & plan, bool head_major);
std::optional<ttnn::Tensor> metalium_head_view_rows(const ggml_tensor * dst);
std::optional<ttnn::Tensor> metalium_one_row_tile_view(const ttnn::Tensor & src, const ttnn::Shape & to);
// ggml-metalium.cpp
std::optional<ttnn::Tensor> metalium_heads_split_head_major(const ggml_tensor * heads);

// trace.cpp
#include "trace-node-props.hpp"

// Capture/replay state for one graph content, held until evicted or the backend is freed.
// Pass 1 runs eagerly (warmup: JIT compile, weight pre-transpose, allocs); pass 2 captures then executes once (capture only
// RECORDS the command stream); pass 3+ replay.
static constexpr size_t METALIUM_ROPE_TABLES_MAX = 64;

// An input a captured trace reads, by the device tensor of the input it reads it through (slot 0 the tensor itself, slots 1..
// a KV position input's row pages), with that tensor as the capture found it: the anchor whose address the trace baked.
struct metalium_trace_pinned_input {
    ggml_tensor * tensor;
    size_t slot;
    std::shared_ptr<ttnn::Tensor> anchor;
};

// A node output a replay binds again: the device tensor the trace writes, bound through row_folded (else tensor), and the form
// its lowering stored it in at the capture, which the fresh extra of a rebuilt graph does not carry.
struct metalium_trace_rebind {
    int node;
    std::shared_ptr<ttnn::Tensor> tensor;
    bool folded;
    bool row_held;
    int64_t held_rotation;
    bool state_in_store;
    int64_t topk_prefix;
};

// A multi-token MUL_MAT_ID node of a graph, as its trace state keeps its calls: its expert stack, its tokens and ids per token,
// and whether b is broadcast to them.
using metalium_mul_mat_id_call_key = std::tuple<const ggml_tensor *, int64_t, int64_t, bool>;

struct metalium_trace_exec_state {
    uint64_t passes = 0;                        ///< Number of times this content has been seen.
    uint64_t last_used = 0;                     ///< Runtime pass serial of the latest pass; eviction retires the least recent.
    bool captured = false;                      ///< Whether the trace has been captured (=> replay).
    std::optional<uint64_t> l1_lowest_at_capture;   ///< The lowest live L1 address when the trace was captured (trace-l1-guard.hpp).
    bool l1_empty_at_capture = false;           ///< Nothing was live in L1 when the capture began.
    bool l1_freed = false;                      ///< The trace's L1 results were freed and the trace kept: it replays only over an empty L1 (trace-l1-guard.hpp).
    bool own_eager_pass = true;                 ///< False from a give-back for L1 until the key's next eager pass: a program miss is expected then.
    bool capture_refused = false;               ///< A capture of this content failed under the allocator; every pass runs eagerly.
    bool room_lent = false;                     ///< Captured on lent room (trace-room.hpp): a step short of its room evicts it.
    uint32_t program_misses = 0;                ///< Captures of this content that loaded a program its eager pass had not compiled (ggml_metalium_is_trace_program_miss).
    uint64_t eager_store_generation = 0;        ///< g_metalium_store_generation when the latest eager pass began (metalium_trace_dispatch::stores_settled).
    uint64_t eager_end_store_generation = 0;    ///< g_metalium_store_generation when the latest eager pass ended (stores_settled).
    // The lowering and sliding window of each decode attention node in the latest eager pass, and in the pass the trace was
    // captured on: W is a program argument of the causal kernel, and the causal kernel and the static call are two programs, so
    // a replay runs the lowerings its capture recorded.
    std::vector<ggml_metalium_decode_lowering> eager_decode_lowerings;
    std::vector<ggml_metalium_decode_lowering> decode_lowerings;
    uint64_t result_bytes = 0;                  ///< Estimated device bytes of the results the graph materializes, 0 until planned (metalium_trace_dispatch::plan_capture).
    uint64_t largest_result_bytes = 0;          ///< The largest of them: a buffer the allocator has to place in one block per bank.
    uint64_t held_bytes = 0;                    ///< Of the results, those a capture holds: released by a later split, or read outside the graph (every released one with GGML_METALIUM_TRACE_RESERVE=0). Summed per plan: the schedule is the step's.
    // The DRAM buffers of this graph's own results that this key's eager passes released and a capture pass holds instead,
    // device-wide, the largest reading over its eager passes run with the log on (0 before one).
    uint64_t eager_released_held_bytes = 0;
    const char * refusal_reported = nullptr;    ///< The reason the last refusal line gave: one line per key and reason (metalium_trace_dispatch::plan_capture).
    uint32_t n_nodes = 0;                       ///< The graph's node count: the command estimate of a split not captured yet where no eager pass counted its programs (plan_capture).
    // The device programs enqueued by the key's latest eager pass with the allocation log on (0 before one): the command estimate
    // of its capture. The latest, not the largest: a key's programs settle once its first pass's one-time work is done, and a
    // capture enqueues what a settled eager pass does.
    uint64_t eager_programs = 0;
    // The eager pass's allocation log for this key, device-wide bytes: the merged ranges the pass allocated and freed, the largest
    // reading over the key's eager passes run with the log on (0 before one). The prediction of what a capture pass of this
    // graph frees; the step is judged again on the measurement after the capture.
    uint64_t eager_hazard_bytes = 0;
    // The reservation a capture of this key is predicted to keep: the latest eager pass's allocation log replayed through the
    // allocator's model, device-wide, the largest over the key's eager passes, a released trace's measured reservation folded in.
    // Charged against the trace byte bound while the latest logged eager pass was reproduced by the model (`reserve_predicted`);
    // otherwise the merged figure is charged.
    uint64_t predicted_reserve_bytes = 0;
    uint64_t measured_reserve_bytes = 0;   ///< the largest reservation a released trace of this key kept: the plan's floor
    bool reserve_predicted = false;
    bool reserve_unreproduced_reported = false;   ///< one line per key for a log the model did not reproduce
    // The key's eager passes run with the allocation log on: a key whose first left no prediction runs a second before its capture.
    uint32_t logged_eager_passes = 0;
    // GGML_METALIUM_TRACE_STATS: this key's passes whose capture was planned and refused, and those it ran eagerly once more
    // instead: never a refusal.
    uint32_t refusals = 0;
    uint32_t deferrals = 0;
    // The key's last logged eager pass, kept for its capture: its events and the free blocks at its push (per bank), which the
    // capture's plan replays against the allocator's live free list.
    std::vector<ggml_metalium_trace_alloc_event> plan_events;
    std::vector<ggml_metalium_dram_range> plan_free_at_start;
    uint64_t plan_alignment = 0;
    // The reservation the trace byte bound is charged with before this key's capture is measured.
    uint64_t planned_reservation() const { return reserve_predicted ? predicted_reserve_bytes : eager_hazard_bytes; }
    // Of that log, the largest single buffer the pass allocated and freed, device-wide, the largest over the key's eager passes.
    uint64_t eager_largest_temporary = 0;
    // Replays of the trace since its capture: 0 means captured this step, and a step measured over the bound releases it.
    uint64_t replays = 0;
    // The step this key belongs to was measured over the trace byte bound: the key runs eagerly, without the allocation log, while
    // the record stands; null otherwise. One record per crossing, shared by the step's keys; a lifted record is dropped at the
    // key's next plan and kept as `tombstone_history`, whose keys the step's next record accumulates (`known`).
    std::shared_ptr<ggml_metalium_trace_step_tombstone> tombstone;
    std::shared_ptr<const ggml_metalium_trace_step_tombstone> tombstone_history;
    bool tombstoned() const { return tombstone != nullptr && !tombstone->lifted; }   ///< a standing tombstone
    ttnn::MeshTraceId tid = ttnn::MeshTraceId{0}; ///< Handle to the captured trace on the device.
    std::vector<metalium_trace_node_props> props;   ///< The content the trace was captured for; checked on every replay hit.
    // The K/V structure of that content, taken by the first pass found unchanged from it and read by every later one; dropped
    // with the content.
    std::optional<MetaliumKvGraphPlan> kv_plan;
    // The Metalium buffers the graph's nodes and sources live in, with their generation at capture. A compute buffer's reset keeps
    // this state (the addresses it baked are its own) and the hit accepts the moved generation; a reset of any other buffer
    // releases the state at once, and a generation that moved without either is a stale trace, given back and captured again.
    std::vector<std::pair<const ggml_backend_metalium_buffer_context*, uint64_t>> buffers;
    std::vector<int> bound_nodes;                   ///< Nodes bound to a device tensor after the capture pass and not release-scheduled.
    // Every device tensor a node of the graph was bound to after the capture pass, by node index: the outputs the trace writes on
    // every replay. The state owns them (the addresses stay allocated for the life of the trace) and a replay binds them again.
    std::vector<std::shared_ptr<ttnn::Tensor>> node_tensors;

    // Replay plan, built at capture. Each external input, per slot the graph reads it through, with the device tensor it held when
    // the trace baked its address; the state owns these anchors, so they are released with the trace.
    std::vector<metalium_trace_pinned_input> pin_plan;
    std::vector<metalium_trace_rebind> rebind_plan;
    // Outputs of this trace the activation-release schedule unbinds that the capture pass did not free: released by a later split,
    // or read by a node outside the graph. The trace writes their addresses on every replay, so they live as long as the trace.
    std::vector<std::shared_ptr<ttnn::Tensor>> held;
    // The graph outputs' readback rows the capture pass staged (metalium_stage_output_rows): every replay writes them.
    std::vector<std::shared_ptr<ttnn::Tensor>> readback_rows;
    uint32_t trace_bytes = 0;                   ///< DRAM the captured command buffer takes.
    // The key's last command buffer, device-wide, kept when its trace goes: the bound of the slot its next capture seats.
    uint64_t last_command_bytes = 0;
    // Per bank, the block a capture pass of the key ran out of under its command buffer slot, kept when its trace goes: the least
    // largest allocation its later seats keep free under the slot.
    uint64_t slot_refused_block = 0;
    // Where the command buffer landed in the slot, per bank; empty without one.
    ggml_metalium_dram_range command_range{0, 0};
    // The capture's DRAM high water mark, per bank.
    uint64_t dram_high_water_mark = 0;
    // The DRAM the capture pass allocated and freed (a composite op's temporaries, the results released after their last reader),
    // held by placeholder buffers so no later allocation lands where a replay writes. Released with the trace; the bytes count
    // toward the byte bound next to trace_bytes.
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> reserved;
    uint64_t reserved_bytes = 0;
    uint32_t unowned_outputs = 0;               ///< Buffers the capture allocated that are alive and owned by nothing here (reserve_after_capture).
    bool recapture = false;                     ///< The trace was given back stale; the capture that follows is a recapture.

    // The ARANGE rows of this graph by (start, stop, step), written from the host on an eager pass. A capture reuses them (tt-metal
    // refuses host writes under capture) and bakes their addresses, so the state owns them.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> arange_rows;
    // The SSM_CONV 0/1 selectors this graph reads, by (rows, columns, shift): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> ssm_conv_selectors;
    // The GDN chunk kernel's constant tiles this graph reads, by (kind, chunk size, 0): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> gdn_constants;
    // The RoPE coefficient tables this graph reads: the same contract.
    std::map<ggml_metalium_rope_table_key, std::shared_ptr<MetaliumRopeTables>> rope_tables;
    // The SSM_SCAN constant tiles this graph reads, by (kind, size, 0): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> ssm_scan_constants;
    // The row ids of this graph's view writes, by (count, 0, 0): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> view_write_ids;
    // The chunk labels of this graph's chunked TOP_K nodes, by (chunk rows, chunk columns, chunks): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> topk_chunk_labels;
    // The SSM_SCAN nodes the fused program took on a pass of this graph: they read no constant tile, so the capture gate asks none of them.
    std::unordered_set<const ggml_tensor *> ssm_scan_fused_nodes;
    // The nodes a fusion folded away on the key's last eager pass: they run no lowering and write no constant, so the capture gates ask none of them.
    std::unordered_set<const ggml_tensor *> inert_nodes;
    const char * wait_reported = nullptr;       ///< The readiness gate the last wait line named: one line per key and gate (metalium_trace_dispatch::begin).
    // The all-ones sparsity operands the MUL_MAT_ID nodes of this graph pass to sparse_matmul, by expert count: the same contract.
    std::map<int64_t, std::shared_ptr<ttnn::Tensor>> expert_sparsity;
    // The diagonal-sum selectors of its folded MUL_MAT_ID nodes, by (k, s, 0): the same contract.
    std::map<std::array<int64_t, 3>, std::shared_ptr<ttnn::Tensor>> mul_mat_id_fold_selectors;
    // The constants its multi-token MUL_MAT_ID nodes read: the same contract.
    std::map<std::array<int64_t, 4>, std::shared_ptr<ttnn::Tensor>> mul_mat_id_token_constants;
    // The calls of each multi-token MUL_MAT_ID node as the latest eager pass made them: a capture repeats them.
    std::map<metalium_mul_mat_id_call_key, ggml_metalium_mul_mat_id_call_plan> mul_mat_id_call_plans;
};

// Captured traces retained per backend, least recently used first out. With a host KV cache or CPU fallbacks inside the layers
// every Metalium split of a decode step is one graph, and all of them have to stay captured for a token to replay; a bound
// below that is a capture-evict cycle slower than eager. A retained trace holds its command buffer in DRAM, so the bound is
// on those bytes: GGML_METALIUM_TRACE_MAX_BYTES, default one 32nd of the device's DRAM plus half of what the live buffers
// leave. The most recently captured trace is always kept. The count bound is a sanity limit for the linear eviction scan.
static constexpr size_t MAX_CAPTURED_TRACES = 1024;

// The program cache of one mesh under its bound, with the last measurement of its binaries and the entry count it was taken at.
// Set up when the mesh opens; under g_metalium_device_lifetime_mutex.
struct metalium_program_cache_state {
    ggml_metalium_program_cache_bound bound;
    bool dynamic_trace_region = false;   // opened with trace_region_size 0: trace command buffers are top-down DRAM
    size_t entries = 0;
    uint64_t bytes = 0;
};

// The allocator's measured counterpart of the footprint model above: the DRAM the allocator has handed out is read when a graph's
// compute begins (what is resident: weights, caches, retained traces) and after every eager op that could have raised the record,
// and the largest excess over the resident bytes in any graph is the measured peak. Replays are not sampled.
struct metalium_dram_high_water : ggml_metalium_dram_high_water {
    uint64_t reported = 0;      // graph_start when last printed
};

// The Metalium splits of one scheduler compute, as graph_optimize sees them before any of them runs. The scheduler optimizes
// every split of a graph, then allocates the graph, then computes the splits in order, so at the compute's first pass every
// split's key can be taken (the tensors are placed by then) and every split knows the members of its step before its plan.
// A compute without a graph_optimize before it keeps the batch; a compute of a graph the batch does not hold has no members,
// so its step falls back to the live window. The activation-release schedule runs over the batch too: when one member needs
// it, every member runs under it, and so does every member of a step whose kept tensors do not fit the free DRAM; a member an
// eval callback computes in parts runs every part under it.
struct metalium_tp_split;

struct metalium_trace_compute_batch {
    struct split {
        ggml_cgraph view;     // the split as graph_optimize saw it: its nodes, the graph's hash set and use counts
        uint64_t key = 0;     // metalium_graph_key(&view), taken at the compute's first pass
        // GGML_METALIUM_TP: its plan and shadow, when the plan places a tensor; GGML_METALIUM_ROW_BUCKET: its row-bucket
        // shadow (an empty plan) and the binding of this graph to it
        std::shared_ptr<metalium_tp_split> tp;
        ggml_metalium_row_bucket_binding bucket;
        // GGML_METALIUM_ROW_BUCKET_WARMUP: the shadows the warm-up sweep runs this graph at before its own pass, and its
        // binding to each
        std::vector<std::pair<std::shared_ptr<metalium_tp_split>, ggml_metalium_row_bucket_binding>> sweep;
        // GGML_METALIUM_BUCKET_SEEN: the settle's input list of this graph while its bucket passes see it unchanged
        mutable metalium_graph_seen bucket_seen;
    };
    const void * hash_keys = nullptr;
    const void * last_nodes = nullptr;
    std::vector<split> splits;
    std::unordered_set<uint64_t> keys;   // the members of the step, once keyed
    bool keyed = false;
    bool release = false;                // a member needs the activation-release schedule
    ggml_metalium_graph_footprint_step footprint;   // what the members keep allocated to the step's end
    bool dram_checked = false;           // the step's first compute priced `footprint.kept` against the free DRAM
    bool leaves_adopted = false;         // the step's first split adopted every leaf its nodes show (metalium_adopt_step_leaves)
    bool computed = false;               // a compute ran since the last record: the next split starts a new step

    // graph_optimize: one more split of the compute, or the first of a new one (true); `needs_release` is the split's own reading
    // of the release policy.
    bool record(const ggml_cgraph * cgraph, bool needs_release) {
        const bool fresh = splits.empty() || computed || cgraph->visited_hash_set.keys != hash_keys ||
            (const void *)cgraph->nodes <= last_nodes;
        if(fresh) {
            computed = false;
            splits.clear();
            keys.clear();
            keyed = false;
            release = false;
            footprint.clear();
            dram_checked = false;
            leaves_adopted = false;
            hash_keys = cgraph->visited_hash_set.keys;
        }
        last_nodes = cgraph->nodes;
        splits.push_back({*cgraph, 0, nullptr, {}, {}});
        release = release || needs_release;
        return fresh;
    }

    split * member_of(const ggml_cgraph * cgraph) {
        return const_cast<split *>(static_cast<const metalium_trace_compute_batch *>(this)->member_of(cgraph));
    }

    // The split graph_optimize recorded in this batch that `cgraph` is, or nullptr.
    const split * member_of(const ggml_cgraph * cgraph) const {
        if(cgraph->visited_hash_set.keys != hash_keys) return nullptr;
        const auto it = std::find_if(splits.begin(), splits.end(), [cgraph](const split & s) {
            return s.view.nodes == cgraph->nodes && s.view.n_nodes == cgraph->n_nodes;
        });
        return it == splits.end() ? nullptr : &*it;
    }

    // `cgraph` is a member or a run of one member's nodes: under an eval callback the scheduler computes each split as the node
    // ranges between the nodes the callback reads.
    bool part_of(const ggml_cgraph * cgraph) const {
        return cgraph->visited_hash_set.keys == hash_keys &&
            std::any_of(splits.begin(), splits.end(), [cgraph](const split & s) {
                return cgraph->nodes >= s.view.nodes && cgraph->nodes + cgraph->n_nodes <= s.view.nodes + s.view.n_nodes;
            });
    }

    // A pass of `cgraph` with key `graph_key`: true when the batch holds it as a member (keying the batch at the compute's first pass).
    bool holds(const ggml_cgraph * cgraph, uint64_t graph_key) {
        const auto it = std::find_if(splits.begin(), splits.end(), [cgraph](const split & s) {
            return s.view.nodes == cgraph->nodes && s.view.n_nodes == cgraph->n_nodes;
        });
        if(it == splits.end()) return false;
        key_members();
        return keys.count(graph_key) != 0;
    }

    // GGML_METALIUM_TP: a member whose plan places a tensor computes its shadow, and the shadow's key is the one its trace state has.
    // A pass of a member's shadow joins the step under that key; the shadow keys of the other members are the ones their latest
    // passes had. Defined after metalium_tp_split.
    bool holds_shadow(const ggml_cgraph * pass, uint64_t pass_key);

    // the members' keys, once per batch (the shadow keys their latest passes had included)
    void key_members();
};

// One capture window as the capture line reports it: the slot (U per bank at p) with its fences and where the command buffer
// landed, and the window's premises, each 0 where the slot holds: the bytes per bank of buffers allocated before the window
// that it freed at or above p, the programs the program cache gained in it, and the calls into the backend from another thread.
struct metalium_trace_window {
    bool closed = false;            ///< this pass closed a capture window (close_recording)
    uint64_t live_mark = 0;         ///< the highest live mark the slot was seated against
    uint64_t slot_bytes = 0;        ///< U; 0 without a slot
    uint64_t slot_begin = 0;        ///< p
    size_t fences = 0;
    uint64_t command_bytes = 0;     ///< S, read by the hook
    uint64_t landed = 0;            ///< per bank; 0 when not read
    uint64_t freed_before = 0;
    size_t programs_at_begin = 0;
    size_t window_programs = 0;
    uint64_t foreign_at_begin = 0;
    uint64_t foreign = 0;
};

// A split's tensor-parallel plan (GGML_METALIUM_TP), its shadow graph and, when the plan places a tensor, the layout of the
// shadow's own tensors in the runtime's shadow buffer.
struct metalium_tp_split {
    ggml_metalium_tp_plan plan;
    ggml_metalium_tp_shadow shadow;
    ggml_metalium_tp_shadow_layout layout;
    ggml_metalium_tp_split_use use;
    ggml_backend_buffer_t arena = nullptr;   // the shadow buffer its own tensors are placed in, null when not placed
    bool views_ready = false;   // the shadow's views initialized (its first compute)
    // GGML_METALIUM_BUCKET_SEEN: the shadow graph's record for recognise (backend-owned: its nodes change only when placed again)
    metalium_graph_seen pass_seen;
    bool late_reduced = false;  // the plan reduces a partial sum away from its matmul: its collectives mark tp_late_reduce
    bool split_gates = false;    // the plan splits a delta-net step's gate chains (tp_split_gates)
    bool gate_vectors = false;   // the plan reads a delta-net mixer's gate vectors split at upload (tp_gate_vectors)
    bool bank_pad = false;       // the plan reads a dense FFN weight padded to whole bank shards (tp_bank_pad)
    // the results an eager pass releases after each reader, made at its first pass
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> releases;
    bool releases_ready = false;

    uint64_t pass_key = 0;      // the trace key of the shadow's latest pass, 0 before its first
    // GGML_METALIUM_ROW_BUCKET: the twins of the planned graph's inputs and nodes, in its order, and its structure with R a
    // symbol (compared before a graph shares the shadow)
    std::vector<ggml_tensor *> bucket_inputs;
    std::vector<ggml_tensor *> bucket_nodes;
    std::vector<uint64_t> bucket_props;
    // each node twin's uses in the planned graph (its original's use count): a 1-row shadow plans its L1 handoffs with them
    std::unordered_map<const ggml_tensor *, int32_t> bucket_uses;

    // A row-bucket shadow reads only its own twins and persistent leaves: a larger shadow buffer places it again.
    bool self_contained() const { return !bucket_nodes.empty(); }

    metalium_tp_split() = default;
    metalium_tp_split(const metalium_tp_split &) = delete;
    metalium_tp_split & operator=(const metalium_tp_split &) = delete;
    ~metalium_tp_split() { unplace(); }

    // The shadow's own tensors at the layout's offsets in `buffer`, their extras made there.
    void place(ggml_backend_buffer_t buffer) {
        const size_t alignment = ggml_backend_buffer_get_alignment(buffer);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
        base += (alignment - reinterpret_cast<uintptr_t>(base) % alignment) % alignment;
        for(size_t i = 0; i < shadow.owned.size(); i++) {
            GGML_ASSERT(ggml_backend_tensor_alloc(buffer, shadow.owned[i], base + layout.offsets[i]) == GGML_STATUS_SUCCESS);
        }
        arena = buffer;
    }

    // Out of the shadow buffer: its extras for the shadow's tensors go and the views are made again at the next compute.
    void unplace() {
        if(arena == nullptr) return;
        auto * bufctx = static_cast<ggml_backend_metalium_buffer_context *>(arena->context);
        for(const std::vector<ggml_tensor *> * tensors : {&shadow.owned, &shadow.views}) {
            for(ggml_tensor * t : *tensors) {
                const auto it = bufctx->metadata_to_free.find(t);
                if(it != bufctx->metadata_to_free.end()) {
                    if(it->second != nullptr && it->second->holds_device_storage_alone()) {
                        bufctx->metadata_replaced.push_back(std::move(it->second));
                    }
                    bufctx->metadata_to_free.erase(it);
                }
                t->buffer = nullptr;
                t->data = nullptr;
                t->extra = nullptr;
            }
        }
        arena = nullptr;
        views_ready = false;
    }
};

static constexpr size_t METALIUM_TP_SPLITS_MAX = 256;

struct MetaliumBackendRuntime {
    ttnn::MeshDevice* mesh = nullptr;
    // The serial its captures record on the anchors they mark, closed at its free.
    uint64_t anchor_serial = 0;
    // GGML_METALIUM_TP: the shadows' one buffer, outliving every split placed in it; its bytes; the largest sum of the live shadows'
    // layouts; the serial of plans and computes.
    ggml_backend_buffer_ptr tp_arena;
    size_t tp_arena_bytes = 0;
    size_t tp_layouts_peak = 0;
    uint64_t tp_serial = 0;
    // GGML_METALIUM_ROW_BUCKET_WARMUP: the sweep ran (or was refused) in this runtime
    bool bucket_warmup_done = false;
    // Each split's plan and shadow by the split's graph key, the least recently computed dropped past a bound (a step's members
    // keep theirs), and every one outside the step being planned when the shadow buffer grows (its graph may be freed); the last
    // plan summary and the last refusal printed.
    std::unordered_map<uint64_t, std::shared_ptr<metalium_tp_split>> tp_splits;
    // tp_select_partition's selection matrices on this runtime's mesh; given back with its traces
    metalium_tp_select_cache tp_select;
    // moe_compute's zeroed [k, T, H] rows by shape (ggml_metalium_moe_zero_rows); given back with its traces
    std::map<std::array<uint32_t, 3>, std::shared_ptr<ttnn::Tensor>> moe_zero_rows;
    // sink_fill's constant attention sinks by (shape, dtype, value bits) (ggml_metalium_fill_constant); given back with its traces
    std::map<std::array<uint32_t, 6>, std::shared_ptr<ttnn::Tensor>> fill_constants;
    ggml_metalium_rms_norm_wide_pending norm_wide_pending;   // bound for each graph (rms_norm_wide.cpp), cleared at its end
    bool room_lending_off = false;   // an eager pass ran out of DRAM beside a lent trace: no more lending (trace-room.hpp)
    std::string tp_reported;
    std::string tp_refused;
    MetaliumReleaseScheduler release_sched;
    std::unordered_map<uint64_t, metalium_trace_exec_state> trace_exec_states;   // by graph content hash
    ggml_metalium_trace_warmup_retention warmup;   // how many warm-up states to keep, learned from the graphs that come back
    // Every node of a captured trace, by the key of that trace (a moved input that a captured trace produces means a stale trace,
    // not a copy).
    std::unordered_map<const ggml_tensor*, uint64_t> traced_nodes;
    // The key each node array (ggml_cgraph::nodes) last keyed to: a pass of the same array is compared with that key's captured
    // content node for node instead of building and hashing its own.
    std::unordered_map<const void*, uint64_t> keys_by_nodes;
    // GGML_METALIUM_GRAPH_SAME (default off): each node array's graph as its last pass saw it (trace-node-props.hpp), so a graph
    // handed again unchanged skips recognise's node-for-node compare and the input settle's scan.
    std::unordered_map<const void*, metalium_graph_seen> graphs_seen;
    // GGML_METALIUM_GRAPH_DIGEST (default on): each node array's exact compact record from the last pass whose graph recognise
    // matched in full (trace-node-props.hpp metalium_graph_digest); a pass whose graph equals it skips the full compare and
    // the input settle's scan
    std::unordered_map<const void*, metalium_graph_digest> graph_digests;
    // full recognise matches in a row per node array (key, count): a record is made from the second on
    std::unordered_map<const void*, std::pair<uint64_t, uint32_t>> graph_digest_streaks;
    // records found different from their graph per node array: from the third, that array gets no more records
    std::unordered_map<const void*, uint32_t> graph_digest_misses;
    uint64_t pass_serial = 0;
    // Running totals printed under GGML_METALIUM_TRACE_STATS
    uint64_t eager_passes = 0;
    uint64_t captures = 0;
    uint64_t recaptures = 0;
    uint64_t replays = 0;
    uint64_t abandoned_captures = 0;
    uint64_t refused_captures = 0;      // passes a capture was planned for and refused: for room, on the bound, or tombstoned (plan_capture)
    uint64_t deferred_captures = 0;     // passes run eagerly once more before a capture, its merged ranges not admitted (defers_to_steady_pass)
    uint64_t evicted_traces = 0;        // retained traces evicted to make room for a capture (plan_capture)
    uint64_t tombstoned_keys = 0;       // distinct keys tombstoned by a step measured over the trace byte bound (tombstone_step)
    std::unordered_set<uint64_t> tombstoned_ever;   // the keys behind tombstoned_keys: a key tombstoned again is not counted again
    metalium_trace_compute_batch compute_batch;     // the Metalium splits of the scheduler compute in flight (graph_optimize)
    // Retained traces evicted for an allocation the DRAM allocator refused: in an eager pass or a host transfer (retried), and in a
    // capture pass before it would be abandoned (the capture is tried again).
    uint64_t eager_oom_evictions = 0;
    uint64_t capture_oom_evictions = 0;
    // Retained traces evicted because a capture's command buffer landed below a DRAM high water mark, theirs or the capture's own,
    // and by key, the runtime and key of the capture that evicted each: that key's own capture never evicts it back. Dropped with
    // the key's state.
    uint64_t overlap_evictions = 0;
    std::unordered_map<uint64_t, std::pair<const MetaliumBackendRuntime *, uint64_t>> overlap_evicted_by;
    // The command buffer slot: this runtime's retained traces evicted before a capture began for its slot, this runtime's passes run
    // eagerly for want of a slot, and its captures' slots that did not take the command buffer where the seat put it.
    uint64_t slot_evictions = 0;
    uint64_t slot_refusals = 0;
    uint64_t slot_misses = 0;
    uint64_t l1_pin_evictions = 0;   ///< Retained traces keeping results in L1 released before another key's eager or capture pass.
    uint64_t l1_recaptures = 0;   ///< Replays refused because a live L1 buffer lies below the one at the capture (trace-l1-guard.hpp).
    // GGML_METALIUM_TRACE_KEEP_ACROSS_PROMPTS: traces kept with their L1 results freed, traces given back because that is not
    // safe for them, and replays of a freed trace refused because something was live in L1.
    uint64_t l1_kept = 0;
    uint64_t l1_given_back = 0;
    uint64_t l1_busy = 0;
    metalium_trace_window last_window;   // the latest capture window this runtime closed (the slot's test hook)
    uint64_t input_copies = 0;
    uint64_t producer_copies = 0;
    // The state of the graph in flight; null for a pass the trace machinery does not see (tracing off, or a stateful graph it excludes).
    metalium_trace_exec_state * trace_state = nullptr;
    // GGML_METALIUM_TRACE_STATS: the last key seen for the first time per node count, with its content.
    std::unordered_map<size_t, std::pair<uint64_t, std::vector<metalium_trace_node_props>>> stats_new_keys;
    // The SSM_CONV selectors alive in some graph's trace state, by (rows, columns, shift), so the graphs of one prefill share one
    // device copy; the states own them, this map only finds them.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> ssm_conv_selectors;
    // The GDN constant tiles alive in some graph's trace state, by (kind, chunk size, 0), the same way.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> gdn_constants;
    // The RoPE coefficient tables written so far, by their key, the most recent few kept here, so a pass without a trace state
    // reuses them too. A trace state also owns the tables its graph reads, so eviction here never frees a baked address.
    std::map<ggml_metalium_rope_table_key, std::shared_ptr<MetaliumRopeTables>> rope_tables;
    std::deque<ggml_metalium_rope_table_key> rope_tables_order;
    // The block-diagonal forms of the attention rotations, by the rotation's values and the row width they rotate, and the
    // values' hash of each rotation leaf (by leaf and its buffer): every layer's leaf of one size shares one form.
    std::map<std::pair<uint64_t, uint32_t>, std::shared_ptr<ttnn::Tensor>> rotation_blocks;
    std::map<std::pair<const ggml_tensor *, const void *>, uint64_t> rotation_hashes;
    // The window's cos / sin tables of a graph pass's head-major q RoPEs, by positions tensor and coefficient key: built once a pass,
    // dropped when the next pass starts or with the runtime.
    std::map<std::pair<const ggml_tensor *, ggml_metalium_rope_table_key>, ttnn::Tensor> rope_heads_tables;
    // The one-token cos / sin tables (the token's values in every row) of a graph pass's rope_decode_norm programs, the same way.
    std::map<std::pair<const ggml_tensor *, ggml_metalium_rope_table_key>, ttnn::Tensor> rope_rows_tables;
    // The SSM_SCAN constant tiles alive in some graph's trace state, by (kind, size, 0), the same way.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> ssm_scan_constants;
    // The view write ids alive in some graph's trace state, by (count, 0, 0), the same way.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> view_write_ids;
    // The chunked TOP_K labels alive in some graph's trace state, by (chunk rows, chunk columns, chunks), the same way.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> topk_chunk_labels;
    // The MUL_MAT_ID sparsity operands alive in some expert-stack leaf or graph's trace state, by expert count, the same way.
    std::map<int64_t, std::weak_ptr<ttnn::Tensor>> expert_sparsity;
    // The folded MUL_MAT_ID selectors alive in some graph's trace state, by (k, s, 0), the same way.
    std::map<std::array<int64_t, 3>, std::weak_ptr<ttnn::Tensor>> mul_mat_id_fold_selectors;
    // The multi-token MUL_MAT_ID constants alive in some expert-stack leaf, by kind and geometry, so the layers of a model share one copy.
    std::map<std::array<int64_t, 4>, std::weak_ptr<ttnn::Tensor>> mul_mat_id_token_constants;
};

// Moves whenever a buffer of this backend is made, reset or freed, or a tensor is initialised in one (metalium_graph_seen).
extern std::atomic<uint64_t> g_metalium_tensor_epoch;
inline void metalium_tensor_epoch_move() { g_metalium_tensor_epoch.fetch_add(1, std::memory_order_relaxed); }
inline uint64_t metalium_tensor_epoch() { return g_metalium_tensor_epoch.load(std::memory_order_relaxed); }
// GGML_METALIUM_GRAPH_SAME=1 turns the graph-seen shortcuts on; off by default. The epoch does not see a graph edited in place
// with no allocation (a node's op params or sources changed between two computes of the same graph, which the backend's trace
// contract allows), so only a caller that never does that may turn them on.
inline bool metalium_graph_same_enabled() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_SAME", false);
    return on;
}
// The record of `graph`'s node array when the shortcuts are on, null otherwise; `same` says whether it still describes the graph.
// Passes that took the shortcut, and graphs found changed in place by recognise's periodic full compare (any turns it off).
extern std::atomic<uint64_t> g_metalium_graph_same_hits;
extern std::atomic<uint64_t> g_metalium_graph_same_missed;
inline metalium_graph_seen * metalium_graph_seen_of(MetaliumBackendRuntime * runtime, const ggml_cgraph * graph, bool & same) {
    same = false;
    if(!metalium_graph_same_enabled() || g_metalium_graph_same_missed.load(std::memory_order_relaxed) != 0) return nullptr;
    metalium_graph_seen & seen = runtime->graphs_seen[graph->nodes];
    same = metalium_graph_seen_same(seen, graph, metalium_tensor_epoch());
    return &seen;
}

// What one eviction round did, for the lines and the counters.
struct metalium_oom_eviction {
    size_t traces = 0;
    uint64_t bytes = 0;            // command buffers and reservations of the evicted traces
    bool fits = false;             // the request fits the largest free block after them
    uint64_t reserve = 0;          // per bank: what the retried pass allocates again before it asks (a capture pass, undone)
    uint64_t largest_before = 0;   // per bank
    uint64_t largest_after = 0;
    uint64_t free_after = 0;       // per bank, after the evictions
    size_t retained_after = 0;     // captured traces left on the mesh
    std::string keys;              // the first evicted keys
};

// Evict retained traces on `mesh` until `request` fits the largest free block of the bank manager it was refused by with
// `reserve` bytes per bank to spare, or nothing is left to evict. The statistics are re-read after each eviction: the
// allocator is the ground truth. `again`: the request was refused after a round the statistics said it fit, so this round
// gives at least one trace back. Victims: of `own` (the caller's runtime) the stale traces first, not replayed since the graph
// in flight's previous pass `previous_pass`, then the live ones as the last resort the plan never takes, each least recently
// used first, equal passes by key; the other runtimes on the mesh after it, in registration order (pass serials are per
// runtime and never compared across two). `exclude`: the state of the graph in flight, never a victim. Finishes the queue
// before the first eviction. `fits` reports the request alone; each victim's runtime counts it under the asker's counter. An
// evicted key is not refused: it warms up and captures again. The capture plan (`asker` plan) takes only the stale traces of
// `own` and reads the free DRAM as the plan does. `room`, when given, says whether the largest free block per bank makes the
// room, in place of the request against that block (an eager prefill attention node making room for its windows).
enum class metalium_eviction_asker {
    eager,     ///< an eager node or a transfer the allocator refused, or a prefill attention node's windows: eager_oom_evictions
    capture,   ///< a capture pass the allocator refused, undone: capture_oom_evictions
    plan,      ///< the capture plan, for its largest block: evicted_traces
};

void metalium_trace_graph_props(const ggml_cgraph* g, std::vector<metalium_trace_node_props>& props);
uint64_t metalium_trace_props_hash(const std::vector<metalium_trace_node_props>& props);
metalium_mul_mat_id_call_key metalium_mul_mat_id_call_key_of(const ggml_tensor * node);
std::string metalium_decode_lowerings_text(const std::vector<ggml_metalium_decode_lowering> & lowerings);
extern const std::optional<uint64_t> g_metalium_program_cache_max_bytes;
extern std::unordered_map<const ttnn::MeshDevice *, metalium_program_cache_state> g_metalium_program_caches;
extern size_t g_metalium_trace_capture_budget;
extern size_t g_metalium_trace_plan_free_dram;
extern size_t g_metalium_trace_plan_largest_free_block;
extern size_t g_metalium_trace_last_plan_bytes;
extern size_t g_metalium_trace_last_plan_largest;
extern size_t g_metalium_trace_last_plan_programs;
extern size_t g_metalium_trace_last_plan_kept_free;
extern size_t g_metalium_trace_last_step_total;
extern size_t g_metalium_trace_last_step_command;
extern size_t g_metalium_trace_last_step_reserved;
extern size_t g_metalium_trace_eager_held_largest;
std::pair<uint64_t, uint64_t> metalium_attention_window_spans(const ggml_tensor * node, tt::ARCH arch, uint64_t banks);
bool metalium_attention_windows_fit(ttnn::MeshDevice * mesh, uint64_t kb, uint64_t vb, uint64_t largest);
uint64_t metalium_graph_footprint_tensor_bytes(const ggml_tensor * tensor, uint64_t banks, tt::tt_metal::DataType type);
int32_t metalium_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * tensor);
void metalium_graph_footprint_account(ggml_backend_metalium_context & ctx, ggml_cgraph * cgraph,
                                      ggml_metalium_graph_footprint_step & batch_step);
uint64_t metalium_dram_allocated_now(ttnn::IDevice & device);
void metalium_dram_high_water_begin(ggml_backend_metalium_context & ctx);
metalium_dram_high_water metalium_dram_high_water_sample(ggml_backend_metalium_context & ctx);
std::pair<uint64_t, uint64_t> metalium_dram_graph_figures(const ttnn::IDevice * device);
void metalium_graph_footprint_close(ggml_backend_metalium_context & ctx);
uint64_t metalium_graph_footprint_step_room(const ttnn::IDevice * device);
uint64_t metalium_graph_footprint_peak(const ttnn::IDevice * device, bool released = false);
size_t metalium_trace_retention_bound(ttnn::MeshDevice & mesh);
const ggml_tensor * metalium_step_unrolled_write(const ggml_cgraph * cgraph, const metalium_trace_compute_batch & batch);
size_t metalium_tp_drop_idle_shadow_results(MetaliumBackendRuntime * runtime);
extern std::unordered_set<MetaliumBackendRuntime*> g_metalium_runtimes;
extern uint64_t g_metalium_captured_command_bytes;
extern uint64_t g_metalium_captured_command_nodes;
extern uint64_t g_metalium_captured_command_programs;
extern std::map<std::tuple<const ttnn::MeshDevice *, uint64_t, uint64_t>, uint64_t> g_metalium_command_families;
extern uint64_t g_metalium_captured_command_per_program;
ggml_metalium_rope_table_key metalium_rope_table_key(const ggml_tensor * node);
void metalium_backend_runtime_free(MetaliumBackendRuntime * runtime);
std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator metalium_trace_erase_state(
        MetaliumBackendRuntime * runtime, std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator it,
        int line = __builtin_LINE());
std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator metalium_trace_evict(ttnn::MeshDevice * mesh,
        MetaliumBackendRuntime * runtime, std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator victim,
        int line = __builtin_LINE());
metalium_oom_eviction metalium_trace_evict_for_request(ttnn::MeshDevice * mesh, const ggml_metalium_dram_request & request,
                                                       const metalium_trace_exec_state * exclude, MetaliumBackendRuntime * own,
                                                       uint64_t previous_pass, metalium_eviction_asker asker, uint64_t reserve, bool again,
                                                       const std::function<bool(uint64_t)> & room = {});
bool metalium_oom_round_report(const std::string & head, const metalium_oom_eviction & evicted, size_t round,
                               const char * again, const char * otherwise,
                               const char * levers = nullptr);
void metalium_trace_release_all_locked(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime);
// Releases a runtime's captured traces and tp_select matrices under the lifetime lock. Defined where the state struct is
// complete.
void metalium_trace_release_all(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime);
void metalium_release_replaced_extras();
size_t metalium_replaced_extras_kept();
void metalium_program_cache_bound_pass(ttnn::MeshDevice * mesh);
extern bool g_metalium_test_trace_unpredicted;
uint64_t ggml_metalium_dram_allocated(ttnn::MeshDevice* mesh);
void ggml_metalium_trace_mem_report(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime, const char* tag,
        uint64_t key, uint64_t planned, uint64_t largest, int64_t measured, uint32_t command,
        uint64_t reserve_planned, uint64_t reserve_measured, uint64_t command_planned);

// Release the states whose graphs read `bufctx` and that `release(state)` selects: a captured one is Finished first (a replay of
// the trace may still be queued) and evicted, a warm-up one erased with what it holds. Under the lifetime lock (the caller's);
// after the device closed the states stay as they are, no device call.
template <typename Release>
static void metalium_trace_release_states_reading(const ggml_backend_metalium_buffer_context * bufctx, Release release,
        size_t * kept = nullptr, size_t * released = nullptr) {
    if(metalium_device_closed_locked("a buffer's trace release")) return;
    for(MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
        for(auto it = runtime->trace_exec_states.begin(); it != runtime->trace_exec_states.end(); ) {
            const bool reads_buffer = std::any_of(it->second.buffers.begin(), it->second.buffers.end(),
                [&](const auto& b) { return b.first == bufctx; });
            if(!reads_buffer) { ++it; continue; }
            if(!release(it->second)) {
                if(kept != nullptr) ++*kept;
                ++it;
                continue;
            }
            if(released != nullptr) ++*released;
            if(it->second.captured) {
                tt::tt_metal::distributed::Finish(runtime->mesh->mesh_command_queue());
                it = metalium_trace_evict(runtime->mesh, runtime, it);
            } else {
                it = metalium_trace_erase_state(runtime, it);
            }
        }
    }
}

// mul-mat-id.cpp
std::optional<std::array<int64_t, 3>> metalium_mul_mat_id_fold_key(const ttnn::IDevice * device, const ggml_tensor * node);
ttnn::Tensor metalium_kept_weight_tiles(const ggml_tensor * t, int64_t kind, ttnn::MeshDevice & mesh,
                                        const std::function<ttnn::Tensor()> & make);
ttnn::Tensor metalium_gguf_pad_k(const ttnn::Tensor & x, const ttggml::gguf_linear_weight & w);
void metalium_mul_mat_id_zero_skipped(struct ggml_tensor * dst);
void ggml_backend_metalium_mul_mat_id(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst);

// graph-reorder.cpp
bool metalium_release_can_release_structural(const ggml_tensor * t);
void ggml_backend_metalium_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
