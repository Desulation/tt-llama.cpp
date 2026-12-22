// SPDX-License-Identifier: MIT

#include "fmt/base.h"
#include "fmt/format.h"
#include "fmt/ranges.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-impl.h"
#ifndef GGML_BACKEND_DL
#include "ggml-cpu.h"
#endif
#include "ggml-cpp.h"
#include "ggml-metalium.h"

#include "ggml-metalium-internal.hpp"
#include "metalium-log.hpp"
#include "swiglu-f32-propagation.hpp"
#include "row-block-view.hpp"
#include "kv-cache.hpp"
#include "kv-cache-plan.hpp"
#include "kv-cache-ordering.hpp"
#include "compiler.hpp"
#include "moe-router.hpp"
#include "readback-copy.hpp"
#include "sdpa_decode.hpp"
#include "attention_softcap.hpp"
#include "ccl.hpp"
#include "tp_select.hpp"
#include "ttnn/operations/ccl/mesh_partition/mesh_partition.hpp"
#include "placement-plan.hpp"
#include "trace-reserve.hpp"
#include "trace-room.hpp"
#include "exit-close.hpp"
#include "process-exit-guard.hpp"
#include "signal-defer.hpp"
#include "runtime-probe.hpp"
#include "node-ids.hpp"
#include "bank_stream_matmul.hpp"
#include "matmul-plan.hpp"
#include "store-k-block.hpp"
#include "prefill-glu-bf16-shape.hpp"
#include "trace_anchor_release.hpp"

#include "hostdevcommon/common_values.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "tt-metalium/bfloat16.hpp"
#include "tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp"
#include "tt-metalium/experimental/fabric/fabric.hpp"
#include "tt-metalium/graph_tracking.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/host_buffer.hpp"
#include "tt-metalium/memory_pin.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/binary/binary_composite.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/moreh/moreh_group_norm/moreh_group_norm.hpp"
#include "ttnn/operations/trace.hpp"
#include "ttnn/tensor/layout/layout.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/storage.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "tt-umd/types/arch.hpp"
#include "tt-umd/types/cluster_descriptor_types.hpp"
#include <tt-logger/tt-logger.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <dlfcn.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <algorithm>
#include <cmath>
#include <array>
#include <atomic>
#include <bit>
#include <ttnn/cpp/ttnn/operations/full/full.hpp>
#include <cstddef>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <chrono>
#include <deque>
#include <any>
#include <map>
#include <span>
#include <sstream>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <tuple>
#include <string_view>
#include <type_traits>
#include <ttnn/core.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/moreh/moreh_matmul/moreh_matmul.hpp>
#include <ttnn/operations/kv_cache/kv_cache.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/transformer/nlp_kv_cache_load_slice/nlp_kv_cache_load_slice.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/unary/unary_composite.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/repeat_interleave/repeat_interleave.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/transformer/chunk_gated_delta_rule/chunk_gated_delta_rule.hpp>
#include <ttnn/operations/data_movement/clone/clone.hpp>
#include <ttnn/operations/data_movement/narrow/narrow.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <tt-metalium/experimental/kernel_cache.hpp>
#include <tt-metalium/experimental/profiler.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/memory_reporter.hpp>
#include <tt-metalium/experimental/byte_based_tensor_transfers.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/bfloat4.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/data_movement/fill_pad/fill_pad.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp>
#include <ttnn/cpp/ttnn/operations/data_movement/gather/tosa/gather_tosa.hpp>
#include <ttnn/cpp/ttnn/operations/data_movement/gather/gather.hpp>
#include <ttnn/cpp/ttnn/operations/data_movement/sort/sort.hpp>
#include <ttnn/cpp/ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp>
#include <ttnn/cpp/ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/cpp/ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/reduction/topk/topk.hpp>
#include <ttnn/cpp/ttnn/operations/reduction/topk/device/topk_constants.hpp>
#include <ttnn/cpp/ttnn/operations/data_movement/scatter/scatter.hpp>
#include <ttnn/operations/data_movement/expand/expand.hpp>
#include <ttnn/operations/data_movement/unsqueeze/unsqueeze.hpp>
#include <ttnn/cpp/ttnn/operations/full/full.hpp>

#ifdef GGML_METALIUM_HAVE_TTPRM
#include "ttprm.hpp"
#endif


#include <memory>
#include <vector>

#include "rope.hpp"
#include "wkv7.hpp"
#include "ssm_scan_fused.hpp"
#include "gdn_step_fused.hpp"
#include "slice_write_folded.hpp"
#include "tile_pages_copy.hpp"
#include "ssm_conv_tiles.hpp"
#include "gdn_prefill_io.hpp"
#include "gdn_prefill_glue.hpp"
#include "gdn_prefill_fused.hpp"
#include "gdn_gated_norm.hpp"
#include "tile_rows_gather.hpp"
#include "head_rows.hpp"
#include "gguf-pack.hpp"
#include "gguf_linear.hpp"
#include "tile_rows_scatter.hpp"
#include "expert_groups.hpp"
#include "moe-groups-tall.hpp"
#include "add-id-fold.hpp"
#include "moe-decode-bias.hpp"
#include "moe_compute.hpp"

void metalium_trace_graph_props(const ggml_cgraph* g, std::vector<metalium_trace_node_props>& props) {
    props.resize(g->n_nodes);
    for(int i = 0; i < g->n_nodes; i++) {
        const size_t size = metalium_trace_node_props_of(g, i, props[i]);
        std::memset(reinterpret_cast<char*>(&props[i]) + size, 0, sizeof(props[i]) - size);
    }
}

uint64_t metalium_trace_props_hash(const std::vector<metalium_trace_node_props>& props) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v){ h ^= v; h *= 1099511628211ull; };
    mix(props.size());
    for(const metalium_trace_node_props& p : props) {
        uint64_t words[sizeof(p) / sizeof(uint64_t)];
        std::memcpy(words, &p, sizeof(p));
        for(uint64_t w : words) mix(w);
    }
    return h;
}

// Identity of a cgraph: a hash over every node (tensor, op, type, shape, strides, params, flags, slot), its sources and its
// readers as the graph was built. A graph rebuilt unchanged keys the same; the same content on other tensors or with one
// more reader outside the split keys differently.
uint64_t metalium_graph_key(const ggml_cgraph* g) {
    std::vector<metalium_trace_node_props> props;
    metalium_trace_graph_props(g, props);
    return metalium_trace_props_hash(props);
}

// Why a pass of this graph runs eagerly outside the trace machinery, leaving the graph's trace state untouched; null when the
// dispatcher may key, capture and replay it. Read after metalium_kv_prepare_graph. The per-token writer's multi-token form takes
// this pass's positions as host runtime arguments, which a replay cannot change; the fused pair writer reads its index pages
// from device tensors set_tensor rewrites in place, so a graph whose multi-token writers all paired is capturable. An
// explicit-mask or host decode attention pass follows this pass's mask values; a pass on the causal kernel's sliding window or
// on the static call replays only on the lowerings its capture ran. A graph none of whose nodes computes has nothing to
// capture. No model allowlist and no op excluded for its size: a predicate over the graph's host state.
const char * metalium_trace_exclusion_reason(const ggml_cgraph * cgraph, const MetaliumKvGraphPlan & plan, bool unchanged) {
    if(!unchanged && std::none_of(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, ggml_metalium_node_computes)) {
        return "no node of it computes";
    }
    return metalium_kv_trace_exclusion_reason(cgraph, plan);
}

metalium_mul_mat_id_call_key metalium_mul_mat_id_call_key_of(const ggml_tensor * node)
{
    return {node->src[0], node->src[2]->ne[1], node->src[2]->ne[0], node->src[1]->ne[1] == 1};
}

// The decode attention lowerings of a pass as the [trace lowering] lines print them: `causal/W` or `static/W` per node.
std::string metalium_decode_lowerings_text(const std::vector<ggml_metalium_decode_lowering> & lowerings) {
    std::string text;
    for(const ggml_metalium_decode_lowering & lowering : lowerings) {
        text += fmt::format("{}{}/{}", text.empty() ? "" : ",",
            lowering.rows == ggml_metalium_rows_pass::paged ? "rows_paged"
                : lowering.rows == ggml_metalium_rows_pass::run ? "rows_run"
                : lowering.pass == ggml_metalium_decode_pass::explicit_static ? "static"
                : lowering.pass == ggml_metalium_decode_pass::device_mask ? "device_mask" : "causal",
            lowering.rows == ggml_metalium_rows_pass::none || lowering.rows == ggml_metalium_rows_pass::dense
                ? lowering.window : lowering.rows_param);
    }
    return text;
}

// Warm-up states (seen, not captured yet) are bounded by the budget the runtime learns from the graphs that come back after a retirement.

// 0: derived from the device's DRAM at first use.
static size_t g_metalium_trace_max_bytes = static_cast<size_t>(ggml_metalium_env_int("GGML_METALIUM_TRACE_MAX_BYTES", 0, 0, INT64_MAX));

// GGML_METALIUM_PROGRAM_CACHE_MAX_BYTES: unset, the default share of the device's DRAM; 0, no bound.
const std::optional<uint64_t> g_metalium_program_cache_max_bytes = []() -> std::optional<uint64_t> {
    const int64_t bytes = ggml_metalium_env_int("GGML_METALIUM_PROGRAM_CACHE_MAX_BYTES", -1, 0, INT64_MAX);
    return bytes < 0 ? std::nullopt : std::optional<uint64_t>(static_cast<uint64_t>(bytes));
}();

std::unordered_map<const ttnn::MeshDevice *, metalium_program_cache_state> g_metalium_program_caches;

// Test hooks (declared again by the tests, not in ggml-metalium.h): the trace byte bound, a tensor's device address and, with
// the trace footprint further down, what the trace machinery retains.
extern "C" void ggml_backend_metalium_set_trace_max_bytes(size_t bytes);
extern "C" void ggml_backend_metalium_set_trace_max_bytes(size_t bytes) {
    g_metalium_trace_max_bytes = bytes;
}

// Test hook: the device address of the buffer a tensor's storage holds, 0 when none. A recurrent store's or a KV cache's
// address must not change across passes: a captured trace bakes it.
extern "C" uint64_t ggml_backend_metalium_tensor_device_address(const ggml_tensor * tensor);
extern "C" uint64_t ggml_backend_metalium_tensor_device_address(const ggml_tensor * tensor) {
    if(tensor == nullptr) return 0;
    if(const ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(tensor)) {
        return (uint64_t)folded->row_folded->buffer()->address();
    }
    if(const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(tensor); state != nullptr) {
        const std::shared_ptr<ttnn::Tensor> & held = state->cache != nullptr ? state->cache : state->records;
        return held != nullptr ? (uint64_t)held->buffer()->address() : 0;
    }
    const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
    if(meta == nullptr || meta->tensor == nullptr || meta->tensor->storage_type() != ttnn::StorageType::DEVICE) return 0;
    return (uint64_t)meta->tensor->buffer()->address();
}

// Test hook: what the device holds a persistent leaf as (0 plain memory, 1 a KV cache, 2 a recurrent store's row fold), and
// whether its plain copy or its fold is FLOAT32.
extern "C" void ggml_backend_metalium_leaf_storage(const ggml_tensor * leaf, int * kind, bool * float32);
extern "C" void ggml_backend_metalium_leaf_storage(const ggml_tensor * leaf, int * kind, bool * float32) {
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(leaf->extra);
    const std::shared_ptr<ttnn::Tensor> & copy = meta != nullptr && meta->row_folded != nullptr ? meta->row_folded
        : meta != nullptr ? meta->tensor : nullptr;
    *kind = static_cast<int>(metalium_leaf_kind(leaf));
    *float32 = copy != nullptr && copy->dtype() == tt::tt_metal::DataType::FLOAT32;
}

// Test hook: the width in tiles of each DRAM bank's shard of a weight leaf's DRAM-sharded store (one chip's), 0 when the leaf
// has no such store.
extern "C" uint32_t ggml_backend_metalium_tensor_dram_shard_tiles(const ggml_tensor * tensor);
extern "C" uint32_t ggml_backend_metalium_tensor_dram_shard_tiles(const ggml_tensor * tensor) {
    const auto * meta = tensor != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(tensor->extra) : nullptr;
    if(meta == nullptr || meta->dram_sharded == nullptr) return 0;
    return meta->dram_sharded->shard_spec()->shape[1] / tt::constants::TILE_WIDTH;
}

// Test hook: the device bytes the results of one capture pass may take before the pass is treated as the allocator's refusal.
// 0: no budget. Models a full device, where tt-metal's allocator throws from the op that asks.
size_t g_metalium_trace_capture_budget = 0;
extern "C" void ggml_backend_metalium_set_trace_capture_budget(size_t bytes);
extern "C" void ggml_backend_metalium_set_trace_capture_budget(size_t bytes) {
    g_metalium_trace_capture_budget = bytes;
}

// Test hooks for the capture plan. The free DRAM the plan sees as two figures, the total free bytes (plus what the plan's own
// evictions free) and the largest free block; a total of 0: the allocator's statistics. Models a full or fragmented device.
// And the last plan's footprint: (0, 0) for a plan the trace byte bound refused before the room was judged.
size_t g_metalium_trace_plan_free_dram = 0;
size_t g_metalium_trace_plan_largest_free_block = 0;
size_t g_metalium_trace_last_plan_bytes = 0;
size_t g_metalium_trace_last_plan_largest = 0;
void ggml_metalium_last_pass_footprint(size_t * planned_bytes, size_t * largest_bytes) {
    *planned_bytes = g_metalium_trace_last_plan_bytes;
    *largest_bytes = g_metalium_trace_last_plan_largest;
}
extern "C" void ggml_backend_metalium_set_trace_plan_free_dram(size_t total_bytes, size_t largest_block_bytes);
extern "C" void ggml_backend_metalium_set_trace_plan_free_dram(size_t total_bytes, size_t largest_block_bytes) {
    g_metalium_trace_plan_free_dram = total_bytes;
    g_metalium_trace_plan_largest_free_block = largest_block_bytes;
}
extern "C" void ggml_backend_metalium_trace_last_plan(size_t * planned_bytes, size_t * largest_alloc);
extern "C" void ggml_backend_metalium_trace_last_plan(size_t * planned_bytes, size_t * largest_alloc) {
    if(planned_bytes != nullptr) *planned_bytes = g_metalium_trace_last_plan_bytes;
    if(largest_alloc != nullptr) *largest_alloc = g_metalium_trace_last_plan_largest;
}
// And the programs the last plan's own command term was charged over: its key's latest eager pass's count, 0 where none was
// counted (the term is then per node).
size_t g_metalium_trace_last_plan_programs = 0;
extern "C" void ggml_backend_metalium_trace_last_plan_programs(size_t * programs);
extern "C" void ggml_backend_metalium_trace_last_plan_programs(size_t * programs) {
    if(programs != nullptr) *programs = g_metalium_trace_last_plan_programs;
}
// And the room the last plan kept free beside its footprint: 0 for a plan refused before the room was judged.
size_t g_metalium_trace_last_plan_kept_free = 0;
extern "C" void ggml_backend_metalium_trace_last_plan_kept_free(size_t * kept_free);
extern "C" void ggml_backend_metalium_trace_last_plan_kept_free(size_t * kept_free) {
    if(kept_free != nullptr) *kept_free = g_metalium_trace_last_plan_kept_free;
}
// And the last plan's step under the trace byte bound: its total, its command buffers and its reservations.
size_t g_metalium_trace_last_step_total = 0;
size_t g_metalium_trace_last_step_command = 0;
size_t g_metalium_trace_last_step_reserved = 0;
extern "C" void ggml_backend_metalium_trace_last_step(size_t * total_bytes, size_t * command_bytes, size_t * reserved_bytes);
extern "C" void ggml_backend_metalium_trace_last_step(size_t * total_bytes, size_t * command_bytes, size_t * reserved_bytes) {
    if(total_bytes != nullptr) *total_bytes = g_metalium_trace_last_step_total;
    if(command_bytes != nullptr) *command_bytes = g_metalium_trace_last_step_command;
    if(reserved_bytes != nullptr) *reserved_bytes = g_metalium_trace_last_step_reserved;
}
// And the largest held count an eager pass with the log on made at its releases since the hook last read it; the read starts
// the next span at 0.
size_t g_metalium_trace_eager_held_largest = 0;
extern "C" size_t ggml_backend_metalium_trace_eager_held_take(void);
extern "C" size_t ggml_backend_metalium_trace_eager_held_take(void) {
    return std::exchange(g_metalium_trace_eager_held_largest, 0);
}


// The K and V windows a prefill attention node realizes from the cache, as the pages per bank of each: both are allocated while
// the node runs, so they need that much in free blocks together. {0, 0} for any other node, a decode node and an operand
// that is no view, V 0 when it is read from the K root (MLA).
std::pair<uint64_t, uint64_t> metalium_attention_window_spans(const ggml_tensor * node, tt::ARCH arch, uint64_t banks) {
    if(node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return {0, 0};
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    if(q == nullptr || k == nullptr || q->ne[1] == 1) return {0, 0};
    const auto window = [&](const ggml_tensor * t) -> uint64_t {
        return t != nullptr && ggml_metalium_graph_footprint_is_view(t) ? metalium_reorder_bank_span_bytes(t, arch, banks) : 0;
    };
    const bool v_in_k = v != nullptr && ggml_metalium_graph_footprint_is_view(v) && ggml_metalium_graph_footprint_is_view(k) &&
        ggml_metalium_read_storage(v) == ggml_metalium_read_storage(k) && v->ne[0] < k->ne[0];
    return {window(k), v_in_k ? 0 : window(v)};
}

// The two largest free DRAM blocks per bank, from the allocator's block table. Read only where one block does not hold both
// windows of a prefill attention node.
static std::pair<uint64_t, uint64_t> metalium_two_largest_free_dram_blocks(ttnn::MeshDevice * mesh) {
    uint64_t first = 0;
    uint64_t second = 0;
    const tt::tt_metal::detail::MemoryView view = tt::tt_metal::detail::GetMemoryView(mesh, tt::tt_metal::BufferType::DRAM);
    for(const auto & block : view.block_table) {
        const auto allocated = block.find("allocated");
        const auto size = block.find("size");
        if(allocated == block.end() || size == block.end() || allocated->second != "no") continue;
        const uint64_t bytes = std::stoull(size->second);
        if(bytes > first) {
            second = first;
            first = bytes;
        } else if(bytes > second) {
            second = bytes;
        }
    }
    return {first, second};
}

// Whether the free DRAM holds a prefill attention node's K and V windows (pages per bank, `kb` and `vb`) as the node allocates
// them, K first: one block of both, or two blocks that each hold the larger window. Reads the block table only when the
// largest block alone does not do.
bool metalium_attention_windows_fit(ttnn::MeshDevice * mesh, uint64_t kb, uint64_t vb, uint64_t largest) {
    const uint64_t larger = std::max(kb, vb);
    if(largest >= kb + vb) return true;
    if(largest < larger || std::min(kb, vb) == 0) return false;
    return metalium_two_largest_free_dram_blocks(mesh).second >= larger;
}

// The trace bound as the retention reads it: the override, else one 32nd of one device's DRAM.
size_t metalium_trace_bytes_bound(ttnn::IDevice & device) {
    if(g_metalium_trace_max_bytes != 0) return g_metalium_trace_max_bytes;
    const tt::tt_metal::Statistics stats = device.allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    return (size_t)stats.total_allocatable_size_bytes * device.num_dram_channels() / 32;
}

// The largest graph footprint planned per device: every split the scheduler hands graph_optimize extends the release walk of the
// step it belongs to, and the largest step is the device's planned peak, which the capture plan and the release decision read;
// 0 before any graph. The walk prices a tensor at the dtype its allocation will give it: the ggml type's device mapping (an F32
// result as BF16), FLOAT32 where the allocation marks it.
static std::mutex g_metalium_graph_footprint_mutex;
static std::unordered_map<const ttnn::IDevice *, ggml_metalium_graph_footprint_tracker> g_metalium_graph_footprint;

// a type without a device format (an I64 index the scheduler copies in) counts as its ggml bytes
uint64_t metalium_graph_footprint_tensor_bytes(const ggml_tensor * tensor, uint64_t banks, tt::tt_metal::DataType type) {
    if(type == tt::tt_metal::DataType::INVALID) return (uint64_t) ggml_nbytes(tensor);
    return metalium_estimated_device_bytes(tensor, banks, type);
}

// The uses of a tensor in the whole graph a split views (its hash set's use counts), 0 for a tensor outside it.
int32_t metalium_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * tensor) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    if(pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

void metalium_graph_footprint_account(ggml_backend_metalium_context & ctx, ggml_cgraph * cgraph,
                                             ggml_metalium_graph_footprint_step & batch_step) {
    const tt::ARCH arch = ctx.device->arch();
    const uint64_t banks = metalium_storage_channels(arch);
    // a node a fusion makes inert is never computed: the compiler is bound to this split by graph_optimize, which calls this
    // right after its analyzeGraph (GGML_METALIUM_ANALYZE_REUSE_VERIFY=1 binds anew here and aborts on a difference)
    static const bool verify = ggml_metalium_env_flag("GGML_METALIUM_ANALYZE_REUSE_VERIFY");
    if(ctx.compiler != nullptr && verify) ctx.compiler->verifyBinding(cgraph);
    const MetaliumGraphCompiler * compiler = ctx.compiler.get();
    const auto bytes = [arch, banks](const ggml_tensor * tensor) {
        return metalium_graph_footprint_tensor_bytes(tensor, banks, ggml2tt_type_internal(tensor->type, arch));
    };
    const auto inert = [compiler](const ggml_tensor * node) {
        return compiler != nullptr && compiler->isInert(node) && compiler->rootWriter(node) == nullptr;
    };
    ggml_metalium_graph_footprint_bytes(cgraph, bytes, inert, &batch_step);

    std::unordered_set<const ggml_tensor *> f32;
    const ggml_metalium_admission & admission = ctx.dev_ctx->admission;
    const ggml_metalium_router_policy policy = metalium_router_policy(*ctx.device);
    for(int i = 0; i < cgraph->n_nodes; i++) {
        metalium_mark_f32_operands(admission, policy, cgraph->nodes[i], f32, [](ggml_tensor *) {});
    }
    const auto uses = [cgraph](const ggml_tensor * tensor) { return metalium_graph_use_count(cgraph, tensor); };
    f32.merge(ggml_metalium_index_f32_operands(policy, cgraph, uses));
    const auto allocated_bytes = [&](const ggml_tensor * tensor) {
        return metalium_graph_footprint_tensor_bytes(tensor, banks,
            f32.count(tensor) != 0 ? tt::tt_metal::DataType::FLOAT32 : ggml2tt_type_internal(tensor->type, arch));
    };
    // the working set an op allocates beside its operands while it runs, where it is modelled: the prefill attention's realized
    // operands (the K and V windows of the cache)
    const auto working = [&allocated_bytes](const ggml_tensor * node) {
        return ggml_metalium_attention_working_set_bytes(node, allocated_bytes);
    };
    std::lock_guard<std::mutex> lock(g_metalium_graph_footprint_mutex);
    ggml_metalium_graph_footprint_tracker & tracker = g_metalium_graph_footprint[ctx.device];
    tracker.trace_bound = metalium_trace_bytes_bound(*ctx.device);
    tracker.begin_split(cgraph->visited_hash_set.keys, cgraph->nodes);
    ggml_metalium_release_footprint_add(cgraph, allocated_bytes, inert, uses, working, tracker.step);
}

static std::mutex g_metalium_dram_high_water_mutex;
static std::unordered_map<const ttnn::IDevice *, metalium_dram_high_water> g_metalium_dram_high_water;

uint64_t metalium_dram_allocated_now(ttnn::IDevice & device) {
    const tt::tt_metal::Statistics stats = device.allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    return (uint64_t) stats.total_allocated_bytes * device.num_dram_channels();
}

void metalium_dram_high_water_begin(ggml_backend_metalium_context & ctx) {
    const uint64_t now = metalium_dram_allocated_now(*ctx.device);
    std::lock_guard<std::mutex> lock(g_metalium_dram_high_water_mutex);
    metalium_dram_high_water & hw = g_metalium_dram_high_water[ctx.device];
    // GGML_METALIUM_PRINT_REJECTED_OPS: what a chip holds between graphs, each time it grew by 256 MiB or more
    if(g_debug_flags.print_rejected_ops && now >= hw.reported + (256ull << 20)) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium DRAM: {:.1f} MiB a chip held when a graph began (weights, caches, retained traces)", now / 1048576.0);
        hw.reported = now;
    }
    hw.graph_start = now;
    hw.in_graph = 0;
}

// the graph's record so far
metalium_dram_high_water metalium_dram_high_water_sample(ggml_backend_metalium_context & ctx) {
    const uint64_t now = metalium_dram_allocated_now(*ctx.device);
    std::lock_guard<std::mutex> lock(g_metalium_dram_high_water_mutex);
    metalium_dram_high_water & hw = g_metalium_dram_high_water[ctx.device];
    if (now > hw.graph_start) {
        hw.in_graph = std::max(hw.in_graph, now - hw.graph_start);
        hw.peak = std::max(hw.peak, hw.in_graph);
    }
    return hw;
}

// The DRAM a chip held when the device's graph in flight began and the most the graph added to it so far, in bytes; 0, 0 for a
// device that ran no graph.
std::pair<uint64_t, uint64_t> metalium_dram_graph_figures(const ttnn::IDevice * device) {
    std::lock_guard<std::mutex> lock(g_metalium_dram_high_water_mutex);
    const auto it = g_metalium_dram_high_water.find(device);
    return it == g_metalium_dram_high_water.end() ? std::pair<uint64_t, uint64_t>{0, 0}
                                                  : std::pair<uint64_t, uint64_t>{it->second.graph_start, it->second.in_graph};
}

static uint64_t metalium_dram_high_water_peak(const ttnn::IDevice * device) {
    std::lock_guard<std::mutex> lock(g_metalium_dram_high_water_mutex);
    const auto it = g_metalium_dram_high_water.find(device);
    return it == g_metalium_dram_high_water.end() ? 0 : it->second.peak;
}

// A compute ends the plan of the step in flight: the next split graph_optimize sees is a new graph.
void metalium_graph_footprint_close(ggml_backend_metalium_context & ctx) {
    std::lock_guard<std::mutex> lock(g_metalium_graph_footprint_mutex);
    const auto it = g_metalium_graph_footprint.find(ctx.device);
    if(it != g_metalium_graph_footprint.end()) it->second.close();
}

// the release schedule's room of the step graph_optimize saw last (the step in flight), 0 before any graph
uint64_t metalium_graph_footprint_step_room(const ttnn::IDevice * device) {
    std::lock_guard<std::mutex> lock(g_metalium_graph_footprint_mutex);
    const auto it = g_metalium_graph_footprint.find(device);
    return it == g_metalium_graph_footprint.end() ? 0 : it->second.step.bytes();
}

// the planned activations, or with `released` the release schedule's room alone (the capture plan keeps it free)
uint64_t metalium_graph_footprint_peak(const ttnn::IDevice * device, bool released) {
    std::lock_guard<std::mutex> lock(g_metalium_graph_footprint_mutex);
    const auto it = g_metalium_graph_footprint.find(device);
    return it == g_metalium_graph_footprint.end() ? 0 : released ? it->second.released_peak() : it->second.peak();
}

// The bound a step's captured traces are judged against: GGML_METALIUM_TRACE_MAX_BYTES when set; unset, the runtime reserve plus
// half of the DRAM the live buffers, the planned graph peak and that reserve leave, so a long step stays traced where the
// device has the room. alloc_buffer and get_memory keep the reserve alone.
size_t metalium_trace_retention_bound(ttnn::MeshDevice & mesh) {
    const size_t reserve = metalium_trace_bytes_bound(mesh);
    if(g_metalium_trace_max_bytes != 0) return reserve;
    size_t held = 0;
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        held = metalium_buffer_bytes_held_locked(&mesh);
    }
    const size_t used = held + (size_t) metalium_graph_footprint_peak(&mesh) + reserve;
    const size_t dram = metalium_dram_bytes(mesh);
    return used < dram ? reserve + (dram - used) / 2 : reserve;
}

// Test hook: the DRAM allocated, across the banks, when the device's latest graph began.
extern "C" uint64_t ggml_backend_metalium_dram_graph_start(ggml_backend_t backend);
extern "C" uint64_t ggml_backend_metalium_dram_graph_start(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const ggml_backend_metalium_context * ctx = (const ggml_backend_metalium_context *) backend->context;
    std::lock_guard<std::mutex> lock(g_metalium_dram_high_water_mutex);
    const auto it = g_metalium_dram_high_water.find(ctx->device);
    return it == g_metalium_dram_high_water.end() ? 0 : it->second.graph_start;
}

// Test hook: the device's planned graph peak, the allocator's measured peak and the runtime reserve alloc_buffer and get_memory
// keep free.
extern "C" void ggml_backend_metalium_memory_figures(ggml_backend_t backend, size_t * graph_peak, size_t * graph_peak_measured, size_t * runtime_reserve);
extern "C" void ggml_backend_metalium_memory_figures(ggml_backend_t backend, size_t * graph_peak, size_t * graph_peak_measured, size_t * runtime_reserve) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const ggml_backend_metalium_context * ctx = (const ggml_backend_metalium_context *) backend->context;
    if(graph_peak != nullptr) *graph_peak = metalium_graph_footprint_peak(ctx->device);
    if(graph_peak_measured != nullptr) *graph_peak_measured = metalium_dram_high_water_peak(ctx->device);
    if(runtime_reserve != nullptr) *runtime_reserve = metalium_trace_bytes_bound(*ctx->device);
}

// The node of the step up to `cgraph` that wrote in place what llama's removal of a failed ubatch's positions does not undo
// (a storage root outside the compute buffers, written other than by a SET_ROWS), or nullptr; an eager refusal's line names it.
// With the step known, its splits that ran before this one are read too; a CPU split's are not seen.
const ggml_tensor * metalium_step_unrolled_write(const ggml_cgraph * cgraph, const metalium_trace_compute_batch & batch) {
    const auto persistent = [](const ggml_tensor * root) {
        return root->buffer != nullptr && ggml_backend_buffer_get_usage(root->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    };
    const auto row_write = [](const ggml_tensor * node) { return node->op == GGML_OP_SET_ROWS; };
    if(!batch.part_of(cgraph)) return ggml_metalium_unrolled_write(cgraph->nodes, cgraph->n_nodes, persistent, row_write);
    for(const metalium_trace_compute_batch::split & s : batch.splits) {
        if(const ggml_tensor * write = ggml_metalium_unrolled_write(s.view.nodes, s.view.n_nodes, persistent, row_write)) return write;
        if(cgraph->nodes >= s.view.nodes && cgraph->nodes < s.view.nodes + s.view.n_nodes) break;
    }
    return nullptr;
}

void metalium_trace_compute_batch::key_members() {
    if(keyed) return;
    for(split & s : splits) {
        s.key = metalium_graph_key(&s.view);
        keys.insert(s.key);
        if(s.tp != nullptr && s.tp->pass_key != 0) keys.insert(s.tp->pass_key);
    }
    keyed = true;
}

bool metalium_trace_compute_batch::holds_shadow(const ggml_cgraph * pass, uint64_t pass_key) {
    const auto it = std::find_if(splits.begin(), splits.end(), [pass](const split & s) {
        return s.tp != nullptr && s.tp->shadow.graph == pass;
    });
    if(it == splits.end()) return false;
    key_members();
    it->tp->pass_key = pass_key;
    keys.insert(pass_key);
    return true;
}

// The results of the TP shadows that are not splits of the compute in flight, left on their extras: a shadow's own tensors live in
// the shadows' buffer, which no scheduler reset clears, so a captured pass of a shadow leaves its results allocated after its
// trace goes. Dropped here, a result nothing else holds is freed; one a retained trace holds stays. Returns the tensors dropped.
size_t metalium_tp_drop_idle_shadow_results(MetaliumBackendRuntime * runtime) {
    std::unordered_set<const metalium_tp_split *> in_flight;
    for(const metalium_trace_compute_batch::split & s : runtime->compute_batch.splits) in_flight.insert(s.tp.get());
    size_t dropped = 0;
    for(const auto & entry : runtime->tp_splits) {
        const metalium_tp_split * split = entry.second.get();
        if(split == nullptr || in_flight.count(split) != 0) continue;
        for(ggml_tensor * t : split->shadow.owned) {
            if(!ggml_metalium_trace_shadow_result_droppable(t->extra != nullptr, ggml_metalium_node_computes(t),
                   metalium_kv_state(t) != nullptr, t->view_src != nullptr)) continue;
            auto * meta = static_cast<ggml_tensor_extra_metalium *>(t->extra);
            if(meta->tensor == nullptr && meta->row_folded == nullptr && meta->heads_major == nullptr &&
               meta->streams_rows == nullptr) continue;
            meta->tensor.reset();
            meta->row_folded.reset();
            meta->heads_major.reset();
            meta->streams_rows.reset();
            dropped++;
        }
    }
    return dropped;
}

// Live runtimes, so a buffer reset can release the traces that read it and the close handler can release what every one of them
// holds; under g_metalium_device_lifetime_mutex.
std::unordered_set<MetaliumBackendRuntime*> g_metalium_runtimes;

bool metalium_device_closed_locked(const char * path) {
    if(!g_metalium_devices_closed) return false;
    static bool reported = false;
    if(!reported) {
        reported = true;
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: the mesh device is closed or left to the process exit; {} and every teardown call after it skip the device, the buffers and traces are left to the exit", path);
    }
    return true;
}

// GGML_METALIUM_REORDER_MEM: who holds the device's DRAM buffers, by owner, at a compute buffer reset. Every DRAM buffer the
// allocator holds is attributed by address to the first owner that holds a tensor in it: the weight and compute buffers' extras,
// the trace states, the runtimes' shared tables; the rest is unowned. The largest unowned buffers are listed. Under
// g_metalium_device_lifetime_mutex (the caller's).
void metalium_dram_holders_report_locked(ttnn::MeshDevice * mesh, const char * when) {
    if(!g_debug_flags.print_reorder_mem || mesh == nullptr || metalium_device_closed_locked("the DRAM holders report")) return;
    std::unordered_map<uint64_t, int> owner;   // buffer address -> owner class
    const auto own = [&](const std::shared_ptr<ttnn::Tensor> & t, int cls) {
        if(!t || t->storage_type() != ttnn::StorageType::DEVICE || !t->is_allocated()) return;
        try { owner.emplace((uint64_t) t->buffer()->address(), cls); } catch(...) {}
    };
    const auto own_value = [&](const ttnn::Tensor & t, int cls) {
        if(t.storage_type() != ttnn::StorageType::DEVICE || !t.is_allocated()) return;
        try { owner.emplace((uint64_t) t.buffer()->address(), cls); } catch(...) {}
    };
    const auto own_extra = [&](const ggml_tensor_extra_metalium * m, int cls) {
        if(m == nullptr) return;
        own(m->tensor, cls); own(m->row_folded, cls); own(m->expert_stack, cls); own(m->expert_sparsity, cls);
        own(m->dram_sharded, cls); own(m->split_k, cls); own(m->attention_sink_prefill, cls); own(m->attention_sink_decode, cls);
        own(m->f32_vector_exact, cls);
        for(const auto & kv : m->expert_token_constants) own(kv.second, cls);
        if(m->moe_compute) { own(m->moe_compute->w0_w1, cls); own(m->moe_compute->w2, cls); own(m->moe_compute->mapping, cls); }
        for(const auto & kv : m->kept_tiles) own(kv.second.second, cls);
        if(m->kv_cache) { own(m->kv_cache->cache, cls); own(m->kv_cache->records, cls); own(m->kv_cache->decode_positions, cls); }
        if(m->kv_position) { own(m->kv_position->tensor, cls); for(const auto & r : m->kv_position->rows) own(r, cls); }
        if(m->kv_fused) own(m->kv_fused->first_update, cls);
        if(m->slot_rows) { own(m->slot_rows->rows, cls); own(m->slot_rows->expand, cls); own(m->slot_rows->mask, cls); }
        if(m->group_rows) { for(const auto & s : m->group_rows->slabs) own_value(s, cls); own(m->group_rows->pair_rows, cls); }
    };
    enum { WEIGHTS, COMPUTE, REPLACED, TRACE_OUT, TRACE_PIN, TRACE_HELD, TRACE_RESERVED, TRACE_CONST, SHARED, UNOWNED, N };
    static const char * names[N] = {"weight-extras", "compute-extras", "replaced-extras", "trace-outputs", "trace-pinned",
        "trace-held", "trace-reserved", "trace-constants", "shared-tables", "unowned"};
    std::vector<std::pair<uint64_t, std::string>> compute_named;   // a compute extra's buffer, by its tensor's name
    for(const ggml_backend_metalium_buffer_context * b : g_metalium_buffers) {
        if(b->device.get() != mesh) continue;
        const int cls = b->reset_in_place ? COMPUTE : WEIGHTS;
        for(const auto & [t, m] : b->metadata_to_free) {
            own_extra(m.get(), cls);
            if(cls == COMPUTE && m && m->tensor && m->tensor->storage_type() == ttnn::StorageType::DEVICE && m->tensor->is_allocated()) {
                try { compute_named.emplace_back((uint64_t) m->tensor->buffer()->address(), t->name); } catch(...) {}
            }
        }
        for(const auto & m : b->metadata_replaced) own_extra(m.get(), REPLACED);
    }
    for(const MetaliumBackendRuntime * r : g_metalium_runtimes) {
        if(r->mesh != mesh) continue;
        for(const auto & [key, s] : r->trace_exec_states) {
            for(const auto & t : s.node_tensors) own(t, TRACE_OUT);
            for(const auto & p : s.pin_plan) own(p.anchor, TRACE_PIN);
            for(const auto & rb : s.rebind_plan) own(rb.tensor, TRACE_OUT);
            for(const auto & t : s.held) own(t, TRACE_HELD);
            for(const auto & t : s.readback_rows) own(t, TRACE_HELD);
            for(const auto & mb : s.reserved) if(mb) owner.emplace((uint64_t) mb->address(), TRACE_RESERVED);
            for(const auto * m : {&s.arange_rows, &s.ssm_conv_selectors, &s.gdn_constants, &s.ssm_scan_constants, &s.view_write_ids,
                                  &s.mul_mat_id_fold_selectors, &s.topk_chunk_labels}) for(const auto & kv : *m) own(kv.second, TRACE_CONST);
            for(const auto & kv : s.expert_sparsity) own(kv.second, TRACE_CONST);
            for(const auto & kv : s.mul_mat_id_token_constants) own(kv.second, TRACE_CONST);
            for(const auto & kv : s.rope_tables) if(kv.second) { own_value(kv.second->coefficients, TRACE_CONST); own_value(kv.second->plan, TRACE_CONST); }
        }
        for(const auto & kv : r->rope_tables) if(kv.second) { own_value(kv.second->coefficients, SHARED); own_value(kv.second->plan, SHARED); }
        for(const auto * m : {&r->ssm_conv_selectors, &r->gdn_constants, &r->ssm_scan_constants, &r->view_write_ids, &r->mul_mat_id_fold_selectors})
            for(const auto & kv : *m) own(kv.second.lock(), SHARED);
        for(const auto & kv : r->expert_sparsity) own(kv.second.lock(), SHARED);
        for(const auto & kv : r->mul_mat_id_token_constants) own(kv.second.lock(), SHARED);
    }
    uint64_t bytes[N] = {}, count[N] = {};
    std::vector<std::pair<uint64_t, uint64_t>> unowned;   // (size, page size)
    std::unordered_map<uint64_t, uint64_t> size_at;
    for(const tt::tt_metal::Buffer * buf : mesh->allocator()->get_allocated_buffers()) {
        if(buf == nullptr || buf->buffer_type() != tt::tt_metal::BufferType::DRAM) continue;
        const auto it = owner.find((uint64_t) buf->address());
        const int cls = it == owner.end() ? UNOWNED : it->second;
        bytes[cls] += buf->size(); count[cls]++;
        size_at[(uint64_t) buf->address()] = buf->size();
        if(cls == UNOWNED) unowned.emplace_back(buf->size(), buf->page_size());
    }
    const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    const uint64_t banks = mesh->num_dram_channels();
    const double MB = 1024.0 * 1024.0;
    std::string line = fmt::format("[metalium-mem] {}: DRAM allocated {:.1f} MB (largest free block {:.1f} MB per bank of {:.1f} MB free per bank) |",
        when, (double) stats.total_allocated_bytes * banks / MB, stats.largest_free_block_bytes / MB, stats.total_free_bytes / MB);
    for(int c = 0; c < N; c++) line += fmt::format(" {} {:.1f} MB/{}", names[c], bytes[c] / MB, count[c]);
    std::sort(unowned.rbegin(), unowned.rend());
    line += " | largest unowned (MB, page B):";
    for(size_t i = 0; i < unowned.size() && i < 8; i++) line += fmt::format(" {:.1f}/{}", unowned[i].first / MB, unowned[i].second);
    std::sort(compute_named.begin(), compute_named.end(), [&](const auto & a, const auto & b) { return size_at[a.first] > size_at[b.first]; });
    line += " | largest compute extras (MB):";
    for(size_t i = 0; i < compute_named.size() && i < 8; i++) line += fmt::format(" {}={:.1f}", compute_named[i].second, size_at[compute_named[i].first] / MB);
    metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", line);
}

// The command buffers of every trace captured so far in the process, the nodes of their graphs and the device programs their
// capture passes enqueued: the per-program estimate a capture plan charges for its own, per node where no eager pass counted
// the graph's programs. Process-wide, not per backend; the prior is charged only while nothing has captured anywhere.
uint64_t g_metalium_captured_command_bytes = 0;
uint64_t g_metalium_captured_command_nodes = 0;
uint64_t g_metalium_captured_command_programs = 0;
// The largest command buffer captured per mesh and graph family (its node count and the programs its eager pass enqueued), and
// the largest command bytes per program of any capture: the bound of a slot whose key has no buffer of its own.
std::map<std::tuple<const ttnn::MeshDevice *, uint64_t, uint64_t>, uint64_t> g_metalium_command_families;
uint64_t g_metalium_captured_command_per_program = 0;

// The key of a RoPE node's coefficient table: the parameters it runs with and the values of its frequency factors (the node's
// src[2], an F32 vector weight).
ggml_metalium_rope_table_key metalium_rope_table_key(const ggml_tensor * node)
{
    uint64_t factors_hash = 0;
    if(node->src[2] != nullptr) {
        const std::vector<float> & factors = metalium_f32_vector_values(node->src[2]);
        factors_hash = ggml_metalium_rope_factors_hash(factors.data(), factors.size());
    }
    return ggml_metalium_rope_table_key_of(metalium_rope_node_params(node), factors_hash);
}

// The pass counts of a backend's life, one line at its release. The evaluation tooling reads it: an abandoned capture turned a
// graph eager for good.
void metalium_backend_runtime_free(MetaliumBackendRuntime * runtime) {
    if(runtime == nullptr) return;
    if(g_debug_flags.print_trace_stats) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium row bucket summary: passes={} refused={}", g_metalium_row_bucket_passes.load(),
            g_metalium_row_bucket_refused.load());
    }
    if(g_metalium_trace_enabled) {
        metalium_log(g_debug_flags.print_trace_stats ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG, "Metalium trace summary: passes eager={} capture={} recapture={} replay={} abandoned={} refused={} evicted={} tombstoned={} overlap_evictions={} slot_evictions={} slot_refusals={} slot_misses={} l1_recaptures={} l1_pin_evictions={} l1_kept={} l1_given_back={} l1_busy={}",
            runtime->eager_passes, runtime->captures, runtime->recaptures, runtime->replays, runtime->abandoned_captures,
            runtime->refused_captures, runtime->evicted_traces, runtime->tombstoned_keys, runtime->overlap_evictions,
            runtime->slot_evictions, runtime->slot_refusals, runtime->slot_misses, runtime->l1_recaptures, runtime->l1_pin_evictions,
            runtime->l1_kept, runtime->l1_given_back, runtime->l1_busy);
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium readback summary: device routes={} page fallbacks={}",
            g_metalium_readback_device_routes.load(), g_metalium_readback_page_fallbacks.load());
        const ggml_metalium_moe_compute_census moe = ggml_metalium_moe_compute_counts();
        if(moe.layers_packed > 0) {
            metalium_log(GGML_LOG_LEVEL_INFO, "Metalium moe_compute summary: layers packed={} calls lowered: one token={} more tokens={}",
                moe.layers_packed, moe.sites_one_token, moe.sites_tokens);
        }
        if(g_debug_flags.print_trace_stats) {
            metalium_log(GGML_LOG_LEVEL_INFO, "Metalium trace stats: deferred={}", runtime->deferred_captures);
        }
    }
    if(runtime->tp_serial > 0) {
        int64_t credit = 0;
        {
            std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
            for(const ggml_backend_metalium_buffer_context * live : g_metalium_buffers) {
                for(const auto & kv : live->tp_root_credit) {
                    credit += live->device.get() == runtime->mesh ? kv.second : 0;
                }
            }
        }
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium TP summary: shadow buffer {:.1f} MiB a chip for {} cached plans (one buffer a split: {:.1f} MiB "
            "at most); split KV and recurrent roots charged {:.1f} MiB a chip less than whole",
            runtime->tp_arena_bytes / 1048576.0, runtime->tp_splits.size(), runtime->tp_layouts_peak / 1048576.0, credit / 1048576.0);
    }
    // the shadow buffer frees under the lifetime lock itself, after its splits
    runtime->compute_batch.splits.clear();
    runtime->tp_splits.clear();
    runtime->norm_wide_pending.clear();
    runtime->tp_arena.reset();
    ggml_metalium_anchor_runtime_close(runtime->anchor_serial);
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    g_metalium_runtimes.erase(runtime);
    for(MetaliumBackendRuntime * other : g_metalium_runtimes) {
        std::erase_if(other->overlap_evicted_by, [runtime](const auto & kv) { return kv.second.first == runtime; });
    }
    if(metalium_device_closed_locked("the backend's runtime free")) return;   // its tables and states hold device tensors
    delete runtime;
}

// Drop one state with everything it holds (anchors, boundary outputs, held outputs, node registrations).
std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator metalium_trace_erase_state(
        MetaliumBackendRuntime * runtime, std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator it,
        int line) {
    if(g_debug_flags.print_trace_stats) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace drop     ] key {:016x}: {} state erased (unowned={}, reserved {} B, source line {})",
            it->first, it->second.captured ? "captured" : "warm-up", it->second.unowned_outputs, it->second.reserved_bytes, line);
    }
    for(auto node = runtime->traced_nodes.begin(); node != runtime->traced_nodes.end(); ) {
        node = node->second == it->first ? runtime->traced_nodes.erase(node) : std::next(node);
    }
    runtime->overlap_evicted_by.erase(it->first);
    for(auto nodes = runtime->keys_by_nodes.begin(); nodes != runtime->keys_by_nodes.end(); ) {
        nodes = nodes->second == it->first ? runtime->keys_by_nodes.erase(nodes) : std::next(nodes);
    }
    return runtime->trace_exec_states.erase(it);
}

// A retained trace a recovery may evict: captured, and not the state of the graph in flight (`exclude`).
static bool metalium_trace_evictable(const metalium_trace_exec_state & state, const void * exclude) {
    return state.captured && &state != exclude;
}

// The allocation guard's premise, on its would-refuse path only, on the compute thread.
bool metalium_trace_retained_on(const tt::tt_metal::IDevice * device, const void * exclude) {
    for(const MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
        if(static_cast<const tt::tt_metal::IDevice *>(runtime->mesh) != device) continue;
        for(const auto & kv : runtime->trace_exec_states) {
            if(metalium_trace_evictable(kv.second, exclude)) return true;
        }
    }
    return false;
}

// Give one retained trace back for good: its command buffer, its reservation and the outputs only it holds are freed, its state
// goes (the key warms up again: eager, capture). The byte bound's retirement, the capture plan making room, the eviction for
// a refused request and the release of the traces that read a freed or reset buffer all end here. The warm-up learner records
// the eviction as one it does not learn from. The caller has Finished the queue: a replay of the trace may still be queued.
// Returns the state after the victim's.
std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator metalium_trace_evict(ttnn::MeshDevice * mesh,
        MetaliumBackendRuntime * runtime, std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator victim,
        int line) {
    ttnn::operations::trace::release_trace(mesh, victim->second.tid);
    runtime->warmup.retired(victim->first, victim->second.last_used, runtime->pass_serial, /*warmup*/false);
    return metalium_trace_erase_state(runtime, victim, line);
}

metalium_oom_eviction metalium_trace_evict_for_request(ttnn::MeshDevice * mesh, const ggml_metalium_dram_request & request,
                                                              const metalium_trace_exec_state * exclude, MetaliumBackendRuntime * own,
                                                              uint64_t previous_pass, metalium_eviction_asker asker, uint64_t reserve, bool again,
                                                              const std::function<bool(uint64_t)> & room) {
    metalium_oom_eviction result;
    result.reserve = reserve;
    const bool plan = asker == metalium_eviction_asker::plan;
    const bool stale_only = plan;   // the plan takes this runtime's stale traces only
    const tt::tt_metal::BufferType type = request.kind == ggml_metalium_dram_request_kind::trace
        ? tt::tt_metal::BufferType::TRACE : tt::tt_metal::BufferType::DRAM;
    auto measure = [&]() {
        if(plan && g_metalium_trace_plan_free_dram != 0) {
            const uint64_t banks = mesh->num_dram_channels();
            result.largest_after = g_metalium_trace_plan_largest_free_block / banks;
            result.free_after = g_metalium_trace_plan_free_dram / banks;
        } else {
            tt::tt_metal::Statistics stats;
            try {
                stats = mesh->allocator()->get_statistics(type);
            } catch(const std::exception &) {
                stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
            }
            result.largest_after = stats.largest_free_block_bytes;
            result.free_after = stats.total_free_bytes;
        }
        result.fits = room ? room(result.largest_after) : result.largest_after >= request.per_bank;
        result.retained_after = 0;
        for(const MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
            if(runtime->mesh != mesh) continue;
            for(const auto & kv : runtime->trace_exec_states) result.retained_after += kv.second.captured;
        }
    };
    // The next victim among the captured states of `runtime` that are not `exclude`, by the shared order; end() for none.
    auto lru = [&](MetaliumBackendRuntime * runtime) {
        std::vector<ggml_metalium_trace_eviction_candidate> candidates;
        for(const auto & kv : runtime->trace_exec_states) {
            if(!metalium_trace_evictable(kv.second, exclude)) continue;
            const bool live = runtime == own && ggml_metalium_trace_retained_is_live(kv.second.last_used, previous_pass);
            if(stale_only && live) continue;
            candidates.push_back({kv.first, kv.second.last_used, {}, live});
        }
        const auto victim = ggml_metalium_trace_lru_candidate(candidates.begin(), candidates.end());
        return victim == candidates.end() ? runtime->trace_exec_states.end() : runtime->trace_exec_states.find(victim->key);
    };
    std::vector<MetaliumBackendRuntime *> runtimes;
    if(own != nullptr) runtimes.push_back(own);
    for(MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
        if(!stale_only && runtime->mesh == mesh && runtime != own) runtimes.push_back(runtime);
    }
    measure();
    result.largest_before = result.largest_after;
    bool finished = false;
    while((room ? !room(result.largest_after) : result.largest_after < request.per_bank + reserve) || (again && result.traces == 0)) {
        MetaliumBackendRuntime * victim_runtime = nullptr;
        auto victim = std::unordered_map<uint64_t, metalium_trace_exec_state>::iterator{};
        for(MetaliumBackendRuntime * runtime : runtimes) {
            victim = lru(runtime);
            if(victim != runtime->trace_exec_states.end()) {
                victim_runtime = runtime;
                break;
            }
        }
        if(victim_runtime == nullptr) break;
        if(!finished) {
            tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
            finished = true;
        }
        result.bytes += victim->second.trace_bytes + victim->second.reserved_bytes;
        if(result.traces < 4) result.keys += fmt::format("{}{:016x}", result.traces == 0 ? ": " : " ", victim->first);
        else if(result.traces == 4) result.keys += " ...";
        result.traces++;
        (stale_only ? victim_runtime->evicted_traces
                    : asker == metalium_eviction_asker::capture ? victim_runtime->capture_oom_evictions : victim_runtime->eager_oom_evictions)++;
        metalium_trace_evict(mesh, victim_runtime, victim);
        measure();
    }
    return result;
}

// One eviction line and its verdict. `head` names the fault (the op or the transfer, the request, the room at the fault); then
// what the round evicted and the room now, and when the request still does not fit, what is retained and, with nothing
// retained, the levers. true: the op or the transfer runs again (`again`): the request fits, and the round evicted something
// or is the first (`round` 0). false: `otherwise`, after the reason.
bool metalium_oom_round_report(const std::string & head, const metalium_oom_eviction & evicted, size_t round,
                                      const char * again, const char * otherwise,
                                      const char * levers) {
    const bool retry = evicted.fits && (round == 0 || evicted.traces > 0);
    std::string room = fmt::format("evicted {} retained traces ({} B of command buffers and reservations{}), the largest free block is now {} B per bank of {} B free",
        evicted.traces, evicted.bytes, evicted.keys, evicted.largest_after, evicted.free_after);
    if(evicted.reserve != 0) room += fmt::format(" (the retried pass allocates {} B per bank again before it asks)", evicted.reserve);
    if(!evicted.fits) {
        room += fmt::format(", {} traces retained", evicted.retained_after);
        if(evicted.retained_after == 0) {
            room += fmt::format("; the levers are {}", levers != nullptr ? levers
                : "a smaller batch (-b, -ub), GGML_METALIUM_TRACE_RESERVE=0 and a smaller GGML_METALIUM_TRACE_MAX_BYTES");
        }
    }
    const char * why = retry ? "" : !evicted.fits && evicted.traces == 0 && round == 0 ? "nothing is retained to give back; "
        : !evicted.fits ? "the request still does not fit; " : "nothing more to give back; ";
    metalium_log(retry ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_ERROR, "{}; {}: {}{}", head, room, why, retry ? again : otherwise);
    return retry;
}

// A host transfer threw, in round `round` of its retries (0: the first): the DRAM allocator's Out of Memory evicts retained
// traces for the room (the buffer knows no runtime, so the runtimes on the mesh are taken in registration order) and says
// whether the transfer can run again. false: another fault, a refusal after a round that evicted nothing, or one nothing
// retained can make room for (the caller rethrows; the line is already printed).
bool metalium_transfer_recover_oom(ggml_backend_metalium_buffer_context * bufctx, const std::exception & e,
                                          const char * what, const ggml_tensor * tensor, size_t round) {
    ggml_metalium_dram_request request;
    if(g_metalium_trace_capturing || bufctx->device == nullptr || !ggml_metalium_parse_dram_out_of_memory(e.what(), request)) return false;
    g_metalium_unexpected_ooms++;
    const metalium_oom_eviction evicted = metalium_trace_evict_for_request(bufctx->device.get(), request, nullptr, nullptr,
        /*previous_pass*/0, metalium_eviction_asker::eager, /*reserve*/0, /*again*/round > 0);
    return metalium_oom_round_report(fmt::format("Metalium trace: {} '{}' ({}): {} {} B ({} B per bank across {} banks){}, with {} B free in blocks of at most {} B per bank",
        what, tensor != nullptr ? tensor->name : "-", tensor != nullptr ? ggml_op_name(tensor->op) : "-",
        ggml_metalium_dram_refusal_words(request), request.bytes, request.per_bank, request.banks, round == 0 ? "" : " again", request.free_per_bank, request.largest_free_block),
        evicted, round, "running the transfer again", "the fault is fatal");
}

// The readback of a cache window a CPU node reads realizes the window on the device first (a slice copy of every stream the
// view reads, up to the whole cache): when the largest free DRAM block cannot hold its pages per bank, retained traces are
// evicted for it first, as before an eager prefill attention node.
void metalium_transfer_make_room_for_window(ggml_backend_metalium_buffer_context * bufctx, const ggml_tensor * tensor) {
    if(g_metalium_trace_capturing || bufctx == nullptr || bufctx->device == nullptr || tensor == nullptr ||
       tensor->view_src == nullptr || metalium_kv_root(tensor) == nullptr) return;
    ttnn::MeshDevice * mesh = bufctx->device.get();
    const uint64_t banks = mesh->num_dram_channels();
    const uint64_t per_bank = metalium_reorder_bank_span_bytes(tensor, mesh->arch(), banks);
    if(per_bank == 0) return;
    const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    if(stats.largest_free_block_bytes >= per_bank) return;
    ggml_metalium_dram_request request;
    request.bytes = per_bank * banks;
    request.per_bank = per_bank;
    request.banks = (uint32_t) banks;
    const metalium_oom_eviction evicted = metalium_trace_evict_for_request(mesh, request, nullptr, nullptr,
        /*previous_pass*/0, metalium_eviction_asker::eager, /*reserve*/0, /*again*/false);
    if(evicted.traces == 0) return;
    metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: the readback of '{}' ({}) realizes {} B per bank, the largest free block was {} B per bank of {} B free; evicted {} retained traces ({} B of command buffers and reservations{}), the largest free block is now {} B per bank of {} B free",
        tensor->name, ggml_op_name(tensor->op), per_bank, (uint64_t) stats.largest_free_block_bytes, (uint64_t) stats.total_free_bytes,
        evicted.traces, evicted.bytes, evicted.keys, evicted.largest_after, evicted.free_after);
}

// A freed buffer: every trace that read it goes.
void metalium_trace_release_buffer(const ggml_backend_metalium_buffer_context * bufctx) {
    metalium_trace_release_states_reading(bufctx, [](const metalium_trace_exec_state&) { return true; });
}

// A reset buffer: the traces that read it stay when the reset keeps their addresses (a compute buffer, a state that owns
// everything its capture left alive), else they go as on a free.
void metalium_trace_reset_buffer(const ggml_backend_metalium_buffer_context * bufctx, enum ggml_backend_buffer_usage usage) {
    size_t kept = 0, released = 0;
    metalium_trace_release_states_reading(bufctx, [&](const metalium_trace_exec_state& s) {
        return !ggml_metalium_trace_survives_buffer_reset(usage, s.unowned_outputs);
    }, &kept, &released);
    if(g_debug_flags.print_trace_stats && kept + released > 0) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace reset    ] {} buffer {} reset: {} captured traces kept, {} released",
            usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE ? "compute" : "non-compute", (const void*)bufctx, kept, released);
    }
}

// Every trace of one runtime with everything its states hold (anchors, held outputs, reserved ranges), given back on an open
// device: the close's body and, before the close, the backend free's. Under the lifetime lock (the caller's).
void metalium_trace_release_all_locked(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime) {
    for(auto& kv : runtime->trace_exec_states) {
        if(kv.second.captured) {
            try { ttnn::operations::trace::release_trace(mesh, kv.second.tid); }
            catch(...) {}
        }
    }
    runtime->trace_exec_states.clear();
    runtime->traced_nodes.clear();
    runtime->keys_by_nodes.clear();
}

void metalium_trace_release_all(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime) {
    if(runtime == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    if(metalium_device_closed_locked("the backend's trace release")) return;   // the states stay; the close gave the traces back
    metalium_trace_release_all_locked(mesh, runtime);
    runtime->tp_select.clear();
    runtime->moe_zero_rows.clear();
    runtime->fill_constants.clear();
}

ttnn::Tensor ggml_metalium_fill_constant(ggml_backend_metalium_context * ctx, const ggml_tensor * fill) {
    const tt::tt_metal::DataType dtype = ggml2tt_type_for_tensor(fill, ctx->device->arch());
    const float value = ggml_get_op_params_f32(fill, 0);
    const auto make = [&] {
        return ttnn::moreh_full({(uint32_t) fill->ne[3], (uint32_t) fill->ne[2], (uint32_t) fill->ne[1], (uint32_t) fill->ne[0]},
            value, ctx->device->get_mesh_device().get(), dtype, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG);
    };
    const std::array<uint32_t, 6> key = {(uint32_t) fill->ne[0], (uint32_t) fill->ne[1], (uint32_t) fill->ne[2], (uint32_t) fill->ne[3],
        static_cast<uint32_t>(dtype), std::bit_cast<uint32_t>(value)};
    const auto it = ctx->runtime->fill_constants.find(key);
    if(it != ctx->runtime->fill_constants.end()) {
        return *it->second;
    }
    if(g_metalium_trace_capturing) {
        return make();
    }
    return *(ctx->runtime->fill_constants[key] = std::make_shared<ttnn::Tensor>(make()));
}

const ttnn::Tensor & ggml_metalium_moe_zero_rows(ggml_backend_metalium_context * ctx, uint32_t k, uint32_t tokens, uint32_t hidden) {
    std::shared_ptr<ttnn::Tensor> & rows = ctx->runtime->moe_zero_rows[{k, tokens, hidden}];
    if(rows == nullptr) {
        if(g_metalium_trace_capturing) {
            throw std::runtime_error("metalium: moe_compute's zeroed rows are made on an eager pass, not under capture");
        }
        rows = std::make_shared<ttnn::Tensor>(ttnn::zeros(ttnn::Shape({k, tokens, hidden}), tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::Layout::ROW_MAJOR, std::ref(*ctx->device->get_mesh_device()), ttnn::DRAM_MEMORY_CONFIG));
    }
    return *rows;
}

// Before a graph pass: the replaced extras the buffers keep for the device storage they alone hold go once no trace counts
// unowned outputs. Every other trace owns each buffer its capture baked, and nothing reaches a replaced extra but such a trace.
void metalium_release_replaced_extras() {
    const bool kept = std::any_of(g_metalium_buffers.begin(), g_metalium_buffers.end(),
        [](const ggml_backend_metalium_buffer_context * live) { return !live->metadata_replaced.empty(); });
    if(!kept) return;
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        for(const MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
            for(const auto & kv : runtime->trace_exec_states) {
                if(kv.second.unowned_outputs > 0) return;
            }
        }
    }
    for(ggml_backend_metalium_buffer_context * live : g_metalium_buffers) {
        live->metadata_replaced.clear();
    }
}

// The replaced extras the live buffers keep.
size_t metalium_replaced_extras_kept() {
    size_t kept = 0;
    for(const ggml_backend_metalium_buffer_context * live : g_metalium_buffers) kept += live->metadata_replaced.size();
    return kept;
}

// The process's anonymous resident memory (RssAnon), 0 where /proc does not say.
static uint64_t metalium_rss_anon_bytes() {
    FILE * status = std::fopen("/proc/self/status", "r");
    if(status == nullptr) return 0;
    char line[256];
    unsigned long long kb = 0;
    while(std::fgets(line, sizeof(line), status) != nullptr && std::sscanf(line, "RssAnon: %llu kB", &kb) != 1) {}
    std::fclose(status);
    return (uint64_t)kb * 1024;
}

// The DRAM the program cache holds, a total across the banks: every cached workload keeps its kernel binaries in a top-down DRAM
// buffer, the only top-down DRAM buffers besides the command buffers of the traces in a dynamic trace region.
static uint64_t metalium_program_cache_dram_bytes(ttnn::MeshDevice * mesh, const metalium_program_cache_state & cache) {
    const tt::tt_metal::Allocator & allocator = *mesh->allocator();
    const uint64_t banks = allocator.get_num_banks(tt::tt_metal::BufferType::DRAM);
    uint64_t top_down = 0;
    for(const tt::tt_metal::Buffer * buffer : allocator.get_allocated_buffers()) {
        if(buffer->buffer_type() == tt::tt_metal::BufferType::DRAM && buffer->is_allocated() &&
           !buffer->impl().bottom_up()) {
            top_down += buffer->aligned_size_per_bank() * banks;
        }
    }
    const uint64_t traces = cache.dynamic_trace_region ? mesh->get_trace_buffers_size() : 0;
    return top_down > traces ? top_down - traces : 0;
}

// Before a graph pass on `mesh`: measure the program cache's binaries when it gained entries since the last measurement, and
// flush it when its bound says so. Every trace and warm-up state on the mesh goes first: a trace replays binaries from the
// addresses it baked, and a warm-up state's next pass is its capture, which cannot build a program.
void metalium_program_cache_bound_pass(ttnn::MeshDevice * mesh) {
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    const auto it = g_metalium_program_caches.find(mesh);
    if(it == g_metalium_program_caches.end() || metalium_device_closed_locked("the program cache bound")) return;
    metalium_program_cache_state & cache = it->second;
    if(const size_t entries = mesh->num_program_cache_entries(); entries != cache.entries) {
        cache.entries = entries;
        cache.bytes = metalium_program_cache_dram_bytes(mesh, cache);
    }
    const uint64_t last_flush = cache.bound.flushed_at;
    if(!cache.bound.flush_before_pass(cache.bytes)) return;
    const auto start = std::chrono::steady_clock::now();
    const size_t entries = cache.entries;
    const uint64_t bytes = cache.bytes;
    const uint64_t rss_before = metalium_rss_anon_bytes();
    size_t traces = 0, warmups = 0;
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay may still be queued
    for(MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
        if(runtime->mesh != mesh) continue;
        for(const auto & kv : runtime->trace_exec_states) ++(kv.second.captured ? traces : warmups);
        metalium_trace_release_all_locked(mesh, runtime);
        runtime->tp_select.clear();
        runtime->moe_zero_rows.clear();
        runtime->fill_constants.clear();
        runtime->norm_wide_pending.clear();
        runtime->trace_state = nullptr;
        // Every flushed graph comes back as an arrival: a retirement recorded before the flush would learn them as its working set.
        runtime->warmup.evicted.clear();
    }
    mesh->clear_program_cache();
    metalium_ccl_forget(mesh);
#if defined(__GLIBC__)
    malloc_trim(0);   // the programs' host structures are many small blocks
#endif
    cache.entries = mesh->num_program_cache_entries();
    cache.bytes = metalium_program_cache_dram_bytes(mesh, cache);
    const uint64_t dram_free = (uint64_t)mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_free_bytes *
        mesh->num_dram_channels();
    const double MB = 1024.0 * 1024.0;
    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: program cache flush {}: {} programs held {:.1f} MB of kernel binaries in DRAM, over GGML_METALIUM_PROGRAM_CACHE_MAX_BYTES = {:.1f} MB, {} passes after the last flush; released {} traces and {} warm-up states; {:.1f} MB left, DRAM free {:.1f} MB, RssAnon {:.1f} -> {:.1f} MB, {} ms",
        cache.bound.flushes, entries, bytes / MB, cache.bound.max_bytes / MB, cache.bound.flushed_at - last_flush, traces, warmups,
        cache.bytes / MB, dram_free / MB, rss_before / MB, metalium_rss_anon_bytes() / MB,
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
}

// Test hooks: the program cache of the backend's mesh measured now (its entries and the DRAM its binaries hold), its flushes and
// its bound; and the bound to set (bytes, 0 for none) with the least passes between two flushes.
extern "C" void ggml_backend_metalium_program_cache_footprint(ggml_backend_t backend, size_t * entries, size_t * dram_bytes,
        size_t * flushes, size_t * max_bytes);
extern "C" void ggml_backend_metalium_program_cache_footprint(ggml_backend_t backend, size_t * entries, size_t * dram_bytes,
        size_t * flushes, size_t * max_bytes) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    const metalium_program_cache_state & cache = g_metalium_program_caches.at(mesh);
    if(entries != nullptr) *entries = mesh->num_program_cache_entries();
    if(dram_bytes != nullptr) *dram_bytes = metalium_program_cache_dram_bytes(mesh, cache);
    if(flushes != nullptr) *flushes = cache.bound.flushes;
    if(max_bytes != nullptr) *max_bytes = cache.bound.max_bytes;
}

extern "C" void ggml_backend_metalium_set_program_cache_bound(ggml_backend_t backend, size_t max_bytes, size_t min_flush_passes);
extern "C" void ggml_backend_metalium_set_program_cache_bound(ggml_backend_t backend, size_t max_bytes, size_t min_flush_passes) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    ggml_metalium_program_cache_bound & bound = g_metalium_program_caches.at(mesh).bound;
    bound.max_bytes = max_bytes;
    bound.min_flush_passes = min_flush_passes;
}

// Test hook: retained captured traces, the distinct input anchors those traces hold, their command buffer bytes, the released
// outputs they hold, the DRAM they keep reserved for the ranges their captures freed, and the buffers their captures allocated
// that are alive and owned by nothing in the state.
extern "C" void ggml_backend_metalium_trace_footprint(ggml_backend_t backend, size_t * captured_traces, size_t * pinned_inputs, size_t * trace_bytes, size_t * held_outputs, size_t * reserved_bytes, size_t * unowned_outputs);
extern "C" void ggml_backend_metalium_trace_footprint(ggml_backend_t backend, size_t * captured_traces, size_t * pinned_inputs, size_t * trace_bytes, size_t * held_outputs, size_t * reserved_bytes, size_t * unowned_outputs) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    size_t captured = 0, bytes = 0, held = 0, reserved = 0, unowned = 0;
    std::unordered_set<const ttnn::Tensor*> anchors;
    for(const auto& kv : runtime->trace_exec_states) {
        if(!kv.second.captured) continue;
        captured++;
        bytes += kv.second.trace_bytes;
        held += kv.second.held.size();
        reserved += kv.second.reserved_bytes;
        unowned += kv.second.unowned_outputs;
        for(const auto& pin : kv.second.pin_plan) anchors.insert(pin.anchor.get());
    }
    if(captured_traces != nullptr) *captured_traces = captured;
    if(pinned_inputs != nullptr) *pinned_inputs = anchors.size();
    if(trace_bytes != nullptr) *trace_bytes = bytes;
    if(held_outputs != nullptr) *held_outputs = held;
    if(reserved_bytes != nullptr) *reserved_bytes = reserved;
    if(unowned_outputs != nullptr) *unowned_outputs = unowned;
}

// Test hooks for the eviction on an allocation failure: the counters of the stats line, the DRAM bank manager's statistics as
// the eviction reads them (per bank), and placeholders a test allocates in every DRAM bank to leave the free list fragmented
// (released one by one or all at once with 0).
extern "C" void ggml_backend_metalium_trace_oom_counters(ggml_backend_t backend, size_t * eager_oom_evictions, size_t * capture_oom_evictions,
        size_t * abandoned_captures, size_t * unexpected_ooms);
extern "C" void ggml_backend_metalium_trace_oom_counters(ggml_backend_t backend, size_t * eager_oom_evictions, size_t * capture_oom_evictions,
        size_t * abandoned_captures, size_t * unexpected_ooms) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    if(eager_oom_evictions != nullptr) *eager_oom_evictions = runtime->eager_oom_evictions;
    if(capture_oom_evictions != nullptr) *capture_oom_evictions = runtime->capture_oom_evictions;
    if(abandoned_captures != nullptr) *abandoned_captures = runtime->abandoned_captures;
    if(unexpected_ooms != nullptr) *unexpected_ooms = g_metalium_unexpected_ooms.load();
}
// Test hook for the overlap recovery: the stats line's overlap_evictions=, the highest DRAM high water mark among the backend's
// retained traces (per bank, 0 with none) and their count.
extern "C" void ggml_backend_metalium_trace_overlap_state(ggml_backend_t backend, size_t * overlap_evictions, uint64_t * highest_mark, size_t * retained);
extern "C" void ggml_backend_metalium_trace_overlap_state(ggml_backend_t backend, size_t * overlap_evictions, uint64_t * highest_mark, size_t * retained) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    uint64_t highest = 0;
    size_t count = 0;
    for(const auto & kv : runtime->trace_exec_states) {
        if(!kv.second.captured) continue;
        count++;
        highest = std::max(highest, kv.second.dram_high_water_mark);
    }
    if(overlap_evictions != nullptr) *overlap_evictions = runtime->overlap_evictions;
    if(highest_mark != nullptr) *highest_mark = highest;
    if(retained != nullptr) *retained = count;
}
// Test hook for the command buffer slot: the stats line's slot_evictions=, slot_refusals= and slot_misses=, and the latest capture
// window the backend closed: its slot (p and U per bank, 0 without one), the command buffer S per bank and where it landed.
extern "C" void ggml_backend_metalium_trace_slot_state(ggml_backend_t backend, size_t * evictions, size_t * refusals, size_t * misses,
        uint64_t * slot_begin, uint64_t * slot_bytes, uint64_t * command_bytes, uint64_t * landed);
extern "C" void ggml_backend_metalium_trace_slot_state(ggml_backend_t backend, size_t * evictions, size_t * refusals, size_t * misses,
        uint64_t * slot_begin, uint64_t * slot_bytes, uint64_t * command_bytes, uint64_t * landed) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    if(evictions != nullptr) *evictions = runtime->slot_evictions;
    if(refusals != nullptr) *refusals = runtime->slot_refusals;
    if(misses != nullptr) *misses = runtime->slot_misses;
    if(slot_begin != nullptr) *slot_begin = runtime->last_window.slot_begin;
    if(slot_bytes != nullptr) *slot_bytes = runtime->last_window.slot_bytes;
    if(command_bytes != nullptr) *command_bytes = runtime->last_window.command_bytes;
    if(landed != nullptr) *landed = runtime->last_window.landed;
}
extern "C" void ggml_backend_metalium_dram_statistics(ggml_backend_t backend, size_t * banks, size_t * free_per_bank, size_t * largest_free_block_per_bank);
extern "C" void ggml_backend_metalium_dram_statistics(ggml_backend_t backend, size_t * banks, size_t * free_per_bank, size_t * largest_free_block_per_bank) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    if(banks != nullptr) *banks = mesh->num_dram_channels();
    if(free_per_bank != nullptr) *free_per_bank = stats.total_free_bytes;
    if(largest_free_block_per_bank != nullptr) *largest_free_block_per_bank = stats.largest_free_block_bytes;
}
static std::unordered_map<uint64_t, std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> g_metalium_test_dram_plugs;
static uint64_t g_metalium_test_dram_plug_serial = 0;
// A placeholder `place` allocates on the backend's mesh, held by its id; 0 when the allocator refuses it.
template <typename Place>
static uint64_t metalium_test_dram_hold(ggml_backend_t backend, Place && place) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    try {
        std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> plug = place(mesh);
        const uint64_t id = ++g_metalium_test_dram_plug_serial;
        g_metalium_test_dram_plugs.emplace(id, std::move(plug));
        return id;
    } catch(const std::exception &) {
        return 0;
    }
}
extern "C" uint64_t ggml_backend_metalium_test_dram_plug(ggml_backend_t backend, size_t bytes_per_bank);
extern "C" uint64_t ggml_backend_metalium_test_dram_plug(ggml_backend_t backend, size_t bytes_per_bank) {
    return metalium_test_dram_hold(backend, [&](ttnn::MeshDevice * mesh) { return metalium_dram_plug(mesh, bytes_per_bank, mesh->num_dram_channels()); });
}
// The same placeholder top-down, as the command buffer slot and its fences are placed.
extern "C" uint64_t ggml_backend_metalium_test_dram_plug_top_down(ggml_backend_t backend, size_t bytes_per_bank);
extern "C" uint64_t ggml_backend_metalium_test_dram_plug_top_down(ggml_backend_t backend, size_t bytes_per_bank) {
    return metalium_test_dram_hold(backend, [&](ttnn::MeshDevice * mesh) {
        return metalium_dram_plug(mesh, bytes_per_bank, mesh->num_dram_channels(), /*bottom_up*/false);
    });
}
// A placeholder allocated as a [rows, cols] BFLOAT16 device tensor's buffer is, row-major or tiled: interleaved over the DRAM banks
// with `cores` 0, else width-sharded over the first `cores` of them with a [rows, cols] shard in each. And the DRAM alignment the
// allocator rounds every page and block to.
extern "C" uint64_t ggml_backend_metalium_test_dram_tensor(ggml_backend_t backend, size_t rows, size_t cols, bool tiled, size_t cores);
extern "C" uint64_t ggml_backend_metalium_test_dram_tensor(ggml_backend_t backend, size_t rows, size_t cols, bool tiled, size_t cores) {
    using namespace tt::tt_metal;
    return metalium_test_dram_hold(backend, [&](ttnn::MeshDevice * mesh) {
        const MemoryConfig memory = cores == 0 ? ttnn::DRAM_MEMORY_CONFIG
            : MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM,
                  ShardSpec(CoreRangeSet(CoreRange({0, 0}, {cores - 1, 0})), {(uint32_t)rows, (uint32_t)cols}, ShardOrientation::ROW_MAJOR));
        const TensorSpec spec(ttnn::Shape({1, 1, (uint32_t)rows, (uint32_t)(cols * std::max<size_t>(cores, 1))}),
                              TensorLayout(DataType::BFLOAT16, PageConfig(tiled ? Layout::TILE : Layout::ROW_MAJOR), memory));
        return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = spec.compute_packed_buffer_size_bytes()},
            distributed::DeviceLocalBufferConfig{.page_size = spec.compute_page_size_bytes(), .buffer_type = BufferType::DRAM,
                                                 .sharding_args = spec.compute_buffer_sharding_args()},
            mesh);
    });
}
// Test hook: an L1 placeholder on every bank, under the live L1 buffers, so that at most `budget` B of each bank stay above them;
// 0 frees it. Returns the budget a plan then reads, 0 when the allocator refused the placeholder.
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_metalium_test_l1_hold;
extern "C" size_t ggml_backend_metalium_test_hold_l1(ggml_backend_t backend, size_t budget);
extern "C" size_t ggml_backend_metalium_test_hold_l1(ggml_backend_t backend, size_t budget) {
    using namespace tt::tt_metal;
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    g_metalium_test_l1_hold.reset();
    const uint32_t l1_bank = static_cast<uint32_t>(mesh->allocator()->get_bank_size(BufferType::L1));
    const auto left = [&]() -> size_t { return ggml_metalium_l1_budget_above_tenants(l1_bank, metalium_l1_live_reserve(mesh)); };
    if (budget == 0 || left() <= budget) {
        return left();
    }
    const uint64_t alignment = mesh->allocator()->get_alignment(BufferType::L1);
    const uint64_t bytes = (left() - budget + alignment - 1) / alignment * alignment;
    try {
        g_metalium_test_l1_hold = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes * mesh->allocator()->get_num_banks(BufferType::L1)},
            distributed::DeviceLocalBufferConfig{.page_size = bytes, .buffer_type = BufferType::L1, .sharding_args = {},
                                                 .bottom_up = false},
            mesh);
    } catch(const std::exception &) {
        return 0;
    }
    return left();
}
extern "C" size_t ggml_backend_metalium_test_dram_alignment(ggml_backend_t backend);
extern "C" size_t ggml_backend_metalium_test_dram_alignment(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    return ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device()->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
}
// The free DRAM blocks per bank as the slot reads them, ascending: up to `capacity` of them as begin, end pairs in `ranges`;
// returns how many there are.
extern "C" size_t ggml_backend_metalium_test_dram_free_blocks(ggml_backend_t backend, uint64_t * ranges, size_t capacity);
extern "C" size_t ggml_backend_metalium_test_dram_free_blocks(ggml_backend_t backend, uint64_t * ranges, size_t capacity) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::MeshDevice * mesh = ((ggml_backend_metalium_context *)backend->context)->device->get_mesh_device().get();
    const std::vector<ggml_metalium_dram_range> free = metalium_dram_free_blocks(mesh);
    for(size_t i = 0; i < free.size() && i < capacity; i++) {
        ranges[2 * i] = free[i].begin;
        ranges[2 * i + 1] = free[i].end;
    }
    return free.size();
}
// The per-bank DRAM address a placeholder landed at (0 for an unknown id): a test lays the free list out with it.
extern "C" uint64_t ggml_backend_metalium_test_dram_plug_address(uint64_t plug);
extern "C" uint64_t ggml_backend_metalium_test_dram_plug_address(uint64_t plug) {
    const auto it = g_metalium_test_dram_plugs.find(plug);
    return it == g_metalium_test_dram_plugs.end() || it->second == nullptr ? 0 : (uint64_t)it->second->address();
}
extern "C" void ggml_backend_metalium_test_dram_release(uint64_t plug);
extern "C" void ggml_backend_metalium_test_dram_release(uint64_t plug) {
    if(plug == 0) {
        g_metalium_test_dram_plugs.clear();
    } else {
        g_metalium_test_dram_plugs.erase(plug);
    }
}
// The readbacks by route since the process started: through the device, and from the tile pages after the allocator or the
// allocation guard refused the device route's transient.
extern "C" void ggml_backend_metalium_readback_counters(ggml_backend_t backend, size_t * device_routes, size_t * page_fallbacks);
extern "C" void ggml_backend_metalium_readback_counters(ggml_backend_t backend, size_t * device_routes, size_t * page_fallbacks) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    if(device_routes != nullptr) *device_routes = g_metalium_readback_device_routes.load();
    if(page_fallbacks != nullptr) *page_fallbacks = g_metalium_readback_page_fallbacks.load();
}
// The readbacks of a sharded device tensor since the process started, each through its DRAM-interleaved copy.
extern "C" size_t ggml_backend_metalium_readback_sharded_count(void);
extern "C" size_t ggml_backend_metalium_readback_sharded_count(void) {
    return g_metalium_readback_sharded.load();
}
// Test hooks for the allocation guard: its counters over the process (guarded_oom=, guard_passthrough=, guard_unarmed=); the next
// `count` DRAM requests of at most `max_per_bank` B per bank it judges on this thread taken as refused; a guarded scope opened or
// closed on this thread.
extern "C" void ggml_backend_metalium_alloc_guard_state(size_t * guarded_oom, size_t * passthrough, size_t * unarmed);
extern "C" void ggml_backend_metalium_alloc_guard_state(size_t * guarded_oom, size_t * passthrough, size_t * unarmed) {
    const metalium_allocation_guard_counters & guard = g_metalium_allocation_guard;
    if(guarded_oom != nullptr) *guarded_oom = guard.guarded_oom.load();
    if(passthrough != nullptr) *passthrough = guard.passthrough.load();
    if(unarmed != nullptr) *unarmed = guard.unarmed.load();
}
extern "C" void ggml_backend_metalium_test_alloc_guard_refuse(size_t count, size_t max_per_bank);
extern "C" void ggml_backend_metalium_test_alloc_guard_refuse(size_t count, size_t max_per_bank) {
    metalium_allocation_guard_refuse(count, max_per_bank);
}
extern "C" void ggml_backend_metalium_test_alloc_guard_arm(bool armed);
extern "C" void ggml_backend_metalium_test_alloc_guard_arm(bool armed) {
    static thread_local std::optional<metalium_allocation_guard_scope> scope;
    if(armed) scope.emplace();
    else scope.reset();
}

// Test hook: the backend's running pass totals (the stats line's `passes:` counters) and its replay copy totals (`input copies=`,
// `producer copies=`), so a test can tell a replay from a recapture where the footprint alone cannot, and a copied input from one
// read in its anchor.
extern "C" void ggml_backend_metalium_trace_passes(ggml_backend_t backend, size_t * eager, size_t * captures, size_t * recaptures, size_t * replays,
        size_t * input_copies, size_t * producer_copies);
extern "C" void ggml_backend_metalium_trace_passes(ggml_backend_t backend, size_t * eager, size_t * captures, size_t * recaptures, size_t * replays,
        size_t * input_copies, size_t * producer_copies) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    if(eager != nullptr) *eager = runtime->eager_passes;
    if(captures != nullptr) *captures = runtime->captures;
    if(recaptures != nullptr) *recaptures = runtime->recaptures;
    if(replays != nullptr) *replays = runtime->replays;
    if(input_copies != nullptr) *input_copies = runtime->input_copies;
    if(producer_copies != nullptr) *producer_copies = runtime->producer_copies;
}

// Test hook, declared locally by test-metalium-moe-compute: the tensor-parallel splits (plans and shadows) of graphs the
// test has freed go, with the traces that read the shadows' buffer; a later graph plans again.
extern "C" void ggml_backend_metalium_test_drop_tp_splits(ggml_backend_t backend);
extern "C" void ggml_backend_metalium_test_drop_tp_splits(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    if(runtime->tp_arena != nullptr) {
        tt::tt_metal::distributed::Finish(runtime->mesh->mesh_command_queue());
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        metalium_trace_release_buffer(static_cast<const ggml_backend_metalium_buffer_context *>(runtime->tp_arena->context));
    }
    for(metalium_trace_compute_batch::split & split : runtime->compute_batch.splits) {
        split.tp.reset();
    }
    runtime->tp_splits.clear();
}

// Test hook: the backend's passes run eagerly once more before a capture (the stats line's `deferred=`).
extern "C" size_t ggml_backend_metalium_trace_deferred(ggml_backend_t backend);
extern "C" size_t ggml_backend_metalium_trace_deferred(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    return ((ggml_backend_metalium_context *)backend->context)->runtime->deferred_captures;
}
// Test hook: every eager pass leaves no reservation prediction, as a first pass that is not steady does, so a test reaches the
// deferral on any device.
bool g_metalium_test_trace_unpredicted = false;
extern "C" void ggml_backend_metalium_test_trace_unpredicted(bool unpredicted);
extern "C" void ggml_backend_metalium_test_trace_unpredicted(bool unpredicted) {
    g_metalium_test_trace_unpredicted = unpredicted;
}

// Test hook: the device operations this thread launches between a start and a stop, counted where tt-metal launches them: every
// program enqueued (one per device operation on one die), and the device operations whose type name holds `name_part`. The
// counter is a background processor (is_capture_processor false), so GraphTracker::is_enabled() is unchanged.
namespace {
class metalium_operation_counter final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override { return false; }
    void track_program(tt::tt_metal::Program * /*program*/, const tt::tt_metal::IDevice * /*device*/) override { ++programs; }
    void track_function_start(std::string_view name, std::span<tt::tt_metal::TrackedArgument> /*arguments*/) override {
        ++operations[std::string(name)];
    }
    size_t programs = 0;
    std::map<std::string, size_t> operations;
};
std::shared_ptr<metalium_operation_counter> g_metalium_operation_counter;

// GGML_METALIUM_OP_NAMES: for each program enqueued, the ttnn functions open at that moment (outermost first), so a node's
// programs name the ops that made them. A background processor like the counter above.
class metalium_op_name_recorder final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override { return false; }
    void track_function_start(std::string_view name, std::span<tt::tt_metal::TrackedArgument> /*arguments*/) override {
        stack.emplace_back(name);
    }
    void track_function_end() override { if(!stack.empty()) stack.pop_back(); }
    void track_function_end(const std::any & /*output_tensors*/) override { if(!stack.empty()) stack.pop_back(); }
    void track_program(tt::tt_metal::Program * /*program*/, const tt::tt_metal::IDevice * /*device*/) override {
        std::string path;
        for(const std::string & f : stack) path += (path.empty() ? "" : ">") + f;
        programs.push_back(path.empty() ? std::string("(no ttnn function)") : path);
    }
    std::vector<std::string> stack;
    std::vector<std::string> programs;
    int64_t first_id = 0;   // the device operation id counter at the node's start
};
std::shared_ptr<metalium_op_name_recorder> g_metalium_op_name_recorder;
}  // namespace

bool ggml_metalium_op_names_on() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_OP_NAMES");
    return on;
}

// Pushed for one node and popped after it (ggml_metalium_op_names_scope): GraphTracker pops the newest processor, so a
// processor left pushed across a pass would be the one the trace reservation's allocation log pops at the pass's end.
void ggml_metalium_op_names_node_begin() {
    if(g_metalium_op_name_recorder == nullptr) g_metalium_op_name_recorder = std::make_shared<metalium_op_name_recorder>();
    g_metalium_op_name_recorder->programs.clear();
    g_metalium_op_name_recorder->stack.clear();
    g_metalium_op_name_recorder->first_id = ttnn::CoreIDs::instance().get_device_operation_id();
    tt::tt_metal::GraphTracker::instance().push_processor(g_metalium_op_name_recorder);
}

void ggml_metalium_op_names_node_pop() {
    tt::tt_metal::GraphTracker::instance().pop_processor();
}

void ggml_metalium_op_names_node_end(const ggml_tensor * node, int index, bool capturing) {
    if(g_metalium_op_name_recorder == nullptr) return;
    std::string line = fmt::format("Metalium op names: {} {} {} [{},{},{},{}] {}{}", index, ggml_op_desc(node), node->name,
        node->ne[0], node->ne[1], node->ne[2], node->ne[3], g_metalium_op_name_recorder->programs.size(), capturing ? " capture" : "");
    // GGML_METALIUM_OP_NAMES_SRCS: the node's sources by name
    static const bool srcs = ggml_metalium_env_flag("GGML_METALIUM_OP_NAMES_SRCS");
    if(srcs) {
        line += " srcs";
        for(int j = 0; j < GGML_MAX_SRC && node->src[j] != nullptr; j++) line += fmt::format(" '{}'", node->src[j]->name);
    }
    // the device operation ids this node's programs took, [first, end) (the profiler reports runtime id = op id << 10)
    if(ggml_metalium_profile_programs_on()) {
        line += fmt::format(" ids {}-{}", g_metalium_op_name_recorder->first_id, ttnn::CoreIDs::instance().get_device_operation_id());
    }
    for(const std::string & p : g_metalium_op_name_recorder->programs) line += " | " + p;
    fmt::println(stderr, "{}", line);
}
bool ggml_metalium_profile_programs_on() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_PROFILE_PROGRAMS");
    return on;
}

// GGML_METALIUM_PROFILE_PROGRAMS (with TT_METAL_DEVICE_PROFILER=1, TT_METAL_PROFILER_MID_RUN_DUMP=1 and
// TT_METAL_PROFILER_CPP_POST_PROCESS=1): after each graph, reads the device profiler and prints one line per program with its
// runtime id (the node ids' device operation id), firmware start and end timestamps, kernel and firmware ns and core count.
void ggml_metalium_profile_programs_dump(ttnn::MeshDevice & mesh, int n_nodes) {
    tt::tt_metal::distributed::Finish(mesh.mesh_command_queue());
    tt::tt_metal::ReadMeshDeviceProfilerResults(mesh);
    const auto data = tt::tt_metal::experimental::GetLatestProgramsPerfData();
    size_t programs = 0;
    for(const auto & [chip, set] : data) programs += set.size();
    fmt::println(stderr, "Metalium program perf graph: nodes {} programs {}", n_nodes, programs);
    const auto result = [](const tt::tt_metal::experimental::ProgramAnalysisData & p, const char * key) {
        const auto it = p.program_analyses_results.find(key);
        return it == p.program_analyses_results.end() ? tt::tt_metal::experimental::ProgramSingleAnalysisResult{} : it->second;
    };
    for(const auto & [chip, set] : data) {
        for(const auto & p : set) {
            const auto fw = result(p, "DEVICE FW DURATION [ns]");
            fmt::println(stderr, "Metalium program perf: {} {} {} {} {} {} {} {}", chip, p.program_execution_uid.runtime_id,
                (int64_t) p.program_execution_uid.trace_id, fw.start_timestamp, fw.end_timestamp,
                result(p, "DEVICE KERNEL DURATION [ns]").duration, fw.duration, p.core_count);
        }
    }
}

// Test hook: the chips this process may open (TT_VISIBLE_DEVICES applied), read before the registry opens any, so a section that
// needs more chips than the host has skips without opening one.
extern "C" size_t ggml_backend_metalium_test_available_chips(void);
extern "C" size_t ggml_backend_metalium_test_available_chips(void) {
    return tt::tt_metal::GetNumAvailableDevices();
}

extern "C" void ggml_backend_metalium_test_count_operations_start(void);
extern "C" void ggml_backend_metalium_test_count_operations_start(void) {
    GGML_ASSERT(g_metalium_operation_counter == nullptr && "an operation count is already running");
    g_metalium_operation_counter = std::make_shared<metalium_operation_counter>();
    tt::tt_metal::GraphTracker::instance().push_processor(g_metalium_operation_counter);
}
extern "C" size_t ggml_backend_metalium_test_count_operations_stop(const char * name_part, size_t * named);
extern "C" size_t ggml_backend_metalium_test_count_operations_stop(const char * name_part, size_t * named) {
    GGML_ASSERT(g_metalium_operation_counter != nullptr && "no operation count is running");
    tt::tt_metal::GraphTracker::instance().pop_processor();
    size_t matched = 0;
    for(const auto & [name, count] : g_metalium_operation_counter->operations) {
        if(name_part != nullptr && name.find(name_part) != std::string::npos) {
            matched += count;
        }
    }
    if(named != nullptr) *named = matched;
    const size_t programs = g_metalium_operation_counter->programs;
    g_metalium_operation_counter.reset();
    return programs;
}

// The allocator's DRAM in use, as a total across the banks (its statistics are per bank; an interleaved buffer takes the same
// range in every bank).
uint64_t ggml_metalium_dram_allocated(ttnn::MeshDevice* mesh) {
    try {
        return (uint64_t)mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes * mesh->num_dram_channels();
    } catch(...) { return 0; }
}

// One line per capture under GGML_METALIUM_TRACE_MEM. `planned` and `largest` are the plan this capture was admitted on, `measured`
// the allocator's DRAM in use after the capture pass minus before it, `command` the command buffer it wrote, `reserve_planned` the
// reservation the plan charged it and `reserve_measured` what the reservation kept. The tag is `captured` for a trace kept and
// `tombstone` for the capture that measured its step over the bound. Every byte figure is a total across the banks.
void ggml_metalium_trace_mem_report(ttnn::MeshDevice* mesh, MetaliumBackendRuntime * runtime, const char* tag,
        uint64_t key, uint64_t planned, uint64_t largest, int64_t measured, uint32_t command,
        uint64_t reserve_planned, uint64_t reserve_measured, uint64_t command_planned) {
    if(!g_debug_flags.print_trace_mem) return;
    if(runtime == nullptr) return;

    std::unordered_set<uint64_t> seen;
    auto buf_bytes = [&](const std::shared_ptr<ttnn::Tensor>& t) -> uint64_t {
        if(!t || t->storage_type() != ttnn::StorageType::DEVICE) return 0;
        try {
            uint64_t addr = (uint64_t)t->buffer()->address();
            if(!seen.insert(addr).second) return 0; // already counted this buffer
            return (uint64_t)t->buffer()->size();
        } catch(...) { return 0; }
    };

    size_t n_traces = 0, n_nodes_pinned = 0;
    uint64_t node_bytes = 0, io_bytes = 0, reserved_bytes = 0;
    for(auto& kv : runtime->trace_exec_states) {
        if(!kv.second.captured) continue;
        n_traces++;
        reserved_bytes += kv.second.reserved_bytes;
        for(auto& nt : kv.second.node_tensors) {
            if(nt) { n_nodes_pinned++; node_bytes += buf_bytes(nt); }
        }
        for(auto& pin : kv.second.pin_plan) io_bytes += buf_bytes(pin.anchor);
    }

    uint64_t dram_alloc = 0, dram_free = 0;
    try {
        auto s = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        const uint64_t banks = mesh->num_dram_channels();
        dram_alloc = (uint64_t)s.total_allocated_bytes * banks;
        dram_free  = (uint64_t)s.total_free_bytes * banks;
    } catch(...) {}

    size_t program_entries = 0;
    uint64_t program_bytes = 0, program_flushes = 0;
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        if(const auto it = g_metalium_program_caches.find(mesh); it != g_metalium_program_caches.end()) {
            program_entries = mesh->num_program_cache_entries();
            program_bytes = metalium_program_cache_dram_bytes(mesh, it->second);
            program_flushes = it->second.bound.flushes;
        }
    }

    const double MB = 1024.0 * 1024.0;
    GGML_LOG_DEBUG(
        "[trace-mem %-10s] key=%016" PRIx64 " DRAM alloc=%.1fMB free=%.1fMB | traces=%zu | "
        "pinned-intermediates: nodes=%zu bytes=%.1fMB | pinned-IO: bytes=%.1fMB | reserved: bytes=%.1fMB | "
        "capture: planned=%" PRIu64 " largest=%" PRIu64 " measured=%" PRId64 " command=%u command_planned=%" PRIu64 " | "
        "reserve: planned=%" PRIu64 " measured=%" PRIu64 " | program-cache: entries=%zu bytes=%.1fMB flushes=%" PRIu64 "\n",
        tag, key, dram_alloc / MB, dram_free / MB, n_traces,
        n_nodes_pinned, node_bytes / MB, io_bytes / MB, reserved_bytes / MB,
        planned, largest, measured, command, command_planned, reserve_planned, reserve_measured,
        program_entries, program_bytes / MB, program_flushes);
}
