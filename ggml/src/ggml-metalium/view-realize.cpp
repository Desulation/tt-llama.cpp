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
#include <map>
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

// The device rows of a result held as rows ([1, 1, rows, width]: an SSM_SCAN or a GATED_DELTA_NET result); null for any
// other tensor. A view of whole rows reads them, the store write-back folds them, get_tensor reads them in ggml's order.
std::shared_ptr<ttnn::Tensor> metalium_row_held_rows(const ggml_tensor * tensor)
{
    const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
    return meta != nullptr && meta->row_held ? meta->tensor : nullptr;
}

// The whole device reads of a result held as rows: each one rebuilds its flat form.
static std::atomic<size_t> g_held_flat_reads;

// Test hook outside ggml-metalium.h (tests/metalium/cpp/test-metalium-kv-cache.cpp): the whole device reads so far.
extern "C" size_t ggml_backend_metalium_held_flat_reads(void);
extern "C" size_t ggml_backend_metalium_held_flat_reads(void) {
    return g_held_flat_reads.load();
}

// The dtype a view of a recurrent result leaves in; the result itself stays FLOAT32 for the state rows the write-back
// copies. GATED_DELTA_NET output rows leave in the device's F32 mapping. SSM_SCAN y rows leave FLOAT32 where the device
// widens a mixed float pair to FLOAT32 (Blackhole) and in the device's F32 mapping where it does not (Wormhole).
static ttnn::Tensor metalium_recurrent_view_dtype(ttnn::Tensor view, const ggml_tensor * storage, const ggml_tensor * tensor)
{
    if(view.dtype() == tt::tt_metal::DataType::FLOAT32 && (ggml_metalium_gdn_view_takes_output_rows(storage, tensor) ||
       (view.device()->arch() != tt::ARCH::BLACKHOLE && ggml_metalium_ssm_scan_view_takes_output_rows(storage, tensor)))) {
        return ttnn::typecast(view, ggml2tt_type(tensor->type, view.device()->arch()));
    }
    return view;
}

// The first k columns of every row of a tile-padded row set: ttnn::narrow where the DRAM pages allow it, else the slice
// the view planner issues (a non-tile-aligned end goes back through ROW_MAJOR). A bare ttnn::narrow on a TILE width
// refuses any k that is not a multiple of 32, which is every router's k.
ttnn::Tensor metalium_first_columns(const ttnn::Tensor& rows, int64_t k) {
    const auto shape = rows.logical_shape();
    const uint32_t rank = shape.rank();
    if(rank == 0 || k >= shape[-1]) {
        return rows;
    }
    ttsl::SmallVector<uint32_t> begins(rank, 0), ends(rank, 0), step(rank, 1);
    for(uint32_t i = 0; i < rank; ++i) {
        ends[i] = shape[i];
    }
    ends[rank - 1] = (uint32_t)k;
    return ggml_metalium_narrow_or_slice(rows, rank - 1, 0, (uint32_t)k, begins, ends, step);
}

// tt-metal's permute and transpose widen a BFLOAT8_B operand to BFLOAT16 before moving its tiles but not a BFLOAT4_B
// one, whose tiles come out scrambled; every BFLOAT4_B value is exact in BFLOAT16.
ttnn::Tensor metalium_tile_movable(const ttnn::Tensor & t) {
    return t.dtype() == tt::tt_metal::DataType::BFLOAT4_B ? ttnn::typecast(t, tt::tt_metal::DataType::BFLOAT16) : t;
}

std::shared_ptr<ttnn::Tensor> realize_ggml_handoff(const ggml_tensor* tensor)
{
    const auto * meta = static_cast<const ggml_tensor_extra_metalium*>(tensor->extra);
    return meta != nullptr && meta->l1_handoff != nullptr ? meta->l1_handoff : realize_ggml_view(tensor);
}

std::shared_ptr<ttnn::Tensor> realize_ggml_handoff_as(const ggml_tensor* tensor, const tt::tt_metal::MemoryConfig& layout)
{
    auto * meta = tensor != nullptr ? static_cast<ggml_tensor_extra_metalium*>(tensor->extra) : nullptr;
    if(meta == nullptr) {
        return nullptr;
    }
    for(const std::shared_ptr<ttnn::Tensor> & held : meta->l1_handoff_copies) {
        if(held->memory_config() == layout) {
            g_l1_handoff_counts[1]++;
            return held;
        }
    }
    if(meta->l1_handoff == nullptr) {
        return nullptr;
    }
    if(meta->l1_handoff->memory_config() == layout) {
        g_l1_handoff_counts[1]++;
        return meta->l1_handoff;
    }
    meta->l1_handoff_copies.push_back(std::make_shared<ttnn::Tensor>(ttnn::to_memory_config(*meta->l1_handoff, layout)));
    g_l1_handoff_counts[3]++;
    return meta->l1_handoff_copies.back();
}

// A result held head-major alone turned token-major [1, T, H, D] for a reader that takes ggml's order: once.
void metalium_heads_major_materialize(ggml_tensor_extra_metalium * meta)
{
    if(meta != nullptr && meta->heads_major != nullptr && meta->tensor == nullptr) {
        if(metalium_heads_gain(meta) != 0.0f) {
            GGML_ABORT("metalium: a query that carries the attention's scale is read outside its attention");
        }
        meta->tensor = std::make_shared<ttnn::Tensor>(ttnn::transpose(*meta->heads_major, 1, 2));
    }
    // hyper-connection streams held as their token rows alone turned into [1, T, hc, n_embd]: once
    if(meta != nullptr && meta->streams_rows != nullptr && meta->tensor == nullptr) {
        const ttnn::Shape rows = meta->streams_rows->logical_shape();
        meta->tensor = std::make_shared<ttnn::Tensor>(ttnn::reshape(*meta->streams_rows,
            ttnn::Shape({1, rows[2], meta->streams_hc, rows[3] / meta->streams_hc})));
    }
}

// Values a fusion root hands one of its inert nodes' readers while it runs that reader itself: the reader's realize of
// the node returns them.
std::unordered_map<const ggml_tensor *, std::shared_ptr<ttnn::Tensor>> g_realize_handed;

void ggml_metalium_store_expert_slab(ggml_tensor_extra_metalium * meta, ttnn::Tensor slab)
{
    if(meta->trace_anchor) {
        const ttnn::Shape shape = slab.logical_shape();
        ggml_metalium_store_tensor(meta, ttnn::reshape(slab, ttnn::Shape({1, 1, shape[1], shape[3]})));
        return;
    }
    ggml_metalium_store_tensor(meta, std::move(slab));
    meta->expert_slab = true;
}

// A product held in slab form that a reader outside the path reads: its ggml-shaped tensor, [1, 1, k, N].
static void metalium_expert_slab_materialize(const ggml_tensor * tensor)
{
    for(const ggml_tensor * t : std::array<const ggml_tensor *, 2>{tensor, tensor->view_src}) {
        auto * meta = t != nullptr ? static_cast<ggml_tensor_extra_metalium *>(t->extra) : nullptr;
        if(meta != nullptr && meta->expert_slab && meta->tensor != nullptr) {
            ggml_metalium_store_tensor(meta, ttnn::reshape(*meta->tensor, ttnn::Shape({static_cast<uint32_t>(t->ne[3]),
                static_cast<uint32_t>(t->ne[2]), static_cast<uint32_t>(t->ne[1]), static_cast<uint32_t>(t->ne[0])})));
        }
    }
}

std::shared_ptr<ttnn::Tensor> realize_ggml_view(const ggml_tensor* tensor)
{
    if(!g_realize_handed.empty()) {
        if(const auto it = g_realize_handed.find(tensor); it != g_realize_handed.end()) {
            return it->second;
        }
    }
    metalium_expert_slab_materialize(tensor);
    ggml_tensor_extra_metalium* meta = static_cast<ggml_tensor_extra_metalium*>(tensor->extra);
    // an attention rotation holding its q head-major ([1, H, T, D]) is read in its own [n, rows] shape: the same element order
    if(meta != nullptr && tensor->op == GGML_OP_MUL_MAT && meta->heads_major != nullptr && meta->tensor == nullptr) {
        meta->tensor = std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(ttnn::transpose(*meta->heads_major, 1, 2), tensor));
    }
    metalium_heads_major_materialize(meta);
    if(meta != nullptr && meta->l1_handoff != nullptr && meta->tensor == meta->l1_handoff) {
        // a reader that takes DRAM interleaved: one copy, kept for the handoff's other such readers
        meta->tensor = std::make_shared<ttnn::Tensor>(ttnn::to_memory_config(*meta->l1_handoff, ttnn::DRAM_MEMORY_CONFIG));
        g_l1_handoff_counts[2]++;
    }
    // An alias initialized before a graph adopted its root reaches the cache by lineage.
    if(const std::shared_ptr<MetaliumKvCacheState> kv_state = metalium_kv_state(tensor)) {
        std::shared_ptr<ttnn::Tensor> kv_view = metalium_realize_kv_view(tensor);
        if(kv_view == nullptr) {
            const MetaliumKvCacheState & state = *kv_state;
            const ggml_metalium_kv_view_plan plan = ggml_metalium_kv_plan_view(tensor, state.geometry);
            metalium_log(GGML_LOG_LEVEL_ERROR,
                "Metalium KV cache: cannot realize {} '{}': {}; ne=[{}, {}, {}, {}] nb=[{}, {}, {}, {}] view_offs={} "
                "root layout={} head_dim={} head_count={} capacity={} stream_count={}",
                ggml_op_name(tensor->op), tensor->name,
                plan.ok ? "a head_dim window is rotated in place by the K-shift, not read" : ggml_metalium_kv_result_name(plan.reason),
                tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3], tensor->view_offs,
                static_cast<uint32_t>(state.geometry.layout), state.geometry.head_dim, state.geometry.head_count,
                state.geometry.capacity, state.geometry.stream_count);
            GGML_ASSERT(false && "unsupported Metalium KV-cache reader view");
        }
        GGML_ASSERT(ggml_tt_tensors_shape_equal(tensor, *kv_view));
        return kv_view;
    }
    // A consumer that needs the canonical layout of a row-folded tensor gets it unfolded on demand.
    if(meta != nullptr && meta->is_row_folded()) {
        return std::make_shared<ttnn::Tensor>(ggml_metalium_row_unfold(*meta->row_folded));
    }
    if(meta != nullptr && meta->topk_prefix > 0) {
        GGML_ABORT("metalium: ARGSORT '%s' holds the %lld-column prefix of its order (GGML_METALIUM_TOPK_IDS); "
                   "only its prefix views read it", tensor->name, (long long) meta->topk_prefix);
    }
    auto res = realize_ggml_view_impl(tensor);
    if(!ggml_tt_tensors_shape_equal(tensor, *res)) {
        GGML_LOG_ERROR("Shape mismatch between TTNN and GGML after view op %s\n  Result: %s\n  GGML expecting: %lld %lld %lld %lld\n",
            ggml_op_name(tensor->op), fmt::format("{}", res->logical_shape()).c_str(),
            (long long) tensor->ne[3], (long long) tensor->ne[2], (long long) tensor->ne[1], (long long) tensor->ne[0]);
        GGML_ASSERT(ggml_tt_tensors_shape_equal(tensor, *res));
    }
    return res;
}

// GGML_METALIUM_HEAD_SPLIT: unset follows the path verdict, 1 takes every head split the form admits, 0 keeps
// ttnn::reshape. Any other value aborts.
static ggml_metalium_arch_switch metalium_head_split_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_HEAD_SPLIT");
    return setting;
}

// GGML_METALIUM_ONE_ROW_HEADS: unset follows the one_row_heads verdict, 1 takes the one-tile-row head splits below, 0 keeps
// the row-moving split and the transpose. Any other value aborts.
static ggml_metalium_arch_switch metalium_one_row_heads_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_ONE_ROW_HEADS");
    return setting;
}

static bool metalium_one_row_heads_on(const ttnn::Tensor & src)
{
    const char * refusal = nullptr;
    return ggml_metalium_one_row_heads_admits(metalium_one_row_heads_switch(), metalium_device_admission(src.device()), &refusal);
}

// A RESHAPE between [1, 1, S, H x D] and [1, S, H, D] (S and D tile multiples, DRAM interleaved BFLOAT16 or FLOAT32
// TILE): the [S, H x D] tile grid is the [H, S, D] one with each run of D / 32 tiles moved whole, so the split is a
// tile-page copy to [1, H, S, D] and a transpose of dims 1 and 2, the join the transpose and the copy back. With S within
// one tile row the head-major split is a view of the same pages (one_row_heads). nullopt for any other reshape.
std::optional<ttnn::Tensor> metalium_head_split_reshape(const ttnn::Tensor & src, const ggml_tensor * tensor,
                                                               bool head_major)
{
    using namespace tt::tt_metal;
    if(src.storage_type() != ttnn::StorageType::DEVICE || src.layout() != Layout::TILE || src.is_sharded() ||
       src.memory_config().buffer_type() != BufferType::DRAM || src.logical_shape().rank() != 4 ||
       (src.dtype() != DataType::BFLOAT16 && src.dtype() != DataType::FLOAT32)) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const uint32_t D = (uint32_t) tensor->ne[0], tile = tt::constants::TILE_HEIGHT;
    const bool split = ggml_n_dims(tensor) == 3 && in[0] == 1 && in[1] == 1 && tensor->ne[2] == in[2] && tensor->ne[1] > 1 &&
        (uint64_t) tensor->ne[0] * tensor->ne[1] == in[3];
    const bool join = ggml_n_dims(tensor) == 2 && in[0] == 1 && in[2] > 1 && tensor->ne[1] == in[1] &&
        (uint64_t) in[2] * in[3] == (uint64_t) tensor->ne[0];
    const uint32_t S = split ? in[2] : in[1], H = split ? (uint32_t) tensor->ne[1] : in[2], head = split ? D : in[3];
    if(split && head_major && S < tile && head % tile == 0 && metalium_one_row_heads_on(src)) {
        return metalium_one_row_tile_view(src, ttnn::Shape({1, H, S, head}));
    }
    if((!split && !join) || S % tile != 0 || head % tile != 0) {
        return std::nullopt;
    }
    const char * refusal = nullptr;
    if(!ggml_metalium_head_split_admits(metalium_head_split_switch(), metalium_device_admission(src.device()), &refusal)) {
        return std::nullopt;
    }
    if(split) {
        ttnn::Tensor heads = ttnn::create_device_tensor(
            TensorSpec(ttnn::Shape({1, H, S, head}), TensorLayout(src.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            src.device());
        ttggml::copy_tile_blocks_transposed(src, heads, S / tile, H, head / tile);
        return head_major ? heads : ttnn::transpose(heads, 1, 2);
    }
    if(head_major) {
        return std::nullopt;
    }
    const ttnn::Tensor heads = ttnn::transpose(src, 1, 2);
    ttnn::Tensor rows = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, S, H * head}), TensorLayout(src.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        src.device());
    ttggml::copy_tile_blocks_transposed(heads, rows, H, S / tile, head / tile);
    return rows;
}

// A tensor of one tile row read in another grouping of its columns: [1, A, S, B] as [1, C, S, E] with A x B = C x E, S at
// most a tile's rows and B, E tile multiples (DRAM interleaved TILE). Page p holds columns [32 p, 32 p + 32) of the
// flattened (A, B) row in both, so head-major [1, H, S, D] and token rows [1, 1, S, H x D] are the same pages in the same
// order: a view of the same buffer, valid while src's buffer lives. nullopt for any other tensor or shape.
std::optional<ttnn::Tensor> metalium_one_row_tile_view(const ttnn::Tensor & src, const ttnn::Shape & to)
{
    using namespace tt::tt_metal;
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    if(src.storage_type() != ttnn::StorageType::DEVICE || src.layout() != Layout::TILE || src.is_sharded() ||
       src.memory_config().buffer_type() != BufferType::DRAM || src.logical_shape().rank() != 4 || to.rank() != 4 ||
       src.padded_shape()[-2] != tile) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const auto out = to.to_array_4D();
    if(in[0] != 1 || out[0] != 1 || in[2] != out[2] || in[3] % tile != 0 || out[3] % tile != 0 ||
       (uint64_t) in[1] * in[3] != (uint64_t) out[1] * out[3]) {
        return std::nullopt;
    }
    return src.reshape(to, ttnn::Shape({1, out[1], tile, out[3]}));
}

// One whole row r > 0 of a row set with fewer rows than a tile ([1, 1, R, W], W a tile multiple: a depth mix's q slices at
// one token): every row moved to its own tile by one row-moving program ([1, R, 1, W]) and row r taken as a DRAM-page
// view where the banks allow it. ttnn::slice of row r > 0 untilizes, slices and tilizes. Row 0 keeps the tile slice, one
// program. GGML_METALIUM_DECODE_ROW_PICK=0 keeps the slice. nullopt for any other view.
static std::optional<ttnn::Tensor> metalium_pick_decode_row(const ttnn::Tensor & src, uint64_t row)
{
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_DECODE_ROW_PICK", true);
    if(!on || src.logical_shape().rank() != 4) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const uint32_t R = in[2], W = in[3];
    // Inkling 2's shapes, the ones its runs cover: at most 5 rows of 2304
    if(in[0] != 1 || in[1] != 1 || R < 2 || R > 5 || W != 2304 || row == 0 || row >= R || !metalium_head_rows_taken(src)) {
        return std::nullopt;
    }
    metalium_log_once(fmt::format("decode_row_pick: row of {} rows of {} by one row-moving program", R, W));
    const uint32_t r = (uint32_t) row;
    const ttnn::Tensor spread = ttggml::split_head_rows(src, 1, W, 0, W);   // [1, R, 1, W]
    const ttsl::SmallVector<uint32_t> begins{0, r, 0, 0}, ends{1, r + 1, 1, W}, step{1, 1, 1, 1};
    return ggml_metalium_narrow_or_slice(spread, 1, r, 1, begins, ends, step);
}

// A per-head column range of a fused projection ([1, 1, S, H x D] storage read as [1, S, H, D], the view's slice on D
// alone at tile edges, S and D tile multiples, H > 1; DRAM interleaved BFLOAT16 or FLOAT32 TILE) by one tile-run gather
// of the range's pages: head-major [1, H, S, Dv] (`head_major`), or token-major [1, 1, S, H x Dv] for a contiguous copy.
// S within one tile row (one_row_heads) gathers one tile row; whole heads head-major are then a view of the same pages.
// ttnn::reshape into [1, S, H, D] would re-tile every row with H padded to the tile. nullopt for any other frame.
std::optional<ttnn::Tensor> metalium_head_split_view(const ttnn::Tensor & src, const MetaliumPackedViewPlan & plan, bool head_major)
{
    using namespace tt::tt_metal;
    if(src.storage_type() != ttnn::StorageType::DEVICE || src.layout() != Layout::TILE || src.is_sharded() ||
       src.memory_config().buffer_type() != BufferType::DRAM || src.logical_shape().rank() != 4 ||
       (src.dtype() != DataType::BFLOAT16 && src.dtype() != DataType::FLOAT32)) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    const uint32_t S = plan.shape[1], H = plan.shape[2], D = plan.shape[3];
    const bool whole_rows = plan.start[0] == 0 && plan.end[0] == plan.shape[0] && plan.start[1] == 0 && plan.end[1] == S &&
        plan.start[2] == 0 && plan.end[2] == H && plan.step[0] == 1 && plan.step[1] == 1 && plan.step[2] == 1 && plan.step[3] == 1;
    const bool one_row = S < tile;
    if(plan.shape[0] != 1 || in[0] != 1 || in[1] != 1 || in[2] != S || (uint64_t) H * D != in[3] || H < 2 ||
       (S % tile != 0 && !one_row) || D % tile != 0 || !whole_rows || plan.start[3] % tile != 0 || plan.end[3] % tile != 0 ||
       plan.end[3] <= plan.start[3]) {
        return std::nullopt;
    }
    const char * refusal = nullptr;
    if(one_row ? !metalium_one_row_heads_on(src)
               : !ggml_metalium_head_split_admits(metalium_head_split_switch(), metalium_device_admission(src.device()), &refusal)) {
        return std::nullopt;
    }
    const uint32_t Dv = plan.end[3] - plan.start[3], rows = one_row ? 1 : S / tile, head_tiles = D / tile, run = Dv / tile;
    if(one_row && head_major && Dv == D) {
        return metalium_one_row_tile_view(src, ttnn::Shape({1, H, S, D}));
    }
    metalium_log_once(fmt::format("head_split_tiles: {} gather of a per-head view, {} heads x columns [{}, {}) of {}",
        head_major ? "head-major" : "token-major", H, plan.start[3], plan.end[3], D));
    ttnn::Tensor out = ttnn::create_device_tensor(
        TensorSpec(head_major ? ttnn::Shape({1, H, S, Dv}) : ttnn::Shape({1, 1, S, H * Dv}),
                   TensorLayout(src.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        src.device());
    if(head_major) {
        ttggml::copy_tile_runs_gathered(src, out, plan.start[3] / tile, H, rows, head_tiles, H * head_tiles, run);
    } else {
        ttggml::copy_tile_runs_gathered(src, out, plan.start[3] / tile, rows, H, H * head_tiles, head_tiles, run);
    }
    return out;
}

// A per-head column range of a fused projection with fewer tokens than a tile's rows ([1, 1, S, H x D] storage read as
// [1, S, H, D], the view's slice on D alone at tile edges, H > 1): the sliced frame [1, S, H, Dv] by one row-moving
// program; or, `flat`, the contiguous copy [1, 1, S, H x Dv] by one gather of the heads' tile runs. nullopt for any other
// frame.
static std::optional<ttnn::Tensor> metalium_head_rows_view(const ttnn::Tensor & src, const MetaliumPackedViewPlan & plan,
                                                           bool flat = false)
{
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    if(src.logical_shape().rank() != 4) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const uint32_t S = plan.shape[1], H = plan.shape[2], D = plan.shape[3];
    const bool whole_rows = plan.start[0] == 0 && plan.end[0] == plan.shape[0] && plan.start[1] == 0 && plan.end[1] == S &&
        plan.start[2] == 0 && plan.end[2] == H && plan.step[0] == 1 && plan.step[1] == 1 && plan.step[2] == 1 && plan.step[3] == 1;
    if(plan.shape[0] != 1 || in[0] != 1 || in[1] != 1 || in[2] != S || (uint64_t) H * D != in[3] || H < 2 || S >= tile ||
       D % tile != 0 || !whole_rows || plan.start[3] % tile != 0 || plan.end[3] % tile != 0 || plan.end[3] <= plan.start[3] ||
       !metalium_head_rows_taken(src)) {
        return std::nullopt;
    }
    metalium_log_once(fmt::format("decode_head_rows: {} per-head view of {} tokens, {} heads x columns [{}, {}) of {}",
        flat ? "contiguous" : "head-split", S, H, plan.start[3], plan.end[3], D));
    if(!flat) {
        return ttggml::split_head_rows(src, H, D, plan.start[3], plan.end[3] - plan.start[3]);
    }
    using namespace tt::tt_metal;
    const uint32_t Dv = plan.end[3] - plan.start[3], head_tiles = D / tile, run = Dv / tile;
    ttnn::Tensor out = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, S, H * Dv}), TensorLayout(src.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        src.device());
    ttggml::copy_tile_runs_gathered(src, out, plan.start[3] / tile, 1, H, H * head_tiles, head_tiles, run);
    return out;
}

// A contiguous copy [H x Dv, S] of a per-head view [Dv, H, S] of a fused projection's storage as one token-major
// gather, not the view's head-major frame turned token-major and re-tiled. nullopt for any other copy.
std::optional<ttnn::Tensor> metalium_head_view_rows(const ggml_tensor * dst)
{
    const ggml_tensor * view = dst->src[0];
    if(dst->op != GGML_OP_CONT || view == nullptr || view->op != GGML_OP_VIEW || view->view_src == nullptr ||
       dst->type != view->type || !ggml_is_contiguous(dst) || ggml_n_dims(dst) != 2 || ggml_n_dims(view) != 3 ||
       dst->ne[0] != view->ne[0] * view->ne[1] || dst->ne[1] != view->ne[2]) {
        return std::nullopt;
    }
    const ggml_tensor * storage = view->view_src;
    if(metalium_plan_slice_view(storage, view).has_value()) {
        return std::nullopt;
    }
    const std::optional<MetaliumPackedViewPlan> plan = metalium_plan_packed_view(storage, view);
    if(!plan.has_value()) {
        return std::nullopt;
    }
    const std::shared_ptr<ttnn::Tensor> parent = realize_ggml_view(storage);
    if(parent->logical_shape() == ttnn::Shape(plan->shape)) {
        return std::nullopt;
    }
    if(std::optional<ttnn::Tensor> rows = metalium_head_rows_view(*parent, *plan, true)) {
        return rows;
    }
    return metalium_head_split_view(*parent, *plan, false);
}

std::shared_ptr<ttnn::Tensor> realize_ggml_view_impl(const ggml_tensor* tensor)
{
    // TTNN has no view operation: this extracts the data from the source tensor into a new tensor separate from it. Do
    // not call it eagerly.
    ggml_tensor* src0 = tensor->src[0];
    ggml_op op = tensor->op;


    if(op == GGML_OP_TRANSPOSE) {
        auto parent = realize_ggml_view(src0);
        auto res = ttnn::transpose(metalium_tile_movable(*parent), -2, -1);
        return std::make_shared<ttnn::Tensor>(res);
    }
    if(op == GGML_OP_VIEW) {
        // A view addresses the bytes of its storage tensor (view_src); view_offs is relative to it, and src0 may be an
        // intermediate view with another shape, so index math uses the storage.
        const ggml_tensor* storage = tensor->view_src;
        // A storage held as rows on the device (an SSM_SCAN result, a GATED_DELTA_NET result): a contiguous view of whole
        // rows that are one range of held rows takes them as a row range and reshapes, instead of the flat form. Any other
        // view of it reads the flat form below.
        if(const std::shared_ptr<ttnn::Tensor> held_rows = metalium_row_held_rows(storage);
           held_rows != nullptr && ggml_is_contiguous(tensor)) {
            const ggml_tensor_extra_metalium * held_meta = static_cast<const ggml_tensor_extra_metalium *>(storage->extra);
            const uint32_t width = held_rows->logical_shape()[3];
            const ggml_metalium_held_rows held{width, held_rows->logical_shape()[2], held_meta->held_rotation};
            const uint64_t off_e = metalium_view_offset_elements(storage, tensor->view_offs);
            const uint64_t len_e = (uint64_t) ggml_nelements(tensor);
            // A fused program's store form holds the y / output rows alone; only the inert write-back CPY views the state.
            GGML_ASSERT((!held_meta->state_in_store || off_e + len_e <= (uint64_t) held.rows * width) &&
                        "metalium: a view reads the state rows of a fused SSM_SCAN or GDN result, which live in the recurrent store");
            GGML_ASSERT((!held_meta->output_rows_unwritten || off_e >= (uint64_t) held.rotation * width) &&
                        "metalium: a view reads the output rows of a GDN result its gated-norm root reads head-major");
            const std::optional<int64_t> first = off_e % width == 0 && len_e % width == 0
                ? ggml_metalium_held_first_row(held, (int64_t) (off_e / width), (int64_t) (len_e / width)) : std::nullopt;
            if(first.has_value()) {
                const std::array<uint32_t, GGML_MAX_DIMS> rstart{0, 0, (uint32_t) *first, 0};
                const std::array<uint32_t, GGML_MAX_DIMS> rend{1, 1, (uint32_t) (*first + len_e / width), width};
                const std::array<uint32_t, GGML_MAX_DIMS> rstep{1, 1, 1, 1};
                return std::make_shared<ttnn::Tensor>(metalium_recurrent_view_dtype(
                    reshape_tt_tensor_into_ggml(ggml_metalium_narrow_single_dim_or_slice(*held_rows, rstart, rend, rstep), tensor),
                    storage, tensor));
            }
        }
        // An ARGSORT that stored only the k-column prefix of its order is read by its prefix views alone.
        if(const ggml_tensor_extra_metalium * storage_meta = (const ggml_tensor_extra_metalium*) storage->extra;
           storage_meta != nullptr && storage_meta->topk_prefix > 0) {
            GGML_ASSERT(ggml_metalium_is_row_prefix_view(tensor, storage) && tensor->ne[0] <= storage_meta->topk_prefix &&
                        "metalium: a reader of a prefix-stored ARGSORT is not one of its prefix views");
            if(tensor->ne[0] == storage_meta->topk_prefix) {
                return storage_meta->tensor;
            }
            return std::make_shared<ttnn::Tensor>(metalium_first_columns(*storage_meta->tensor, tensor->ne[0]));
        }
        std::shared_ptr<ttnn::Tensor> parent = realize_ggml_view(storage);
        std::array dst_size = std::to_array(tensor->ne);
        std::array dst_stride = std::to_array(tensor->nb);
        std::array src_size = std::to_array(storage->ne);
        std::array src_stride = std::to_array(storage->nb);
        size_t offset = tensor->view_offs;

        // Fast path: the view is a no-op
        if(dst_size == src_size && dst_stride == src_stride && offset == 0) {
            return parent;
        }
        // One whole row of a row set with fewer rows than a tile (a depth mix's q slice at one token)
        if(ggml_is_contiguous(tensor) && storage->ne[0] == tensor->ne[0] && ggml_nelements(tensor) == tensor->ne[0] &&
           ggml_is_contiguous(storage) && offset % storage->nb[1] == 0) {
            if(std::optional<ttnn::Tensor> picked = metalium_pick_decode_row(*parent, offset / storage->nb[1])) {
                return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*picked, tensor));
            }
        }
        // Slice bounds in TTNN dimension order (GGML dimensions reversed).
        std::array<uint32_t, GGML_MAX_DIMS> start{};
        std::array<uint32_t, GGML_MAX_DIMS> end{};
        std::array<uint32_t, GGML_MAX_DIMS> step{1, 1, 1, 1};
        const std::optional<MetaliumRowBlockViewPlan> row_block_plan = metalium_plan_row_block_view(storage, tensor);
        const std::optional<MetaliumSliceViewPlan> slice_plan = metalium_plan_slice_view(storage, tensor);
        const std::optional<MetaliumPackedViewPlan> packed_plan = slice_plan.has_value()
            ? std::nullopt : metalium_plan_packed_view(storage, tensor);
        const std::optional<MetaliumPermutedViewPlan> permuted_plan = slice_plan.has_value() || packed_plan.has_value()
            ? std::nullopt : metalium_plan_permuted_view(storage, tensor);
        if (row_block_plan.has_value()) {
            start = {0, 0, row_block_plan->row_begin, row_block_plan->column_start};
            end = {
                1,
                1,
                row_block_plan->row_begin + row_block_plan->row_count,
                row_block_plan->column_start + row_block_plan->column_count,
            };
        } else if (slice_plan.has_value()) {
            std::reverse_copy(slice_plan->start.begin(), slice_plan->start.end(), start.begin());
            std::reverse_copy(slice_plan->end.begin(), slice_plan->end.end(), end.begin());
            std::reverse_copy(slice_plan->step.begin(), slice_plan->step.end(), step.begin());
        }
        ttnn::Tensor res;

        // A packed row block is a valid non-contiguous view: slice the selected columns in every parent row, then reshape.
        if (row_block_plan.has_value()) {
            // The plan addresses rows of the row-flattened storage; a higher-dimensional realization is reshaped to
            // [1, 1, S T, W] first.
            const auto pshape = parent->logical_shape();
            GGML_ASSERT(pshape.rank() == 4 && parent->storage_type() == ttnn::StorageType::DEVICE);
            const uint32_t rows = pshape[0] * pshape[1] * pshape[2];
            GGML_ASSERT(rows == row_block_plan->parent_rows && pshape[3] == row_block_plan->parent_width &&
                "metalium: realized storage shape differs from its GGML shape");
            // A column range of every row that keeps the storage's row dimensions (the gate and up halves of a fused
            // gate_up), with the expert-groups form on: the storage's last dimension is sliced where it stands, avoiding a
            // copy of every tile.
            const bool every_row = row_block_plan->row_begin == 0 && row_block_plan->row_count == rows &&
                tensor->ne[1] == storage->ne[1] && tensor->ne[2] == storage->ne[2] && tensor->ne[3] == storage->ne[3] &&
                pshape[0] == (uint32_t) storage->ne[3] && pshape[1] == (uint32_t) storage->ne[2] &&
                pshape[2] == (uint32_t) storage->ne[1] &&
                ggml_metalium_mul_mat_id_groups_refusal(metalium_mul_mat_id_groups_switch(), metalium_device_admission(parent->device())) == nullptr;
            if(every_row && pshape[0] * pshape[1] != 1) {
                const std::array<uint32_t, GGML_MAX_DIMS> columns_begin{0, 0, 0, row_block_plan->column_start};
                const std::array<uint32_t, GGML_MAX_DIMS> columns_end{pshape[0], pshape[1], pshape[2],
                    row_block_plan->column_start + row_block_plan->column_count};
                res = reshape_tt_tensor_into_ggml(
                    ggml_metalium_narrow_single_dim_or_slice(*parent, columns_begin, columns_end, step), tensor);
            } else {
                const ttnn::Tensor flat_rows = pshape[0] * pshape[1] == 1
                    ? *parent
                    : ttnn::reshape(*parent, ttnn::Shape({1, 1, rows, row_block_plan->parent_width}));
                res = ttnn::slice(flat_rows, start, end, step);
                res = reshape_tt_tensor_into_ggml(res, tensor);
            }
        }
        // A reshape written as a view: a contiguous view of the whole storage.
        else if(offset == 0 && ggml_nelements(storage) == ggml_nelements(tensor) && ggml_is_contiguous(tensor)) {
            res = reshape_tt_tensor_into_ggml(*parent, tensor);
        }
        // A flat 1D tensor to N-D (with an offset, else it's the above case); only for a contiguous view.
        else if(ggml_n_dims(storage) == 1 && ggml_n_dims(tensor) > 1 && ggml_is_contiguous(tensor)) {
            uint32_t offset_elements = metalium_view_offset_elements(storage, offset);
            uint32_t dst_volume = (uint32_t)ggml_nelements(tensor);
            std::array<uint32_t, GGML_MAX_DIMS> start{0, 0, 0, offset_elements};
            std::array<uint32_t, GGML_MAX_DIMS> end({1, 1, 1, dst_volume + offset_elements});
            std::array<uint32_t, GGML_MAX_DIMS> step = {1, 1, 1, 1};
            ttnn::Tensor tmp = ggml_metalium_narrow_single_dim_or_slice(*parent, start, end, step);
            res = reshape_tt_tensor_into_ggml(tmp, tensor);
        }
        // 1-D contiguous sub-view (with offset): a flat sub-range of the storage's data that may span several of its rows.
        // Only the tile-row band of the touched rows is sliced and flattened.
        else if(ggml_n_dims(tensor) == 1 && ggml_is_contiguous(tensor)) {
            const auto pshape = parent->logical_shape();
            std::array<uint32_t, GGML_MAX_DIMS> shape{1, 1, 1, 1};
            for(uint32_t i = 0; i < pshape.rank(); ++i) {
                shape[GGML_MAX_DIMS - pshape.rank() + i] = pshape[i];
            }
            const uint32_t length = (uint32_t) ggml_nelements(tensor);
            const std::optional<MetaliumFlatRangePlan> range = metalium_plan_flat_range(
                shape, metalium_view_offset_elements(storage, offset), length, tt::constants::TILE_HEIGHT);
            GGML_ASSERT(range.has_value() && "metalium: 1-D view runs past its storage");
            const ttnn::Tensor frame = ttnn::reshape(*parent, range->row_flatten
                ? ttnn::Shape({1, 1, shape[0] * shape[1] * shape[2], shape[3]}) : ttnn::Shape(shape));
            const std::array<uint32_t, GGML_MAX_DIMS> unit{1, 1, 1, 1};
            const ttnn::Tensor band = ggml_metalium_narrow_single_dim_or_slice(frame, range->band_begin, range->band_end, unit);
            const std::array<uint32_t, GGML_MAX_DIMS> rows_begin{0, 0, range->row_begin, 0};
            const std::array<uint32_t, GGML_MAX_DIMS> rows_end{1, 1, range->row_begin + range->row_count, shape[3]};
            const ttnn::Tensor flat = ttnn::reshape(ggml_metalium_narrow_single_dim_or_slice(band, rows_begin, rows_end, unit),
                ttnn::Shape({1, 1, 1, range->row_count * shape[3]}));
            const std::array<uint32_t, GGML_MAX_DIMS> columns_begin{0, 0, 0, range->column_start};
            const std::array<uint32_t, GGML_MAX_DIMS> columns_end{1, 1, 1, range->column_start + length};
            res = reshape_tt_tensor_into_ggml(
                ggml_metalium_narrow_single_dim_or_slice(flat, columns_begin, columns_end, unit), tensor);
        }
        // Flat (contiguous) view spanning whole rows of a multi-dimensional storage: the row range of the row-flattened
        // storage, reshaped. A contiguous range that starts or ends inside a row is left to the packed plan.
        else if(ggml_is_contiguous(tensor) && !slice_plan.has_value() && storage->ne[0] > 0 &&
                metalium_view_offset_elements(storage, offset) % (uint64_t) storage->ne[0] == 0 &&
                (uint64_t) ggml_nelements(tensor) % (uint64_t) storage->ne[0] == 0) {
            const auto pshape = parent->logical_shape();
            GGML_ASSERT(pshape.rank() == 4);
            const uint32_t Cc = pshape[3];
            const uint32_t rows = pshape[0] * pshape[1] * pshape[2];
            const uint32_t off_e = (uint32_t) metalium_view_offset_elements(storage, offset);
            const uint32_t len_e = (uint32_t)ggml_nelements(tensor);
            GGML_ASSERT(Cc == (uint32_t) storage->ne[0] && "metalium: realized storage width differs from its GGML width");
            const uint32_t r0 = off_e / Cc;
            const uint32_t r1 = r0 + len_e / Cc;
            if(r1 > rows) {
                metalium_log(GGML_LOG_LEVEL_ERROR, "metalium: contiguous view \"{}\" takes rows [{}, {}) of storage \"{}\" realized as {} ({} rows of {})",
                    tensor->name, r0, r1, storage->name, parent->logical_shape(), rows, Cc);
                GGML_ASSERT(false && "metalium: contiguous view runs past its storage");
            }
            const ttnn::Tensor flat_rows = pshape[0] * pshape[1] == 1
                ? *parent
                : ttnn::reshape(*parent, ttnn::Shape({1, 1, rows, Cc}));
            std::array<uint32_t, GGML_MAX_DIMS> start{0, 0, r0, 0};
            std::array<uint32_t, GGML_MAX_DIMS> end{1, 1, r1, Cc};
            std::array<uint32_t, GGML_MAX_DIMS> step = {1, 1, 1, 1};
            ttnn::Tensor tmp = ggml_metalium_narrow_single_dim_or_slice(flat_rows, start, end, step);
            res = reshape_tt_tensor_into_ggml(tmp, tensor);
        }
        // The fast path, what TTNN is designed for (direct slicing). Each view dimension walks one storage dimension;
        // storage dimensions the view does not walk are pinned at one index and folded away by the reshape. A view whose
        // dimensions walk one storage dimension several times (the per-head split of a fused projection) is sliced in the
        // reshaped frame of its packed plan, zero-filling the tile padding the reshapes introduce.
        else {
            // supports_op refuses a source whose lineage has no view plan.
            if(!slice_plan.has_value() && !packed_plan.has_value() && !permuted_plan.has_value()) {
                metalium_log(GGML_LOG_LEVEL_ERROR, "metalium: view \"{}\" ne=[{}, {}, {}, {}] nb=[{}, {}, {}, {}] offset={} of storage \"{}\" ne=[{}, {}, {}, {}] "
                    "walks no frame of its storage (overlapping dimensions, strides that do not nest)",
                    tensor->name, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3], offset,
                    storage->name, storage->ne[0], storage->ne[1], storage->ne[2], storage->ne[3]);
                GGML_ASSERT(false && "metalium: unsupported view layout");
            }
            if(!ggml_tt_tensors_shape_equal(storage, *parent)) {
                GGML_LOG_ERROR("metalium: storage \"%s\" realized as %s but GGML expects %lld %lld %lld %lld\n", storage->name,
                    fmt::format("{}", parent->logical_shape()).c_str(),
                    (long long) storage->ne[3], (long long) storage->ne[2], (long long) storage->ne[1], (long long) storage->ne[0]);
                GGML_ASSERT(false && "metalium: realized storage shape differs from its GGML shape");
            }
            if(slice_plan.has_value()) {
                res = ggml_metalium_narrow_single_dim_or_slice(*parent, start, end, step);
                res = reshape_tt_tensor_into_ggml(res, tensor);
            } else {
                // The packed frame of the view, or of the view with its dimensions in stride order (permuted back after).
                const MetaliumPackedViewPlan & frame_plan = packed_plan.has_value() ? *packed_plan : permuted_plan->frame;
                const ttnn::Shape frame_shape(frame_plan.shape);
                if(std::optional<ttnn::Tensor> rows = parent->logical_shape() == frame_shape ? std::nullopt
                       : metalium_head_rows_view(*parent, frame_plan)) {
                    res = std::move(*rows);
                } else if(std::optional<ttnn::Tensor> heads = parent->logical_shape() == frame_shape ? std::nullopt
                       : metalium_head_split_view(*parent, frame_plan, true)) {
                    // the view's columns gathered head-major [1, H, S, Dv], then turned token-major
                    res = ttnn::transpose(*heads, 1, 2);
                } else {
                    const ttnn::Tensor frame = parent->logical_shape() == frame_shape
                        ? *parent : ttnn::reshape(*parent, frame_shape, std::nullopt, ggml_metalium_pad_value{0.0f});
                    res = ggml_metalium_narrow_single_dim_or_slice(frame, frame_plan.start, frame_plan.end, frame_plan.step, 0.0f);
                }
                // a view when the sliced frame keeps the view's last two dimensions; a data movement with filled padding
                // otherwise
                std::array<uint32_t, GGML_MAX_DIMS> view_shape;
                for(int i = 0; i < GGML_MAX_DIMS; i++) {
                    view_shape[i] = (uint32_t) (packed_plan.has_value() ? tensor->ne[GGML_MAX_DIMS - i - 1]
                                                                        : permuted_plan->sorted_ne[GGML_MAX_DIMS - i - 1]);
                }
                res = ttnn::reshape(res, ttnn::Shape(view_shape), std::nullopt, ggml_metalium_pad_value{0.0f});
                if(permuted_plan.has_value()) {
                    // TTNN axis a holds GGML dim 3 - a: the view's dim d is the sorted view's dim j with order[j] == d.
                    ttsl::SmallVector<int64_t> axes(GGML_MAX_DIMS);
                    for(int a = 0; a < GGML_MAX_DIMS; a++) {
                        const int j = (int) (std::find(permuted_plan->order.begin(), permuted_plan->order.end(), GGML_MAX_DIMS - 1 - a) -
                                             permuted_plan->order.begin());
                        axes[a] = GGML_MAX_DIMS - 1 - j;
                    }
                    res = ttnn::permute(metalium_tile_movable(res), axes);
                }
            }
        }

        return std::make_shared<ttnn::Tensor>(metalium_recurrent_view_dtype(std::move(res), storage, tensor));
    }
    if(op == GGML_OP_RESHAPE) {
        // A chain of reshapes is one reshape of its innermost source (every reshape keeps the row-major order), so a round
        // trip through another tile layout moves no data. A row-folded store at the end of it (build_rs's reshape of the
        // state store) is reshaped from its folded [1, R, dim / 32, 32] tiles: unfolding first would build the canonical
        // [1, 1, R, dim] tensor, whose one row is padded to a tile's 32, i.e. 32 x the state's bytes allocated and freed
        // per layer per pass.
        const ggml_tensor * inner = tensor;
        while(inner->op == GGML_OP_RESHAPE) {
            inner = inner->src[0];
        }
        if(const ggml_tensor_extra_metalium * folded = static_cast<const ggml_tensor_extra_metalium *>(inner->extra);
           inner != tensor && folded != nullptr && folded->is_row_folded()) {
            return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*folded->row_folded, tensor));
        }
        if(const ggml_metalium_fold_rows rows = ggml_metalium_fold_rows_of(inner); inner != tensor && rows.count > 0) {
            const auto * storage_meta = static_cast<const ggml_tensor_extra_metalium *>(rows.storage->extra);
            const std::array<uint32_t, 4> shape = storage_meta != nullptr && storage_meta->is_row_folded()
                ? storage_meta->row_folded->logical_shape().to_array_4D() : std::array<uint32_t, 4>{};   // [1, R, dim / 32, 32]
            if((int64_t) shape[1] == rows.storage->ne[1] && (int64_t) shape[2] * shape[3] == rows.storage->ne[0]) {
                const ttnn::Tensor & fold = *storage_meta->row_folded;
                const std::array<uint32_t, GGML_MAX_DIMS> begin{0, (uint32_t) rows.first, 0, 0};
                const std::array<uint32_t, GGML_MAX_DIMS> end{1, (uint32_t) (rows.first + rows.count), shape[2], shape[3]};
                const std::array<uint32_t, GGML_MAX_DIMS> step{1, 1, 1, 1};
                return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(
                    rows.count == shape[1] ? fold : ggml_metalium_narrow_single_dim_or_slice(fold, begin, end, step), tensor));
            }
        }
        if(inner != tensor && ggml_n_dims(tensor) <= 2) {
            if(std::optional<ttnn::Tensor> rows = ggml_metalium_hc_streams_rows(inner, (uint32_t) tensor->ne[1], (uint32_t) tensor->ne[0])) {
                return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*rows, tensor));
            }
        }
        // the reshape back of an attention rotation holding its q head-major
        if(const auto * held = static_cast<const ggml_tensor_extra_metalium *>(inner->extra);
           inner != tensor && inner->op == GGML_OP_MUL_MAT && held != nullptr && held->heads_major != nullptr && held->tensor == nullptr) {
            return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(ttnn::transpose(*held->heads_major, 1, 2), tensor));
        }
        // a MUL_MAT result held as rows (the prompt-chunk depth mix) read in the rows' own shape: the rows
        if(const std::shared_ptr<ttnn::Tensor> held = metalium_row_held_rows(inner);
           held != nullptr && inner != tensor && inner->op == GGML_OP_MUL_MAT && ggml_tt_tensors_shape_equal(tensor, *held)) {
            return held;
        }
        auto t = realize_ggml_view(inner);
        if(std::optional<ttnn::Tensor> heads = metalium_head_split_reshape(*t, tensor)) {
            return std::make_shared<ttnn::Tensor>(std::move(*heads));
        }
        return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*t, tensor));
    }
    if(op == GGML_OP_PERMUTE) {
        std::array<int32_t, GGML_MAX_DIMS> permute;
        memcpy(permute.data(), tensor->op_params, sizeof(permute));

        int ndiff = 0;
        for(int i=0;i<GGML_MAX_DIMS;i++) {
            ndiff += permute[i] != i;
        }
        GGML_ASSERT(ndiff != 1);

        // the q permute of a RoPE held head-major, or of its single-stream view: [1, H, T, D] is this permute in ttnn order
        if(permute[0] == 0 && permute[1] == 2 && permute[2] == 1 && permute[3] == 3) {
            const ggml_tensor * rope = ggml_metalium_attn_heads_holder(src0);
            if(const auto * held = static_cast<const ggml_tensor_extra_metalium *>(rope->extra); held != nullptr && held->heads_major != nullptr) {
                return held->heads_major;
            }
        }
        // a one-tile-row head split read head-major as gathered (one_row_heads), not split token-major and transposed
        if(permute[0] == 0 && permute[1] == 2 && permute[2] == 1 && permute[3] == 3 && src0->ne[2] < tt::constants::TILE_HEIGHT &&
           src0->ne[3] == 1) {
            if(std::optional<ttnn::Tensor> heads = metalium_heads_split_head_major(src0)) {
                return std::make_shared<ttnn::Tensor>(std::move(*heads));
            }
        }
        auto t = realize_ggml_view(src0);

        bool all_zero = true;
        for(int i=0;i<GGML_MAX_DIMS;i++) {
            if(permute[i] != 0) {
                all_zero = false;
                break;
            }
        }
        if(ndiff == 0 || all_zero) {
            return t;
        }

        ttsl::SmallVector<int64_t> permute_tt(GGML_MAX_DIMS);
        for(int i=0;i<GGML_MAX_DIMS;i++) {
            permute_tt[i] = GGML_MAX_DIMS - permute[GGML_MAX_DIMS - i - 1] - 1;
        }
        ttsl::SmallVector<int64_t> permute_tt_real(GGML_MAX_DIMS);
        for(int i=0;i<GGML_MAX_DIMS;i++) {
            permute_tt_real[permute_tt[i]] = i;
        }

        auto res = ttnn::permute(metalium_tile_movable(*t), permute_tt_real);
        return std::make_shared<ttnn::Tensor>(std::move(res));
    }

    ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)tensor->extra;
    GGML_ASSERT(meta != nullptr);
    if(meta != nullptr && meta->tensor != nullptr) {
        // A result held as rows read whole: ggml's flat form, rotated rows put back in order (its views read row ranges
        // above).
        if(metalium_row_held_rows(tensor) != nullptr) {
            GGML_ASSERT(!meta->output_rows_unwritten && "metalium: a flat read of a GDN result whose output rows are unwritten");
            g_held_flat_reads++;
            if(tensor->op == GGML_OP_MUL_MAT) {
                metalium_log_once(fmt::format("depth_mix_rows: '{}' read whole: its rows rebuilt in ggml's form", tensor->name));
            }
            ttnn::Tensor flat = *meta->tensor;
            if(meta->held_rotation != 0) {
                const uint32_t rows = flat.logical_shape()[2], width = flat.logical_shape()[3];
                const uint32_t tail = rows - static_cast<uint32_t>(meta->held_rotation);   // the held row of flat row 0
                const std::array<uint32_t, GGML_MAX_DIMS> step{1, 1, 1, 1};
                flat = ttnn::concat(std::vector<ttnn::Tensor>{
                    ggml_metalium_narrow_single_dim_or_slice(flat, std::array<uint32_t, GGML_MAX_DIMS>{0, 0, tail, 0},
                        std::array<uint32_t, GGML_MAX_DIMS>{1, 1, rows, width}, step),
                    ggml_metalium_narrow_single_dim_or_slice(flat, std::array<uint32_t, GGML_MAX_DIMS>{0, 0, 0, 0},
                        std::array<uint32_t, GGML_MAX_DIMS>{1, 1, tail, width}, step)}, 2);
            }
            return std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(flat, tensor));
        }
        return meta->tensor;
    }
    if(ggml_metalium_stack_only_packed(meta) || (meta != nullptr && meta->expert_stack != nullptr)) {
        metalium_scaled_stack_guard(tensor, "another operation reads it");
    }
    if(ggml_metalium_stack_only_packed(meta)) {
        ggml_metalium_moe_compute_restore(meta);   // a stack whose tiles live in its layer's moe_compute weights
    }
    if(meta != nullptr && meta->expert_stack != nullptr) {
        // Stored [1, E, K, N] for MUL_MAT_ID and MUL_MAT, which read the stack directly; any other reader gets the ggml
        // order back, one expert at a time. A block-float stack comes back as BFLOAT16: requantizing would round the values
        // once more for no reader. No host copy of an uploaded leaf is kept, so an exact readback of a block-quantized leaf
        // is not available from any device copy.
        const ttnn::Tensor & stack = *meta->expert_stack;
        const tt::tt_metal::DataType readback_dtype = metalium_block_float_dtype(stack.dtype())
            ? tt::tt_metal::DataType::BFLOAT16 : stack.dtype();
        metalium_log_once(fmt::format("expert stack '{}' read outside MUL_MAT_ID: transposed back per read", tensor->name));
        ttnn::Shape canonical = stack.logical_shape();
        canonical[canonical.rank() - 2] = static_cast<uint32_t>(tensor->ne[1]);
        canonical[canonical.rank() - 1] = static_cast<uint32_t>(tensor->ne[0]);
        return std::make_shared<ttnn::Tensor>(
            metalium_transpose_expert_stack(stack, canonical, readback_dtype, /*into_stack=*/ false));
    }

    if(meta != nullptr && meta->dram_sharded != nullptr) {
        // The matmuls read the store directly; any other reader, and a matmul with no program over the store, gets a
        // transient copy in the upload's order.
        metalium_log_once(fmt::format("a [{} x {}] {} weight's DRAM-sharded store read through a transient copy",
                                      tensor->ne[1], tensor->ne[0], ggml_type_name(tensor->type)));
        g_dram_sharded_counts[2]++;
        return std::make_shared<ttnn::Tensor>(metalium_dram_sharded_upload(*meta->dram_sharded));
    }

    if(meta != nullptr && meta->split_k != nullptr) {
        // As the DRAM-sharded store: the one-tile-high matmuls read it, any other reader a copy.
        metalium_log_once(fmt::format("a [{} x {}] {} weight's split-K store read through a transient copy",
                                      tensor->ne[1], tensor->ne[0], ggml_type_name(tensor->type)));
        return std::make_shared<ttnn::Tensor>(metalium_split_k_upload(*meta->split_k));
    }

    // A SET_ROWS the row scatter ran holds no tensor: its result is a view of its destination.
    if(op == GGML_OP_SET_ROWS) {
        return realize_ggml_view(tensor->src[2]);
    }
    if(is_view(tensor) && tensor->view_src != nullptr) {
        // resolve the source tensor
        return realize_ggml_view(tensor->view_src);
    }

    // A leaf nothing writes: no source, no input flag, outside a weight buffer, no bytes set (a cache before its first
    // write). ggml leaves its content undefined; the device reads zeros, written by a device program so a trace capture
    // records it. moreh_full writes BFLOAT16 or FLOAT32; a block-float store is a typecast of the BFLOAT16 zeros.
    if(tensor->op == GGML_OP_NONE && (tensor->flags & GGML_TENSOR_FLAG_INPUT) == 0 && metalium_resident_leaf(tensor) &&
       ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS && ggml_nelements(tensor) > 0 &&
       meta->staged_host_bytes.empty() && meta->set_bytes.empty()) {
        const auto * bufctx = static_cast<const ggml_backend_metalium_buffer_context *>(tensor->buffer->context);
        const tt::tt_metal::DataType dtype = ggml2tt_type_for_tensor(tensor, bufctx->device->arch());
        const bool block_float = metalium_block_float_dtype(dtype);
        if(dtype == tt::tt_metal::DataType::BFLOAT16 || dtype == tt::tt_metal::DataType::FLOAT32 || block_float) {
            ttnn::Tensor zeros = ttnn::moreh_full(
                {(uint32_t) tensor->ne[3], (uint32_t) tensor->ne[2], (uint32_t) tensor->ne[1], (uint32_t) tensor->ne[0]},
                0.0f, bufctx->device.get(), block_float ? tt::tt_metal::DataType::BFLOAT16 : dtype,
                tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG);
            meta->tensor = std::make_shared<ttnn::Tensor>(block_float ? ttnn::typecast(zeros, dtype) : std::move(zeros));
            return meta->tensor;
        }
    }
    // An index leaf keeps the ids it was set to: a reader that finds no device copy uploads them again.
    if(tensor->op == GGML_OP_NONE && tensor->view_src == nullptr && tensor->buffer != nullptr &&
       (tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_I64) && meta->set_bytes.size() == ggml_nbytes(tensor)) {
        const std::vector<std::byte> ids = meta->set_bytes;
        metalium_log_once(fmt::format("index leaf '{}' read with no device copy: uploaded from its kept ids", tensor->name));
        ggml_backend_metalium_buffer_set_tensor_impl(tensor->buffer, const_cast<ggml_tensor *>(tensor), ids.data(), 0, ids.size());
        if(meta->tensor != nullptr) {
            return meta->tensor;
        }
    }
    metalium_log(GGML_LOG_LEVEL_ERROR, "Tensor \"{}\" getting through fallback path. OP = {}, dtype={}, flags={:#x}, usage={}, released={}, "
                 "set_bytes={}, staged={}, folded={}, data={}", tensor->name, ggml_op_name(tensor->op), ggml_type_name(tensor->type),
                 (unsigned) tensor->flags, tensor->buffer != nullptr ? (int) ggml_backend_buffer_get_usage(tensor->buffer) : -1,
                 meta->released, meta->set_bytes.size(), meta->staged_host_bytes.size(), meta->is_row_folded(), fmt::ptr(tensor->data));
    GGML_ASSERT(false && "Fallback path not implemented");
}
