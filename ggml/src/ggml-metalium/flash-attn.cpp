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
#include "kvq_attend.hpp"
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
#include "kv_window.hpp"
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

ggml_metalium_attention_signature ggml_backend_metalium_attention_signature(const ggml_tensor * fa, ggml_backend_dev_t dev, bool predict)
{
    GGML_ASSERT(fa->op == GGML_OP_FLASH_ATTN_EXT);
    // Canonical operands after build_attn_mha's permute: q [D, Sq, NQ, S], k [D, n_kv, KVH, S],
    // v [Dv, n_kv, KVH, S], mask [n_kv, Sq, 1, S | 1]. Never follow PERMUTE/TRANSPOSE upstream.
    const ggml_tensor * q = fa->src[0];
    const ggml_tensor * k = fa->src[1];
    const ggml_tensor * v = fa->src[2];
    const ggml_tensor * mask = fa->src[3];

    ggml_metalium_attention_signature sig;
    sig.q_tokens = static_cast<uint32_t>(q->ne[1]);
    sig.q_heads = static_cast<uint32_t>(q->ne[2]);
    sig.kv_heads = static_cast<uint32_t>(k->ne[2]);
    sig.head_dim_q = static_cast<uint32_t>(q->ne[0]);
    sig.head_dim_k = static_cast<uint32_t>(k->ne[0]);
    sig.head_dim_v = static_cast<uint32_t>(v->ne[0]);
    sig.kv_len = static_cast<uint32_t>(k->ne[1]);
    sig.streams = static_cast<uint32_t>(q->ne[3]);
    float params[3];
    memcpy(params, fa->op_params, sizeof(params));
    sig.scale = params[0];
    // a query that already carries the scale (qkvr_rows): ttnn then leaves the mask as it is
    if(!predict && dev != nullptr && q->op == GGML_OP_PERMUTE) {
        const float gain = metalium_heads_gain(static_cast<const ggml_tensor_extra_metalium *>(ggml_metalium_attn_heads_holder(q->src[0])->extra));
        if(gain != 0.0f) {
            GGML_ASSERT(gain == sig.scale);
            sig.scale = 1.0f;
        }
    }
    sig.max_bias = params[1];
    sig.logit_softcap = params[2];
    sig.prec = ggml_flash_attn_ext_get_prec(fa);
    sig.v_len = static_cast<uint32_t>(v->ne[1]);
    sig.v_heads = static_cast<uint32_t>(v->ne[2]);
    sig.has_mask = mask != nullptr;
    sig.mask_float = mask != nullptr && (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    if(mask != nullptr) {
        for(int i = 0; i < 4; ++i) {
            sig.mask_ne[i] = static_cast<uint32_t>(mask->ne[i]);
        }
    }
    sig.kv_rows = fa->src[5] != nullptr;
    sig.kv_rows_len = sig.kv_rows ? static_cast<uint32_t>(fa->src[5]->ne[0]) : 0;
    sig.mask_plain_shape = sig.mask_float && mask->ne[0] == (sig.kv_rows ? fa->src[5]->ne[0] : k->ne[1]) &&
        mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == q->ne[3];
    sig.has_sinks = fa->src[4] != nullptr;
    // The K/V roots the operands read: the adopted ones, or as the node shows them to supports_op.
    const auto root_of = [&](const ggml_tensor * operand) -> std::optional<ggml_metalium_kv_root_geometry> {
        if(predict && dev != nullptr) {
            const ggml_metalium_leaf_form form = metalium_leaf_seen(operand, fa, dev);
            return form.kind == ggml_metalium_leaf_kind::kv ? std::optional(form.kv) : std::nullopt;
        }
        const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(operand);
        if(state == nullptr || (dev != nullptr && !ggml_backend_metalium_device_supports_buft(dev, ggml_metalium_storage_leaf(operand)->buffer->buft))) {
            return std::nullopt;
        }
        return metalium_kv_leaf_geometry(*state, ggml_metalium_storage_leaf(operand));
    };
    const std::optional<ggml_metalium_kv_root_geometry> k_root_geometry = root_of(k);
    const std::optional<ggml_metalium_kv_root_geometry> v_root_geometry = root_of(v);
    sig.k_device_kv = dev != nullptr && k_root_geometry.has_value();
    sig.v_device_kv = dev != nullptr && v_root_geometry.has_value();
    const auto in_host_buffer = [](const ggml_tensor * operand) {
        const ggml_tensor * leaf = ggml_metalium_storage_leaf(operand);
        return leaf != nullptr && leaf->buffer != nullptr && ggml_backend_buffer_is_host(leaf->buffer);
    };
    sig.kv_host_buffer = in_host_buffer(k) || in_host_buffer(v);
    sig.kv_reader_ok = (!k_root_geometry || ggml_metalium_kv_reader_refusal(k, *k_root_geometry) == nullptr) &&
        (!v_root_geometry || ggml_metalium_kv_reader_refusal(v, *v_root_geometry) == nullptr);
    if(dev != nullptr) {
        sig.device = metalium_device_facts(*static_cast<const ggml_backend_metalium_device_context *>(dev->context));
    }
    if(!k_root_geometry || !v_root_geometry) {
        return sig;
    }
    const ggml_tensor * k_root = ggml_metalium_storage_leaf(k);
    const ggml_tensor * v_root = ggml_metalium_storage_leaf(v);
    const ggml_metalium_kv_root_geometry & k_geometry = *k_root_geometry;
    const ggml_metalium_kv_root_geometry & v_geometry = *v_root_geometry;
    sig.kv_head_dim = k_geometry.head_dim;
    sig.kv_head_count = k_geometry.head_count;
    sig.kv_capacity = k_geometry.capacity;
    sig.kv_stream_count = k_geometry.stream_count;
    const ggml_metalium_kv_view_plan k_plan = ggml_metalium_kv_plan_view(k, k_geometry);
    sig.kv_stream_start = k_plan.start[GGML_METALIUM_KV_AXIS_STREAM];
    sig.kv_pair_ok = k_root != v_root &&
        k_geometry.layout == ggml_metalium_kv_layout::token_major &&
        v_geometry.layout == ggml_metalium_kv_layout::token_major &&
        k_geometry.head_dim == v_geometry.head_dim && k_geometry.head_count == v_geometry.head_count &&
        k_geometry.capacity == v_geometry.capacity && k_geometry.stream_count == v_geometry.stream_count &&
        ggml_metalium_kv_plan_view(v, v_geometry).start[GGML_METALIUM_KV_AXIS_STREAM] == sig.kv_stream_start;
    if(k_root == v_root && k_geometry.layout == ggml_metalium_kv_layout::token_major) {
        // build_attn's operands over an absorbed-MLA cache: get_k over n_kv rows and V as its head_dim_v-wide window, both
        // permuted (0, 2, 1, 3). Planned from strides and offsets alone: K over the whole head, V over its prefix.
        const ggml_metalium_kv_view_plan v_plan = ggml_metalium_kv_plan_view(v, k_geometry);
        bool prefix = k_plan.ok && v_plan.ok && k_plan.length[GGML_METALIUM_KV_AXIS_DIM] == k_geometry.head_dim &&
            v_plan.length[GGML_METALIUM_KV_AXIS_DIM] == sig.head_dim_v && sig.head_dim_v <= k_geometry.head_dim;
        for(int axis = 0; axis < 4 && prefix; ++axis) {
            prefix = (axis == GGML_METALIUM_KV_AXIS_STREAM ? k_plan.start[axis] == v_plan.start[axis]
                                                           : k_plan.start[axis] == 0 && v_plan.start[axis] == 0) &&
                (axis == GGML_METALIUM_KV_AXIS_DIM || k_plan.length[axis] == v_plan.length[axis]);
        }
        sig.v_prefix_of_k = prefix;
    }
    return sig;
}

bool ggml_backend_metalium_can_flash_attn(const struct ggml_tensor * dst, ggml_backend_dev_t device)
{
    const ggml_metalium_attention_signature sig = ggml_backend_metalium_attention_signature(dst, device, /*predict=*/ true);
    const char * reason = nullptr;
    if(ggml_metalium_attention_route_for(sig, g_attention_switches, &reason) == ggml_metalium_attention_route::cpu) {
        if(g_debug_flags.print_rejected_ops) {
            METALIUM_DIAG("Metalium flash attention: '%s' stays on the CPU: %s\n", dst->name, reason);
        }
        return false;
    }
    return true;
}

// Both SDPA kernels fold the sink into the softmax as exp((sink - max) * scale); ggml's sink is a finished logit,
// so the sink is uploaded divided by scale. The kernels apply the scale to that term as BF16, truncated (scale_fp32 >> 16),
// so the upload divides by the same truncated value: dividing by the F32 scale left the sink logit low by up to 0.5 %
// (hsk 320: 0.04 at a sink of 10). Prefill reads element [0, 0] of one [1, NH, 1, 1] tile per query head;
// decode reads column 0 of each [NH, 1] row.
//
// The layout is allocated on first use in an eager pass and never reallocated: a captured trace reads it at that
// address, so value changes are written into the existing tensor. Neither may run under capture (host reads and
// writes are refused there); set_tensor runs before capture opens.
static void metalium_attention_sink_fill(
        ggml_tensor_extra_metalium * meta,
        std::shared_ptr<ttnn::Tensor> & layout,
        bool decode,
        tt::tt_metal::distributed::MeshDevice * device)
{
    GGML_ASSERT(!g_metalium_trace_capturing && "attention sink layouts are written outside trace capture");
    GGML_ASSERT(meta->attention_sink_scale > 0.0f);
    uint32_t scale_bits;
    std::memcpy(&scale_bits, &meta->attention_sink_scale, sizeof(scale_bits));
    scale_bits &= 0xFFFF0000u;
    float kernel_scale;
    std::memcpy(&kernel_scale, &scale_bits, sizeof(kernel_scale));
    std::vector<bfloat16> values;
    values.reserve(meta->f32_vector_shadow.size());
    for(float value : meta->f32_vector_shadow) {
        // One rounding: F32 sink / kernel scale to the BF16 the op stores (relative error at most 2^-8 on the sink term).
        values.push_back(bfloat16(value / kernel_scale));
    }
    // GGML_METALIUM_TP splits the sinks by query head: each chip's layout holds its own heads' slice
    const ttnn::MeshShape & shape = device->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const size_t slices = meta->is_tp_split() ? ggml_metalium_tp_host_reads(meta->tp_upload.state, mesh).size() : 1;
    GGML_ASSERT(slices > 0 && values.size() % slices == 0);
    const uint32_t heads = static_cast<uint32_t>(values.size() / slices);
    // from_vector tiles on the host and zero-pads the logical shape up to the tile.
    const tt::tt_metal::TensorSpec spec(
        decode ? ttnn::Shape({heads, 1u}) : ttnn::Shape({1u, heads, 1u, 1u}),
        tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    ttnn::Tensor fresh = [&] {
        if(slices == 1) {
            return ttnn::Tensor::from_vector(std::move(values), spec, device);
        }
        const uint32_t axis = meta->tp_upload.state[0].kind == ggml_metalium_axis_split_kind::split ? 0 : 1;
        std::vector<ttnn::Tensor> hosts;
        for(const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
            const size_t slice = coord[axis] / meta->tp_upload.state[axis].replicas;
            hosts.push_back(ttnn::Tensor::from_vector(
                std::vector<bfloat16>(values.begin() + slice * heads, values.begin() + (slice + 1) * heads), spec));
        }
        return metalium_hosts_to_device(device, hosts, decode ? 0 : 1);
    }();
    if(layout == nullptr) {
        layout = std::make_shared<ttnn::Tensor>(std::move(fresh));
        return;
    }
    GGML_ASSERT(fresh.logical_shape() == layout->logical_shape() && fresh.padded_shape() == layout->padded_shape() &&
        fresh.dtype() == layout->dtype() && fresh.layout() == layout->layout());
    ttnn::copy(fresh, *layout);
}

// Rewrite the layouts that exist after the values or the scale changed.
void metalium_attention_sink_refresh(ggml_tensor_extra_metalium * meta, tt::tt_metal::distributed::MeshDevice * device)
{
    if(meta->attention_sink_prefill != nullptr) {
        metalium_attention_sink_fill(meta, meta->attention_sink_prefill, false, device);
    }
    if(meta->attention_sink_decode != nullptr) {
        metalium_attention_sink_fill(meta, meta->attention_sink_decode, true, device);
    }
}

// The values of an F32 vector: its last whole upload, else read back once from the device copy (tt-metal refuses that under trace capture).
const std::vector<float> & metalium_f32_vector_values(const ggml_tensor * vector)
{
    GGML_ASSERT(vector->type == GGML_TYPE_F32 && ggml_is_vector(vector));
    ggml_tensor_extra_metalium * meta = static_cast<ggml_tensor_extra_metalium *>(vector->extra);
    GGML_ASSERT(meta != nullptr);
    // a vector split by GGML_METALIUM_TP at upload: the whole vector's values, also where a TP shadow reads it through a view of its chip's slice
    const ggml_tensor * whole = vector;
    while(meta->is_tp_split() && whole->view_src != nullptr) {
        whole = whole->view_src;
    }
    if(meta->f32_vector_shadow.empty() && vector->op == GGML_OP_FILL && vector->view_src == nullptr) {
        // a constant vector (a zero attention sink): its values are the op's constant, nothing is read back
        meta->f32_vector_shadow.assign(static_cast<size_t>(vector->ne[0]), ggml_get_op_params_f32(vector, 0));
    } else if(meta->f32_vector_shadow.empty() && meta->is_tp_split()) {
        GGML_ASSERT(!g_metalium_trace_capturing && "F32 vector values are read back outside trace capture");
        std::vector<float> values(static_cast<size_t>(whole->ne[0]));
        metalium_read_split_leaf(whole, values.data(), 0, ggml_nbytes(whole));
        meta->f32_vector_shadow = std::move(values);
    } else if(meta->f32_vector_shadow.empty()) {
        GGML_ASSERT(!g_metalium_trace_capturing && "F32 vector values are read back outside trace capture");
        std::shared_ptr<ttnn::Tensor> source = realize_ggml_view(vector);
        if(source->dtype() == tt::tt_metal::DataType::FLOAT32) {
            meta->f32_vector_shadow = metalium_device_shard(*source, {0, 0}).to_vector<float>();
        } else {
            GGML_ASSERT(source->dtype() == tt::tt_metal::DataType::BFLOAT16);
            for(const bfloat16 & value : metalium_device_shard(*source, {0, 0}).to_vector<bfloat16>()) {
                meta->f32_vector_shadow.push_back(static_cast<float>(value));
            }
        }
    }
    GGML_ASSERT(meta->f32_vector_shadow.size() == static_cast<size_t>(whole->ne[0]));
    return meta->f32_vector_shadow;
}

// Forgets the host copies a whole upload left (F32 vector values, block-quantized leaf bytes) and the staging copy of a part write
// in the tensor `node` writes. Called before the node computes and for every node a trace replay serves, so a readback never
// returns values the device no longer holds.
bool metalium_drop_host_copies_clears(const ggml_tensor * node)
{
    if(node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_TRANSPOSE ||
       node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE) {
        return false;
    }
    const ggml_tensor * written = node->view_src != nullptr ? node->view_src : node;
    if(written->extra == nullptr) {
        return false;
    }
    return true;
}

void metalium_drop_host_copies(ggml_tensor * node)
{
    if(!metalium_drop_host_copies_clears(node)) {
        return;
    }
    ggml_tensor * written = node->view_src != nullptr ? node->view_src : node;
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(written->extra);
    // a FILL leaves every value its op constant: F32 vector values already equal to it are kept (the sink layouts over
    // them stay valid), every other host copy goes
    if(node->op == GGML_OP_FILL && node->view_src == nullptr) {
        const float c = ggml_get_op_params_f32(node, 0);
        const std::vector<float> & kept = meta->f32_vector_shadow;
        if(node->type != GGML_TYPE_F32 || !std::all_of(kept.begin(), kept.end(), [c](float v) { return v == c; })) {
            meta->f32_vector_shadow.clear();
        }
        meta->set_bytes.clear();
        meta->staged_host_bytes.clear();
        return;
    }
    meta->f32_vector_shadow.clear();
    meta->set_bytes.clear();
    meta->staged_host_bytes.clear();
}

const ttnn::Tensor & metalium_attention_sink(const ggml_tensor * sinks, float scale, bool decode)
{
    GGML_ASSERT(sinks->type == GGML_TYPE_F32 && scale > 0.0f);
    ggml_tensor_extra_metalium * meta = static_cast<ggml_tensor_extra_metalium *>(sinks->extra);
    GGML_ASSERT(meta != nullptr);
    bool changed = meta->f32_vector_shadow.empty();
    metalium_f32_vector_values(sinks);
    std::shared_ptr<ttnn::Tensor> source = realize_ggml_view(sinks);
    if(meta->attention_sink_scale != scale) {
        meta->attention_sink_scale = scale;
        changed = true;
    }
    if(changed) {
        metalium_attention_sink_refresh(meta, source->device());
    }
    std::shared_ptr<ttnn::Tensor> & layout = decode ? meta->attention_sink_decode : meta->attention_sink_prefill;
    if(layout == nullptr) {
        metalium_attention_sink_fill(meta, layout, decode, source->device());
    }
    return *layout;
}

// A graph whose sink layout does not exist yet, or holds another scale, must run eagerly: neither the allocation nor the
// rewrite can happen under capture. Decode attention reads [NH, 1]; prefill attention and the softmax fold read [1, NH, 1, 1].
bool metalium_graph_lacks_sink_layout(const ggml_cgraph * cgraph, ttnn::IDevice & device)
{
    for(int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        const bool attention = node->op == GGML_OP_FLASH_ATTN_EXT;
        const ggml_tensor * sinks = attention ? node->src[4] : node->op == GGML_OP_SOFT_MAX ? node->src[2] : nullptr;
        if(sinks == nullptr || sinks->extra == nullptr ||
           (!attention && metalium_soft_max_fp32(node, device))) {
            continue;
        }
        const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(sinks->extra);
        // A one-token node reads the decode layout on the decode kernels and the prefill layout where it takes the prefill SDPA
        // (a per-head mask, a device mask): the layout its route reads is the one its eager passes wrote.
        const bool one_token = attention && node->src[0]->ne[1] == 1;
        const bool has_layout = one_token ? (meta->attention_sink_decode != nullptr || meta->attention_sink_prefill != nullptr)
                                          : meta->attention_sink_prefill != nullptr;
        // the node's own scale: a graph whose query carries it (qkvr_rows) holds its sinks at 1 and is never captured
        const float scale = attention ? ggml_get_op_params_f32(node, 0) : 1.0f;
        if(meta->f32_vector_shadow.empty() || !has_layout || meta->attention_sink_scale != scale) {
            return true;
        }
    }
    return false;
}

ttnn::Tensor metalium_attention_kernel_operand(ttnn::Tensor operand, const char * role, const ggml_tensor * source)
{
    const tt::tt_metal::DataType dtype = operand.dtype();
    const bool kernel_dtype = dtype == tt::tt_metal::DataType::BFLOAT16 || dtype == tt::tt_metal::DataType::BFLOAT8_B ||
        dtype == tt::tt_metal::DataType::BFLOAT4_B;
    switch(ggml_metalium_attention_operand_form_for(kernel_dtype, dtype == tt::tt_metal::DataType::FLOAT32)) {
        case ggml_metalium_attention_operand_form::kernel:
            return operand;
        case ggml_metalium_attention_operand_form::cast_bf16:
            metalium_log_once(fmt::format(
                "flash attention: {} {} '{}' [{}, {}, {}, {}] arrives FLOAT32 and is cast to BFLOAT16 for the kernel",
                role, ggml_op_desc(source), source->name, source->ne[0], source->ne[1], source->ne[2], source->ne[3]));
            return ttnn::typecast(operand, tt::tt_metal::DataType::BFLOAT16);
        case ggml_metalium_attention_operand_form::defect:
            break;
    }
    GGML_ABORT("flash attention: %s %s '%s' arrives as %s, a dtype no SDPA kernel takes", role, ggml_op_desc(source),
        source->name, fmt::format("{}", dtype).c_str());
}

// The prefill SDPA switches, each read once; any other value aborts.
enum class metalium_prefill_sdpa_knob { causal, chunks, streaming, bf8, COUNT };

static ggml_metalium_arch_switch metalium_prefill_sdpa_switch(metalium_prefill_sdpa_knob knob)
{
    static const std::array<ggml_metalium_arch_switch, static_cast<size_t>(metalium_prefill_sdpa_knob::COUNT)> settings = [] {
        constexpr std::array<const char *, static_cast<size_t>(metalium_prefill_sdpa_knob::COUNT)> names = {
            "GGML_METALIUM_PREFILL_SDPA_CAUSAL", "GGML_METALIUM_PREFILL_SDPA_CHUNKS",
            "GGML_METALIUM_PREFILL_SDPA_STREAMING", "GGML_METALIUM_PREFILL_SDPA_BF8",
        };
        std::array<ggml_metalium_arch_switch, static_cast<size_t>(metalium_prefill_sdpa_knob::COUNT)> parsed{};
        for(size_t i = 0; i < names.size(); ++i) {
            parsed[i] = ggml_metalium_env_switch(names[i]);
        }
        return parsed;
    }();
    return settings[static_cast<size_t>(knob)];
}

// GGML_METALIUM_PREFILL_SDPA_FIDELITY: the streaming program's fidelity, HiFi2 (unset), HiFi3 or HiFi4.
static tt::tt_metal::MathFidelity metalium_prefill_sdpa_streaming_fidelity()
{
    using tt::tt_metal::MathFidelity;
    static const MathFidelity fidelity = ggml_metalium_env_enum("GGML_METALIUM_PREFILL_SDPA_FIDELITY", MathFidelity::HiFi2,
        {{"HiFi2", MathFidelity::HiFi2}, {"HiFi3", MathFidelity::HiFi3}, {"HiFi4", MathFidelity::HiFi4}});
    return fidelity;
}

// GGML_METALIUM_PREFILL_SDPA_CHUNK_SIZES ("q,k"): chunks forced, wherever they fit L1.
static const std::optional<ggml_metalium_prefill_sdpa_chunks> & metalium_prefill_sdpa_chunk_sizes()
{
    static const std::optional<ggml_metalium_prefill_sdpa_chunks> forced = ggml_metalium_env_optional(
        "GGML_METALIUM_PREFILL_SDPA_CHUNK_SIZES", ggml_metalium_parse_prefill_sdpa_chunks, "\"q,k\" in multiples of 32");
    return forced;
}

// What the prefill SDPA ran since the process started: causal program, block map, full mask (or none), streaming program,
// BFLOAT8_B operands. Tests read them via get_proc_address "ggml_backend_metalium_prefill_sdpa_counts".
static std::array<std::atomic<size_t>, 5> g_prefill_sdpa_counts{};

void ggml_backend_metalium_prefill_sdpa_counts(size_t * counts)
{
    for(size_t i = 0; i < g_prefill_sdpa_counts.size(); i++) {
        counts[i] = g_prefill_sdpa_counts[i].load();
    }
}

// A one-token pass over K/V rows on the paged decode call: the page table and mask rows the graph-entry proof wrote.
static void metalium_flash_attn_rows_paged(ggml_backend_metalium_context * ctx, ggml_tensor * dst,
        const ggml_metalium_attention_signature & sig, const ggml_tensor_extra_metalium & mask_meta)
{
    const uint32_t pages = mask_meta.rows_param;
    const auto table = mask_meta.rows_page_tables.find({sig.streams, sig.kv_heads, ggml_metalium_rows_head_pages(sig), pages});
    const auto mask = mask_meta.rows_masks.find({sig.streams, pages});
    GGML_ASSERT(table != mask_meta.rows_page_tables.end() && table->second != nullptr &&
        mask != mask_meta.rows_masks.end() && mask->second != nullptr);
    const uint32_t group = sig.q_heads / sig.kv_heads;
    const uint32_t users = sig.streams * sig.kv_heads;
    ggml_metalium_rows_decode_program program = ggml_metalium_rows_decode_program_for(sig.head_dim_k, sig.head_dim_v, group,
        users, sig.device.grid_cores, pages,
        ggml_metalium_l1_budget_above_tenants(sig.device.l1_budget, metalium_l1_live_reserve(ctx->device)));
    if(program.k_chunk == 0) {
        metalium_log_once(fmt::format("attention over K/V rows: no k chunk fits the L1 left above the live L1 buffers at {} pages; "
            "running {} rows", pages, GGML_METALIUM_SDPA_DECODE_K_CHUNK));
        program = {GGML_METALIUM_SDPA_DECODE_K_CHUNK, GGML_METALIUM_ROWS_DECODE_MAX_CORES_PER_HEAD};
    }
    const uint32_t k_chunk = program.k_chunk;
    const ttnn::Tensor res = metalium_sdpa_decode_rows_paged(ctx, dst, *table->second, *mask->second, k_chunk,
        program.max_cores_per_head, sig.scale);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), reshape_tt_tensor_into_ggml(res, dst));
    if(metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "METALIUM_KV attention op=sdpa_decode_rows_paged slices={} users={} pages={} k_chunk={} n_rows={} host_kv_bytes=0",
            sig.streams, users, pages, k_chunk, sig.kv_rows_len);
    }
}

// A prompt over K/V rows on the prefill SDPA: over the run of cache rows its list names (traced), or over the whole K and V
// under the mask laid out on the host, one call per slice (eager).
static void metalium_flash_attn_rows_prefill(ggml_backend_metalium_context * ctx, ggml_tensor * dst,
        const ggml_metalium_attention_signature & sig, const ggml_tensor_extra_metalium & mask_meta)
{
    ttnn::Tensor qt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[0]), "q", dst->src[0]);
    ttnn::Tensor kt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[1]), "k", dst->src[1]);
    ttnn::Tensor vt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[2]), "v", dst->src[2]);
    const uint32_t n_rows = sig.kv_rows_len;
    const bool run = mask_meta.rows_pass == ggml_metalium_rows_pass::run;
    const uint32_t kv_len = run ? n_rows : (sig.kv_len + 31) / 32 * 32;
    const ggml_metalium_prefill_sdpa_chunks chunks = ggml_metalium_prefill_sdpa_chunks_for(
        sig.head_dim_q, sig.head_dim_v, sig.q_tokens, kv_len, sig.device.l1_budget);
    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        ctx->device->compute_with_storage_grid_size(),
        std::nullopt,
        chunks.q_chunk,
        chunks.k_chunk,
        /*exp_approx_mode=*/false,
    };
    // The prefill route's program (HiFi4, fp32 destination accumulation).
    const ttnn::WormholeComputeKernelConfig compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    const auto attend = [&](const ttnn::Tensor & q, const ttnn::Tensor & k, const ttnn::Tensor & v, const ttnn::Tensor & mask) {
        return ttnn::transformer::scaled_dot_product_attention(q, k, v, mask, /*is_causal=*/false, sig.scale,
            /*sliding_window_size=*/std::nullopt, /*memory_config=*/std::nullopt, program_config, compute_kernel_config,
            /*attention_sink=*/std::nullopt);
    };
    ttnn::Tensor res;
    if(run) {
        const uint32_t first = mask_meta.rows_param * 32;
        const ttsl::SmallVector<uint32_t> begin{0, 0, first, 0};
        const ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
        kt = ttnn::slice(kt, begin, ttsl::SmallVector<uint32_t>{1, sig.kv_heads, first + n_rows, sig.head_dim_k}, step);
        vt = ttnn::slice(vt, begin, ttsl::SmallVector<uint32_t>{1, sig.kv_heads, first + n_rows, sig.head_dim_v}, step);
        res = attend(qt, kt, vt, metalium_sdpa_mask(*realize_ggml_view(dst->src[3])));
    } else {
        GGML_ASSERT(!g_metalium_trace_capturing);
        std::vector<int32_t> rows;
        GGML_ASSERT(metalium_rows_values(dst->src[5], rows));
        const std::optional<std::vector<float>> dense = ggml_metalium_rows_dense_mask(rows.data(),
            mask_meta.attention_mask_shadow.data(), n_rows, sig.q_tokens, sig.streams, kv_len);
        GGML_ASSERT(dense.has_value());
        if(kv_len != sig.kv_len) {
            ttsl::SmallVector<std::array<uint32_t, 2>> padding(4, {0, 0});
            padding[2] = {0, kv_len - sig.kv_len};
            kt = ttnn::pad(kt, padding, 0.0f);
            vt = ttnn::pad(vt, padding, 0.0f);
        }
        const size_t slice_values = static_cast<size_t>(sig.q_tokens) * kv_len;
        const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, 1, sig.q_tokens, kv_len}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        std::vector<ttnn::Tensor> parts;
        for(uint32_t s = 0; s < sig.streams; ++s) {
            std::vector<bfloat16> values;
            values.reserve(slice_values);
            for(size_t i = 0; i < slice_values; ++i) {
                values.emplace_back((*dense)[s * slice_values + i]);
            }
            const ttnn::Tensor mask = ttnn::Tensor::from_vector(std::move(values), spec, ctx->device->get_mesh_device().get());
            const ttnn::Tensor q = sig.streams == 1 ? qt
                : ttnn::slice(qt, ttsl::SmallVector<uint32_t>{s, 0, 0, 0},
                    ttsl::SmallVector<uint32_t>{s + 1, sig.q_heads, sig.q_tokens, sig.head_dim_q}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            parts.push_back(attend(q, kt, vt, mask));
        }
        res = parts.size() == 1 ? parts.front() : ttnn::concat(parts, 0);
    }
    // [B, NQ, Sq, Dv] -> ggml's permuted [Dv, NQ, Sq, B] (ttnn [B, Sq, NQ, Dv]), as the prefill route.
    res = ttnn::transpose(res, 1, 2);
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), std::move(res));
}

// `heads`, where given, takes the prefill SDPA result head-major [B, n_head, Sq, Dv] instead of storing it; every other route
// stores the node's result and leaves it null.
// The query tokens of one stream kvq_attend takes under a mask: it runs a token at a time.
constexpr uint32_t GGML_METALIUM_KVQ_ATTEND_MAX_TOKENS = 8;

// Whether kvq_attend (kvq_attend.hpp) takes a node over two Q8_0 / Q4_0 roots: no sink, ALiBi or MLA, heads whose q rows
// fill tile blocks, one head_dim of whole tiles, n_kv of whole tiles. GGML_METALIUM_KVQ_ATTEND=0: the dequantize-then-attend
// path.
static bool metalium_kvq_attend_takes(const ggml_metalium_attention_signature & sig, const MetaliumKvCacheState & k_state,
                                      const MetaliumKvCacheState & v_state, const ggml_tensor * dst) {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_KVQ_ATTEND", true);
    return on && k_state.records != nullptr && v_state.records != nullptr && !sig.v_prefix_of_k && dst->src[4] == nullptr &&
        sig.max_bias == 0.0f && sig.logit_softcap == 0.0f && ttggml::kvq_attend_heads(sig.q_heads, sig.kv_heads) &&
        sig.head_dim_q == sig.kv_head_dim && sig.head_dim_v == sig.kv_head_dim && sig.kv_head_dim % 32 == 0 &&
        sig.kv_len % 32 == 0 && sig.kv_len <= sig.kv_capacity;
}

// The device mask kvq_attend reads in place of the causal limit: one row per query row (no per-head mask), TILE in DRAM,
// BFLOAT16 or FLOAT32; llama.cpp's masks are 0 / -inf without ALiBi, which kvq_attend_takes refuses.
static std::optional<ttnn::Tensor> metalium_kvq_attend_mask(const ggml_tensor * mask) {
    if(mask == nullptr || mask->ne[2] != 1) {
        return std::nullopt;
    }
    const ttnn::Tensor device = *realize_ggml_view(mask);
    if(device.layout() != tt::tt_metal::Layout::TILE || !device.memory_config().is_dram() || device.is_sharded() ||
       (device.dtype() != tt::tt_metal::DataType::BFLOAT16 && device.dtype() != tt::tt_metal::DataType::FLOAT32)) {
        return std::nullopt;
    }
    return device;
}

// GGML_METALIUM_HEAD_MASK_DECODE (default on): a one-token node of one stream under a per-head mask [n_kv, 1, NQ, 1] (a
// folded attention bias, Inkling 2) over a BFLOAT16 KV cache runs the decode SDPA with the mask as its explicit
// [1, 1, NQ, n_kv] mask (non-causal, no position: the mask alone defines visibility), q as the head rows the heads permute
// reads and K / V as the stream's rows [0, n_kv); the prefill route takes q and the output through transposes and the
// mask through a broadcast. The decode kernel adds the mask before the softmax scale, so it goes in divided by the scale.
// False (nothing run) where the node is not such a node.
// Whether the head-mask decode route takes `dst` (rel_bias_mask asks before it writes the mask in the route's form).
// The head-mask decode route's k chunk: 128 rows where kv_len is at most 512 and a multiple of 128 (Inkling 2 at a short
// context: 36.7 -> 28.3 µs a call on its SWA layers, 38.6 -> 25.9 on full attention at kv_len 256), else 32 (at 1.5k-2k rows
// 64 to 256 measured no better). GGML_METALIUM_SDPA_DECODE_K_CHUNK (32, 64, 128 or 256) overrides it where kv_len divides.
static uint32_t metalium_head_mask_decode_k_chunk(uint32_t kv_len)
{
    static const int64_t set = [] {
        const int64_t v = ggml_metalium_env_int("GGML_METALIUM_SDPA_DECODE_K_CHUNK", 0, 0, 256);
        GGML_ASSERT((v == 0 || v == 32 || v == 64 || v == 128 || v == 256) && "GGML_METALIUM_SDPA_DECODE_K_CHUNK: 32, 64, 128 or 256");
        return v;
    }();
    if (set != 0) {
        return kv_len % static_cast<uint32_t>(set) == 0 ? static_cast<uint32_t>(set) : GGML_METALIUM_SDPA_DECODE_K_CHUNK;
    }
    return kv_len <= 512 && kv_len % 128 == 0 ? 128u : GGML_METALIUM_SDPA_DECODE_K_CHUNK;
}

static bool metalium_head_mask_decode_takes(ggml_backend_metalium_context * ctx, const ggml_tensor * dst,
                                            const ggml_metalium_attention_signature & sig)
{
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_HEAD_MASK_DECODE", true);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    if(!on || sig.q_tokens != 1 || !sig.has_mask || mask == nullptr || sig.streams != 1 || sig.kv_rows || sig.v_prefix_of_k ||
       sig.logit_softcap != 0.0f || sig.max_bias != 0.0f || !(sig.scale > 0.0f) || mask->ne[0] != sig.kv_len || mask->ne[1] != 1 ||
       mask->ne[2] != sig.q_heads || mask->ne[3] != 1 || sig.kv_len % GGML_METALIUM_SDPA_DECODE_K_CHUNK != 0) {
        return false;
    }
    const bool q_is_head_permute = q->op == GGML_OP_PERMUTE && q->src[0] != nullptr && q->src[0]->ne[2] == 1 &&
        q->src[0]->ne[3] == 1 && q->op_params[0] == 0 && q->op_params[1] == 2 && q->op_params[2] == 1 && q->op_params[3] == 3;
    const std::shared_ptr<MetaliumKvCacheState> k_state = metalium_kv_state(dst->src[1]);
    const std::shared_ptr<MetaliumKvCacheState> v_state = metalium_kv_state(dst->src[2]);
    const auto bf16_tiles = [](const std::shared_ptr<ttnn::Tensor> & cache) {
        return cache != nullptr && cache->layout() == tt::tt_metal::Layout::TILE && cache->dtype() == tt::tt_metal::DataType::BFLOAT16;
    };
    return q_is_head_permute && k_state != nullptr && v_state != nullptr && bf16_tiles(k_state->cache) &&
        bf16_tiles(v_state->cache) && k_state->owning_device == ctx->device && v_state->owning_device == ctx->device &&
        ggml_metalium_explicit_decode_geometry_reject(sig.head_dim_q, sig.q_heads, sig.kv_heads, 1, sig.kv_len) ==
            ggml_metalium_decode_mask_reject::NONE;
}

bool ggml_metalium_head_mask_decode_takes(ggml_backend_metalium_context * ctx, const ggml_tensor * fa)
{
    return fa != nullptr && fa->op == GGML_OP_FLASH_ATTN_EXT &&
        metalium_head_mask_decode_takes(ctx, fa, ggml_backend_metalium_attention_signature(fa, ctx->dev));
}

static bool metalium_flash_attn_head_mask_decode(ggml_backend_metalium_context * ctx, ggml_tensor * dst,
                                                 const ggml_metalium_attention_signature & sig)
{
    if(!metalium_head_mask_decode_takes(ctx, dst, sig)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const std::shared_ptr<MetaliumKvCacheState> k_state = metalium_kv_state(dst->src[1]);
    const std::shared_ptr<MetaliumKvCacheState> v_state = metalium_kv_state(dst->src[2]);
    // the stream's rows [0, n_kv) of a [S, H, capacity, D] cache
    const auto window = [&](const ttnn::Tensor & cache) {
        const ttnn::Shape & shape = cache.logical_shape();
        const uint32_t stream = sig.kv_stream_start;
        if(shape[0] == 1 && shape[2] == sig.kv_len) {
            return cache;
        }
        return ttnn::slice(cache, ttsl::SmallVector<uint32_t>{stream, 0, 0, 0},
                           ttsl::SmallVector<uint32_t>{stream + 1, shape[1], sig.kv_len, shape[3]},
                           ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    const ttnn::Tensor & k_cache = *k_state->cache;
    const ttnn::Tensor & v_cache = *v_state->cache;
    ttnn::Tensor q_decode = metalium_attention_kernel_operand(*realize_ggml_view(q->src[0]), "q", q);
    if(q_decode.logical_shape() != ttnn::Shape({1, 1, sig.q_heads, sig.head_dim_q})) {
        q_decode = ttnn::reshape(q_decode, ttnn::Shape({1, 1, sig.q_heads, sig.head_dim_q}));
    }
    if(!q_decode.memory_config().is_dram()) {
        q_decode = ttnn::to_memory_config(q_decode, ttnn::DRAM_MEMORY_CONFIG);
    }
    // the decode kernel adds the mask to q k before the softmax scale (exp((q k + mask - max) scale)), as it takes the sink,
    // and a k chunk wholly at -inf zeroes the output: the mask goes in divided by the scale, its -inf entries finite. A mask
    // rel_bias_mask wrote for this route is already so; any other is reshaped, scaled and clamped here.
    const auto * mask_meta = static_cast<const ggml_tensor_extra_metalium *>(mask->extra);
    // (a prescaled mask is held in the route's shape, not the node's: read as held, not realized)
    const bool prescaled = mask_meta != nullptr && mask_meta->head_mask_prescaled && mask_meta->tensor != nullptr;
    ttnn::Tensor mask_heads = prescaled ? *mask_meta->tensor : *realize_ggml_view(mask);
    const ttnn::Shape mask_shape({1, 1, sig.q_heads, sig.kv_len});
    if(!prescaled) {
        if(mask_heads.logical_shape() != mask_shape) {
            mask_heads = ttnn::reshape(mask_heads, mask_shape);
        }
        if(mask_heads.layout() != tt::tt_metal::Layout::TILE) {
            mask_heads = ttnn::to_layout(mask_heads, tt::tt_metal::Layout::TILE);
        }
        mask_heads = ttnn::clamp(ttnn::multiply(mask_heads, 1.0f / sig.scale, tt::tt_metal::DataType::BFLOAT16),
                                 -1.0e30f, std::numeric_limits<float>::max());
    }
    GGML_ASSERT(mask_heads.logical_shape() == mask_shape && mask_heads.dtype() == tt::tt_metal::DataType::BFLOAT16);
    std::optional<const ttnn::Tensor> sink;
    if(dst->src[4] != nullptr) {
        sink.emplace(metalium_attention_sink(dst->src[4], sig.scale, true));
    }
    const uint32_t k_chunk = metalium_head_mask_decode_k_chunk(sig.kv_len);
    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        ctx->device->compute_with_storage_grid_size(),
        std::nullopt,
        k_chunk,
        k_chunk,
        false,
        16,
    };
    const ttnn::DeviceComputeKernelConfig compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = GGML_METALIUM_SDPA_DECODE_FP32_DEST,
        .packer_l1_acc = false,
    };
    // GGML_METALIUM_KV_WINDOW=0: a slice program each; else both windows in one page-copy program (kv_window.hpp)
    static const bool kv_window_on = ggml_metalium_env_flag("GGML_METALIUM_KV_WINDOW", true);
    std::vector<ttnn::Tensor> windows;
    if(kv_window_on && !(k_cache.logical_shape()[0] == 1 && k_cache.logical_shape()[2] == sig.kv_len) &&
       ttggml::kv_window_operand_refusal(k_cache, v_cache, sig.kv_stream_start, sig.kv_len) == nullptr) {
        windows = ttggml::kv_window(k_cache, v_cache, sig.kv_stream_start, sig.kv_len);
    } else {
        windows = {window(k_cache), window(v_cache)};
    }
    const ttnn::Tensor res = ttnn::transformer::scaled_dot_product_attention_decode(
        q_decode, windows[0], windows[1],
        /*is_causal=*/false,
        std::optional<const ttnn::Tensor>(mask_heads),
        /*cur_pos=*/{},
        /*cur_pos_tensor=*/std::nullopt,
        sink,
        sig.scale,
        /*sliding_window_size=*/std::nullopt,
        ttnn::DRAM_MEMORY_CONFIG,
        program_config,
        compute_kernel_config,
        /*share_cache=*/std::nullopt);
    // [1, 1, NQ, Dv] is ggml's [Dv, NQ, 1, 1] output
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(dst->extra), reshape_tt_tensor_into_ggml(res, dst));
    metalium_log_once("flash attention: a one-token node under a per-head mask runs the decode SDPA with the mask explicit "
                      "(GGML_METALIUM_HEAD_MASK_DECODE)");
    metalium_log_once(fmt::format("head-mask decode SDPA: kv_len {} k chunk {} ({} heads, {} kv heads, head dim {})", sig.kv_len, k_chunk,
                                  sig.q_heads, sig.kv_heads, sig.head_dim_q));
    return true;
}

void ggml_backend_metalium_flash_attn(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst,
                                             std::shared_ptr<ttnn::Tensor> * heads, bool * joined)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    // The node is a reader of its mask's prepared static form whatever lowering it takes: a first reader drops what a closed
    // group left, the last reader of the group drops what it made.
    struct decode_mask_reader_scope {
        ggml_metalium_decode_mask_pass<ttnn::Tensor> & pass;
        const ggml_tensor * node;
        const ggml_metalium_operand_reader reader;
        ~decode_mask_reader_scope() { pass.end(node, reader); }
    } decode_mask_reader{ctx->decode_masks, dst, ctx->decode_masks.begin(dst)};
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    ggml_metalium_attention_signature sig = ggml_backend_metalium_attention_signature(dst, ctx->dev);
    if(sig.kv_rows) {
        // The graph-entry proof decided how this pass runs the node over its K/V rows (metalium_kv_prepare_graph).
        const auto * rows_meta = static_cast<const ggml_tensor_extra_metalium *>(dst->src[3]->extra);
        GGML_ASSERT(rows_meta != nullptr);
        switch(rows_meta->rows_pass) {
            case ggml_metalium_rows_pass::dense:
                sig = ggml_metalium_rows_dense_signature(sig);
                break;
            case ggml_metalium_rows_pass::paged:
                metalium_flash_attn_rows_paged(ctx, dst, sig, *rows_meta);
                return;
            case ggml_metalium_rows_pass::run:
            case ggml_metalium_rows_pass::dense_mask:
                metalium_flash_attn_rows_prefill(ctx, dst, sig, *rows_meta);
                return;
            case ggml_metalium_rows_pass::none:
                GGML_ABORT("flash attention node '%s' over K/V rows has no pass from the graph-entry proof", dst->name);
        }
    }
    const ggml_metalium_attention_route route = ggml_metalium_attention_route_for(sig, g_attention_switches);
    switch(route) {
        case ggml_metalium_attention_route::cpu:
            GGML_ABORT("flash attention node '%s' was placed on the device with a cpu route", dst->name);
        case ggml_metalium_attention_route::rows:
            GGML_ABORT("flash attention node '%s' over K/V rows reached dispatch without its pass", dst->name);
        case ggml_metalium_attention_route::softcap:
            metalium_flash_attn_softcap(ctx, dst, sig);
            return;
        case ggml_metalium_attention_route::decode_causal: {
            std::shared_ptr<MetaliumKvCacheState> k_state = metalium_kv_state(dst->src[1]);
            std::shared_ptr<MetaliumKvCacheState> v_state = metalium_kv_state(dst->src[2]);
            GGML_ASSERT(k_state != nullptr && v_state != nullptr);
            const auto * mask_meta = static_cast<const ggml_tensor_extra_metalium *>(dst->src[3]->extra);
            GGML_ASSERT(mask_meta != nullptr);
            if(mask_meta->decode_pass == ggml_metalium_decode_pass::device_mask) {
                // The prefill SDPA below over the device copy of the mask.
                break;
            }
            // The sliding window the proof read from the mask rows of this pass (0: none).
            const uint32_t window = mask_meta->decode_window;
            const uint32_t users = std::max<uint32_t>(sig.kv_stream_count, 1);
            const ggml_metalium_admission & decode_admission = ctx->dev_ctx->admission;
            if((window != 0 && mask_meta->decode_pass == ggml_metalium_decode_pass::causal) ||
               mask_meta->decode_pass == ggml_metalium_decode_pass::explicit_static) {
                decode_admission.mark_taken(ggml_metalium_arch_path::decode_window_default);
            }
            if(mask_meta->decode_pass == ggml_metalium_decode_pass::explicit_mask && sig.kv_stream_count > 1) {
                decode_admission.mark_taken(ggml_metalium_arch_path::decode_explicit_streams);
            }
            // Admission judged the causal program against the empty bank; the call is fitted to the L1 above the buffers live now,
            // on fewer cores per KV head if needed. With no rung left the pass runs on the CPU, which a capture cannot record:
            // the capture gives up and the graph runs eagerly.
            GGML_ASSERT(mask_meta->decode_pass != ggml_metalium_decode_pass::host || mask_meta->decode_host_reason != nullptr);
            const char * host_reason = mask_meta->decode_pass == ggml_metalium_decode_pass::host ? mask_meta->decode_host_reason : nullptr;
            // The proof had no values for the mask: read them back now that the graph computed them, and take the explicit-mask
            // lowering only for a set it takes, else the CPU.
            std::vector<float> mask_read_back;
            const std::vector<float> * mask_values = &mask_meta->attention_mask_shadow;
            if(mask_meta->decode_mask_readback) {
                GGML_ASSERT(!g_metalium_trace_capturing);
                const ggml_tensor * mask = dst->src[3];
                mask_read_back.resize(static_cast<size_t>(ggml_nelements(mask)));
                const std::shared_ptr<ttnn::Tensor> mask_device = realize_ggml_view(mask);
                if(mask_device->dtype() == tt::tt_metal::DataType::FLOAT32) {
                    copy_tt_tensor_to_host_pointer<float>(*mask_device, mask_read_back.data(), GGML_TYPE_F32);
                } else {
                    GGML_ASSERT(mask_device->dtype() == tt::tt_metal::DataType::BFLOAT16);
                    copy_tt_tensor_to_host_pointer<bfloat16>(*mask_device, mask_read_back.data(), GGML_TYPE_F32);
                }
                mask_values = &mask_read_back;
                const uint32_t rows = static_cast<uint32_t>(mask->ne[0]);
                for(uint32_t b = 0; host_reason == nullptr && b < sig.streams; ++b) {
                    const std::vector<float> values(mask_read_back.begin() + static_cast<size_t>(b) * rows,
                        mask_read_back.begin() + static_cast<size_t>(b + 1) * rows);
                    const int64_t row_ne[GGML_MAX_DIMS] = {rows, 1, 1, 1};
                    const char * analysis = nullptr;
                    const int32_t written_row = k_state->decode_position->positions[b];
                    if(!ggml_metalium_analyze_explicit_decode_mask(values, row_ne, &analysis).has_value()) {
                        host_reason = analysis;
                    } else if(written_row < 0 || written_row >= static_cast<int32_t>(rows) || values[written_row] != 0.0f) {
                        host_reason = "the mask hides the row the writers fill";
                    } else if(!ggml_metalium_explicit_decode_mask_rows_valid(values, k_state->valid_rows, v_state->valid_rows,
                                  static_cast<size_t>(sig.kv_stream_start + b) * sig.kv_capacity)) {
                        // The proof's own refusal with the values known: no side has the data to compute the node.
                        GGML_ABORT("decode attention '%s': the mask read back shows a row not populated in both K and V", dst->name);
                    }
                }
            }
            uint32_t l1_reserve = 0;
            std::optional<ggml_metalium_causal_decode_program> program;
            if(mask_meta->decode_pass == ggml_metalium_decode_pass::causal) {
                const auto program_within = [&](uint32_t reserve) {
                    return ggml_metalium_causal_decode_program_for(
                        sig.kv_head_dim, sig.head_dim_v, sig.q_heads, sig.kv_heads, users, sig.device.grid_cores, sig.kv_capacity,
                        ggml_metalium_l1_budget_above_tenants(sig.device.l1_budget, reserve), window != 0);
                };
                l1_reserve = metalium_l1_live_reserve(ctx->device);
                program = program_within(l1_reserve);
                // L1 handoffs live across the attention give way to the program admitted on the empty bank
                const auto admitted = program_within(0);
                const auto runs_admitted = [&] {
                    return program.has_value() && admitted.has_value() && program->k_chunk == admitted->k_chunk &&
                        program->cores_per_head == admitted->cores_per_head;
                };
                if(admitted.has_value() && !runs_admitted()) {
                    metalium_l1_handoffs_give_way(ctx, "the decode attention", [&] {
                        l1_reserve = metalium_l1_live_reserve(ctx->device);
                        program = program_within(l1_reserve);
                        return runs_admitted();
                    });
                }
                if(!program.has_value()) {
                    host_reason = "the causal decode kernel does not fit the L1 left above the live L1 buffers";
                    if(g_metalium_trace_capturing) {
                        throw std::runtime_error(fmt::format("decode attention '{}': {}", dst->name, host_reason));
                    }
                }
            }
            if(host_reason != nullptr) {
                // Neither device lowering takes this pass: the node runs on the CPU over the operands read back, q through its realized
                // view, K and V as the token rows of each stream [s0, s0 + ns) at s * capacity, the mask and sinks from their shadows.
                // Untraced.
                GGML_ASSERT(!g_metalium_trace_capturing);
                const ggml_tensor * q = dst->src[0];
                const ggml_tensor * k_root = metalium_kv_root(dst->src[1]);
                const ggml_tensor * v_root = metalium_kv_root(dst->src[2]);
                GGML_ASSERT(k_root != nullptr && v_root != nullptr);
                const uint32_t streams = sig.streams;
                std::vector<float> q_host(static_cast<size_t>(ggml_nelements(q)));
                const std::shared_ptr<ttnn::Tensor> q_device = realize_ggml_view(q);
                if(q_device->dtype() == tt::tt_metal::DataType::FLOAT32) {
                    copy_tt_tensor_to_host_pointer<float>(*q_device, q_host.data(), GGML_TYPE_F32);
                } else {
                    GGML_ASSERT(q_device->dtype() == tt::tt_metal::DataType::BFLOAT16);
                    copy_tt_tensor_to_host_pointer<bfloat16>(*q_device, q_host.data(), GGML_TYPE_F32);
                }
                // Each root's own type: llama pairs -ctk and -ctv freely and the CPU kernel takes them apart.
                const int64_t row_values = static_cast<int64_t>(sig.kv_head_dim) * sig.kv_head_count;
                const size_t k_stream_bytes = static_cast<size_t>(sig.kv_len) * ggml_row_size(k_root->type, row_values);
                const size_t v_stream_bytes = static_cast<size_t>(sig.kv_len) * ggml_row_size(v_root->type, row_values);
                std::vector<std::byte> k_rows(k_stream_bytes * streams);
                std::vector<std::byte> v_rows(v_stream_bytes * streams);
                for(uint32_t b = 0; b < streams; ++b) {
                    const size_t stream = sig.kv_stream_start + b;
                    metalium_read_kv_range(k_root, k_rows.data() + b * k_stream_bytes,
                        stream * sig.kv_capacity * ggml_row_size(k_root->type, row_values), k_stream_bytes);
                    metalium_read_kv_range(v_root, v_rows.data() + b * v_stream_bytes,
                        stream * sig.kv_capacity * ggml_row_size(v_root->type, row_values), v_stream_bytes);
                }
                static const std::vector<float> no_sinks;
                // The sinks' F32 values are the vector's whole-upload shadow.
                const std::vector<float> & sinks = dst->src[4] != nullptr ? metalium_f32_vector_values(dst->src[4]) : no_sinks;
                const std::vector<float> result = metalium_flash_attn_host(dst, q_host,
                    k_root->type, k_rows.data(), v_root->type, v_rows.data(), *mask_values, sinks);
                // [ns, 1, NQ, D] BF16 tiles in DRAM, the layout the device consumers read; from_vector tiles on the host.
                std::vector<bfloat16> values;
                values.reserve(result.size());
                for(float value : result) {
                    values.emplace_back(value);
                }
                const tt::tt_metal::TensorSpec spec(
                    ttnn::Shape({streams, 1u, sig.q_heads, sig.kv_head_dim}),
                    tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
                        tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(
                    ttnn::Tensor::from_vector(std::move(values), spec, ctx->device->get_mesh_device().get()), dst));
                g_metalium_host_attention_passes++;
                // Over several streams the line also names the stream whose mask row the reason is about (-1: the writers).
                metalium_log_once(fmt::format(
                    "decode attention: {} (K binding {}, V binding {}{}); the node runs on the CPU for such passes",
                    host_reason, metalium_kv_binding_state(k_state.get()),
                    metalium_kv_binding_state(v_state.get()),
                    sig.kv_stream_count > 1 ? fmt::format(", stream {}", mask_meta->decode_host_stream) : std::string()));
                if(metalium_kv_trace_enabled()) {
                    // pos= is the writer the proof saw: K's binding under the current allocation epoch, one row per stream, -1 when none.
                    const MetaliumKvPositionInput * k_writer = metalium_kv_bound_writer(k_state.get());
                    metalium_log(GGML_LOG_LEVEL_INFO,
                        "METALIUM_KV attention op=flash_attn_ext_host pos={}{} k_binding={} v_binding={} epoch={} n_kv={} mask_mode=host reason=\"{}\" host_kv_bytes={}",
                        k_writer != nullptr ? fmt::format("{}", fmt::join(k_writer->positions, ",")) : std::string("-1"),
                        sig.kv_stream_count > 1
                            ? fmt::format(" streams={} active={} first={} stream={}", sig.kv_stream_count, streams,
                                sig.kv_stream_start, mask_meta->decode_host_stream)
                            : std::string(),
                        metalium_kv_binding_state(k_state.get()), metalium_kv_binding_state(v_state.get()),
                        metalium_kv_allocation_epoch(),
                        sig.kv_len, host_reason, k_rows.size() + v_rows.size());
                }
                return;
            }
            GGML_ASSERT((k_state->cache != nullptr || k_state->records != nullptr) &&
                (v_state->cache != nullptr || v_state->records != nullptr) &&
                k_state->owning_device == ctx->device && v_state->owning_device == ctx->device);
            // The graph-entry proof bound both writers and checked the mask against them: one written row in each of the node's streams
            // [first, first + active) of the root's `users`.
            GGML_ASSERT(k_state->decode_position != nullptr && v_state->decode_position != nullptr);
            const MetaliumKvPositionInput & position = *k_state->decode_position;
            const uint32_t active = sig.streams;
            const uint32_t first = sig.kv_stream_start;
            // The node's queries as [1, active, NQ, D] (the decode op's form).
            const auto decode_q = [&]() {
                // build_attn_mha hands q over as permute(0, 2, 1, 3) of the roped heads [D, NQ, 1, ns], whose device tensor is
                // [ns, 1, NQ, D]: swapping the two leading dims gives the [1, B = ns, NQ, D] the decode op takes, a reshape.
                const ggml_tensor * q = dst->src[0];
                const bool q_is_head_permute = q->op == GGML_OP_PERMUTE && q->src[0] != nullptr && q->src[0]->ne[2] == 1 &&
                    q->op_params[0] == 0 && q->op_params[1] == 2 && q->op_params[2] == 1 && q->op_params[3] == 3;
                ttnn::Tensor q_decode = metalium_attention_kernel_operand(q_is_head_permute
                    ? *realize_ggml_view(q->src[0])
                    : ttnn::permute(*realize_ggml_view(q), ttsl::SmallVector<int64_t>{2, 0, 1, 3}), "q", q);
                if(!q_is_head_permute) {
                    metalium_log_once(fmt::format(
                        "flash attention decode: q is not the head permute, realized and permuted back: {} [{}, {}, {}, {}]",
                        ggml_op_desc(q), q->ne[0], q->ne[1], q->ne[2], q->ne[3]));
                } else if(active != 1) {
                    q_decode = ttnn::reshape(q_decode, ttnn::Shape({1, active, sig.q_heads, sig.head_dim_q}));
                }
                return q_decode;
            };
            // Both roots Q8_0 / Q4_0 under the plain causal pass or the explicit-mask pass: attention over their records in place
            // (kvq_attend.hpp), stream by stream, each causal limit read on device from the K root's position page, or each
            // stream's mask row read on device; no dequantized copy.
            const std::optional<ttnn::Tensor> kvq_mask = mask_meta->decode_pass == ggml_metalium_decode_pass::explicit_mask
                ? metalium_kvq_attend_mask(dst->src[3]) : std::nullopt;
            if(metalium_kvq_attend_takes(sig, *k_state, *v_state, dst) &&
               ((mask_meta->decode_pass == ggml_metalium_decode_pass::causal && window == 0) || kvq_mask.has_value())) {
                ttnn::Tensor q_one = decode_q();
                if(!q_one.memory_config().is_dram()) {
                    q_one = ttnn::to_memory_config(q_one, ttnn::DRAM_MEMORY_CONFIG);
                }
                const ttnn::Tensor positions = k_state->decode_positions != nullptr ? *k_state->decode_positions : *position.tensor;
                const ttnn::Tensor res = ttggml::kvq_attend(q_one, *k_state->records, k_state->type, *v_state->records,
                    v_state->type, positions, sig.kv_heads, sig.kv_head_dim, sig.kv_capacity, sig.kv_len, first, sig.scale,
                    kvq_mask);
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(res, dst));
                if(metalium_kv_trace_enabled()) {
                    metalium_log(GGML_LOG_LEVEL_INFO,
                        "METALIUM_KV attention op=kvq_attend pos={} n_kv={} mask_mode={} streams={} k_type={} v_type={} host_kv_bytes=0",
                        fmt::join(position.positions, ","), sig.kv_len, kvq_mask ? "explicit" : "causal", active,
                        ggml_type_name(k_state->type), ggml_type_name(v_state->type));
                }
                return;
            }
            // A Q8_0 / Q4_0 root is read as its rows [0, n_kv) dequantized.
            const ttnn::Tensor & k_cache = metalium_kv_values(*k_state, sig.kv_len, first, active);
            const ttnn::Tensor & v_cache = sig.v_prefix_of_k ? k_cache : metalium_kv_values(*v_state, sig.kv_len, first, active);
            GGML_ASSERT(position.tensor != nullptr && position.writer.steps == 1 &&
                position.positions.size() == active);

            std::optional<const ttnn::Tensor> sink;
            if(dst->src[4] != nullptr) {
                sink.emplace(metalium_attention_sink(dst->src[4], sig.scale, true));
            }
            if(mask_meta->decode_pass == ggml_metalium_decode_pass::explicit_static) {
                // A window wrapped around the bounded cache: the static explicit-mask call over every row of the node's streams, the mask
                // read on the device, the same program whatever the window's phase, so the pass is captured and replayed. The proof
                // admitted a sink under GGML_METALIUM_DECODE_WINDOW only; never an MLA node.
                GGML_ASSERT(!sink.has_value() || ggml_metalium_decode_window_on(g_attention_switches.decode_window, ggml_metalium_facts_admission(sig.device)));
                GGML_ASSERT(!sig.v_prefix_of_k && first + active <= users);
                const ttnn::Tensor res = metalium_sdpa_decode_window_static(
                    ctx, dst->src[0], k_cache, v_cache, dst->src[3], first, sink, sig.scale);
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(res, dst));
                if(metalium_kv_trace_enabled()) {
                    metalium_log(GGML_LOG_LEVEL_INFO,
                        "METALIUM_KV attention op=sdpa_decode_static pos={}{} n_kv={} mask_mode=static window={} k_address={} v_address={} host_kv_bytes=0",
                        fmt::join(position.positions, ","),
                        users > 1 ? fmt::format(" streams={} active={} first={}", users, active, first) : std::string(),
                        sig.kv_len, window, k_cache.buffer()->address(), v_cache.buffer()->address());
                }
                return;
            }
            if(mask_meta->decode_pass == ggml_metalium_decode_pass::explicit_mask) {
                // A 0/-inf mask that is not the kernel's set: a run the written row does not end, a window the window program does not
                // take or wrapped around a bounded cache, streams with no common window, one sequence's cells in a shared cache. One call
                // of one user per stream of the node [first, first + active) over that stream's rows, its mask row and written row; results
                // in stream order. Only the k chunks holding visible rows reach the kernel, so this pass runs outside trace capture and
                // replay. A sink is admitted only under GGML_METALIUM_DECODE_WINDOW, never an MLA node (its op is causal only).
                GGML_ASSERT(!sink.has_value() || ggml_metalium_decode_window_on(g_attention_switches.decode_window, ggml_metalium_facts_admission(sig.device)));
                GGML_ASSERT(!sig.v_prefix_of_k && first + active <= users);
                const ttnn::Tensor res = metalium_sdpa_decode_explicit_mask(
                    ctx,
                    dst->src[0],
                    k_cache,
                    v_cache,
                    dst->src[3],
                    *mask_values,
                    k_state->valid_rows,
                    v_state->valid_rows,
                    first,
                    position.positions,
                    sink,
                    sig.scale);
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(res, dst));
                return;
            }
            GGML_ASSERT(route == ggml_metalium_attention_route::decode_causal);

            ttnn::Tensor q_decode = decode_q();
            if(active != users) {
                // The op takes one user per cache stream (K batch == Q batch): a filler row stands in for each stream
                // the node does not read, whose position -1 every kernel of the call skips.
                const ttnn::Tensor filler = ttnn::slice(q_decode, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},
                    ttsl::SmallVector<uint32_t>{1, 1, sig.q_heads, sig.head_dim_q}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
                std::vector<ttnn::Tensor> parts;
                if(first > 0) {
                    parts.push_back(ttnn::repeat(filler, ttnn::Shape({1, first, 1, 1})));
                }
                parts.push_back(q_decode);
                if(first + active < users) {
                    parts.push_back(ttnn::repeat(filler, ttnn::Shape({1, users - first - active, 1, 1})));
                }
                q_decode = ttnn::concat(parts, 1);
            }
            if(!q_decode.memory_config().is_dram()) {
                q_decode = ttnn::to_memory_config(q_decode, ttnn::DRAM_MEMORY_CONFIG);
            }
            // is_causal over rows [0, P], or [max(0, P + 1 - W), P] with the sliding window W read from the mask rows (a program
            // argument, so a trace replays only on that W), P read on device from the K root's position page; the whole grid, the
            // wrapper's own k chunk (0) unless its circular buffers would not fit L1.
            GGML_ASSERT(program.has_value());
            if(program->cores_per_head != GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD) {
                metalium_log_once(fmt::format(
                    "decode attention: no causal program on {} cores per KV head fits the L1 above the live L1 buffers; "
                    "running k chunk {} on at most {} cores per KV head",
                    GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD, program->k_chunk, program->cores_per_head));
            }
            // GGML_METALIUM_SDPA_DECODE_CORES_PER_HEAD: the causal decode program's max_cores_per_head_batch cap. Unset: 8 on
            // Blackhole for GQA decode over 4 or more KV heads (fewer cores per KV head cut the program's fixed cost at every
            // context length measured, 0 to 16k cells, on 4 and 8 KV heads), the program's own cap elsewhere (MLA's single latent
            // head on 8 cores lost 8.5 % at 4k); 0 keeps the program's own cap; 1 to 64 caps every causal decode there.
            static const int64_t cores_per_head_set = ggml_metalium_env_int("GGML_METALIUM_SDPA_DECODE_CORES_PER_HEAD", -1, 0,
                                                                            GGML_METALIUM_SDPA_DECODE_MAX_CORES_PER_HEAD);
            // The default cap only where it was measured to win: GQA decode (not MLA's latent head) over at least
            // GGML_METALIUM_SDPA_DECODE_CAP_MIN_KV_HEADS KV heads, so heads x cap still spreads over a good part of the grid.
            const bool cap_by_default = ctx->device->arch() == tt::ARCH::BLACKHOLE && !sig.v_prefix_of_k &&
                sig.kv_heads >= GGML_METALIUM_SDPA_DECODE_CAP_MIN_KV_HEADS;
            const int64_t cores_per_head_cap = cores_per_head_set >= 0 ? cores_per_head_set
                : cap_by_default ? GGML_METALIUM_SDPA_DECODE_BLACKHOLE_CORES_PER_HEAD : 0;
            const uint32_t cores_per_head = cores_per_head_cap > 0
                ? std::min<uint32_t>(program->cores_per_head, (uint32_t) cores_per_head_cap) : program->cores_per_head;
            const ttnn::operations::transformer::SDPAProgramConfig program_config{
                ctx->device->compute_with_storage_grid_size(),
                std::nullopt,
                /*q_chunk_size=*/0,
                program->k_chunk,
                /*exp_approx_mode=*/std::nullopt,
                cores_per_head,
            };
            // The K writer's [1, users] position page as the K root holds it (its address never moves), or the writer's own where a
            // second decode writer of the root released it: the row each stream writes this step, -1 for a stream it does not.
            const std::optional<const ttnn::Tensor> cur_pos_tensor(
                k_state->decode_positions != nullptr ? *k_state->decode_positions : *position.tensor);
            const std::optional<uint32_t> sliding_window = window != 0 ? std::optional<uint32_t>(window) : std::nullopt;
            // V a dim-prefix window of the K root: the MLA call takes the K cache alone and reads V as the first
            // head_dim_v columns of each of its rows (no V tensor), causal only; its result is [1, 1, NQ, Dv].
            ttnn::Tensor res = sig.v_prefix_of_k
                ? ttnn::transformer::flash_multi_latent_attention_decode(
                    q_decode,
                    k_cache,
                    /*input_tensor_v=*/std::nullopt,
                    sig.head_dim_v,
                    /*is_causal=*/true,
                    /*attn_mask=*/std::nullopt,
                    /*cur_pos=*/{},
                    cur_pos_tensor,
                    sink,
                    sig.scale,
                    sliding_window,
                    ttnn::DRAM_MEMORY_CONFIG,
                    program_config,
                    make_attention_compute_kernel_config(ctx->device))
                : ttnn::transformer::scaled_dot_product_attention_decode(
                    q_decode,
                    k_cache,
                    v_cache,
                    /*is_causal=*/true,
                    /*attn_mask=*/std::nullopt,
                    /*cur_pos=*/{},
                    cur_pos_tensor,
                    sink,
                    sig.scale,
                    sliding_window,
                    ttnn::DRAM_MEMORY_CONFIG,
                    program_config,
                    make_attention_compute_kernel_config(ctx->device),
                    /*share_cache=*/std::nullopt);
            if(active != users) {
                const std::array<uint32_t, 4> shape = res.logical_shape().to_array_4D();
                res = ttnn::slice(res, ttsl::SmallVector<uint32_t>{0, first, 0, 0},
                    ttsl::SmallVector<uint32_t>{1, first + active, shape[2], shape[3]}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            }
            // [1, ns, NQ, Dv] is ggml's [Dv, NQ, 1, ns] output.
            ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(res, dst));
            if(metalium_kv_trace_enabled()) {
                metalium_log(GGML_LOG_LEVEL_INFO,
                    "METALIUM_KV attention op={} pos={}{} n_kv={} mask_mode={} window={} k_chunk={} cores_per_head={} l1_reserve={} k_address={} v_address={} host_kv_bytes=0",
                    sig.v_prefix_of_k ? "flash_mla_decode" : "sdpa_decode",
                    fmt::join(position.positions, ","),
                    users > 1 ? fmt::format(" streams={} active={} first={}", users, active, first) : std::string(),
                    sig.kv_len,
                    window != 0 ? "causal_window" : "causal",
                    window,
                    program->k_chunk,
                    program->cores_per_head,
                    l1_reserve,
                    k_cache.buffer()->address(),
                    v_cache.buffer()->address());
            }
            return;
        }
        case ggml_metalium_attention_route::prefill: {
            // A few query tokens of one stream over two Q8_0 / Q4_0 roots under a mask (a unified cache's sequences decoding
            // together): kvq_attend a token at a time over the records in place, each token's mask row read on device.
            const std::shared_ptr<MetaliumKvCacheState> k_state = metalium_kv_state(dst->src[1]);
            const std::shared_ptr<MetaliumKvCacheState> v_state = metalium_kv_state(dst->src[2]);
            if(k_state == nullptr || v_state == nullptr || k_state->owning_device != ctx->device ||
               v_state->owning_device != ctx->device || sig.streams != 1 || sig.q_tokens < 2 ||
               sig.q_tokens > GGML_METALIUM_KVQ_ATTEND_MAX_TOKENS || !sig.has_mask || sig.mask_ne[3] != 1 ||
               !metalium_kvq_attend_takes(sig, *k_state, *v_state, dst)) {
                break;
            }
            const std::optional<ttnn::Tensor> kvq_mask = metalium_kvq_attend_mask(dst->src[3]);
            if(!kvq_mask.has_value()) {
                break;
            }
            // q as [1, tokens, NQ, D]: the roped heads [D, NQ, tokens, 1] under build_attn_mha's permute(0, 2, 1, 3).
            const ggml_tensor * q = dst->src[0];
            const bool q_is_head_permute = q->op == GGML_OP_PERMUTE && q->src[0] != nullptr && q->op_params[0] == 0 &&
                q->op_params[1] == 2 && q->op_params[2] == 1 && q->op_params[3] == 3;
            ttnn::Tensor q_tokens = metalium_attention_kernel_operand(q_is_head_permute
                ? *realize_ggml_view(q->src[0])
                : ttnn::permute(*realize_ggml_view(q), ttsl::SmallVector<int64_t>{0, 2, 1, 3}), "q", q);
            if(!q_tokens.memory_config().is_dram()) {
                q_tokens = ttnn::to_memory_config(q_tokens, ttnn::DRAM_MEMORY_CONFIG);
            }
            const ttnn::Tensor res = ttggml::kvq_attend(q_tokens, *k_state->records, k_state->type, *v_state->records,
                v_state->type, std::nullopt, sig.kv_heads, sig.kv_head_dim, sig.kv_capacity, sig.kv_len, sig.kv_stream_start,
                sig.scale, kvq_mask, /*stream_per_slab=*/false);
            ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(res, dst));
            if(metalium_kv_trace_enabled()) {
                metalium_log(GGML_LOG_LEVEL_INFO,
                    "METALIUM_KV attention op=kvq_attend tokens={} n_kv={} mask_mode=explicit stream={} k_type={} v_type={} host_kv_bytes=0",
                    sig.q_tokens, sig.kv_len, sig.kv_stream_start, ggml_type_name(k_state->type), ggml_type_name(v_state->type));
            }
            return;
        }
    }

    if(heads == nullptr && metalium_flash_attn_head_mask_decode(ctx, dst, sig)) {
        return;
    }
    // Prefill SDPA on the canonical operands, in ttnn order (ggml ne[] reversed), BFLOAT16, GQA and batch included:
    //   q    [D,    Sq,   NQ,  B] -> [B,     NQ,     Sq, D]
    //   k    [D,    n_kv, KVH, B] -> [B,     KVH,    n_kv, D]
    //   v    [D,    n_kv, KVH, B] -> [B,     KVH,    n_kv, D]
    //   mask [n_kv, Sq,   1|NQ, B|1] -> [B|1,   1|NQ,   Sq, n_kv]
    //   sinks [NQ]                 -> [1,     NQ,     1,  1]  (sink / scale)
    // The additive mask carries causality and any window, so is_causal=false (the wrapper folds 1 / scale into the mask). Under
    // prefill_sdpa_causal a plain causal mask runs the causal program with no mask, and a mask with a wholly masked block
    // passes its block map. A FLOAT32 q is cast to BFLOAT16.
    ttnn::Tensor qt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[0]), "q", dst->src[0]);
    ttnn::Tensor kt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[1]), "k", dst->src[1]);
    // V a dim-prefix window of the K root is read by flash_mla_prefill from kt itself; a KEY/VALUE pair realizes its V.
    std::optional<ttnn::Tensor> vt;
    if(!sig.v_prefix_of_k) {
        vt = metalium_attention_kernel_operand(*realize_ggml_view(dst->src[2]), "v", dst->src[2]);
    }
    // A KEY/VALUE pair whose widths are not one whole-tile head dim runs zero padded to it (the result sliced back below).
    const uint32_t head_dim = sig.v_prefix_of_k ? sig.head_dim_k : ggml_metalium_sdpa_prefill_padded_head_dim(sig.head_dim_k, sig.head_dim_v);
    const uint32_t head_dim_v = sig.v_prefix_of_k ? sig.head_dim_v : head_dim;
    if(!sig.v_prefix_of_k) {
        const auto pad_to_head_dim = [head_dim](ttnn::Tensor & operand) {
            const uint32_t width = operand.logical_shape()[-1];
            if(width < head_dim) {
                ttsl::SmallVector<std::array<uint32_t, 2>> padding(4, {0, 0});
                padding[3] = {0, head_dim - width};
                operand = ttnn::pad(operand, padding, 0.0f);
            }
        };
        pad_to_head_dim(qt);
        pad_to_head_dim(kt);
        pad_to_head_dim(*vt);
    }
    std::optional<ttnn::Tensor> sink;
    if(dst->src[4] != nullptr) {
        sink = metalium_attention_sink(dst->src[4], sig.scale, false);
    }
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    const char * refusal = nullptr;
    // The mask's upload summary (set_tensor), read only outside a capture: a replay would bake one pass's lowering.
    const ggml_tensor * mask_node = dst->src[3];
    const auto * mask_meta = mask_node != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(mask_node->extra) : nullptr;
    const ggml_metalium_prefill_mask_form * form = mask_meta != nullptr && mask_meta->prefill_attention_mask &&
            mask_meta->prefill_mask_form.valid && !g_metalium_trace_capturing &&
            ggml_get_op_params_f32(dst, 1) == 0.0f &&
            mask_meta->prefill_mask_form.rows == static_cast<uint32_t>(dst->src[0]->ne[1]) &&
            mask_meta->prefill_mask_form.n_kv == static_cast<uint32_t>(dst->src[1]->ne[1])
        ? &mask_meta->prefill_mask_form : nullptr;
    const bool skip_masked = form != nullptr &&
        ggml_metalium_prefill_sdpa_causal_admits(metalium_prefill_sdpa_switch(metalium_prefill_sdpa_knob::causal), admission, &refusal);
    // The causal program when every stream is plain causal over K's own rows; MLA keeps its mask (its call takes it).
    const bool causal = skip_masked && form->plain_causal && !sig.v_prefix_of_k;
    // The non-streaming program takes the MLA call's V width, so MLA keeps HiFi4 / FP32 destination.
    const bool streaming = !sig.v_prefix_of_k &&
        ggml_metalium_prefill_sdpa_streaming_admits(metalium_prefill_sdpa_switch(metalium_prefill_sdpa_knob::streaming), admission,
            ctx->has_head_dim_512_attention, &refusal);
    const bool bf8 = !sig.v_prefix_of_k &&
        ggml_metalium_prefill_sdpa_bf8_admits(metalium_prefill_sdpa_switch(metalium_prefill_sdpa_knob::bf8), admission, &refusal);
    if(bf8) {
        // Only BFLOAT16 operands narrow; a K or V root already held as a block float stays as it is.
        const auto narrow = [](ttnn::Tensor & operand) {
            if(operand.dtype() == tt::tt_metal::DataType::BFLOAT16) {
                operand = ttnn::typecast(operand, tt::tt_metal::DataType::BFLOAT8_B);
            }
        };
        narrow(qt);
        narrow(kt);
        narrow(*vt);
    }
    std::optional<ttnn::Tensor> mask_tensor;
    if(mask_node != nullptr && !causal) {
        mask_tensor = metalium_sdpa_mask(*realize_ggml_view(mask_node));
    }
    // The chunks fit the L1 above the buffers live at the call (a mesh's collectives leave some).
    const uint32_t prefill_l1_reserve = metalium_l1_live_reserve(ctx->device);
    const uint32_t prefill_l1_budget = ggml_metalium_l1_budget_above_tenants(sig.device.l1_budget, prefill_l1_reserve);
    const uint32_t cores = ctx->device->compute_with_storage_grid_size().x * ctx->device->compute_with_storage_grid_size().y;
    const uint32_t max_k_chunk = streaming && sig.kv_len > GGML_METALIUM_SDPA_PREFILL_TUNED_MAX_K_CHUNK
        ? GGML_METALIUM_SDPA_PREFILL_STREAMING_MAX_K_CHUNK : GGML_METALIUM_SDPA_PREFILL_TUNED_MAX_K_CHUNK;
    ggml_metalium_prefill_sdpa_chunks chunks =
        ggml_metalium_prefill_sdpa_chunks_admits(metalium_prefill_sdpa_switch(metalium_prefill_sdpa_knob::chunks), admission, &refusal)
        ? ggml_metalium_prefill_sdpa_chunks_tuned_for(head_dim, head_dim_v, sig.q_tokens, sig.kv_len,
              static_cast<uint32_t>(qt.logical_shape()[0] * qt.logical_shape()[1]), cores, prefill_l1_budget, max_k_chunk)
        : ggml_metalium_prefill_sdpa_chunks_for(head_dim, head_dim_v, sig.q_tokens, sig.kv_len, prefill_l1_budget);
    if(const std::optional<ggml_metalium_prefill_sdpa_chunks> & forced = metalium_prefill_sdpa_chunk_sizes(); forced.has_value() &&
       ggml_metalium_sdpa_prefill_cb_bytes(head_dim, head_dim_v, forced->q_chunk, forced->k_chunk) <= prefill_l1_budget) {
        chunks = *forced;
    }
    if(prefill_l1_reserve != 0) {
        metalium_log_once(fmt::format("prefill attention: {} B of each L1 bank held by live buffers at the call; chunks {} x {}",
            prefill_l1_reserve, chunks.q_chunk, chunks.k_chunk));
    }
    // The block map of a proven mask with a wholly masked block at these chunks, uploaded once per mask upload and chunk pair.
    std::optional<ttnn::Tensor> block_map;
    if(skip_masked && !causal && !sig.v_prefix_of_k && form->any_masked_tile) {
        auto * map_meta = const_cast<ggml_tensor_extra_metalium *>(mask_meta);
        const std::pair<uint32_t, uint32_t> key{chunks.q_chunk, chunks.k_chunk};
        if(map_meta->prefill_mask_block_map == nullptr || map_meta->prefill_mask_block_map_chunks != key) {
            map_meta->prefill_mask_block_map.reset();
            std::vector<uint32_t> map = ggml_metalium_prefill_mask_block_map(*form, chunks.q_chunk, chunks.k_chunk);
            if(std::find(map.begin(), map.end(), 0u) != map.end()) {
                const uint32_t qn = (form->rows + chunks.q_chunk - 1) / chunks.q_chunk;
                const uint32_t kn = (form->n_kv + chunks.k_chunk - 1) / chunks.k_chunk;
                const tt::tt_metal::TensorSpec spec(ttnn::Shape({form->streams, 1u, qn, kn}),
                    tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32,
                        tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
                map_meta->prefill_mask_block_map = std::make_shared<ttnn::Tensor>(
                    ttnn::Tensor::from_vector(std::move(map), spec, ctx->device->get_mesh_device().get()));
            }
            map_meta->prefill_mask_block_map_chunks = key;
        }
        if(map_meta->prefill_mask_block_map != nullptr) {
            block_map = *map_meta->prefill_mask_block_map;
        }
    }
    g_prefill_sdpa_counts[causal ? 0 : block_map.has_value() ? 1 : 2]++;
    if(streaming) {
        g_prefill_sdpa_counts[3]++;
    }
    if(bf8) {
        g_prefill_sdpa_counts[4]++;
    }
    const ttnn::operations::transformer::SDPAProgramConfig program_config{
        ctx->device->compute_with_storage_grid_size(),
        std::nullopt,
        chunks.q_chunk,
        chunks.k_chunk,
        /*exp_approx_mode=*/false,
    };
    // HiFi4 with fp32 destination accumulation, unlike the decode kernel: the prefill kernel is right with it. fp32_dest_acc_en
    // also selects the non-streaming compute kernel, the one that takes the MLA call's V width. The prefill_sdpa_streaming path
    // runs the streaming program (BF16 destination) at GGML_METALIUM_PREFILL_SDPA_FIDELITY instead.
    const ttnn::WormholeComputeKernelConfig compute_kernel_config{
        .math_fidelity = streaming ? metalium_prefill_sdpa_streaming_fidelity() : tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = !streaming,
        .packer_l1_acc = false
    };
    // A caller joining the heads takes them side by side from the SDPA writer (the same tiles, no copy after).
    const bool concat_heads = heads != nullptr && joined != nullptr && !sig.v_prefix_of_k && head_dim_v == sig.head_dim_v &&
        qt.logical_shape()[0] == 1 && qt.logical_shape()[2] % tt::constants::TILE_HEIGHT == 0;
    ttnn::Tensor res = sig.v_prefix_of_k
        ? ttnn::transformer::flash_mla_prefill(
            qt,
            kt,
            sig.head_dim_v,
            /*input_tensor_v=*/std::nullopt,
            mask_tensor,
            /*is_causal=*/false,
            sig.scale,
            /*memory_config=*/std::nullopt,
            program_config,
            compute_kernel_config)
        : ttnn::transformer::scaled_dot_product_attention(
            qt,
            kt,
            *vt,
            mask_tensor,
            causal,
            sig.scale,
            /*sliding_window_size=*/std::nullopt,
            /*memory_config=*/std::nullopt,
            program_config,
            compute_kernel_config,
            sink,
            /*cu_window_seqlens=*/std::nullopt,
            /*windowed_q_token_offset=*/0,
            /*windowed_q_token_offset_tensor=*/std::nullopt,
            /*output_concat_heads=*/concat_heads,
            block_map);
    if(bf8 && res.dtype() == tt::tt_metal::DataType::BFLOAT8_B) {
        res = ttnn::typecast(res, tt::tt_metal::DataType::BFLOAT16);
    }
    if(head_dim_v != sig.head_dim_v) {
        const std::array<uint32_t, 4> shape = res.logical_shape().to_array_4D();
        res = ttnn::slice(res, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},
            ttsl::SmallVector<uint32_t>{shape[0], shape[1], shape[2], sig.head_dim_v}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    }

    if(heads != nullptr) {
        *heads = std::make_shared<ttnn::Tensor>(std::move(res));
        if(joined != nullptr) {
            *joined = concat_heads;
        }
        return;
    }
    // SDPA returns [B, n_head, Sq, Dv]; ggml's output is the permuted ne[Dv, n_head, Nq, ne3] = TTNN [B, Sq, n_head, Dv],
    // so swap dims 1 and 2.
    res = ttnn::transpose(res, 1, 2);

    ggml_metalium_store_tensor(dst_meta, std::move(res));
}
