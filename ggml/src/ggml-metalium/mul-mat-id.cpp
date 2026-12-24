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
#include "sparse_matmul_indexed.hpp"


// GGML_METALIUM_MUL_MAT_ID_GROUPS_INVERSE: unset follows the path verdict; 0 keeps each gather's scan of the pair rows,
// 1 tiles the group rows from the plan's map of pairs.
static const ggml_metalium_arch_switch g_mul_mat_id_groups_inverse_switch =
    ggml_metalium_env_switch("GGML_METALIUM_MUL_MAT_ID_GROUPS_INVERSE");

// The diagonal-sum selector a folded MUL_MAT_ID node reads, by (k, s, 0); none for an unfolded node.
std::optional<std::array<int64_t, 3>> metalium_mul_mat_id_fold_key(const ttnn::IDevice * device, const ggml_tensor * node)
{
    const uint32_t fold = metalium_mul_mat_id_geometry(device, node).fold;
    if(fold == 1) {
        return std::nullopt;
    }
    return std::array<int64_t, 3>{node->src[2]->ne[0], fold, 0};
}

// GGML_METALIUM_MUL_MAT_ID_SHARED_INPUT: the readers of one ids tensor over one broadcast b (an MoE's gate and up) take the b and
// the rows form's A the first one made; 0 makes them per node. Read once (on unless set off). The test hook below switches it
// off at run time too.
static const bool g_mul_mat_id_shared_input = ggml_metalium_env_flag("GGML_METALIUM_MUL_MAT_ID_SHARED_INPUT", true);
static std::atomic<bool> g_mul_mat_id_shared_input_test_off{false};
extern "C" void ggml_backend_metalium_test_mul_mat_id_shared_input(bool on);
extern "C" void ggml_backend_metalium_test_mul_mat_id_shared_input(bool on) {
    g_mul_mat_id_shared_input_test_off = !on;
}
static bool metalium_mul_mat_id_shared_input() {
    return g_mul_mat_id_shared_input && !g_mul_mat_id_shared_input_test_off.load();
}

// Test hooks: the multi-token MUL_MAT_ID form every node takes, 0 the geometry's, 1 the batched form, 2 the rows form, 3 the
// expert-groups form where its device limits hold (whatever its switch), so one binary times each; and the form the last
// multi-token node took (1 batched, 2 rows, 3 expert groups, 0 none yet).
static std::atomic<int> g_metalium_mul_mat_id_tokens_form_override{0};
static std::atomic<int> g_metalium_mul_mat_id_tokens_form_taken{0};
// and the group height of the last multi-token node's expert-groups plan (0 another form), beside the height the moe_groups_tall
// verdict gives its last offer whatever GGML_METALIUM_MOE_GROUPS_TALL says
static std::atomic<uint32_t> g_metalium_mul_mat_id_groups_height_taken{0};
static std::atomic<uint32_t> g_metalium_mul_mat_id_groups_height_verdict{0};
static std::atomic<uint32_t> g_metalium_mul_mat_id_groups_most_per_call{0};   // and the groups its call's DRAM budget holds
extern "C" int ggml_backend_metalium_test_mul_mat_id_groups_height_taken(void);
extern "C" int ggml_backend_metalium_test_mul_mat_id_groups_height_taken(void) {
    return (int) g_metalium_mul_mat_id_groups_height_taken.load();
}
extern "C" int ggml_backend_metalium_test_mul_mat_id_groups_height_verdict(void);
extern "C" int ggml_backend_metalium_test_mul_mat_id_groups_height_verdict(void) {
    return (int) g_metalium_mul_mat_id_groups_height_verdict.load();
}
extern "C" uint32_t ggml_backend_metalium_test_mul_mat_id_groups_most_per_call(void);
extern "C" uint32_t ggml_backend_metalium_test_mul_mat_id_groups_most_per_call(void) {
    return g_metalium_mul_mat_id_groups_most_per_call.load();
}
extern "C" void ggml_backend_metalium_test_mul_mat_id_tokens_form(int form);
extern "C" void ggml_backend_metalium_test_mul_mat_id_tokens_form(int form) {
    g_metalium_mul_mat_id_tokens_form_override = form;
}
extern "C" int ggml_backend_metalium_test_mul_mat_id_tokens_form_taken(void);
extern "C" int ggml_backend_metalium_test_mul_mat_id_tokens_form_taken(void) {
    return g_metalium_mul_mat_id_tokens_form_taken.load();
}
// Test hook: at most `batches` A batches a call in either multi-token form (the batched form's A batches of whole rows, the rows
// form's slot rows), under the DRAM budget; 0 the budget alone.
static std::atomic<uint32_t> g_metalium_mul_mat_id_tokens_call_batches{0};
extern "C" void ggml_backend_metalium_test_mul_mat_id_tokens_call_batches(uint32_t batches);
extern "C" void ggml_backend_metalium_test_mul_mat_id_tokens_call_batches(uint32_t batches) {
    g_metalium_mul_mat_id_tokens_call_batches = batches;
}
// Test hook: the expert-groups plan program over the ids [T, k] (I32, each below 65536) of `experts` experts, `calls` calls of
// `per_call` groups in A batches of `height` groups, on this device's split; its pair rows (T k) and the calls' expert sticks
// read back, and with `row_pairs` non-null the plan that also writes the map of pairs, read back into it. false where the split
// refuses the plan (or the map).
extern "C" bool ggml_backend_metalium_test_mul_mat_id_groups_plan(ggml_backend_t backend, const int32_t * ids, int64_t tokens, int64_t k,
                                                                  int64_t experts, uint32_t calls, uint32_t per_call,
                                                                  uint32_t * pair_rows, uint16_t * group_experts, uint32_t * row_pairs,
                                                                  uint32_t height);
extern "C" bool ggml_backend_metalium_test_mul_mat_id_groups_plan(ggml_backend_t backend, const int32_t * ids, int64_t tokens, int64_t k,
                                                                  int64_t experts, uint32_t calls, uint32_t per_call,
                                                                  uint32_t * pair_rows, uint16_t * group_experts, uint32_t * row_pairs,
                                                                  uint32_t height) {
    using namespace tt::tt_metal;
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::IDevice * device = ((ggml_backend_metalium_context *)backend->context)->device;
    ttnn::MeshDevice * mesh = device->get_mesh_device().get();
    const ggml_metalium_mul_mat_id_groups_geometry g{static_cast<uint32_t>(tokens * k),
                                                     ggml_metalium_mul_mat_id_groups_bound(tokens, k, experts, height), calls, per_call,
                                                     calls * per_call, height};
    const auto grid = device->compute_with_storage_grid_size();
    const uint64_t l1_budget = ggml_metalium_l1_budget_above_tenants(
        static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1)), metalium_l1_live_reserve(device));
    const std::optional<ggml_metalium_mul_mat_id_groups_split> split = ggml_metalium_mul_mat_id_groups_split_for(
        g, experts, k, ggml_metalium_tile_side * 2, static_cast<uint32_t>(grid.x * grid.y), l1_budget);
    if(!split.has_value()) {
        return false;
    }
    const uint32_t map_rows = row_pairs != nullptr ? ggml_metalium_mul_mat_id_groups_map_rows_for(g, *split, experts, k, l1_budget) : 0;
    if(row_pairs != nullptr && map_rows == 0) {
        return false;
    }
    std::vector<int32_t> values(ids, ids + tokens * k);
    const ttnn::Tensor host(HostBuffer(std::move(values)), ttnn::Shape({1, 1, static_cast<uint32_t>(tokens), static_cast<uint32_t>(k)}),
                            DataType::INT32, Layout::ROW_MAJOR);
    const ttnn::Tensor picks = ttnn::typecast(ttnn::tilize_with_zero_padding(host.to_device(mesh)), DataType::UINT16);
    const std::vector<ttnn::Tensor> plan = ttggml::plan_expert_groups(picks, static_cast<uint32_t>(experts), calls, per_call,
                                                                      split->cores, split->pairs_per_core, map_rows, height);
    const std::vector<uint32_t> rows = plan[0].to_vector<uint32_t>();
    const std::vector<uint16_t> sticks = plan[1].to_vector<uint16_t>();
    std::copy(rows.begin(), rows.end(), pair_rows);
    std::copy(sticks.begin(), sticks.end(), group_experts);
    if(row_pairs != nullptr) {
        const std::vector<uint32_t> map = plan[2].to_vector<uint32_t>();
        std::copy(map.begin(), map.end(), row_pairs);
    }
    return true;
}

// Test hook: the gather-tilize program on this device's split, over `src_rows` rows of `width` values (FLOAT32 or BFLOAT16 on the
// device, `fp32`): gather by the `pairs` entries of `pair_rows` and `divisor`, or identity where `pair_rows` is null (`bound` the
// source rows taken); `out_rows` rows from global row `first`, read back as floats into `out`. With `map`, the map program: a
// gather's `pair_rows` is the map of pairs (`pairs` its entries) and `bound` the pairs. false where the split refuses it.
extern "C" bool ggml_backend_metalium_test_rows_tilize(ggml_backend_t backend, const float * src, uint32_t src_rows, uint32_t width,
                                                       bool fp32, const uint32_t * pair_rows, uint32_t pairs, uint32_t divisor,
                                                       uint32_t first, uint32_t bound, uint32_t out_rows, float * out, bool map);
extern "C" bool ggml_backend_metalium_test_rows_tilize(ggml_backend_t backend, const float * src, uint32_t src_rows, uint32_t width,
                                                       bool fp32, const uint32_t * pair_rows, uint32_t pairs, uint32_t divisor,
                                                       uint32_t first, uint32_t bound, uint32_t out_rows, float * out, bool map) {
    using namespace tt::tt_metal;
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    ttnn::IDevice * device = ((ggml_backend_metalium_context *)backend->context)->device;
    ttnn::MeshDevice * mesh = device->get_mesh_device().get();
    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    const auto grid = device->compute_with_storage_grid_size();
    const std::optional<ggml_metalium_rows_tilize_split> split = ggml_metalium_rows_tilize_split_for(
        out_rows / static_cast<uint32_t>(ggml_metalium_tile_side), width / static_cast<uint32_t>(ggml_metalium_tile_side),
        tile_size(dtype), tile_size(dtype), static_cast<uint32_t>(grid.x * grid.y),
        ggml_metalium_l1_budget_above_tenants(static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1)),
                                              metalium_l1_live_reserve(device)));
    if(!split.has_value()) {
        return false;
    }
    const ttnn::Shape src_shape({1, 1, src_rows, width});
    ttnn::Tensor rows;
    if(fp32) {
        rows = ttnn::Tensor(HostBuffer(std::vector<float>(src, src + static_cast<size_t>(src_rows) * width)), src_shape, dtype,
                            Layout::ROW_MAJOR).to_device(mesh);
    } else {
        std::vector<bfloat16> values;
        values.reserve(static_cast<size_t>(src_rows) * width);
        for(size_t i = 0; i < static_cast<size_t>(src_rows) * width; ++i) {
            values.push_back(bfloat16(src[i]));
        }
        rows = ttnn::Tensor(HostBuffer(std::move(values)), src_shape, dtype, Layout::ROW_MAJOR).to_device(mesh);
    }
    const bool gather = pair_rows != nullptr;
    const ttnn::Tensor pairs_tensor = gather
        ? ttnn::Tensor(HostBuffer(std::vector<uint32_t>(pair_rows, pair_rows + pairs)), ttnn::Shape({1, 1, 1, pairs}),
                       DataType::UINT32, Layout::ROW_MAJOR).to_device(mesh)
        : rows;
    const ttnn::Tensor tiles = ttggml::tilize_expert_rows(rows, pairs_tensor,
        gather ? ttggml::expert_rows_tilize_mode::gather : ttggml::expert_rows_tilize_mode::identity, divisor, first,
        gather && !map ? pairs : bound, ttnn::Shape({1, 1, out_rows, width}), split->cores, split->items_per_core, split->block_tiles,
        split->buffers, map ? ttggml::expert_rows_tilize_program::map : ttggml::expert_rows_tilize_program::scan);
    const ttnn::Tensor back = ttnn::untilize(tiles);
    if(fp32) {
        const std::vector<float> values = back.to_vector<float>();
        std::copy(values.begin(), values.end(), out);
    } else {
        const std::vector<bfloat16> values = back.to_vector<bfloat16>();
        for(size_t i = 0; i < values.size(); ++i) {
            out[i] = static_cast<float>(values[i]);
        }
    }
    return true;
}

#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
// GGML_METALIUM_MUL_MAT_ID_CALL_MAX_BYTES: a bound on the DRAM one call of a multi-token MUL_MAT_ID takes, below the budget read from
// the allocator; unset or 0, none.
static const uint64_t g_metalium_mul_mat_id_call_max_bytes =
    static_cast<uint64_t>(ggml_metalium_env_int("GGML_METALIUM_MUL_MAT_ID_CALL_MAX_BYTES", 0, 0, INT64_MAX));

// The DRAM one call of a multi-token MUL_MAT_ID may take: from the largest free DRAM block across the banks at launch, at most
// GGML_METALIUM_MUL_MAT_ID_CALL_MAX_BYTES, and in a pass with a trace state (`traced`: one that may be captured) within its share
// of the trace byte bound.
static uint64_t metalium_mul_mat_id_call_budget(ttnn::MeshDevice * mesh, bool traced)
{
    const tt::tt_metal::Statistics dram = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    return ggml_metalium_mul_mat_id_call_budget(static_cast<uint64_t>(dram.largest_free_block_bytes) * mesh->num_dram_channels(),
        g_metalium_mul_mat_id_call_max_bytes,
        traced ? std::optional<uint64_t>(metalium_trace_bytes_bound(*mesh)) : std::nullopt);
}

// The A batches a call takes, `fit` by the DRAM budget, at most the test hook's count.
static uint32_t metalium_mul_mat_id_call_batches(uint32_t fit)
{
    const uint32_t forced = g_metalium_mul_mat_id_tokens_call_batches.load();
    return forced > 0 ? std::min(fit, forced) : fit;
}

// A constant of the multi-token MUL_MAT_ID forms, by (kind, experts, a, b): 1 the batched form's selection pattern (slots, s), 2 the
// rows form's diagonal-sum selector (slot rows a call, s), 3 the batched form's all-ones sparsity of a call (A batches, 0). Held
// by the stack's leaf, the pass's trace state and the runtime's weak map, so the layers of a model share one copy.
static ttnn::Tensor metalium_mul_mat_id_token_constant(ggml_backend_metalium_context * ctx, ggml_tensor_extra_metalium * stack_meta,
        std::array<int64_t, 4> key, const std::function<ttnn::Tensor()> & build)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    const std::shared_ptr<ttnn::Tensor> constant = ggml_metalium_mul_mat_id_token_constant(stack_meta->expert_token_constants,
        state != nullptr ? &state->mul_mat_id_token_constants : nullptr, ctx->runtime->mul_mat_id_token_constants, key,
        g_metalium_trace_capturing, build);
    GGML_ASSERT(constant != nullptr && "MUL_MAT_ID constants are written outside trace capture");
    return *constant;
}
#endif

// A MUL_MAT_ID's ids as UINT16 [1, 1, T, k] TILE (a view of the argsort, TILE, or an uploaded I32 leaf, ROW_MAJOR), the operand every
// form's index operand is made from: made once a graph pass for the readers of the ids that share it.
static ttnn::Tensor metalium_mul_mat_id_picks(ggml_backend_metalium_context * ctx, const ggml_tensor * ids)
{
    return ctx->mul_mat_id_ids.operand(ids, ggml_metalium_mul_mat_id_ids_form::picks, 0, 0, [&] {
        ttnn::Tensor picks = *realize_ggml_view(ids);
        if(picks.layout() != tt::tt_metal::Layout::TILE) {
            picks = ttnn::tilize_with_zero_padding(picks);
        }
        return ttnn::typecast(picks, tt::tt_metal::DataType::UINT16);
    });
}

// The products of a MUL_MAT_ID in the groups' order made into its ggml-shaped result, and a column range of one call's tiles.
ttnn::Tensor ggml_metalium_group_rows_tensor(const ggml_metalium_group_rows & rows)
{
    using namespace tt::tt_metal;
    GGML_ASSERT(!rows.slabs.empty() && rows.slabs.size() == rows.calls && rows.pair_rows != nullptr && "group rows need a call's tiles each");
    const uint32_t group_rows = rows.per_call * static_cast<uint32_t>(ggml_metalium_tile_side);
    const ttnn::Tensor results = ttnn::create_device_tensor(TensorSpec(ttnn::Shape({1, rows.tokens, rows.k, rows.width}),
        TensorLayout(rows.slabs.front().dtype(), PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)), rows.slabs.front().device());
    for(uint32_t call = 0; call < rows.calls; ++call) {
        ttggml::copy_expert_rows(ttnn::untilize(rows.slabs[call]), *rows.pair_rows, results, call * group_rows, group_rows,
                                 rows.split.cores, rows.split.pairs_per_core, rows.split.relay);
    }
    return ttnn::tilize_with_zero_padding(results);
}

ttnn::Tensor ggml_metalium_group_rows_columns(const ttnn::Tensor & slab, uint32_t column, uint32_t width)
{
    const ttnn::Shape shape = slab.logical_shape();
    GGML_ASSERT(shape.rank() == 4 && column % ggml_metalium_tile_side == 0 && width % ggml_metalium_tile_side == 0 &&
                column + width <= shape[3] && "a column range of the groups' tiles is whole tiles of their rows");
    return ggml_metalium_narrow_single_dim_or_slice(slab, ttsl::SmallVector<uint32_t>{0, 0, 0, column},
        ttsl::SmallVector<uint32_t>{shape[0], shape[1], shape[2], column + width}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
}

#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
// The rows form of a multi-token MUL_MAT_ID (where the batched form would stream more expert weights than this form's extra calls
// cost): each activation row of every slot its own A batch in the indexed mode, as the one-token per-slot form runs its k rows,
// n = `per_call` rows a call (at most E, and as many as the call's DRAM budget holds), so ceil(T k / n) calls of equal rows (the
// last one's rows past the last slot zero, with id 0; the reshape of a UINT16 stick is refused, so the ids are laid out per call
// in FLOAT32 and cast). A call widens only its own slots to A batches. Every product is the one-token form's; a folded row's s
// partial blocks are summed by the one-token fold's 0/1 matmul. The calls' results are concatenated once their rows fill a tile
// row, so the results held stay within twice the node's result.
static ttnn::Tensor metalium_mul_mat_id_rows(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * dst,
    ggml_tensor_extra_metalium * stack_meta,
    const ttnn::Tensor & stack,
    const ttnn::Tensor & sparsity,
    const ttnn::Tensor & rows,
    uint32_t per_call,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig & program_config,
    const ttnn::DeviceComputeKernelConfig & compute_config,
    std::optional<const tt::tt_metal::DataType> slab_dtype,
    tt::tt_metal::DataType result_dtype,
    const ttnn::WormholeComputeKernelConfig & select_config,
    const ttnn::Tensor * a_slab = nullptr,
    bool slab_out = false)
{
    using tt::tt_metal::DataType;
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * ids = dst->src[2];
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(ctx->device, dst);
    const uint32_t width = static_cast<uint32_t>(held.k), out_width = static_cast<uint32_t>(held.n);
    const uint32_t experts = static_cast<uint32_t>(as->ne[2]);
    const uint32_t k = static_cast<uint32_t>(ids->ne[0]), tokens = static_cast<uint32_t>(ids->ne[1]);
    const bool broadcast = dst->src[1]->ne[1] == 1;
    const uint32_t token_rows = broadcast ? 1u : k;    // b's rows per token
    const uint32_t fold = held.fold, stack_width = width / fold;
    const uint32_t slot_rows = tokens * k;
    const uint32_t calls = (slot_rows + per_call - 1) / per_call, padded = calls * per_call;
    // A slab ([1, T k, 1, K], each slot row its own one-tile-high A batch: a moe_slab_decode GLU's result) is the A of a single call of
    // all the slot rows; slab_out hands the product in that form, [1, T k, 1, N]
    GGML_ASSERT((a_slab == nullptr && !slab_out) || (calls == 1 && padded == slot_rows && fold == 1));
    const auto pad = [](const ttnn::Tensor & t, int dim, uint32_t extra) {
        if(extra == 0) {
            return t;
        }
        ttsl::SmallVector<std::array<uint32_t, 2>> padding(t.logical_shape().rank(), {0, 0});
        padding[dim] = {0, extra};
        return ttnn::pad(t, padding, 0.0f);
    };
    // the ids as [1, 1, calls, n] ROW_MAJOR UINT16, slot q of token t at t k + q (FLOAT32 on the way: exact up to 2^24, and the reshapes
    // take it), row c the id stick of call c; shared with the pass's other readers of the ids
    const ttnn::Tensor index_rows = ctx->mul_mat_id_ids.operand(ids, ggml_metalium_mul_mat_id_ids_form::rows, calls, per_call, [&] {
        const ttnn::Tensor flat = pad(ttnn::reshape(ttnn::typecast(metalium_mul_mat_id_picks(ctx, ids), DataType::FLOAT32),
                                                    ttnn::Shape({1, 1, 1, slot_rows})), 3, padded - slot_rows);
        return ttnn::untilize_with_unpadding(
            ttnn::typecast(ttnn::reshape(flat, ttnn::Shape({1, 1, calls, per_call})), DataType::UINT16),
            ttnn::Shape({0, 0, calls - 1, per_call - 1}));
    });
    const uint32_t merge = (static_cast<uint32_t>(ggml_metalium_tile_side) + per_call - 1) / per_call;
    std::vector<ttnn::Tensor> parts, pending;
    for(uint32_t call = 0; call < calls; ++call) {
        const uint32_t first = call * per_call, count = std::min(per_call, slot_rows - first);
        // [1, n, s, K / s]: the call's slots [first, first + count) are those of tokens [t0, t1); their rows of b, each slot's (a broadcast
        // row repeated for its k slots) as its s rows, zero rows to n
        const auto call_rows = [&] {
            if(a_slab != nullptr) {
                return *a_slab;
            }
            const uint32_t t0 = first / k, t1 = (first + count + k - 1) / k, skip = first - t0 * k;
            ttnn::Tensor a = t0 == 0 && t1 == tokens ? rows
                : ttnn::slice(rows, ttsl::SmallVector<uint32_t>{0, t0, 0, 0}, ttsl::SmallVector<uint32_t>{1, t1, token_rows, width},
                              ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            a = ttnn::reshape(a, ttnn::Shape({1, (t1 - t0) * token_rows, fold, stack_width}), std::nullopt,
                              ggml_metalium_pad_value{0.0f});
            if(broadcast && k > 1) {
                a = ttnn::repeat_interleave(a, k, 1);
            }
            if(skip != 0 || (t1 - t0) * k != count) {
                a = ttnn::slice(a, ttsl::SmallVector<uint32_t>{0, skip, 0, 0},
                                ttsl::SmallVector<uint32_t>{1, skip + count, fold, stack_width}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            }
            return pad(a, 1, per_call - count);
        };
        const ttnn::Tensor index = calls == 1 ? index_rows : ttnn::slice(index_rows, ttsl::SmallVector<uint32_t>{0, 0, call, 0},
            ttsl::SmallVector<uint32_t>{1, 1, call + 1, per_call}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        // a broadcast b's A is the same for every reader of these ids over the same b (an MoE's gate and up)
        const ttnn::Tensor a = broadcast && metalium_mul_mat_id_shared_input()
                                   ? ctx->mul_mat_id_ids.call_rows(ids, dst->src[1], call, per_call, fold, width, call_rows)
                                         : call_rows();
        const ttnn::Tensor slab = metalium_indexed_sparse_matmul(a, stack, sparsity, program_config, /* a sparse = */ true,
                                                                 slab_dtype, compute_config, index, std::nullopt);
        if(slab_out) {
            return ttnn::reshape(slab, ttnn::Shape({1, per_call, 1, out_width}));
        }
        if(fold == 1) {
            pending.push_back(ttnn::reshape(slab, ttnn::Shape({1, 1, per_call, out_width})));
        } else {
            // row q's [s, 32 s] product as its s x s blocks of 32 (zero padding, as the one-token fold's), summed by the
            // [n, n s s] selector with a 1 at (q, (q s + i) s + i)
            const ttnn::Tensor blocks = ttnn::reshape(slab, ttnn::Shape({1, 1, per_call * fold * fold, out_width}), std::nullopt,
                                                      ggml_metalium_pad_value{0.0f});
            const ttnn::Tensor diagonal = metalium_mul_mat_id_token_constant(ctx, stack_meta, {2, experts, per_call, fold}, [&] {
                const uint32_t columns = per_call * fold * fold;
                std::vector<bfloat16> values(static_cast<size_t>(per_call) * columns, bfloat16(0.0f));
                for(uint32_t q = 0; q < per_call; ++q) {
                    for(uint32_t i = 0; i < fold; ++i) {
                        values[static_cast<size_t>(q) * columns + (q * fold + i) * fold + i] = bfloat16(1.0f);
                    }
                }
                return metalium_constant_tiles(ctx, std::move(values), per_call, columns, DataType::BFLOAT16);
            });
            pending.push_back(ttnn::operations::matmul::matmul(diagonal, blocks, false, false, std::nullopt, result_dtype,
                                                               std::nullopt, std::nullopt, select_config));
        }
        if(pending.size() == merge || call + 1 == calls) {
            parts.push_back(pending.size() == 1 ? pending.front() : ttnn::concat(pending, 2));
            pending.clear();
        }
    }
    ttnn::Tensor out = parts.size() == 1 ? parts.front() : ttnn::concat(parts, 2);
    parts.clear();
    if(padded != slot_rows) {
        out = ttnn::slice(out, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{1, 1, slot_rows, out_width},
                          ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    }
    return ttnn::reshape(out, ttnn::Shape({1, tokens, k, out_width}));
}

// MUL_MAT_ID over T > 1 tokens (a prefill MoE split or a multi-token decode step), in a number of calls that does not grow with T
// up to the DRAM one call may take. The factory's indexed mode takes one A batch a call, so this form runs its sparsity mode with
// every pair valid: the activation rows in A batches of whole rows, one tile row each ([1, B, block_rows s, K / s], the padding
// rows zero), give Y[a, e] = A[a] W_e as [1, B, 1, E, block_rows s, N s]. Slot q of row t of A batch a is then picked by one
// batched 0/1 matmul, L[a] Yr[a]: Yr[a] the batch's E blocks as rows (a folded row's s column blocks each a row, so the fold's
// diagonal sum is the same matmul), L[a] = (id == pattern) with a 1 per term. The picks sum 0/1 products in FP32: exact for a
// BFLOAT16 Y; the FPU reads a FLOAT32 operand as TF32, so a FLOAT32 Y is picked as its BFLOAT16 head plus its FLOAT32 remainder,
// and a folded FLOAT32 slab is summed as the one-token fold sums it. A call takes `per_call` A batches (as many as its DRAM
// budget holds); an A batch's values do not depend on its call. Returns [1, T, k, N].
static ttnn::Tensor metalium_mul_mat_id_tokens(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * dst,
    ggml_tensor_extra_metalium * stack_meta,
    const ttnn::Tensor & stack,
    const ttnn::Tensor & rows,
    uint32_t per_call,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig & program_config,
    const ttnn::DeviceComputeKernelConfig & compute_config,
    std::optional<const tt::tt_metal::DataType> slab_dtype,
    tt::tt_metal::DataType result_dtype,
    const ttnn::WormholeComputeKernelConfig & select_config)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * ids = dst->src[2];
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(ctx->device, dst);
    const uint32_t width = static_cast<uint32_t>(held.k), out_width = static_cast<uint32_t>(held.n);
    const uint32_t experts = static_cast<uint32_t>(as->ne[2]);
    const uint32_t k = static_cast<uint32_t>(ids->ne[0]), tokens = static_cast<uint32_t>(ids->ne[1]);
    const bool broadcast = dst->src[1]->ne[1] == 1;
    const uint32_t fold = held.fold;
    const ggml_metalium_mul_mat_id_tokens_geometry g =
        ggml_metalium_mul_mat_id_tokens_geometry_for(tokens, k, broadcast, fold, experts);
    const uint32_t stack_width = width / fold, folded_rows = g.block_rows * fold;
    const uint32_t select_depth = static_cast<uint32_t>(g.select_depth);
    const bool split = fold == 1 && slab_dtype.value_or(rows.dtype()) == DataType::FLOAT32;
    const auto pad_rows = [](const ttnn::Tensor & t, uint32_t extra, float value) {
        if(extra == 0) {
            return t;
        }
        ttsl::SmallVector<std::array<uint32_t, 2>> padding(t.logical_shape().rank(), {0, 0});
        padding[padding.size() - 2] = {0, extra};
        return ttnn::pad(t, padding, value);
    };

    // the activation rows [1, 1, R, K], zero rows to whole A batches, as [1, B, block_rows s, K / s]
    ttnn::Tensor a = pad_rows(ttnn::reshape(rows, ttnn::Shape({1, 1, g.rows, width})), g.blocks * g.block_rows - g.rows, 0.0f);
    a = ttnn::reshape(a, ttnn::Shape({1, g.blocks, folded_rows, stack_width}), std::nullopt, ggml_metalium_pad_value{0.0f});
    // the ids, row t slot q of A batch a at [1, a, t slots + q, 0]: FLOAT32 (exact up to 2^24, k <= E <= 65536), -2 (no expert) past the
    // last row; shared with the pass's other readers of the ids
    const ttnn::Tensor id_column = ctx->mul_mat_id_ids.operand(ids, ggml_metalium_mul_mat_id_ids_form::column, g.blocks,
                                                               g.select_rows, [&] {
        const ttnn::Tensor flat = ttnn::reshape(ttnn::typecast(metalium_mul_mat_id_picks(ctx, ids), DataType::FLOAT32),
                                                ttnn::Shape({1, 1, tokens * k, 1}));
        return ttnn::reshape(pad_rows(flat, g.blocks * g.select_rows - tokens * k, -2.0f),
                             ttnn::Shape({1, g.blocks, g.select_rows, 1}));
    });
    const ttnn::Tensor pattern = metalium_mul_mat_id_token_constant(ctx, stack_meta, {1, experts, g.slots, fold}, [&] {
        std::vector<float> values(static_cast<size_t>(g.select_rows) * select_depth);
        for(uint32_t row = 0; row < g.select_rows; ++row) {
            for(uint32_t column = 0; column < select_depth; ++column) {
                values[static_cast<size_t>(row) * select_depth + column] = ggml_metalium_mul_mat_id_tokens_pattern(g, row, column);
            }
        }
        return metalium_constant_tiles(ctx, std::move(values), g.select_rows, select_depth, DataType::FLOAT32);
    });

    std::vector<ttnn::Tensor> picked;
    for(uint32_t first = 0; first < g.blocks; first += per_call) {
        const uint32_t count = std::min(per_call, g.blocks - first);
        const auto batches = [&](const ttnn::Tensor & t, uint32_t height, uint32_t columns) {
            return count == g.blocks ? t : ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, first, 0, 0},
                ttsl::SmallVector<uint32_t>{1, first + count, height, columns}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        };
        // every (A batch, expert) pair valid: the [count, E] all-ones sparsity, one page per A batch, and nnz their count (the loop count of
        // the receivers and the compute; the sender multicasts once per nonzero entry)
        const ttnn::Tensor sparsity = metalium_mul_mat_id_token_constant(ctx, stack_meta, {3, experts, count, 0}, [&] {
            std::vector<uint16_t> ones(static_cast<size_t>(count) * experts, uint16_t{1});
            return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(ones)), ttnn::Shape({1u, 1u, count, experts}), DataType::UINT16,
                                Layout::ROW_MAJOR).to_device(ctx->device->get_mesh_device().get());
        });
        const ttnn::Tensor y = ttnn::sparse_matmul(
            batches(a, folded_rows, stack_width), stack, sparsity, program_config,
            /* nnz                    = */ count * experts,
            /* is_input_a_sparse      = */ false,
            /* is_input_b_sparse      = */ true,
            /* memory_config          = */ std::nullopt,
            /* dtype                  = */ slab_dtype,
            /* compute_kernel_config  = */ compute_config,
            /* core_grid              = */ std::nullopt,
            /* output_tile            = */ std::nullopt,
            /* optional_output_tensor = */ std::nullopt,
            /* global_cb              = */ std::nullopt,
            /* sub_device_id          = */ std::nullopt,
            /* indices                = */ std::nullopt);
        // [1, count, 1, E, block_rows s, N s] as [1, count, E block_rows s s, N]: every expert's block of the A batch as
        // rows, a folded row's s column blocks each a row (a copy; the padding zero, as the one-token fold's blocks:
        // the selection reads the padded K extent). Unfolded, the blocks are whole tile rows and the reshape a view.
        const ttnn::Shape stacked({1, count, select_depth, out_width});
        const ttnn::Tensor blocks = fold > 1 ? ttnn::reshape(y, stacked, std::nullopt, ggml_metalium_pad_value{0.0f})
                                             : ttnn::reshape(y, stacked);
        const ttnn::Tensor selection = ttnn::eq(batches(id_column, g.select_rows, 1), pattern, DataType::BFLOAT16);
        const auto select = [&](const ttnn::Tensor & values, DataType dtype) {
            return ttnn::operations::matmul::matmul(selection, values, false, false, std::nullopt, dtype, std::nullopt,
                                                    std::nullopt, select_config);
        };
        if(split) {
            const ttnn::Tensor head = ttnn::typecast(blocks, DataType::BFLOAT16);
            const ttnn::Tensor rest = ttnn::subtract(blocks, ttnn::typecast(head, DataType::FLOAT32), DataType::FLOAT32);
            picked.push_back(ttnn::add(select(head, DataType::FLOAT32), select(rest, DataType::FLOAT32), DataType::FLOAT32));
        } else {
            picked.push_back(select(blocks, result_dtype));
        }
    }
    // [1, B, block_rows slots, N]: rows (row, slot) in order, the padding rows cut, as [1, T, k, N]
    ttnn::Tensor out = ttnn::reshape(picked.size() == 1 ? picked.front() : ttnn::concat(picked, 1),
                                     ttnn::Shape({1, 1, g.blocks * g.select_rows, out_width}));
    if(g.blocks * g.select_rows != tokens * k) {
        out = ttnn::slice(out, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{1, 1, tokens * k, out_width},
                          ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    }
    return ttnn::reshape(out, ttnn::Shape({1, tokens, k, out_width}));
}

// The expert-groups form as a multi-token MUL_MAT_ID node may take it on this device: its calls and its programs' split, and its
// cost; or why it is not offered: a test hook forcing another form, the switch or its verdict, the shape, or the L1 its programs
// need. `forced` is the test hook's form, `budget` the DRAM one call may take. Tall groups where the switch takes them and
// `tall_fits(h)` (the sparse matmul's grid holds an h-tile-high block, the bias block included).
struct metalium_mul_mat_id_groups_offer {
    std::optional<ggml_metalium_mul_mat_id_call_plan> plan;
    uint64_t bytes = 0;
    const char * refusal = nullptr;
    const char * map_refusal = nullptr;   // why the plan writes no map of pairs (mul_mat_id_groups_inverse), or nullptr
    const char * tall_refusal = nullptr;  // why the groups stay one tile high (moe_groups_tall), or nullptr
};

static metalium_mul_mat_id_groups_offer metalium_mul_mat_id_groups_offered(
    ttnn::IDevice * device,
    const ggml_tensor * dst,
    int forced,
    uint32_t fold,
    tt::tt_metal::DataType activation_dtype,
    tt::tt_metal::DataType result_dtype,
    uint64_t budget,
    uint64_t expert_bytes,
    const std::function<bool(uint32_t)> & tall_fits)
{
    using tt::tt_metal::DataType;
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * ids = dst->src[2];
    const int64_t experts = as->ne[2], k = ids->ne[0], tokens = ids->ne[1];
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(device, dst);
    metalium_mul_mat_id_groups_offer offer;
    if(forced == 1 || forced == 2) {
        offer.refusal = "the test hook forces another form";
        return offer;
    }
    const auto row_major = [](DataType dtype) { return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32; };
    offer.refusal = forced == 3 ? nullptr : ggml_metalium_mul_mat_id_groups_refusal(metalium_mul_mat_id_groups_switch(), metalium_device_admission(device));
    if(offer.refusal == nullptr) {
        offer.refusal = ggml_metalium_mul_mat_id_groups_shape_refusal(fold, row_major(activation_dtype), row_major(result_dtype));
    }
    if(offer.refusal != nullptr) {
        return offer;
    }
    const uint64_t a = tt::tt_metal::tile_size(activation_dtype) / 1024, o = tt::tt_metal::tile_size(result_dtype) / 1024;
    const uint64_t group_bytes = ggml_metalium_mul_mat_id_groups_group_bytes(held.k, held.n, a, o);
    uint32_t height = 1;
    uint32_t verdict_height = 1;
    if(ggml_metalium_moe_groups_tall_refusal(ggml_metalium_arch_switch::arch_default, metalium_device_admission(device)) == nullptr) {
        verdict_height = ggml_metalium_moe_groups_height_for(tokens, k, experts, expert_bytes);
        while(verdict_height > 1 && !tall_fits(verdict_height)) {
            verdict_height /= 2;
        }
    }
    g_metalium_mul_mat_id_groups_height_verdict = verdict_height;
    offer.tall_refusal = ggml_metalium_moe_groups_tall_refusal(ggml_metalium_moe_groups_tall_switch(), metalium_device_admission(device));
    if(offer.tall_refusal == nullptr) {
        height = ggml_metalium_moe_groups_height_for(tokens, k, experts, expert_bytes);
        while(height > 1 && !tall_fits(height)) {
            height /= 2;
        }
        offer.tall_refusal = height > 1 ? nullptr : "its experts hold under 64 rows each on average, its expert slice is under 2 MiB, "
                                                    "or an A batch two tiles high overflows the sparse matmul's L1";
    }
    const uint32_t most_per_call = metalium_mul_mat_id_call_batches(ggml_metalium_mul_mat_id_groups_per_call_fit(group_bytes, budget));
    g_metalium_mul_mat_id_groups_most_per_call = most_per_call;
    const ggml_metalium_mul_mat_id_groups_geometry g = ggml_metalium_mul_mat_id_groups_geometry_for(tokens, k, experts, most_per_call,
        height);
    const auto grid = device->compute_with_storage_grid_size();
    const uint64_t l1_budget = ggml_metalium_l1_budget_above_tenants(
        static_cast<uint32_t>(device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)), metalium_l1_live_reserve(device));
    const std::optional<ggml_metalium_mul_mat_id_groups_split> split = ggml_metalium_mul_mat_id_groups_split_for(
        g, experts, k, static_cast<uint64_t>(held.n) * o, static_cast<uint32_t>(grid.x * grid.y), l1_budget);
    if(!split.has_value()) {
        offer.refusal = "the plan's two counters an expert, or two rows of the row copy, overflow the L1 a program may take now";
        return offer;
    }
    // the map of each group row's pair, made by the plan once a pass (mul_mat_id_groups_inverse)
    const ggml_metalium_mul_mat_id_groups_split mapped = ggml_metalium_mul_mat_id_groups_map_plan(g_mul_mat_id_groups_inverse_switch,
        metalium_device_admission(device), g, *split, experts, k, l1_budget, &offer.map_refusal);
    // a call's A: per_call tile rows of K, gathered and tiled by one program
    const std::optional<ggml_metalium_rows_tilize_split> tilize = ggml_metalium_rows_tilize_split_for(
        g.per_call, static_cast<uint32_t>(held.k / ggml_metalium_tile_side), tt::tt_metal::tile_size(activation_dtype),
        tt::tt_metal::tile_size(activation_dtype), static_cast<uint32_t>(grid.x * grid.y), l1_budget);
    if(!tilize.has_value()) {
        offer.refusal = "one tile of the gathered group rows and its tiled copy overflow the L1 a program may take now";
        return offer;
    }
    offer.plan = ggml_metalium_mul_mat_id_call_plan{ggml_metalium_mul_mat_id_tokens_form::groups, g.per_call, g.calls, mapped, *tilize,
                                                     g.height};
    offer.bytes = ggml_metalium_mul_mat_id_groups_bytes(g, tokens, k, dst->src[1]->ne[1] == 1, held.k, held.n, a, o, expert_bytes);
    return offer;
}

// Under GGML_METALIUM_PRINT_REJECTED_OPS, one line per node shape: the form an eager pass's multi-token node took and, for the
// batched or rows form, why not the expert-groups form.
static void metalium_mul_mat_id_groups_census(const ggml_tensor * dst, ggml_metalium_mul_mat_id_tokens_form form,
                                              const metalium_mul_mat_id_groups_offer & offer)
{
    using form_t = ggml_metalium_mul_mat_id_tokens_form;
    if(!g_debug_flags.print_rejected_ops) {
        return;
    }
    const std::string node = fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} {}", dst->src[0]->ne[0], dst->src[0]->ne[1],
        dst->src[0]->ne[2], dst->src[2]->ne[0], dst->src[2]->ne[1], dst->src[1]->ne[1] == 1 ? "broadcast" : "per-slot");
    if(form == form_t::groups) {
        metalium_log_once(fmt::format("{} runs as expert groups ({} groups, {} calls)", node, offer.plan->calls * offer.plan->per_call,
                                      offer.plan->calls));
        if(ggml_metalium_moe_groups_tall_switch() != ggml_metalium_arch_switch::off) {
            metalium_log_once(offer.tall_refusal == nullptr
                ? fmt::format("{} reads each expert's slice once for A batches of {} rows (moe_groups_tall)", node,
                              offer.plan->height * ggml_metalium_tile_side)
                : fmt::format("{} keeps groups of 32 rows (moe_groups_tall): {}", node, offer.tall_refusal));
        }
        metalium_log_once(offer.map_refusal == nullptr ? fmt::format("{} tiles its group rows from the plan's map of pairs", node)
            : fmt::format("{} scans the pair rows each gather (mul_mat_id_groups_inverse): {}", node, offer.map_refusal));
        return;
    }
    metalium_log_once(fmt::format("{} keeps the {} form: {}", node, form == form_t::rows ? "rows" : "batched",
                                  offer.refusal != nullptr ? offer.refusal : "it streams fewer bytes than the expert-groups form"));
}

// moe_groups_bias: an ADD_ID's bias leaf [N, E] as the indexed sparse matmul's per-group bias, BFLOAT16 [1, E, 1, N] tiled (tile row
// e holds expert e's bias in its first row), or none where the leaf on this device is not [N, E] of the stack's N.
static std::optional<ttnn::Tensor> metalium_moe_group_bias_tiles(const ggml_tensor * bias, uint32_t experts, uint32_t out_width)
{
    ttnn::Tensor table = *realize_ggml_view(bias);
    if(table.logical_volume() != static_cast<uint64_t>(experts) * out_width) {
        return std::nullopt;
    }
    if(table.layout() == tt::tt_metal::Layout::TILE) {
        ttsl::SmallVector<uint32_t> end;
        for(size_t dim = 0; dim < table.logical_shape().rank(); ++dim) {
            end.push_back(table.logical_shape()[dim] - 1);
        }
        table = ttnn::untilize_with_unpadding(table, ttnn::Shape(end));
    }
    if(table.dtype() != tt::tt_metal::DataType::BFLOAT16) {
        table = ttnn::typecast(table, tt::tt_metal::DataType::BFLOAT16);
    }
    return ttnn::tilize_with_zero_padding(ttnn::reshape(table, ttnn::Shape({1, experts, 1, out_width})));
}

// The weight leaf whose store `t` reads as it is: the leaf, a view bound to its store (a TP shadow's split weight), or a shadow's
// partition of a replicated leaf (`partitioned`); null for any other.
static ggml_tensor * metalium_kept_tiles_leaf(const ggml_tensor * t, bool * partitioned)
{
    *partitioned = false;
    if(t == nullptr) {
        return nullptr;
    }
    if(const std::optional<ggml_metalium_tp_node_params> params = ggml_metalium_tp_node(t)) {
        if(params->kind != ggml_metalium_tp_node_kind::partition || params->pieces != 1 || t->view_src != nullptr ||
           t->src[0] == nullptr || t->src[0]->view_src != nullptr) {
            return nullptr;
        }
        *partitioned = true;
        t = t->src[0];
    }
    ggml_tensor * leaf = const_cast<ggml_tensor *>(t->view_src != nullptr && t->op == GGML_OP_NONE ? t->view_src : t);
    if(leaf->op != GGML_OP_NONE || leaf->view_src != nullptr || leaf->buffer == nullptr || leaf->extra == nullptr ||
       ggml_backend_buffer_get_usage(leaf->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
       static_cast<const ggml_tensor_extra_metalium *>(leaf->extra)->tensor == nullptr) {
        return nullptr;
    }
    return leaf;
}

// moe_decode_bias: whether `bytes` more may be kept on `mesh`: the allocator's free DRAM stays above the runtime reserve plus the
// planned graph peak.
static bool metalium_kept_tiles_room(ttnn::MeshDevice & mesh, uint64_t bytes)
{
    const tt::tt_metal::Statistics stats = mesh.allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    const uint64_t free_bytes = static_cast<uint64_t>(stats.total_free_bytes) * mesh.num_dram_channels();
    const uint64_t floor = metalium_trace_bytes_bound(mesh) + metalium_graph_footprint_peak(&mesh);
    return free_bytes >= floor + bytes;
}

// moe_decode_bias: `make()`, tiles derived from the weight store `t` reads, kept with that leaf under (kind, partitioned, t's ne0,
// ne1) while `mesh` has the room; a write into the leaf drops them. Outside it, without the room, or under trace capture (which
// allocates nothing kept), made for the pass.
ttnn::Tensor metalium_kept_weight_tiles(const ggml_tensor * t, int64_t kind, ttnn::MeshDevice & mesh,
                                               const std::function<ttnn::Tensor()> & make)
{
    bool partitioned = false;
    ggml_tensor * leaf = metalium_kept_tiles_leaf(t, &partitioned);
    if(leaf == nullptr) {
        return make();
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(leaf->extra);
    const std::array<int64_t, 4> key = {kind, partitioned ? 1 : 0, t->ne[0], t->ne[1]};
    if(const auto it = meta->kept_tiles.find(key); it != meta->kept_tiles.end()) {
        if(it->second.first.lock() == meta->tensor) {
            return *it->second.second;
        }
        meta->kept_tiles.erase(it);
    }
    ttnn::Tensor made = make();
    const uint64_t bytes = static_cast<uint64_t>(made.physical_volume()) * made.element_size();
    if(!g_metalium_trace_capturing && metalium_kept_tiles_room(mesh, bytes)) {
        meta->kept_tiles[key] = {meta->tensor, std::make_shared<ttnn::Tensor>(made)};
    }
    return made;
}

// The expert-groups form of a multi-token MUL_MAT_ID: the plan of its ids (each pair's row and each call's expert stick, made once
// a pass for the readers of the ids that share it), b's rows (`rows`: any tensor whose last dimension is K and whose rows are b's
// in order) out of their tiles into row-major pages, then per call its groups' rows gathered into tiles by one program (a group
// row no pair names is zeros), one indexed sparse_matmul over them (each group a one-tile-high A batch of its expert), its
// products out of their tiles and copied back to the pairs' order. The [1, T, k, N] rows are tiled once every call has written
// its pairs. moe_glu_groups: with `a_rows` each call's A is its tiles there (`rows` is not read); with `hand` the products stay in
// the groups' order, each call's tiles handed there, and the returned tensor is the first. `matmul(a, sticks, call)`: a call's
// products, [1, per_call, 32, N].
static ttnn::Tensor metalium_mul_mat_id_groups(
    ggml_backend_metalium_context * ctx,
    const ggml_tensor * dst,
    const std::function<ttnn::Tensor(const ttnn::Tensor &, const ttnn::Tensor &, uint32_t)> & matmul,
    const ttnn::Tensor & rows,
    const ggml_metalium_mul_mat_id_call_plan & plan,
    tt::tt_metal::DataType result_dtype,
    const std::optional<ggml_metalium_rows_tilize_split> & slot_rows_split = std::nullopt,
    const ggml_metalium_group_rows * a_rows = nullptr,
    ggml_metalium_group_rows * hand = nullptr)
{
    using namespace tt::tt_metal;
    using form_t = ggml_metalium_mul_mat_id_ids_form;
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * ids = dst->src[2];
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(ctx->device, dst);
    const uint32_t width = static_cast<uint32_t>(held.k), out_width = static_cast<uint32_t>(held.n);
    const uint32_t experts = static_cast<uint32_t>(as->ne[2]);
    const uint32_t k = static_cast<uint32_t>(ids->ne[0]), tokens = static_cast<uint32_t>(ids->ne[1]);
    const uint32_t divisor = dst->src[1]->ne[1] == 1 ? k : 1u;
    const uint32_t group_rows = plan.per_call * static_cast<uint32_t>(ggml_metalium_tile_side);
    const ggml_metalium_mul_mat_id_groups_split & split = plan.split;
    // with the map the plan's three outputs, held apart from those of a plan without it
    const bool mapped = split.map_rows_per_core != 0;
    std::optional<ttnn::Tensor> made_sticks, made_map;
    const ttnn::Tensor pair_rows = ctx->mul_mat_id_ids.operand(ids, mapped ? form_t::mapped_rows : form_t::group_rows, plan.calls,
                                                               plan.per_call, [&] {
        std::vector<ttnn::Tensor> made = ttggml::plan_expert_groups(metalium_mul_mat_id_picks(ctx, ids), experts, plan.calls,
                                                                    plan.per_call, split.cores, split.pairs_per_core,
                                                                    split.map_rows_per_core, plan.height);
        made_sticks = made[1];
        if(mapped) {
            made_map = made[2];
        }
        return made[0];
    }, plan.height);
    const ttnn::Tensor sticks = ctx->mul_mat_id_ids.operand(ids, mapped ? form_t::mapped_experts : form_t::group_experts, plan.calls,
                                                            plan.per_call, [&] {
        GGML_ASSERT(made_sticks.has_value() && "the expert sticks are made with the pair rows");
        return *made_sticks;
    }, plan.height);
    const ttnn::Tensor row_pairs = !mapped ? pair_rows : ctx->mul_mat_id_ids.operand(ids, form_t::row_pairs, plan.calls, plan.per_call, [&] {
        GGML_ASSERT(made_map.has_value() && "the map of pairs is made with the pair rows");
        return *made_map;
    }, plan.height);
    const ttggml::expert_rows_tilize_program program = mapped ? ttggml::expert_rows_tilize_program::map
                                                              : ttggml::expert_rows_tilize_program::scan;
    GGML_ASSERT((a_rows == nullptr || (a_rows->calls == plan.calls && a_rows->per_call == plan.per_call && a_rows->height == plan.height &&
                                       a_rows->width == width &&
                                       a_rows->slabs.size() == plan.calls)) && "a call's A in the groups' order is of this plan");
    std::optional<ttnn::Tensor> sources;
    if(a_rows == nullptr) {
        ttsl::SmallVector<uint32_t> last;
        for(size_t dim = 0; dim < rows.logical_shape().rank(); ++dim) {
            last.push_back(rows.logical_shape()[dim] - 1);
        }
        sources = ttnn::untilize_with_unpadding(rows, ttnn::Shape(last));
    }
    const auto row_major = [&](uint32_t batches, uint32_t height, uint32_t columns, DataType dtype) {
        return ttnn::create_device_tensor(TensorSpec(ttnn::Shape({1, batches, height, columns}),
                                                     TensorLayout(dtype, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)),
                                          rows.device());
    };
    // the pairs' rows, [1, T, k, N]; for the rows in pair order (slot_rows_split), the tokens to a tile multiple
    const uint32_t padded_tokens = (tokens + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
    std::optional<ttnn::Tensor> results;
    if(hand == nullptr) {
        results = row_major(slot_rows_split.has_value() ? padded_tokens : tokens, k, out_width, result_dtype);
    } else {
        *hand = ggml_metalium_group_rows{};
        hand->ids = ids;
        hand->calls = plan.calls;
        hand->per_call = plan.per_call;
        hand->width = out_width;
        hand->tokens = tokens;
        hand->k = k;
        hand->pair_rows = std::make_shared<ttnn::Tensor>(pair_rows);
        hand->split = split;
        hand->height = plan.height;
    }
    const ggml_metalium_rows_tilize_split & tilize = plan.tilize;
    for(uint32_t call = 0; call < plan.calls; ++call) {
        const uint32_t first = call * group_rows;
        const ttnn::Tensor a = a_rows != nullptr ? a_rows->slabs[call]
            : ttggml::tilize_expert_rows(*sources, row_pairs, ttggml::expert_rows_tilize_mode::gather, divisor,
                first, tokens * k, ttnn::Shape({1, plan.per_call, static_cast<uint32_t>(ggml_metalium_tile_side), width}),
                tilize.cores, tilize.items_per_core, tilize.block_tiles, tilize.buffers, program);
        const ttnn::Tensor slab = matmul(a, sticks, call);
        if(hand != nullptr) {
            hand->slabs.push_back(slab);
            continue;
        }
        ttggml::copy_expert_rows(ttnn::untilize(slab), pair_rows, *results, first, group_rows, split.cores, split.pairs_per_core,
                                 split.relay);
    }
    if(hand != nullptr) {
        return hand->slabs.front();
    }
    if(slot_rows_split.has_value()) {
        // [1, 1, Tpad k, N], the rows past T k zero
        const ggml_metalium_rows_tilize_split & flat = *slot_rows_split;
        return ttggml::tilize_expert_rows(*results, *results, ttggml::expert_rows_tilize_mode::identity, 1, 0, tokens * k,
            ttnn::Shape({1, 1, padded_tokens * k, out_width}), flat.cores, flat.items_per_core, flat.block_tiles, flat.buffers,
            program);
    }
    return ttnn::tilize_with_zero_padding(*results);
}
#endif

// The ids as one [1, 1, T, k] ROW_MAJOR UINT16 stick (an index operand of the ids, ctx->mul_mat_id_ids).
static ttnn::Tensor metalium_mul_mat_id_stick(ggml_backend_metalium_context * ctx, const ggml_tensor * ids)
{
    return ctx->mul_mat_id_ids.operand(ids, ggml_metalium_mul_mat_id_ids_form::stick, 0, 0, [&] {
        // the router program's UINT16 copy of the ids where it wrote one this pass (TopkMoeLowering)
        const ggml_tensor * source = ids->view_src != nullptr ? ids->view_src : ids;
        const auto * meta = (const ggml_tensor_extra_metalium *) source->extra;
        const ttnn::Shape shape({1, 1, static_cast<uint32_t>(ids->ne[1]), static_cast<uint32_t>(ids->ne[0])});
        if(meta != nullptr && meta->ids_rows_u16 != nullptr && meta->tensor != nullptr &&
           meta->ids_rows_u16_of.lock() == meta->tensor && meta->ids_rows_u16->logical_shape() == shape &&
           ids->view_offs == 0 && ggml_is_contiguous(ids)) {
            return *meta->ids_rows_u16;
        }
        const ttnn::Tensor picks = metalium_mul_mat_id_picks(ctx, ids);
        ttsl::SmallVector<uint32_t> end;
        for(size_t dim = 0; dim < picks.logical_shape().rank(); ++dim) {
            end.push_back(picks.logical_shape()[dim] - 1);
        }
        return ttnn::reshape(ttnn::untilize_with_unpadding(picks, ttnn::Shape(end)),
                             ttnn::Shape({1, 1, static_cast<uint32_t>(ids->ne[1]), static_cast<uint32_t>(ids->ne[0])}));
    });
}

// An activation [.., K] zero-padded to the K of a GGUF weight whose records pad its K shard to whole decoder groups; unchanged
// otherwise. Rank 4.
ttnn::Tensor metalium_gguf_pad_k(const ttnn::Tensor & x, const ttggml::gguf_linear_weight & w)
{
    const ttnn::Shape shape = x.logical_shape();
    if(w.k_held == 0 || shape[-1] >= w.plan->k) {
        return x;
    }
    GGML_ASSERT(shape.rank() == 4 && shape[-1] == w.k_held);
    ttsl::SmallVector<std::array<uint32_t, 2>> padding(4, {0, 0});
    padding[3] = {0, w.plan->k - w.k_held};
    return ttnn::pad(x, padding, 0.0f);
}

// MUL_MAT_ID over an expert stack held as its GGUF records, on ttggml::gguf_linear_experts. One token is one call over its k slots
// (its ids the sticks, b's rows one tile row). More tokens run the expert-groups plan whatever its switches and verdicts, as
// nothing else reads the stack; under capture the calls of an eager pass. The result keeps the ggml shape; the products are BFLOAT16.
static void metalium_mul_mat_id_gguf(ggml_backend_metalium_context * ctx, ggml_tensor * dst,
                                     const ttggml::gguf_linear_weight & w)
{
    using tt::tt_metal::DataType;
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const uint32_t width = dst->src[0]->ne[0], out_width = dst->src[0]->ne[1];
    const uint32_t k = ids->ne[0], tokens = ids->ne[1];
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    ggml_tensor_extra_metalium * b_meta = (ggml_tensor_extra_metalium *) b->extra;
    if(b_meta != nullptr && b_meta->group_rows != nullptr) {  // a GLU's results in the groups' order: their ggml shape
        ggml_metalium_store_tensor(b_meta, ggml_metalium_group_rows_tensor(*b_meta->group_rows));
        b_meta->group_rows.reset();
    }
    const ggml_metalium_mul_mat_id_ids_reader ids_reader = ctx->mul_mat_id_ids.begin(dst);
    const std::shared_ptr<ttnn::Tensor> rows = realize_ggml_view(b);
    const auto bf16 = [](const ttnn::Tensor & t) {
        return t.dtype() == DataType::BFLOAT16 ? t : ttnn::typecast(t, DataType::BFLOAT16);
    };
    // the L1 a call's groups may hold at once (gguf_linear_experts keeps them all where they fit)
    const uint64_t l1_budget = ggml_metalium_l1_budget_above_tenants(
        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
        metalium_l1_live_reserve(ctx->device));
    ttnn::Tensor out;
    if(tokens == 1) {  // b's one row, or its row a slot, in one tile row
        const ttnn::Tensor x = bf16(ttnn::reshape(*rows, ttnn::Shape({1, 1, b->ne[1] == 1 ? 1u : k, width})));
        out = ttggml::gguf_linear_experts_token(metalium_gguf_pad_k(x, w), metalium_mul_mat_id_stick(ctx, ids), w, l1_budget);
    } else {
        metalium_trace_exec_state * state = ctx->runtime->trace_state;
        const metalium_mul_mat_id_call_key call_key = metalium_mul_mat_id_call_key_of(dst);
        ttnn::MeshDevice * mesh = ctx->device->get_mesh_device().get();
        const std::optional<ggml_metalium_mul_mat_id_call_plan> plan = ggml_metalium_mul_mat_id_call_plan_for(
            state != nullptr ? &state->mul_mat_id_call_plans : nullptr, call_key, g_metalium_trace_capturing, [&] {
                const uint64_t budget = metalium_mul_mat_id_call_budget(mesh, state != nullptr);
                // 3: the expert-groups form whatever the switch and verdict; no fold; BFLOAT16 products
                const DataType products = DataType::BFLOAT16;
                const metalium_mul_mat_id_groups_offer offer =
                    metalium_mul_mat_id_groups_offered(ctx->device, dst, 3, 1, rows->dtype(), products, budget, 0,
                                                       [](uint32_t) { return false; });   // its kernel reads one-tile groups
                if(!offer.plan.has_value()) {
                    GGML_ABORT("MUL_MAT_ID '%s' over a GGUF stack has no expert-groups plan at %u tokens: %s",
                               dst->name, tokens, offer.refusal);
                }
                return *offer.plan;
            });
        GGML_ASSERT(plan.has_value() && "a captured multi-token MUL_MAT_ID repeats the calls of an eager pass");
        const auto native = [&](const ttnn::Tensor & a, const ttnn::Tensor & sticks, uint32_t call) {
            return ttggml::gguf_linear_experts(metalium_gguf_pad_k(bf16(a), w), sticks, call, w, l1_budget);
        };
        out = metalium_mul_mat_id_groups(ctx, dst, native, *rows, *plan, DataType::BFLOAT16);
        if(state != nullptr && !g_metalium_trace_capturing) {
            state->mul_mat_id_call_plans[call_key] = *plan;
        }
    }
    const auto boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, dst, b);
    if(boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32) {
        out = ttnn::typecast(out, DataType::FLOAT32);
    }
    ggml_metalium_store_tensor(dst_meta, std::move(out));
    ctx->mul_mat_id_ids.end(dst, ids_reader);
}

// The gguf_glu site (moe-ffn.hpp ggml_metalium_gguf_glu_site): `product` (a one-token MUL_MAT_ID or a one-row MUL_MAT over a
// fused gate_up weight held as GGUF records) as the GGUF op with the GLU epilogue, its [.., n] result stored as the GLU's.
// Returns nullptr when it ran, else why not (nothing run): the caller then runs the product and the GLU per op.
const char * ggml_metalium_gguf_glu_run(ggml_backend_metalium_context * ctx, ggml_tensor * glu, ggml_tensor * product)
{
    using tt::tt_metal::DataType;
    const ggml_tensor * weight = product->src[0];
    const ggml_tensor * b = product->src[1];
    const ttggml::gguf_linear_weight * w = metalium_gguf_weight(weight);
    if(w == nullptr) {
        return "the weight is not held as GGUF records";
    }
    const ggml_tensor * root = weight;
    while(root->view_src != nullptr) {
        root = root->view_src;
    }
    const auto * root_meta = static_cast<const ggml_tensor_extra_metalium *>(root->extra);
    if(root != weight || root_meta == nullptr || root_meta->is_tp_split() || w->k_held != 0) {
        return "the weight is a view, a tensor-parallel shard or K-padded";
    }
    if(static_cast<int64_t>(w->plan->n) != product->ne[0] || !ttggml::gguf_linear_glu_supports(w->plan->n)) {
        return "the weight's halves are not whole tiles";
    }
    const auto * glu_meta = static_cast<const ggml_tensor_extra_metalium *>(glu->extra);
    if(glu_meta == nullptr || (glu_meta->swiglu_f32 && metalium_is_swiglu_node(glu)) ||
       ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, product, b) ==
           ggml_metalium_swiglu_matmul_boundary::producer_f32) {
        return "the GLU keeps a FLOAT32 contract";
    }
    ttggml::gguf_glu act = ttggml::gguf_glu::none;
    switch(ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_GEGLU:     act = ttggml::gguf_glu::gelu_tanh; break;
        case GGML_GLU_OP_GEGLU_ERF: act = ttggml::gguf_glu::gelu_erf;  break;
        case GGML_GLU_OP_SWIGLU:    act = ttggml::gguf_glu::silu;      break;
        default: return "the GLU op has no epilogue";
    }
    const uint64_t l1_budget = ggml_metalium_l1_budget_above_tenants(
        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
        metalium_l1_live_reserve(ctx->device));
    const auto bf16 = [](const ttnn::Tensor & t) {
        return t.dtype() == DataType::BFLOAT16 ? t : ttnn::typecast(t, DataType::BFLOAT16);
    };
    const uint32_t width = static_cast<uint32_t>(weight->ne[0]);
    std::optional<ttnn::Tensor> out;
    if(product->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = product->src[2];
        const ggml_tensor * storage = ggml_metalium_swiglu_f32_operand_storage(ids);
        if(storage != nullptr && storage->op == GGML_OP_NONE) {
            return "uploaded ids may hold a skipped (-1) slot";
        }
        const auto * b_meta = static_cast<const ggml_tensor_extra_metalium *>(b->extra);
        if(b_meta != nullptr && b_meta->group_rows != nullptr) {
            return "the input is held in the groups' order";
        }
        const uint32_t k = static_cast<uint32_t>(ids->ne[0]);
        const ggml_metalium_mul_mat_id_ids_reader ids_reader = ctx->mul_mat_id_ids.begin(product);
        const ttnn::Tensor x = bf16(ttnn::reshape(*realize_ggml_view(b), ttnn::Shape({1, 1, b->ne[1] == 1 ? 1u : k, width})));
        out = ttggml::gguf_linear_experts_token_glu(x, metalium_mul_mat_id_stick(ctx, ids), *w, act, l1_budget);
        ctx->mul_mat_id_ids.end(product, ids_reader);
    } else {
        ttnn::Tensor x = ttnn::reshape(*realize_ggml_view(b), ttnn::Shape({1, 1, 1, width}));
        if(x.layout() != tt::tt_metal::Layout::TILE) {
            x = ttnn::to_layout(x, tt::tt_metal::Layout::TILE);
        }
        out = ttggml::gguf_linear_glu(bf16(x), *w, act, l1_budget);
    }
    if(!out.has_value()) {
        return "the epilogue's form does not fit L1 or the reader's runs";
    }
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(glu->extra), reshape_tt_tensor_into_ggml(*out, glu));
    return nullptr;
}

// A MUL_MAT_ID slot whose id is -1 is skipped and its row is zero (ggml-cpu). Only ids an uploaded leaf holds are checked: a
// selection the graph computes (ARGSORT, TOP_K and their views) never holds -1. Ids another op computes with a -1 in them (a router
// that drops experts) are not zeroed: the indexed sparse_matmul reads such a slot's weights past the stack. The other rows keep
// their values exactly; a skipped row is replaced whatever the forms left in it (inf included).
void metalium_mul_mat_id_zero_skipped(struct ggml_tensor * dst)
{
    const ggml_tensor * ids = dst->src[2];
    const ggml_tensor * storage = ggml_metalium_swiglu_f32_operand_storage(ids);
    if(storage == nullptr || storage->op != GGML_OP_NONE) {
        return;
    }
    ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *) dst->extra;
    if(meta->tensor == nullptr || meta->slot_rows != nullptr) {
        metalium_log_once("MUL_MAT_ID: uploaded ids feed a product held as slot rows; a -1 slot is not zeroed");
        return;
    }
    const uint32_t n = (uint32_t) dst->ne[0], k = (uint32_t) dst->ne[1], tokens = (uint32_t) dst->ne[2];
    const uint32_t experts = (uint32_t) dst->src[0]->ne[2];
    ttnn::Tensor x = *realize_ggml_view(ids);
    if(x.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        x = ttnn::typecast(ttnn::tilize_with_zero_padding(ttnn::reshape(x, ttnn::Shape({1, 1, tokens, k}))), tt::tt_metal::DataType::FLOAT32);
    } else {
        x = ttnn::reshape(ttnn::typecast(x, tt::tt_metal::DataType::FLOAT32), ttnn::Shape({1, 1, tokens, k}));
    }
    const ttnn::Tensor & product = *meta->tensor;
    ttnn::Tensor valid = ttnn::logical_and(ttnn::ge(x, 0.0f), ttnn::lt(x, (float) experts));
    valid = ttnn::repeat(ttnn::reshape(valid, ttnn::Shape({1, tokens, k, 1})), ttnn::Shape({1, 1, 1, n}));
    if(valid.dtype() != product.dtype()) {
        valid = ttnn::typecast(valid, product.dtype());
    }
    ttnn::Tensor kept = ttnn::where(valid, ttnn::reshape(product, ttnn::Shape({1, tokens, k, n})), 0.0f);
    kept = ttnn::reshape(kept, product.logical_shape());
    if(meta->expert_slab) {
        ggml_metalium_store_expert_slab(meta, std::move(kept));
    } else {
        ggml_metalium_store_tensor(meta, std::move(kept));
    }
}

// MUL_MAT_ID: result[:, i, t] = as[:, :, ids[i, t]]^T b[:, i % n_b, t] through ttnn::sparse_matmul in its indexed mode. One token:
// its ids become one UINT16 ROW_MAJOR stick, one call over the whole stack with that stick as `indices`, b's one row broadcast to
// the k selected experts (gate/up) or its k rows compact, one per selected expert (down, is_input_a_sparse). The compact result
// carries the token's k slots on its expert axis, [.., k, 1, N], reshaped to the token's [N, k] slab. T > 1: every row through
// every expert and the slots picked (metalium_mul_mat_id_tokens), a number of calls that does not grow with T up to the DRAM of
// one call. Accumulation is the dense matmul's over the stack's block-float dtype with its K block where it fits. A one-tile-wide
// expert runs folded: its s partial blocks per slot come out FLOAT32 and one matmul against a 0/1 selector sums the diagonal ones
// into the result's dtype. Under trace capture, at any T: the host writes (the stack's transpose, the sparsity operand, the
// selectors and constants) are made on an eager pass and asserted outside capture; a multi-token node runs the calls the graph's
// latest eager pass planned; the ids stay on the device; every other step is a device program whose shapes and offsets follow from
// the node's shapes, which the graph key fixes, so a replay issues the capture's programs over the same addresses.
void ggml_backend_metalium_mul_mat_id(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    metalium_scaled_stack_guard(dst->src[0], "MUL_MAT_ID reads it");
    // supports_op admitted the node (the switches resolved there): its predicate here marks mul_mat_id_sparse, and the K fold only where
    // the fold's verdict admits it (a refused fold holds the expert two tiles wide)
    ggml_metalium_admits_mul_mat_id(true, metalium_mul_mat_id_fold_refusal(ctx->dev_ctx->admission) == nullptr,
                                    ctx->dev_ctx->admission, dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const uint32_t k = (uint32_t) ids->ne[0];
    const uint32_t tokens = (uint32_t) ids->ne[1];
    const bool broadcast = b->ne[1] == 1;
    dst_meta->decode_bias_added = false;

    // The stack as sparse_matmul reads input B, [1, E, K, N] (the op has no transpose flag): uploaded as it is, or built from the
    // canonical [1, E, N, K] upload on the node's first eager pass one expert at a time (the DRAM held beyond the upload and the
    // stack is two BFLOAT16 copies of one expert), which then drops that upload; a trace captured afterwards bakes its address.
    ggml_tensor_extra_metalium * as_meta = (ggml_tensor_extra_metalium *) as->extra;
    GGML_ASSERT(as_meta != nullptr);
    if(ggml_metalium_stack_only_packed(as_meta)) {
        ggml_metalium_moe_compute_restore(as_meta);   // a stack whose tiles live in its layer's moe_compute weights
    }
#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
    if(as_meta->gguf != nullptr) {
        if(g_debug_flags.print_rejected_ops && tokens == 1 && ctx->compiler != nullptr && ctx->compiler->decodeBias(dst) != nullptr) {
            metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T 1 leaves its bias to the ADD_ID (moe_decode_bias): "
                "its stack is GGUF-stored", as->ne[0], as->ne[1], as->ne[2], k));
        }
        metalium_mul_mat_id_gguf(ctx, dst, *as_meta->gguf);
        return;
    }
#endif
    // Each expert is held at whole tiles of K and N: b's rows are zero-padded to the held K and the result sliced to ggml's N. A view
    // of a leaf with an extra of its own is realized and built into a stack each pass (a graph with one is not captured); a TP
    // shadow's bound view of a split weight reads the weight's own stack, its chip's shard.
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(ctx->device, dst);
    const uint32_t width = static_cast<uint32_t>(held.k), out_width = static_cast<uint32_t>(held.n);
    const bool k_padded = held.k != as->ne[0], n_padded = held.n != as->ne[1];
    const bool fold_on_device = metalium_mul_mat_id_fold_refusal(ctx->dev_ctx->admission) == nullptr;
    std::shared_ptr<ttnn::Tensor> view_stack;
    if(as->view_src != nullptr && ggml_metalium_matmul_weight_leaf(as) == nullptr) {
        const ttnn::Tensor realized = ttnn::fill_implicit_tile_padding(*realize_ggml_view(as), ggml_metalium_pad_value{0.0f});
        view_stack = std::make_shared<ttnn::Tensor>(metalium_transpose_expert_stack(realized,
            metalium_expert_stack_shape(realized.logical_shape(), fold_on_device), realized.dtype(), /*into_stack=*/ true));
    } else if(!as_meta->is_expert_stack()) {
        GGML_ASSERT(!g_metalium_trace_capturing && "an expert stack is transposed outside trace capture");
        GGML_ASSERT(as_meta->tensor != nullptr && "an expert stack needs its upload");
        as_meta->expert_stack = std::make_shared<ttnn::Tensor>(metalium_transpose_expert_stack(*as_meta->tensor,
            metalium_expert_stack_shape(as_meta->tensor->logical_shape(), fold_on_device), as_meta->tensor->dtype(),
            /*into_stack=*/ true));
        as_meta->tensor.reset();
    }
    const ttnn::Tensor & stack = view_stack != nullptr ? *view_stack : *as_meta->expert_stack;
    // A one-tile-wide expert is held folded, [1, E, K / s, 32 s]: the call runs on that geometry and sums the s diagonal blocks of
    // each slot below.
    const uint32_t fold = held.fold;
    const uint32_t stack_width = width / fold, stack_out_width = out_width * fold;
    GGML_ASSERT(stack.logical_shape()[-2] == stack_width && stack.logical_shape()[-1] == stack_out_width);
    // ggml's N of a result held at the padded N
    const auto ggml_width = [&](const ttnn::Tensor & out) {
        if(!n_padded) {
            return out;
        }
        const ttnn::Shape shape = out.logical_shape();
        ttsl::SmallVector<uint32_t> end;
        for(size_t dim = 0; dim < shape.rank(); ++dim) {
            end.push_back(dim + 1 == shape.rank() ? static_cast<uint32_t>(as->ne[1]) : shape[dim]);
        }
        return ttnn::slice(out, ttsl::SmallVector<uint32_t>(shape.rank(), 0), end, ttsl::SmallVector<uint32_t>(shape.rank(), 1));
    };
    // The `sparsity` operand the op validates against E (ROW_MAJOR, E entries) and never reads in indexed mode: all ones per expert
    // count, written from the host on an eager pass. The leaf holds it next to its stack, so a pass without a trace state reuses it;
    // the trace state holds it as long as the capture that baked its address; the runtime's weak map lets every leaf and state of one
    // expert count share one copy.
    const int64_t experts = as->ne[2];
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    std::map<int64_t, std::weak_ptr<ttnn::Tensor>> & shared_sparsity = ctx->runtime->expert_sparsity;
    std::shared_ptr<ttnn::Tensor> sparsity = as_meta->expert_sparsity != nullptr ? as_meta->expert_sparsity
        : state != nullptr && state->expert_sparsity.count(experts) != 0 ? state->expert_sparsity.at(experts)
        : shared_sparsity[experts].lock();
    if(sparsity == nullptr) {
        GGML_ASSERT(!g_metalium_trace_capturing && "MUL_MAT_ID sparsity operands are written outside trace capture");
        std::vector<uint16_t> ones(static_cast<size_t>(experts), uint16_t{1});
        ttnn::Tensor host(
            tt::tt_metal::HostBuffer(std::move(ones)),
            ttnn::Shape({1u, 1u, 1u, static_cast<uint32_t>(experts)}),
            tt::tt_metal::DataType::UINT16,
            tt::tt_metal::Layout::ROW_MAJOR);
        sparsity = std::make_shared<ttnn::Tensor>(host.to_device(ctx->device->get_mesh_device().get()));
        for(auto it = shared_sparsity.begin(); it != shared_sparsity.end(); ) {
            it = it->second.expired() ? shared_sparsity.erase(it) : std::next(it);
        }
        shared_sparsity[experts] = sparsity;
    }
    as_meta->expert_sparsity = sparsity;
    if(state != nullptr) {
        state->expert_sparsity.emplace(experts, sparsity);
    }
    // The index operands of the ids: an earlier reader's of the same ids in this pass, or made here and kept for the later readers;
    // the last reader drops them.
    const ggml_metalium_mul_mat_id_ids_reader ids_reader = ctx->mul_mat_id_ids.begin(dst);
    // moe_glu_groups: a b its GLU left in the groups' order is each call's A where this node runs the expert-groups form of the same
    // plan; anything else makes b's ggml-shaped tensor of it first
    ggml_tensor_extra_metalium * b_meta = (ggml_tensor_extra_metalium *) b->extra;
    std::shared_ptr<ggml_metalium_group_rows> b_groups = b_meta != nullptr ? b_meta->group_rows : nullptr;
    const auto ungroup_b = [&](const char * why) {
        if(g_debug_flags.print_rejected_ops) {
            metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} makes its b of the GLU's results in the groups' order "
                                          "(moe_glu_groups): {}", width, out_width, as->ne[2], k, tokens, why));
        }
        ggml_metalium_store_tensor(b_meta, ggml_metalium_group_rows_tensor(*b_groups));
        b_groups.reset();
    };
    if(b_groups != nullptr && tokens <= 1) {
        ungroup_b("one token");
    }
    if(b_groups != nullptr && k_padded) {
        ungroup_b("its expert stack is padded");
    }
    // b as [1, T, n_b, K], zero-padded to the held K, made on first use. A broadcast b that reshapes a computed tensor of the same
    // rows ([K, 1, T] over [K, T]) gives the expert-groups form that tensor instead: the realized view holds each token in its own
    // tile row. A broadcast b of several tokens is made once for the readers of these ids over the same b (an MoE's gate and up).
    std::shared_ptr<ttnn::Tensor> rows_made;
    const auto rows_of = [&]() -> const ttnn::Tensor & {
        if(rows_made == nullptr) {
            const auto make = [&] {
                std::shared_ptr<ttnn::Tensor> made = realize_ggml_view(b);
                if(k_padded) {
                    ttsl::SmallVector<std::array<uint32_t, 2>> padding(made->logical_shape().rank(), {0, 0});
                    padding.back() = {0, width - static_cast<uint32_t>(as->ne[0])};
                    made = std::make_shared<ttnn::Tensor>(ttnn::pad(*made, padding, 0.0f));
                }
                return *made;
            };
            rows_made = std::make_shared<ttnn::Tensor>(broadcast && tokens > 1 && metalium_mul_mat_id_shared_input()
                ? ctx->mul_mat_id_ids.call_rows(ids, b, UINT32_MAX, 0, 0, width, make) : make());
        }
        return *rows_made;
    };
    // Only a tensor held as it is (no view, fold, cache or row store to realize), so neither arm pays a copy for it.
    const ggml_tensor * dense = !k_padded && broadcast && tokens > 1 && b->op == GGML_OP_RESHAPE && b->src[0] != nullptr &&
        b->src[0]->view_src == nullptr && b->src[0]->ne[0] == b->ne[0] && ggml_nrows(b->src[0]) == tokens ? b->src[0] : nullptr;
    const ggml_tensor_extra_metalium * dense_meta = dense != nullptr ? (const ggml_tensor_extra_metalium *) dense->extra : nullptr;
    const std::shared_ptr<ttnn::Tensor> dense_rows = dense_meta != nullptr && dense_meta->tensor != nullptr &&
        !dense_meta->is_row_folded() && !dense_meta->is_kv_cache() && dense_meta->topk_prefix == 0 &&
        dense_meta->tensor->layout() == tt::tt_metal::Layout::TILE && metalium_row_held_rows(dense) == nullptr ? dense_meta->tensor : nullptr;
    // moe_slab_decode: a GLU result held as [1, k, 1, K] is the one-token A of a down that is not folded as it is
    const std::shared_ptr<ttnn::Tensor> b_slab = b_meta != nullptr && b_meta->expert_slab && !broadcast &&
        fold == 1 && !k_padded ? b_meta->tensor : nullptr;
    const tt::tt_metal::DataType rows_dtype = b_slab != nullptr ? b_slab->dtype() : b_groups != nullptr ? b_groups->slabs.front().dtype()
        : dense_rows != nullptr ? dense_rows->dtype() : rows_of().dtype();

    const auto matmul_boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, dst, b);
    const auto output_dtype = matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
        : matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::BFLOAT16)
            : std::optional<const tt::tt_metal::DataType>{};
    const auto compute_config = make_matmul_compute_kernel_config(
        ctx->device, stack.dtype(), as,
        matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32,
        ggml_metalium_matmul_requested_prec(dst));
    // Every A batch is one tile high (one token, one row per slot, or the whole rows of a multi-token A batch). The core grid is the
    // rectangle of exactly the blocks of work the sparse 1D-mcast factory multicasts in0 to (the factory refuses an idle core in that
    // box, and a one-core box hangs), the K block the decode matmul's L1 fit for the N block under the L1 the live tenants hold now;
    // supports_op admitted the node through the same function, so a refusal here is a contract break, not a shape. The second
    // sparsity page holds the token's k ids, or at T > 1 an A batch's E-entry sparsity row. A folded call's s partial blocks come out
    // FLOAT32 and are summed into the result's dtype.
    const uint32_t listed = tokens > 1 ? static_cast<uint32_t>(experts) : k;
    const auto grid = ctx->device->compute_with_storage_grid_size();
    const uint32_t k_tiles = stack_width / tt::constants::TILE_WIDTH, out_tiles = stack_out_width / tt::constants::TILE_WIDTH;
    const auto slab_dtype = fold > 1 ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : output_dtype;
    ggml_metalium_sparse_matmul_grid_refusal grid_refusal = ggml_metalium_sparse_matmul_grid_refusal::none;
    const auto plan = ggml_metalium_sparse_matmul_grid_policy(
        static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
        1, k_tiles, out_tiles,
        static_cast<uint32_t>(experts), listed,
        tt::tt_metal::tile_size(rows_dtype),
        tt::tt_metal::tile_size(stack.dtype()),
        tt::tt_metal::tile_size(slab_dtype.value_or(rows_dtype)),
        compute_config.fp32_dest_acc_en,
        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
        metalium_l1_live_reserve(ctx->device),
        &grid_refusal);
    if(!plan.has_value()) {
        GGML_ABORT("MUL_MAT_ID '%s' was admitted but has no sparse matmul core grid at launch (%u x %u grid, K %u N %u tiles): %s",
                   dst->name, (unsigned) grid.x, (unsigned) grid.y, k_tiles, out_tiles,
                   ggml_metalium_sparse_matmul_grid_refusal_reason(grid_refusal));
    }
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig program_config{
        .compute_with_storage_grid_size = tt::tt_metal::CoreCoord{plan->grid_x, plan->grid_y},
        .in0_block_w = plan->in0_block_w,
        .out_subblock_h = 1,
        .out_subblock_w = plan->out_subblock_w,
        .out_block_h = 1,
        .out_block_w = plan->per_core_N,
        .per_core_M = 1,
        .per_core_N = plan->per_core_N,
        .fuse_batch = false,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
    };
    const ttnn::WormholeComputeKernelConfig fold_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    if(tokens > 1) {
#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
        using form_t = ggml_metalium_mul_mat_id_tokens_form;
        ggml_tensor_extra_metalium * const stack_meta = as_meta;
        const tt::tt_metal::DataType result_dtype = output_dtype.value_or(rows_dtype);
        // The calls: the form by the weight slices each streams (one expert's slice is the stack's [K / s, N s] tiles) and what one call's
        // DRAM budget holds (with a trace state, within its share of the trace byte bound); under capture those the graph's latest eager
        // pass made.
        const metalium_mul_mat_id_call_key call_key = metalium_mul_mat_id_call_key_of(dst);
        const std::optional<ggml_metalium_mul_mat_id_call_plan> plan = ggml_metalium_mul_mat_id_call_plan_for(
            state != nullptr ? &state->mul_mat_id_call_plans : nullptr, call_key, g_metalium_trace_capturing, [&] {
                const ggml_metalium_mul_mat_id_tokens_geometry g =
                    ggml_metalium_mul_mat_id_tokens_geometry_for(tokens, k, broadcast, fold, experts);
                const int forced = g_metalium_mul_mat_id_tokens_form_override.load();
                const uint64_t expert_bytes = static_cast<uint64_t>(k_tiles) * out_tiles * tt::tt_metal::tile_size(stack.dtype());
                const tt::tt_metal::DataType slab = slab_dtype.value_or(rows_dtype);
                const uint64_t budget = metalium_mul_mat_id_call_budget(ctx->device->get_mesh_device().get(), state != nullptr);
                const uint64_t activation_bytes = tt::tt_metal::tile_size(rows_dtype) / 1024;
                const uint64_t slab_bytes = tt::tt_metal::tile_size(slab) / 1024;
                // an h-tile-high call keeps the one-tile call's grid with room for a bias block (moe_groups_tall)
                const auto tall_fits = [&](uint32_t height) {
                    const auto tall = ggml_metalium_sparse_matmul_grid_policy(
                        static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), height, k_tiles, out_tiles,
                        static_cast<uint32_t>(experts), listed, tt::tt_metal::tile_size(rows_dtype), tt::tt_metal::tile_size(stack.dtype()),
                        tt::tt_metal::tile_size(slab), compute_config.fp32_dest_acc_en,
                        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
                        metalium_l1_live_reserve(ctx->device), nullptr, tt::tt_metal::tile_size(tt::tt_metal::DataType::BFLOAT16));
                    return tall.has_value() && tall->grid_x == program_config.compute_with_storage_grid_size.x &&
                           tall->grid_y == program_config.compute_with_storage_grid_size.y;
                };
                const metalium_mul_mat_id_groups_offer groups = metalium_mul_mat_id_groups_offered(ctx->device, dst, forced, fold,
                    rows_dtype, result_dtype, budget, expert_bytes, tall_fits);
                const form_t form = forced == 1 ? form_t::batched : forced == 2 ? form_t::rows
                    : forced == 3 && groups.plan.has_value() ? form_t::groups
                    : ggml_metalium_mul_mat_id_tokens_form_take(g, tokens, k, experts, expert_bytes,
                          groups.plan.has_value() ? std::optional<uint64_t>(groups.bytes) : std::nullopt,
                          ctx->dev_ctx->admission);
                metalium_mul_mat_id_groups_census(dst, form, groups);
                if(form == form_t::groups) {
                    return *groups.plan;
                }
                const uint32_t fit = form == form_t::rows
                    ? ggml_metalium_mul_mat_id_rows_per_call(static_cast<uint64_t>(tokens) * k, experts,
                        ggml_metalium_mul_mat_id_rows_row_bytes(width, out_width, fold, experts, activation_bytes, slab_bytes,
                                                                tt::tt_metal::tile_size(result_dtype) / 1024), budget)
                    : ggml_metalium_mul_mat_id_tokens_call_blocks(g.blocks, ggml_metalium_mul_mat_id_tokens_block_bytes(g, experts,
                        width, out_width, activation_bytes, slab_bytes, fold == 1 && slab == tt::tt_metal::DataType::FLOAT32),
                        budget);
                return ggml_metalium_mul_mat_id_call_plan{form, metalium_mul_mat_id_call_batches(fit)};
            });
        GGML_ASSERT(plan.has_value() && "a captured multi-token MUL_MAT_ID repeats the calls of an eager pass");
        g_metalium_mul_mat_id_tokens_form_taken = plan->form == form_t::rows ? 2 : plan->form == form_t::groups ? 3 : 1;
        g_metalium_mul_mat_id_groups_height_taken = plan->form == form_t::groups ? plan->height : 0;
        ggml_metalium_mul_mat_id_groups_map_take(*plan, ctx->dev_ctx->admission);
        // moe_groups_bias: the ADD_ID a planned GLU or slot sum reads this node through; its bias goes into the groups' matmul where the
        // rows are handed on, else the ADD_ID adds it to the ggml-shaped result
        dst_meta->groups_bias_added = false;
        const ggml_tensor * bias_add = ctx->compiler != nullptr ? ctx->compiler->groupsBias(dst) : nullptr;
        std::optional<ttnn::Tensor> group_bias;
        const char * bias_kept = nullptr;
        if(bias_add != nullptr) {
            bias_kept = plan->form != form_t::groups ? "the node takes another form" : fold != 1 ? "its expert folds"
                : n_padded ? "its expert stack is padded" : nullptr;
            if(bias_kept == nullptr) {
                group_bias = metalium_moe_group_bias_tiles(bias_add->src[1], static_cast<uint32_t>(experts), out_width);
                bias_kept = group_bias.has_value() ? nullptr : "its bias is not the stack's [N, E] on this device";
            }
            if(g_debug_flags.print_rejected_ops) {
                metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} {} (moe_groups_bias){}", width, out_width, experts, k,
                    tokens, bias_kept == nullptr ? "adds its expert bias inside the groups' matmul" : "leaves its bias to the ADD_ID",
                    bias_kept == nullptr ? "" : fmt::format(": {}", bias_kept)));
            }
        }
        const bool bias_ready = bias_add == nullptr || bias_kept == nullptr;
        // A moe_combine_rows root reads this node: the expert-groups form of BFLOAT16 rows hands it the rows in pair order; any other
        // form, or FLOAT32 rows, the ggml-shaped result.
        std::optional<ggml_metalium_rows_tilize_split> slot_rows_split;
        if(ctx->compiler != nullptr && ctx->compiler->producesSlotRows(dst)) {
            const char * kept = plan->form != form_t::groups ? "the node takes another form"
                : result_dtype != tt::tt_metal::DataType::BFLOAT16 ? "its rows are FLOAT32"
                : n_padded ? "its expert stack is padded" : !bias_ready ? "its bias stays a separate ADD_ID" : nullptr;
            if(kept == nullptr) {
                const uint32_t padded = (tokens + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side * ggml_metalium_tile_side;
                slot_rows_split = ggml_metalium_rows_tilize_split_for(padded * k / ggml_metalium_tile_side,
                    out_width / ggml_metalium_tile_side, tt::tt_metal::tile_size(result_dtype), tt::tt_metal::tile_size(result_dtype),
                    static_cast<uint32_t>(grid.x * grid.y), ggml_metalium_l1_budget_above_tenants(
                        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
                        metalium_l1_live_reserve(ctx->device)));
                kept = slot_rows_split.has_value() ? nullptr : "one tile of its rows overflows the L1 a program may take now";
            }
            if(g_debug_flags.print_rejected_ops) {
                metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} {} for the weighted slot sum{}", width, out_width,
                    experts, k, tokens, kept == nullptr ? "hands its rows in pair order" : "keeps its result", kept == nullptr ? ""
                    : fmt::format(" (moe_combine_rows): {}", kept)));
            }
        }
        // moe_glu_groups: b in the groups' order of this plan is each call's A; a gate / up product its GLU reads stays in
        // the groups' order (a one-tile-wide expert folds its products, so it keeps the pairs' order)
        const bool b_grouped = b_groups != nullptr && plan->form == form_t::groups && fold == 1 && b_groups->ids == ids &&
            b_groups->calls == plan->calls && b_groups->per_call == plan->per_call && b_groups->height == plan->height &&
            b_groups->width == width;
        if(b_groups != nullptr && !b_grouped) {
            ungroup_b(plan->form != form_t::groups ? "the node takes another form" : fold != 1 ? "its expert folds"
                                                   : "its plan is not the GLU's");
        }
        std::shared_ptr<ggml_metalium_group_rows> handed;
        if(ctx->compiler != nullptr && ctx->compiler->producesGroupRows(dst)) {
            const char * kept = plan->form != form_t::groups ? "the node takes another form" : fold != 1 ? "its expert folds"
                : n_padded ? "its expert stack is padded" : !bias_ready ? "its bias stays a separate ADD_ID" : nullptr;
            if(kept == nullptr) {
                handed = std::make_shared<ggml_metalium_group_rows>();
            }
            if(g_debug_flags.print_rejected_ops) {
                metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} for the GLU {}{}", width, out_width, experts, k,
                    tokens, kept == nullptr ? "hands its products in the groups' order" : "keeps its result",
                    kept == nullptr ? "" : fmt::format(" (moe_glu_groups): {}", kept)));
            }
        }
        if(b_grouped && g_debug_flags.print_rejected_ops) {
            metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} takes each call's A from the GLU's results in the "
                                          "groups' order", width, out_width, experts, k, tokens));
        }
        // The bias is fused only where the ADD_ID hands the rows on unchanged; the K block leaves L1 for the bias block.
        const bool bias_fused = group_bias.has_value() && (handed != nullptr || slot_rows_split.has_value());
        // a call of tall groups (moe_groups_tall) is plan->height tiles high, one output block row
        const uint32_t height = plan->form == form_t::groups ? plan->height : 1;
        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig groups_config = program_config;
        if(bias_fused || height > 1) {
            const auto fitted = ggml_metalium_sparse_matmul_grid_policy(
                static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), height, k_tiles, out_tiles,
                static_cast<uint32_t>(experts), listed, tt::tt_metal::tile_size(rows_dtype), tt::tt_metal::tile_size(stack.dtype()),
                tt::tt_metal::tile_size(slab_dtype.value_or(rows_dtype)), compute_config.fp32_dest_acc_en,
                static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
                metalium_l1_live_reserve(ctx->device), nullptr,
                bias_fused ? tt::tt_metal::tile_size(tt::tt_metal::DataType::BFLOAT16) : 0u);
            GGML_ASSERT(fitted.has_value() && fitted->grid_x == program_config.compute_with_storage_grid_size.x &&
                        fitted->grid_y == program_config.compute_with_storage_grid_size.y &&
                        "a biased or tall call keeps the one-tile call's grid (the offer checked it with a bias block)");
            groups_config.in0_block_w = fitted->in0_block_w;
            groups_config.per_core_M = height;
            groups_config.out_block_h = height;
            if(bias_fused) {
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::add_id);
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::moe_groups_bias);
            }
            if(height > 1) {
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::moe_groups_tall);
            }
        }
        dst_meta->groups_bias_added = bias_fused;
        // One indexed sparse_matmul over a call's groups; tall groups batch `height` tiles: [1, per_call / h, 32 h, K] -> [1, per_call, 32, N].
        const auto sparse = [&](const ttnn::Tensor & a, const ttnn::Tensor & sticks, uint32_t call) {
            const uint32_t batches = plan->per_call / height, side = static_cast<uint32_t>(ggml_metalium_tile_side);
            const ttnn::Tensor index = plan->calls == 1 ? sticks
                : ttnn::slice(sticks, ttsl::SmallVector<uint32_t>{0, 0, call, 0},
                              ttsl::SmallVector<uint32_t>{1, 1, call + 1, batches},
                              ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
            const ttnn::Tensor a_batches = height == 1 ? a
                : ttnn::reshape(a, ttnn::Shape({1, batches, side * height, a.logical_shape()[-1]}));
            const ttnn::Tensor products = metalium_indexed_sparse_matmul(a_batches, stack, *sparsity, groups_config,
                /* a sparse = */ true, slab_dtype, compute_config, index, bias_fused ? group_bias : std::nullopt);
            return height == 1 ? products
                : ttnn::reshape(products, ttnn::Shape({1, plan->per_call, side, products.logical_shape()[-1]}));
        };
        // One call over all T k slot rows reads a GLU slab as its A and hands a gate / up product back as a slab.
        const bool one_call_rows = plan->form == form_t::rows && plan->per_call == tokens * k && fold == 1;
        const ttnn::Tensor * a_slab = one_call_rows && b_slab != nullptr ? b_slab.get() : nullptr;
        const bool slab_out = one_call_rows && !n_padded && ctx->compiler != nullptr && ctx->compiler->producesExpertSlab(dst);
        if(ctx->compiler != nullptr && ctx->compiler->producesExpertSlab(dst) && !slab_out && g_debug_flags.print_rejected_ops) {
            metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T {} keeps its result for the GLU (moe_slab_decode): {}",
                width, out_width, experts, k, tokens, n_padded ? "its expert stack is padded" : "it takes more than one rows-form call"));
        }
        ttnn::Tensor out = plan->form == form_t::groups
            ? metalium_mul_mat_id_groups(ctx, dst, sparse,
                                         b_grouped ? b_groups->slabs.front() : dense_rows != nullptr ? *dense_rows : rows_of(), *plan,
                                         result_dtype, slot_rows_split, b_grouped ? b_groups.get() : nullptr, handed.get())
            : plan->form == form_t::rows
            ? metalium_mul_mat_id_rows(ctx, dst, stack_meta, stack, *sparsity, a_slab != nullptr ? *a_slab : rows_of(), plan->per_call,
                                       program_config, compute_config, slab_dtype, result_dtype, fold_config, a_slab, slab_out)
            : metalium_mul_mat_id_tokens(ctx, dst, stack_meta, stack, rows_of(), plan->per_call, program_config,
                                         compute_config, slab_dtype, result_dtype, fold_config);
        if(slab_out) {
            if(state != nullptr && !g_metalium_trace_capturing) {
                state->mul_mat_id_call_plans[call_key] = *plan;
            }
            ggml_metalium_store_expert_slab(dst_meta, std::move(out));
            ctx->mul_mat_id_ids.end(dst, ids_reader);
            return;
        }
        if(state != nullptr && !g_metalium_trace_capturing) {
            state->mul_mat_id_call_plans[call_key] = *plan;
        }
        if(b_grouped) {
            b_meta->group_rows.reset();
        }
        if(handed != nullptr) {
            dst_meta->tensor.reset();
            dst_meta->group_rows = std::move(handed);
            ctx->mul_mat_id_ids.end(dst, ids_reader);
            return;
        }
        if(slot_rows_split.has_value()) {
            // Selectors of the root's batched matmul for k, and the stack's constants.
            const uint32_t side = static_cast<uint32_t>(ggml_metalium_tile_side), spread = side * k;
            const uint32_t k_padded = (k + side - 1) / side * side;
            auto slot = std::make_shared<ggml_metalium_slot_rows>();
            slot->rows = std::make_shared<ttnn::Tensor>(std::move(out));
            slot->expand = std::make_shared<ttnn::Tensor>(metalium_mul_mat_id_token_constant(ctx, stack_meta, {4, experts, k, 0}, [&] {
                std::vector<bfloat16> values(static_cast<size_t>(k_padded) * spread, bfloat16(0.0f));
                for(uint32_t j = 0; j < spread; ++j) {
                    values[static_cast<size_t>(j % k) * spread + j] = bfloat16(1.0f);
                }
                return metalium_constant_tiles(ctx, std::move(values), k_padded, spread, tt::tt_metal::DataType::BFLOAT16);
            }));
            slot->mask = std::make_shared<ttnn::Tensor>(metalium_mul_mat_id_token_constant(ctx, stack_meta, {5, experts, k, 0}, [&] {
                std::vector<bfloat16> values(static_cast<size_t>(side) * spread, bfloat16(0.0f));
                for(uint32_t j = 0; j < spread; ++j) {
                    values[static_cast<size_t>(j / k) * spread + j] = bfloat16(1.0f);
                }
                return metalium_constant_tiles(ctx, std::move(values), side, spread, tt::tt_metal::DataType::BFLOAT16);
            }));
            slot->tokens = tokens;
            slot->k = k;
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::moe_combine_rows);
            dst_meta->tensor.reset();
            dst_meta->slot_rows = std::move(slot);
            ctx->mul_mat_id_ids.end(dst, ids_reader);
            return;
        }
        if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32) {
            GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
        } else if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16) {
            GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::BFLOAT16);
        }
        ggml_metalium_store_tensor(dst_meta, ggml_width(out));
        ctx->mul_mat_id_ids.end(dst, ids_reader);
        return;
#else
        GGML_ABORT("%s", GGML_METALIUM_MUL_MAT_ID_BUILD_REFUSAL);
#endif
    }
    const ttnn::Tensor stick = metalium_mul_mat_id_stick(ctx, ids);

    // Diagonal-sum selector of a folded call, [k, k s s] with a 1 at (q, (q s + i) s + i); written on an eager pass so a capture never uploads it.
    const std::optional<std::array<int64_t, 3>> fold_key = metalium_mul_mat_id_fold_key(ctx->device, dst);
    std::optional<ttnn::Tensor> diagonal;
    if(fold_key.has_value()) {
        diagonal = metalium_trace_constant(state != nullptr ? &state->mul_mat_id_fold_selectors : nullptr,
            ctx->runtime->mul_mat_id_fold_selectors, *fold_key, [&] {
                const uint32_t columns = k * fold * fold;
                std::vector<bfloat16> values(static_cast<size_t>(k) * columns, bfloat16(0.0f));
                for(uint32_t q = 0; q < k; ++q) {
                    for(uint32_t i = 0; i < fold; ++i) {
                        values[static_cast<size_t>(q) * columns + (q * fold + i) * fold + i] = bfloat16(1.0f);
                    }
                }
                return metalium_constant_tiles(ctx, std::move(values), k, columns, tt::tt_metal::DataType::BFLOAT16);
            });
    }

    // [1, 1, 1, K] broadcast to every selected expert, or [1, k, 1, K] with one row per slot; folded, the s rows [s, K / s] of the row.
    const ttnn::Tensor activation = b_slab != nullptr ? *b_slab : ttnn::reshape(rows_of(),
        broadcast ? ttnn::Shape({1, 1, fold, stack_width}) : ttnn::Shape({1, k, fold, stack_width}));
    const bool hand_slab = fold == 1 && ctx->compiler != nullptr && ctx->compiler->producesExpertSlab(dst) &&
        !n_padded;
#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
    // moe_decode_bias: the sole ADD_ID reader adds its bias inside the sparse matmul (bias tile row picked by the expert's stick);
    // the K block leaves L1 for the bias block.
    const ggml_tensor * decode_bias_add = ctx->compiler != nullptr ? ctx->compiler->decodeBias(dst) : nullptr;
    std::optional<ttnn::Tensor> decode_bias;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig one_token_config = program_config;
    if(decode_bias_add != nullptr) {
        const char * kept = ggml_metalium_moe_decode_bias_refusal(ggml_metalium_moe_decode_bias_switch(),
                                                                  ctx->dev_ctx->admission);
        if(kept == nullptr) {
            kept = fold != 1 ? "its expert folds" : n_padded ? "its expert stack is padded" : nullptr;
        }
        if(kept == nullptr) {
            const auto fitted = ggml_metalium_sparse_matmul_grid_policy(
                static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), 1, k_tiles, out_tiles,
                static_cast<uint32_t>(experts), listed, tt::tt_metal::tile_size(rows_dtype), tt::tt_metal::tile_size(stack.dtype()),
                tt::tt_metal::tile_size(slab_dtype.value_or(rows_dtype)), compute_config.fp32_dest_acc_en,
                static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
                metalium_l1_live_reserve(ctx->device), nullptr, tt::tt_metal::tile_size(tt::tt_metal::DataType::BFLOAT16));
            if(!fitted.has_value() || fitted->grid_x != program_config.compute_with_storage_grid_size.x ||
               fitted->grid_y != program_config.compute_with_storage_grid_size.y) {
                kept = "its grid leaves no L1 for a bias block";
            } else {
                one_token_config.in0_block_w = fitted->in0_block_w;
            }
        }
        const ggml_tensor * bias_leaf = decode_bias_add->src[1];
        if(kept == nullptr && (bias_leaf->ne[0] != static_cast<int64_t>(out_width) || bias_leaf->ne[1] != experts)) {
            kept = "its bias is not the stack's [N, E] on this device";
        }
        if(kept == nullptr) {
            decode_bias = metalium_kept_weight_tiles(bias_leaf, 0, *ctx->device->get_mesh_device(), [&] {
                std::optional<ttnn::Tensor> tiles = metalium_moe_group_bias_tiles(bias_leaf, static_cast<uint32_t>(experts), out_width);
                GGML_ASSERT(tiles.has_value() && "a bias of the stack's [N, E] makes its group tiles");
                return *tiles;
            });
        }
        if(g_debug_flags.print_rejected_ops) {
            metalium_log_once(fmt::format("MUL_MAT_ID K {} N {} E {} k {} T 1 {} (moe_decode_bias){}", width, out_width, experts, k,
                kept == nullptr ? "adds its expert bias inside the sparse matmul" : "leaves its bias to the ADD_ID",
                kept == nullptr ? "" : fmt::format(": {}", kept)));
        }
        if(decode_bias.has_value()) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::add_id);
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::moe_decode_bias);
        }
    }
    const ttnn::Tensor slab = metalium_indexed_sparse_matmul(activation, stack, *sparsity, one_token_config, /* a sparse = */ !broadcast,
                                                             slab_dtype, compute_config, stick, decode_bias);
    dst_meta->decode_bias_added = decode_bias.has_value();
    ttnn::Tensor out;
    if(fold == 1) {
        out = ttnn::reshape(slab, hand_slab ? ttnn::Shape({1, k, 1, out_width}) : ttnn::Shape({1, 1, k, out_width}));
    } else {
        // A matmul reads the padded K extent of both operands, and ttnn::reshape fills the padding of a FLOAT32 result only given a
        // pad value (the FPU gives no 0 x Inf = 0 for stale words). Slot q's [s, 32 s] product is read as s x s blocks of 32;
        // the selector's row q sums the diagonal blocks of slot q.
        const ttnn::Tensor blocks = ttnn::reshape(slab, ttnn::Shape({1, 1, k * fold * fold, out_width}), std::nullopt,
                                                  ggml_metalium_pad_value{0.0f});
        out = ttnn::operations::matmul::matmul(*diagonal, blocks, false, false, std::nullopt,
            output_dtype.value_or(rows_dtype), std::nullopt, std::nullopt, fold_config);
    }
#else
    // unreachable: ggml_metalium_admits_mul_mat_id refuses every node of a build without the operand
    GGML_UNUSED(sparsity);
    GGML_UNUSED(program_config);
    GGML_UNUSED(compute_config);
    GGML_UNUSED(activation);
    GGML_UNUSED(diagonal);
    GGML_UNUSED(fold_config);
    GGML_UNUSED(stick);
    GGML_ABORT("%s", GGML_METALIUM_MUL_MAT_ID_BUILD_REFUSAL);
    ttnn::Tensor out;
#endif
    if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
    } else if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::BFLOAT16);
    }
    if(hand_slab) {
        ggml_metalium_store_expert_slab(dst_meta, std::move(out));
    } else {
        ggml_metalium_store_tensor(dst_meta, ggml_width(out));
    }
    ctx->mul_mat_id_ids.end(dst, ids_reader);
}
