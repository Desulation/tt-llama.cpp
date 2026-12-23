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
#include "tp-arena.hpp"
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

static ggml_tensor * metalium_release_resolve_view(ggml_tensor * t) {
    while(t != nullptr && is_view(t)) {
        t = t->view_src != nullptr ? t->view_src : t->src[0];
    }
    return t;
}

bool metalium_release_can_release_structural(const ggml_tensor * t) {
    return t->op != GGML_OP_NONE &&
        (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0 &&
        !is_view(t) &&
        t->view_src == nullptr;
}

static uint64_t div_up(uint64_t x, uint64_t y) {
    return y == 0 ? 0 : (x + y - 1) / y;
}

static uint64_t saturating_add(uint64_t x, uint64_t y) {
    if(x > std::numeric_limits<uint64_t>::max() - y) {
        return std::numeric_limits<uint64_t>::max();
    }
    return x + y;
}

static uint64_t saturating_mul(uint64_t x, uint64_t y) {
    if(x != 0 && y > std::numeric_limits<uint64_t>::max() / x) {
        return std::numeric_limits<uint64_t>::max();
    }
    return x * y;
}

static uint64_t metalium_reorder_tt_type_bytes(tt::tt_metal::DataType type) {
    return tt::tt_metal::tile_size(type);
}

// Tiles a tiled tensor takes on the device, rounded up to whole DRAM banks: an interleaved buffer takes the same number of
// pages in every bank (`num_dram_channels()`: the DRAM views, 12 on Wormhole over its 6 channels, 8 on Blackhole).
// The trace plan rounds to that count; the storage budget and the split reorder's byte model use metalium_storage_channels.
static uint64_t metalium_estimated_device_tiles(const ggml_tensor * tensor, uint64_t bank_count) {
    const uint64_t banks = std::max<uint64_t>(1, bank_count);
    return div_up(ggml_metalium_tile_count(tensor->ne), banks) * banks;
}

uint64_t metalium_estimated_device_bytes(const ggml_tensor * tensor, uint64_t bank_count, tt::tt_metal::DataType type) {
    if(ggml_nelements(tensor) == 0) {
        return 0;
    }
    const int64_t banks = (int64_t)std::max<uint64_t>(1, bank_count);
    // integer types are allocated row major, but TT flavored row major
    if(is_integer_type(tensor->type)) {
        return std::max(tensor->ne[0], banks) * tensor->ne[1] * tensor->ne[2] * tensor->ne[3]
            * ggml_type_size(tensor->type);
    }
    return metalium_estimated_device_tiles(tensor, bank_count) * metalium_reorder_tt_type_bytes(type);
}

uint64_t metalium_reorder_estimated_device_bytes(const ggml_tensor * tensor, tt::ARCH arch, uint64_t bank_count) {
    if(tensor == nullptr) {
        return 0;
    }
    return metalium_estimated_device_bytes(tensor, bank_count, ggml2tt_type(tensor->type, arch));
}

// The split reorder's byte model (`plan.alloc_size`): the tensor's tiles rounded to the storage budget's channel count, so a
// node's modeled size and the order the automatic policy picks do not move with the trace plan.
uint64_t metalium_reorder_bank_span_bytes(const ggml_tensor * tensor, tt::ARCH arch, uint64_t bank_count) {
    static constexpr uint64_t page_size = 2048;
    const uint64_t bytes = metalium_reorder_estimated_device_bytes(tensor, arch, metalium_storage_channels(arch));
    if(bytes == 0 || bank_count == 0) {
        return 0;
    }
    const uint64_t pages = div_up(bytes, page_size);
    return div_up(pages, bank_count) * page_size;
}

struct MetaliumReorderFirstFit {
    struct Span {
        uint64_t start = 0;
        uint64_t size = 0;
    };

    std::vector<Span> free_spans;
    std::unordered_map<ggml_tensor *, Span> live;
    uint64_t high_water = 0;
    uint64_t current = 0;

    void allocate(ggml_tensor * tensor, uint64_t size) {
        if(tensor == nullptr || size == 0 || live.find(tensor) != live.end()) {
            return;
        }
        for(size_t i = 0; i < free_spans.size(); i++) {
            Span & span = free_spans[i];
            if(span.size < size) {
                continue;
            }
            const Span alloc{span.start, size};
            span.start += size;
            span.size -= size;
            if(span.size == 0) {
                free_spans.erase(free_spans.begin() + i);
            }
            live[tensor] = alloc;
            current += size;
            return;
        }
        live[tensor] = Span{high_water, size};
        high_water += size;
        current += size;
    }

    void release(ggml_tensor * tensor) {
        const auto it = live.find(tensor);
        if(it == live.end()) {
            return;
        }
        Span span = it->second;
        current -= span.size;
        live.erase(it);

        auto pos = free_spans.begin();
        while(pos != free_spans.end() && pos->start < span.start) {
            ++pos;
        }
        pos = free_spans.insert(pos, span);
        if(pos != free_spans.begin()) {
            auto prev = pos - 1;
            if(prev->start + prev->size == pos->start) {
                prev->size += pos->size;
                pos = free_spans.erase(pos);
                pos = prev;
            }
        }
        auto next = pos + 1;
        if(next != free_spans.end() && pos->start + pos->size == next->start) {
            pos->size += next->size;
            free_spans.erase(next);
        }
    }

    uint64_t fragmentation_penalty() const {
        uint64_t total = 0;
        uint64_t largest = 0;
        for(const Span & span : free_spans) {
            total += span.size;
            largest = std::max(largest, span.size);
        }
        return total - largest;
    }

    uint64_t live_size(ggml_tensor * tensor) const {
        const auto it = live.find(tensor);
        return it == live.end() ? 0 : it->second.size;
    }

    uint64_t projected_high_water(uint64_t size) const {
        if(size == 0) {
            return high_water;
        }
        for(const Span & span : free_spans) {
            if(span.size >= size) {
                return high_water;
            }
        }
        return high_water + size;
    }
};

struct MetaliumReorderPlan {
    std::unordered_map<ggml_tensor *, int> index;
    std::vector<std::vector<int>> users;
    std::vector<int> indegree;
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> reads;
    std::unordered_map<ggml_tensor *, int32_t> remaining_uses;
    std::unordered_set<ggml_tensor *> releasable;
    std::unordered_map<ggml_tensor *, uint64_t> alloc_size;
    std::unordered_map<ggml_tensor *, int> first_reader_index;
};

bool metalium_reorder_materializes(const ggml_tensor * node, MetaliumGraphCompiler * compiler) {
    return node != nullptr &&
        node->op != GGML_OP_NONE &&
        !is_view(node) &&
        ggml_nelements(node) != 0 &&
        (compiler == nullptr || !compiler->isInert(node));
}

// A node the node loop computes and the compiler has not folded away: it reads its sources whether or not it allocates a
// result (the store write-back CPY writes in place and materializes nothing).
static bool metalium_reorder_computes(const ggml_tensor * node, MetaliumGraphCompiler * compiler) {
    return ggml_metalium_node_computes(node) && (compiler == nullptr || !compiler->isInert(node));
}

static void metalium_reorder_collect_effective_read(
        ggml_tensor * tensor,
        MetaliumGraphCompiler * compiler,
        std::vector<ggml_tensor *> & out) {
    if(tensor == nullptr) {
        return;
    }
    if(is_view(tensor)) {
        metalium_reorder_collect_effective_read(
            tensor->view_src != nullptr ? tensor->view_src : tensor->src[0],
            compiler,
            out);
        return;
    }
    // a result a fusion root stores is read from that root
    if(const ggml_tensor * root = compiler != nullptr ? compiler->rootWriter(tensor) : nullptr) {
        out.push_back(const_cast<ggml_tensor *>(root));
        return;
    }
    if(compiler != nullptr && compiler->isInert(tensor)) {
        // (ggml_cast's CPY lists itself as its src[1])
        for(int i = 0; i < GGML_MAX_SRC; i++) {
            if(tensor->src[i] != tensor) {
                metalium_reorder_collect_effective_read(tensor->src[i], compiler, out);
            }
        }
        return;
    }
    out.push_back(tensor);
}

static void metalium_reorder_add_edge(MetaliumReorderPlan & plan, int from, int to, std::unordered_set<uint64_t> & edges) {
    if(from == to || from < 0 || to < 0) {
        return;
    }
    const uint64_t key = ((uint64_t)(uint32_t)from << 32) | (uint32_t)to;
    if(!edges.insert(key).second) {
        return;
    }
    plan.users[from].push_back(to);
    plan.indegree[to]++;
}

static void metalium_reorder_apply_node(
        ggml_tensor * node,
        const MetaliumReorderPlan & plan,
        MetaliumReorderFirstFit & alloc,
        std::unordered_map<ggml_tensor *, int32_t> & remaining_uses) {
    const auto alloc_it = plan.alloc_size.find(node);
    if(alloc_it != plan.alloc_size.end()) {
        alloc.allocate(node, alloc_it->second);
    }

    const auto reads_it = plan.reads.find(node);
    if(reads_it == plan.reads.end()) {
        return;
    }
    for(ggml_tensor * producer : reads_it->second) {
        const auto remaining_it = remaining_uses.find(producer);
        if(remaining_it == remaining_uses.end()) {
            continue;
        }
        remaining_it->second--;
        if(remaining_it->second == 0 && plan.releasable.find(producer) != plan.releasable.end()) {
            alloc.release(producer);
        }
    }
}

static int metalium_reorder_choose_node(
        const std::vector<ggml_tensor *> & nodes,
        const std::vector<int> & ready,
        const std::vector<int> & indegree,
        const MetaliumReorderPlan & plan,
        const MetaliumReorderFirstFit & alloc,
        const std::unordered_map<ggml_tensor *, int32_t> & remaining_uses) {
    int best = -1;
    uint64_t best_pressure = std::numeric_limits<uint64_t>::max();
    uint64_t best_lifetime = std::numeric_limits<uint64_t>::max();
    uint64_t best_peak = std::numeric_limits<uint64_t>::max();
    uint64_t best_current = std::numeric_limits<uint64_t>::max();
    uint64_t best_alloc_size = std::numeric_limits<uint64_t>::max();
    uint64_t best_freed = 0;

    for(int i : ready) {
        ggml_tensor * node = nodes[i];
        uint64_t alloc_size = 0;
        if(const auto alloc_it = plan.alloc_size.find(node); alloc_it != plan.alloc_size.end()) {
            alloc_size = alloc_it->second;
        }

        uint64_t freed = 0;
        if(const auto reads_it = plan.reads.find(node); reads_it != plan.reads.end()) {
            for(ggml_tensor * producer : reads_it->second) {
                const auto remaining_it = remaining_uses.find(producer);
                if(remaining_it != remaining_uses.end() &&
                    remaining_it->second == 1 &&
                    plan.releasable.find(producer) != plan.releasable.end()) {
                    freed += alloc.live_size(producer);
                }
            }
        }

        const uint64_t peak = alloc.projected_high_water(alloc_size);
        const uint64_t current = alloc.current + alloc_size - std::min(freed, alloc.current + alloc_size);
        uint64_t lifetime = 0;
        if(alloc_size > 0 && plan.releasable.find(node) != plan.releasable.end()) {
            bool unlocks_consumer = false;
            for(int user : plan.users[i]) {
                if(indegree[user] == 1) {
                    unlocks_consumer = true;
                    break;
                }
            }
            const auto reader_it = plan.first_reader_index.find(node);
            if(!unlocks_consumer && reader_it != plan.first_reader_index.end()) {
                const int distance = std::max(0, reader_it->second - i);
                lifetime = saturating_mul(alloc_size, (uint64_t)distance);
            }
        }
        const uint64_t pressure = saturating_add(peak, lifetime);

        if(best == -1 ||
            pressure < best_pressure ||
            (pressure == best_pressure && lifetime < best_lifetime) ||
            (pressure == best_pressure && lifetime == best_lifetime && peak < best_peak) ||
            (pressure == best_pressure && lifetime == best_lifetime && peak == best_peak && current < best_current) ||
            (pressure == best_pressure && lifetime == best_lifetime && peak == best_peak && current == best_current && freed > best_freed) ||
            (pressure == best_pressure && lifetime == best_lifetime && peak == best_peak && current == best_current && freed == best_freed && alloc_size < best_alloc_size)) {
            best = i;
            best_pressure = pressure;
            best_lifetime = lifetime;
            best_peak = peak;
            best_current = current;
            best_alloc_size = alloc_size;
            best_freed = freed;
        }
    }

    return best;
}

static uint64_t metalium_reorder_modeled_peak(const std::vector<ggml_tensor *> & order, const MetaliumReorderPlan & plan) {
    MetaliumReorderFirstFit alloc;
    std::unordered_map<ggml_tensor *, int32_t> remaining_uses = plan.remaining_uses;
    for(ggml_tensor * node : order) {
        metalium_reorder_apply_node(node, plan, alloc, remaining_uses);
    }
    return alloc.high_water;
}

static bool metalium_reorder_split(ggml_backend_metalium_context * ctx, ggml_cgraph * cgraph) {
    if(cgraph->n_nodes < 3 || ctx->device == nullptr || g_debug_flags.no_reorder) {
        return false;
    }

    MetaliumGraphCompiler * compiler = ctx->compiler.get();
    const uint64_t graph_key_before_reorder = metalium_graph_key(cgraph);
    const tt::ARCH arch = ctx->device->arch();
    const uint64_t bank_count = std::max<uint64_t>(1, ctx->device->num_dram_channels());
    std::vector<ggml_tensor *> nodes(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);

    MetaliumReorderPlan plan;
    plan.users.resize(nodes.size());
    plan.indegree.assign(nodes.size(), 0);
    for(int i = 0; i < (int)nodes.size(); i++) {
        plan.index[nodes[i]] = i;
    }

    std::unordered_map<ggml_tensor *, int32_t> local_direct_uses;
    std::unordered_set<uint64_t> edges;
    for(int i = 0; i < (int)nodes.size(); i++) {
        ggml_tensor * node = nodes[i];
        for(int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * src = node->src[j];
            if(src == nullptr) {
                continue;
            }
            local_direct_uses[src]++;

            const auto direct = plan.index.find(src);
            if(direct != plan.index.end()) {
                metalium_reorder_add_edge(plan, direct->second, i, edges);
            }
            ggml_tensor * resolved = metalium_release_resolve_view(src);
            const auto resolved_it = plan.index.find(resolved);
            if(resolved_it != plan.index.end()) {
                metalium_reorder_add_edge(plan, resolved_it->second, i, edges);
            }
        }
    }

    metalium_add_kv_resource_hazards(
        nodes,
        [&](int from, int to) {
            metalium_reorder_add_edge(plan, from, to, edges);
        });

    auto global_use_count = [&](const ggml_tensor * t) { return metalium_graph_use_count(cgraph, t); };

    for(ggml_tensor * node : nodes) {
        if(metalium_reorder_materializes(node, compiler)) {
            plan.alloc_size[node] = metalium_reorder_bank_span_bytes(node, arch, bank_count);
        }

        if(!metalium_reorder_computes(node, compiler)) {
            continue;
        }
        for(int j = 0; j < GGML_MAX_SRC; j++) {
            std::vector<ggml_tensor *> reads;
            metalium_reorder_collect_effective_read(node->src[j], compiler, reads);
            for(ggml_tensor * producer : reads) {
                plan.reads[node].push_back(producer);
                plan.remaining_uses[producer]++;
                auto it = plan.first_reader_index.find(producer);
                if(it == plan.first_reader_index.end() || plan.index[node] < it->second) {
                    plan.first_reader_index[producer] = plan.index[node];
                }
            }
        }
    }

    for(const auto & item : plan.remaining_uses) {
        ggml_tensor * producer = item.first;
        const auto local_it = local_direct_uses.find(producer);
        const int32_t local_uses = local_it == local_direct_uses.end() ? 0 : local_it->second;
        if(metalium_release_can_release_structural(producer) && global_use_count(producer) == local_uses) {
            plan.releasable.insert(producer);
        }
    }

    const uint64_t pre_peak = g_debug_flags.print_reorder_mem ? metalium_reorder_modeled_peak(nodes, plan) : 0;

    MetaliumReorderFirstFit alloc;
    std::unordered_map<ggml_tensor *, int32_t> remaining_uses = plan.remaining_uses;
    std::vector<int> indegree = plan.indegree;
    std::vector<int> ready;
    ready.reserve(nodes.size());
    for(int i = 0; i < (int)nodes.size(); i++) {
        if(indegree[i] == 0) {
            ready.push_back(i);
        }
    }
    std::vector<ggml_tensor *> ordered;
    ordered.reserve(nodes.size());

    for(int step = 0; step < (int)nodes.size(); step++) {
        const int choice = metalium_reorder_choose_node(nodes, ready, indegree, plan, alloc, remaining_uses);
        if(choice < 0) {
            return false;
        }

        ready.erase(std::find(ready.begin(), ready.end(), choice));
        ordered.push_back(nodes[choice]);
        metalium_reorder_apply_node(nodes[choice], plan, alloc, remaining_uses);
        for(int user : plan.users[choice]) {
            indegree[user]--;
            if(indegree[user] == 0) {
                ready.push_back(user);
            }
        }
    }

    bool changed = false;
    int moved = 0;
    for(int i = 0; i < (int)ordered.size(); i++) {
        if(cgraph->nodes[i] != ordered[i]) {
            changed = true;
            moved++;
        }
        cgraph->nodes[i] = ordered[i];
    }
    if(changed && compiler != nullptr) {
        compiler->rebuildAfterNodeReorder(cgraph, graph_key_before_reorder);
    }
    if(g_debug_flags.print_reorder_mem) {
        const uint64_t post_peak = alloc.high_water;
        const double mb = 1024.0 * 1024.0;
        GGML_LOG_INFO(
            "[metalium-reorder] nodes=%d moved=%d modeled_peak=%.2fMB -> %.2fMB bank_span=%.2fMB -> %.2fMB\n",
            cgraph->n_nodes,
            moved,
            (pre_peak * bank_count) / mb,
            (post_peak * bank_count) / mb,
            pre_peak / mb,
            post_peak / mb);
    }
    return changed;
}

// GGML_METALIUM_TP: the runtime's shadow buffer holding at least `bytes` (placement-plan.hpp). A larger one replaces it:
// the splits of the step being planned are placed again at their offsets, every other cached split is dropped without
// reading its graph (tp-arena.hpp); the traces that read the former buffer go with it.
static void metalium_tp_arena_hold(MetaliumBackendRuntime & runtime, ggml_backend_buffer_type_t buft, size_t bytes) {
    if(runtime.tp_arena != nullptr && bytes <= runtime.tp_arena_bytes) return;
    std::vector<metalium_tp_split *> step;
    for(const metalium_trace_compute_batch::split & s : runtime.compute_batch.splits) step.push_back(s.tp.get());
    const size_t cached = runtime.tp_splits.size();
    const size_t again = ggml_metalium_tp_arena_grow(runtime.tp_splits, step,
        [&runtime] {
            tt::tt_metal::distributed::Finish(runtime.mesh->mesh_command_queue());   // a pass may still read the extras
        },
        [&runtime, buft, bytes] {
            runtime.tp_arena.reset();
            runtime.tp_arena.reset(ggml_backend_buft_alloc_buffer(buft, bytes));
            if(runtime.tp_arena == nullptr) {
                GGML_ABORT("metalium: no room for the %zu B of the tensor-parallel shadows' buffer", bytes);
            }
            ggml_backend_buffer_set_usage(runtime.tp_arena.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            runtime.tp_arena_bytes = bytes;
            return runtime.tp_arena.get();
        });
    size_t held = 0;
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        held = metalium_buffer_bytes_held_locked(runtime.mesh);
    }
    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium TP: the shadows' buffer holds {:.1f} MiB a chip ({} splits placed again, {} cached "
        "plans of other graphs dropped); buffers hold {:.1f} MiB a chip",
        bytes / 1048576.0, again, cached - runtime.tp_splits.size(), held / 1048576.0);
}

// GGML_METALIUM_TP: a KV root or recurrent store each chip holds as `local` (its twin's ne) charges its buffer that slice,
// not the whole root; null charges it whole again. More than the device leaves the buffers refuses here.
static void metalium_tp_charge_root(const ggml_tensor * root, const ggml_tensor * local) {
    auto * bufctx = static_cast<ggml_backend_metalium_buffer_context *>(root->buffer->context);
    const std::array<int64_t, GGML_MAX_DIMS> whole = {root->ne[0], root->ne[1], root->ne[2], root->ne[3]};
    const bool dense = metalium_dense_beside_expert_stacks(root);
    const int64_t credit = local == nullptr ? 0 : static_cast<int64_t>(metalium_alloc_bytes(root, whole, dense)) -
        static_cast<int64_t>(metalium_alloc_bytes(root, {local->ne[0], local->ne[1], local->ne[2], local->ne[3]}, dense));
    int64_t & held_credit = bufctx->tp_root_credit[root];
    const int64_t more = held_credit - credit;
    if(more == 0) return;
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    const size_t capacity = metalium_buffer_capacity_bytes(*bufctx->device);
    const size_t held = metalium_buffer_bytes_held_locked(bufctx->device.get());
    if(more > 0 && held + static_cast<size_t>(more) > capacity) {
        GGML_ABORT("metalium: GGML_METALIUM_TP lays '%s' whole again at %lld B a chip more; the device's buffers hold %zu of the "
            "%zu B it leaves them", root->name, (long long) more, held, capacity);
    }
    bufctx->ggml_buffer_size_bytes = static_cast<size_t>(static_cast<int64_t>(bufctx->ggml_buffer_size_bytes) + more);
    held_credit = credit;
}

void ggml_backend_metalium_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    const metalium_host_call_timer timed(metalium_host_times::optimize);
    metalium_queue_touch();
    // nodes are reordered in place before allocation, nothing runs out of order
    GGML_UNUSED(params);
    // GGML_METALIUM_TRACE_STATS: a call of more than 5 ms logs its stages (diagnosis of the graph rebuild at llama's n_kv steps)
    struct stage_times {
        using clock = std::chrono::steady_clock;
        const ggml_cgraph * graph;
        clock::time_point last = g_debug_flags.print_trace_stats ? clock::now() : clock::time_point{}, start = last;
        std::string stages;
        void mark(const char * stage) {
            if(!g_debug_flags.print_trace_stats) return;
            const clock::time_point now = clock::now();
            stages += fmt::format(" {}={:.0f}", stage, std::chrono::duration<double, std::micro>(now - last).count());
            last = now;
        }
        ~stage_times() {
            if(!g_debug_flags.print_trace_stats) return;
            mark("last_readers");
            const double us = std::chrono::duration<double, std::micro>(last - start).count();
            if(us > 5000) metalium_log(GGML_LOG_LEVEL_DEBUG, "[host optimize ] nodes={} us={:.0f} |{}", graph->n_nodes, us, stages);
        }
    } stage{ cgraph };

    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    // every split the scheduler plans, reserve or compute, is a member of the step the trace plan judges and the release
    // schedule runs over: the readers of every member are collected, since any member can turn it on
    metalium_trace_compute_batch & batch = ctx->runtime->compute_batch;
    const bool split_release = metalium_release_activations_enabled(cgraph, ctx->device->l1_size_per_core());
    const bool new_step = batch.record(cgraph, split_release);

    MetaliumReleaseScheduler & release_sched = ctx->runtime->release_sched;

    if(new_step || release_sched.finalized ||
        release_sched.graph_keys != cgraph->visited_hash_set.keys ||
        release_sched.graph_used != cgraph->visited_hash_set.used) {
        release_sched.reset();
        release_sched.graph_keys = cgraph->visited_hash_set.keys;
        release_sched.graph_used = cgraph->visited_hash_set.used;
    }

    stage.mark("record");
    if(ctx->compiler != nullptr) {
        ctx->compiler->analyzeGraph(cgraph, /*refresh_stale=*/ true);
    }
    stage.mark("analyze");
    if(ctx->compiler != nullptr && g_debug_flags.print_trace_stats) {
        stage.stages += fmt::format(" (build_plan={:.0f})", ctx->compiler->lastBuildPlanUs());
    }

    // The step's inputs whose whole uploads wait on the host: those only an unselected select branch reads (llama's
    // mixed-batch rows; never read on the device, so never uploaded), and below the row-bucket shadows' inputs. Kept by tensor
    // from this plan, as the graph's tensors are allocated after it.
    const auto persistent_leaf = [](const ggml_tensor * t) {
        return t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    };
    if(new_step) {
        g_metalium_held_inputs.clear();
    }
    for(ggml_tensor * leaf : ggml_metalium_unselected_inputs(cgraph, persistent_leaf)) {
        g_metalium_held_inputs.insert(leaf);
    }

    // GGML_METALIUM_ROW_BUCKET: on one chip, a graph of R tokens runs as its shadow at B rows (row-bucket-plan.hpp), shared by
    // every graph of its structure and B; its inputs' whole uploads wait on the host for the compute to pad into the twins.
    // Planned in llama's node order, before the split reorder: that order follows the modeled sizes, so it differs per R.
    static const ggml_metalium_arch_switch row_bucket_setting = ggml_metalium_env_switch("GGML_METALIUM_ROW_BUCKET");
    if(ggml_metalium_row_bucket_refusal(row_bucket_setting, ctx->dev_ctx->admission) == nullptr && ctx->compiler != nullptr && ctx->device->get_mesh_device()->shape().mesh_size() == 1) {
        const ggml_metalium_tp_readers uses = [&](const ggml_tensor * t) { return ctx->compiler->uses(t); };
        // GGML_METALIUM_KV_BUCKET: unset follows the kv_bucket verdict; the steps are developer switches
        static const ggml_metalium_arch_switch kv_bucket_setting = ggml_metalium_env_switch("GGML_METALIUM_KV_BUCKET");
        static const ggml_metalium_kv_steps kv_steps = {
            ggml_metalium_env_int("GGML_METALIUM_KV_BUCKET_FINE", 512, 256, 1 << 20),
            ggml_metalium_env_int("GGML_METALIUM_KV_BUCKET_FINE_LIMIT", 4096, 0, 1 << 24),
            ggml_metalium_env_int("GGML_METALIUM_KV_BUCKET_COARSE", 1024, 256, 1 << 20),
            ggml_metalium_env_flag("GGML_METALIUM_KV_BUCKET_DECODE", true),   // on unless set to 0
        };
        const bool kv_bucket = ggml_metalium_kv_bucket_refusal(kv_bucket_setting, ctx->dev_ctx->admission) == nullptr;
        const ggml_metalium_row_bucket_plan plan = ggml_metalium_row_bucket_plan_graph(cgraph, persistent_leaf, uses,
                                                                                       kv_bucket ? &kv_steps : nullptr);
        std::unordered_map<uint64_t, std::shared_ptr<metalium_tp_split>> & splits = ctx->runtime->tp_splits;
        // a row-bucket key never meets a TP key: TP plans only on a mesh
        const uint64_t key = plan.key ^ 0x726f772d6275636bull;
        auto found = plan.refusal == nullptr ? splits.find(key) : splits.end();
        // a graph already at its bucket takes the shadow of its key when one exists (the warm-up sweep's): nothing padded
        const bool shadowed = plan.rows != plan.bucket || plan.kv_bucketed() || found != splits.end();
        // a new shadow of `plan` at `key` in the runtime's cache, placed in the shadow arena
        const auto kv_cells_read = [](const ggml_metalium_row_bucket_plan & plan) {
            std::string read;
            for(const ggml_metalium_row_bucket_plan::kv_group & g : plan.kv_groups) {
                if(g.bucket > g.cells) {
                    read += fmt::format(", {} K/V cells read as {}", g.cells, g.bucket);
                }
            }
            return read;
        };
        const auto make_shadow = [&](const ggml_metalium_row_bucket_plan & plan, uint64_t key) {
            while(splits.size() >= METALIUM_TP_SPLITS_MAX) {
                const auto victim = std::min_element(splits.begin(), splits.end(), [](const auto & a, const auto & b) {
                    return ggml_metalium_tp_evicts_before(a.second->use, b.second->use);
                });
                if(victim->second->use.computed > 0 && ctx->runtime->tp_arena != nullptr) {
                    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
                    metalium_trace_release_buffer(static_cast<const ggml_backend_metalium_buffer_context *>(ctx->runtime->tp_arena->context));
                }
                splits.erase(victim);
            }
            ggml_metalium_row_bucket_shadow made = ggml_metalium_row_bucket_shadow_graph(cgraph, plan, uses);
            if(const ggml_tensor * v = made.refused_view; v != nullptr) {
                const ggml_tensor * of = v->view_src != nullptr ? v->view_src : v->src[0];
                const auto axis = plan.axis.find(v->src[0]);
                metalium_log_once(fmt::format("Metalium row bucket: a graph runs at its own rows: at {} rows its twin of view '{}' [{}, {}, {}, {}] "
                    "(nb {} {} {}, offset {} B) of '{}' ({} B, axis {}) would end past its storage", plan.bucket, v->name, v->ne[0], v->ne[1],
                    v->ne[2], v->ne[3], v->nb[1], v->nb[2], v->nb[3], v->view_offs, of != nullptr ? of->name : "?",
                    of != nullptr ? ggml_nbytes(of) : 0, axis != plan.axis.end() ? axis->second : -1));
                return splits.end();
            }
            std::shared_ptr<metalium_tp_split> split = std::make_shared<metalium_tp_split>();
            split->shadow = std::move(made.shadow);
            split->bucket_inputs = std::move(made.inputs);
            split->bucket_nodes = std::move(made.nodes);
            split->bucket_props = plan.props;
            for(int i = 0; i < cgraph->n_nodes && cgraph->use_counts != nullptr; i++) {
                if(static_cast<size_t>(i) < split->bucket_nodes.size() && split->bucket_nodes[i] != nullptr) {
                    split->bucket_uses[split->bucket_nodes[i]] = metalium_graph_use_count(cgraph, cgraph->nodes[i]);
                }
            }
            split->use.planned = ++ctx->runtime->tp_serial;
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
            split->layout = ggml_metalium_tp_shadow_layout_of(split->shadow, ggml_backend_buft_get_alignment(buft),
                [buft](const ggml_tensor * t) { return ggml_backend_buft_get_alloc_size(buft, t); });
            // held at once for every first-turn and later bucket (ggml_metalium_row_bucket_arena_bytes)
            metalium_tp_arena_hold(*ctx->runtime, buft, ggml_metalium_row_bucket_arena_bytes(split->layout.bytes, plan));
            split->place(ctx->runtime->tp_arena.get());
            // casts (ggml_cast's CPY onto itself) the shadow twins: census of the row-bucket cast twin
            const int64_t casts = std::count_if(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, [](const ggml_tensor * n) {
                return n->op == GGML_OP_CPY && n->src[1] == n && ggml_metalium_row_bucket_computes(n);
            });
            std::string line = fmt::format("Metalium row bucket: {} rows run at {}{} (a new shadow of {} nodes, {} inputs, {} casts, {:.1f} MiB laid out)",
                plan.rows, plan.bucket, kv_cells_read(plan),
                cgraph->n_nodes, plan.inputs.size(), casts, split->layout.bytes / 1048576.0);
            // against the previous new shadow of this B: where the structures part
            static std::unordered_map<int64_t, std::vector<uint64_t>> last_props;
            std::vector<uint64_t> & last = last_props[plan.bucket];
            if(last.size() == plan.props.size()) {
                const size_t at = std::mismatch(last.begin(), last.end(), plan.props.begin()).first - last.begin();
                if(at < plan.props.size()) {
                    const int32_t of = plan.prop_of[at];
                    const ggml_tensor * t = of >= 0 ? cgraph->nodes[of] : plan.inputs[static_cast<size_t>(-of - 1)];
                    line += fmt::format("; it parts from the previous one at '{}' ({}): {:#x} -> {:#x}", t->name, ggml_op_name(t->op), last[at], plan.props[at]);
                }
            } else if(!last.empty()) {
                line += fmt::format("; {} structure words against the previous one's {}", plan.props.size(), last.size());
            }
            last = plan.props;
            if(ggml_metalium_diagnostics_to_stderr(g_debug_flags.print_rejected_ops)) {
                METALIUM_DIAG("%s\n", line.c_str());
            } else {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", line);
            }
            return splits.emplace(key, std::move(split)).first;
        };
        if(plan.refusal != nullptr) {
            std::string at;
            if(const ggml_tensor * node = plan.refused_at; node != nullptr) {
                at = fmt::format(" ('{}', {} [{}, {}, {}, {}]", node->name, ggml_op_name(node->op), node->ne[0], node->ne[1], node->ne[2], node->ne[3]);
                for(const ggml_tensor * src : node->src) {
                    if(src != nullptr) {
                        const auto axis = plan.axis.find(src);
                        at += fmt::format("; '{}' {} [{}, {}, {}, {}] axis {}", src->name, ggml_op_name(src->op), src->ne[0], src->ne[1],
                            src->ne[2], src->ne[3], axis != plan.axis.end() ? axis->second : -1);
                    }
                }
                at += ")";
            }
            metalium_log_once(fmt::format("Metalium row bucket: a graph runs at its own rows: {}{}", plan.refusal, at));
        } else if(shadowed && found != splits.end() && found->second->bucket_props != plan.props) {
            metalium_log_once("Metalium row bucket: a graph's structure hash meets another's: it runs at its own rows");
        } else if(shadowed) {
            if(found == splits.end()) {
                found = make_shadow(plan, key);
            }
            if(found != splits.end()) {
                metalium_trace_compute_batch::split & member = batch.splits.back();
                member.tp = found->second;
                member.bucket = ggml_metalium_row_bucket_bind(cgraph, plan, found->second->bucket_inputs, found->second->bucket_nodes);
                g_metalium_held_inputs.insert(plan.inputs.begin(), plan.inputs.end());
            }
        }
        // GGML_METALIUM_ROW_BUCKET_WARMUP: unset follows the row_bucket_warmup verdict. A runtime's first graph of at most 32
        // tokens (llama's load-time warm-up) also gets a shadow at every first-turn bucket up to _ROWS rows (512, llama's
        // default ubatch), each at the K/V cells a prompt in that bucket reads; graph_compute runs it at each before its own pass.
        static const ggml_metalium_arch_switch warmup_setting = ggml_metalium_env_switch("GGML_METALIUM_ROW_BUCKET_WARMUP");
        static const int64_t warmup_rows = ggml_metalium_env_int("GGML_METALIUM_ROW_BUCKET_WARMUP_ROWS", 512, 32, 1 << 16);
        metalium_trace_compute_batch::split & member = batch.splits.back();
        member.sweep.clear();
        // GGML_METALIUM_ROW_BUCKET_WARMUP_DECODE_CELLS (4096, 0 none): then its last row alone (a decode's shape) at every 256 K/V
        // cells up to that many and the caches' cells, so a decode at a new K/V length finds its programs built
        static const int64_t warmup_decode_cells = ggml_metalium_env_int("GGML_METALIUM_ROW_BUCKET_WARMUP_DECODE_CELLS", 4096, 0, 1 << 24);
        if(!ctx->runtime->bucket_warmup_done && plan.rows >= 2 && plan.rows <= 32 &&
           ggml_metalium_row_bucket_warmup_refusal(warmup_setting, ctx->dev_ctx->admission) == nullptr) {
            std::vector<ggml_metalium_row_bucket_at> targets = ggml_metalium_row_bucket_first_turn(warmup_rows, kv_bucket ? &kv_steps : nullptr);
            int64_t kv_limit = -1;   // the caches' cells, from the first sweep plan
            for(size_t t = 0; t < targets.size(); ++t) {
                const ggml_metalium_row_bucket_at at = targets[t];
                const ggml_metalium_row_bucket_plan swept = ggml_metalium_row_bucket_plan_graph(cgraph, persistent_leaf, uses,
                                                                                                kv_bucket ? &kv_steps : nullptr, &at);
                if(swept.refusal != nullptr) {
                    metalium_log_once(fmt::format("Metalium row bucket warm-up: the warm-up graph does not run at {} rows: {}", at.bucket, swept.refusal));
                    break;
                }
                if(kv_limit < 0) {
                    kv_limit = 0;
                    for(const ggml_metalium_row_bucket_plan::kv_group & g : swept.kv_groups) {
                        kv_limit = std::max(kv_limit, g.limit);
                    }
                    if(kv_bucket && warmup_decode_cells > 0 && kv_limit > 0) {
                        for(const ggml_metalium_row_bucket_at & step : ggml_metalium_row_bucket_decode_steps(std::min(warmup_decode_cells, kv_limit))) {
                            targets.push_back(step);
                        }
                    }
                }
                const uint64_t swept_key = swept.key ^ 0x726f772d6275636bull;
                auto it = splits.find(swept_key);
                if(it != splits.end() && it->second->bucket_props != swept.props) {
                    continue;
                }
                if(it == splits.end()) {
                    it = make_shadow(swept, swept_key);
                }
                if(it == splits.end()) {
                    break;
                }
                member.sweep.emplace_back(it->second, ggml_metalium_row_bucket_bind(cgraph, swept, it->second->bucket_inputs, it->second->bucket_nodes));
                g_metalium_held_inputs.insert(swept.inputs.begin(), swept.inputs.end());
            }
        }
    }

    stage.mark("row_bucket");
    // the split reorder stays with the splits that need the schedule themselves; the others keep the graph's order
    if(split_release) {
        metalium_reorder_split(ctx, cgraph);
    }
    stage.mark("reorder");
    // GGML_METALIUM_TP: the split's plan and shadow, once per graph key, over the readers the compiler counted
    if(g_tp_switch && ctx->compiler != nullptr && ctx->device->get_mesh_device()->shape().mesh_size() > 1) {
        using partial_sum_t = ggml_metalium_partial_sum;
        static const partial_sum_t partial_sum = ggml_metalium_env_enum("GGML_METALIUM_TP_PARTIAL_SUM", partial_sum_t::bf16,
            {{"BF16", partial_sum_t::bf16}, {"FP32_EXACT", partial_sum_t::fp32_exact}, {"FP32_FPU", partial_sum_t::fp32_fpu}});
        // GGML_METALIUM_TP_LATE_REDUCE: unset follows the tp_late_reduce verdict; on carries a partial sum through the ops
        // linear in it (ggml_metalium_tp_partial_rule) and reduces where a reader is not, off reduces after the matmul
        // that makes it.
        static const ggml_metalium_arch_switch late_setting = ggml_metalium_env_switch("GGML_METALIUM_TP_LATE_REDUCE");
        const char * late_refusal = nullptr;
        const bool late_reduce = ggml_metalium_tp_late_reduce_admits(late_setting, ctx->dev_ctx->admission, &late_refusal);
        // GGML_METALIUM_TP_SPLIT_GATES: unset follows the tp_split_gates verdict
        static const ggml_metalium_arch_switch gates_setting = ggml_metalium_env_switch("GGML_METALIUM_TP_SPLIT_GATES");
        const char * gates_refusal = nullptr;
        const bool split_gates = ggml_metalium_tp_split_gates_admits(gates_setting, ctx->dev_ctx->admission, &gates_refusal);
        const ttnn::MeshShape & shape = ctx->device->get_mesh_device()->shape();
        std::unordered_map<uint64_t, std::shared_ptr<metalium_tp_split>> & splits = ctx->runtime->tp_splits;
        // a split root's placement: its storage's record, else (no device state: llama's no_alloc pass) the plan of an
        // earlier split of this step that places it
        const auto root_of = [](const ggml_metalium_tp_plan & plan, const ggml_tensor * leaf) -> std::optional<ggml_metalium_tp_root> {
            const bool store = std::find(plan.store_roots.begin(), plan.store_roots.end(), leaf) != plan.store_roots.end();
            if(!store && std::find(plan.kv_roots.begin(), plan.kv_roots.end(), leaf) == plan.kv_roots.end()) {
                return std::nullopt;
            }
            const auto pieces = plan.pieces.find(leaf);
            return ggml_metalium_tp_root{plan.placement.at(leaf), pieces != plan.pieces.end() ? pieces->second : std::vector<int64_t>{}, store};
        };
        std::optional<std::unordered_map<const ggml_tensor *, ggml_metalium_tp_root>> step_roots;
        const ggml_metalium_tp_held held = [&](const ggml_tensor * leaf) -> std::optional<ggml_metalium_tp_root> {
            if(metalium_resident_leaf(leaf)) {
                return static_cast<const ggml_tensor_extra_metalium *>(leaf->extra)->tp_root;
            }
            if(!step_roots) {
                step_roots.emplace();
                for(size_t i = 0; i + 1 < batch.splits.size(); i++) {
                    const ggml_metalium_tp_plan * plan = batch.splits[i].tp != nullptr ? &batch.splits[i].tp->plan : nullptr;
                    for(const ggml_tensor * root : plan != nullptr ? plan->kv_roots : std::vector<const ggml_tensor *>{}) {
                        step_roots->try_emplace(root, *root_of(*plan, root));
                    }
                    for(const ggml_tensor * root : plan != nullptr ? plan->store_roots : std::vector<const ggml_tensor *>{}) {
                        step_roots->try_emplace(root, *root_of(*plan, root));
                    }
                }
            }
            const auto it = step_roots->find(leaf);
            return it != step_roots->end() ? std::optional<ggml_metalium_tp_root>(it->second) : std::nullopt;
        };
        // the graph's key and the records of the roots it reads: a record made after a plan plans the graph again
        const auto key_of = [&] {
            uint64_t key = metalium_graph_key(cgraph);
            for(int i = 0; i < cgraph->n_nodes; i++) {
                for(const ggml_tensor * src : cgraph->nodes[i]->src) {
                    const ggml_tensor * leaf = src == nullptr || src->view_src == nullptr ? src : src->view_src;
                    const std::optional<ggml_metalium_tp_root> root = leaf != nullptr && leaf->op == GGML_OP_NONE ? held(leaf) : std::nullopt;
                    if(root) {
                        uint64_t h = reinterpret_cast<uintptr_t>(leaf) * 0x9e3779b97f4a7c15ull ^ root->store;
                        for(const ggml_metalium_axis_split & s : root->state) {
                            h = (h ^ (static_cast<uint64_t>(s.kind) << 40 | static_cast<uint64_t>(s.replicas) << 8 | static_cast<uint8_t>(s.dim))) * 1099511628211ull;
                        }
                        for(int64_t piece : root->pieces) {
                            h = (h ^ static_cast<uint64_t>(piece)) * 1099511628211ull;
                        }
                        key ^= h;
                    }
                }
            }
            return key;
        };
        const uint64_t key = key_of();
        auto found = splits.find(key);
        if(found == splits.end()) {
            // a dropped split that ran may be in a captured trace: those reading the shadow buffer go
            while(splits.size() >= METALIUM_TP_SPLITS_MAX) {
                const auto victim = std::min_element(splits.begin(), splits.end(), [](const auto & a, const auto & b) {
                    return ggml_metalium_tp_evicts_before(a.second->use, b.second->use);
                });
                if(victim->second->use.computed > 0 && ctx->runtime->tp_arena != nullptr) {
                    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
                    metalium_trace_release_buffer(static_cast<const ggml_backend_metalium_buffer_context *>(ctx->runtime->tp_arena->context));
                }
                splits.erase(victim);
            }
            const ggml_metalium_tp_readers uses = [&](const ggml_tensor * t) { return ctx->compiler->uses(t); };
            // as set_tensor places each weight, its layer's heads the graph's: the same plan whatever buffer the weights sit on; a
            // weight whose store holds another split does not bind (metalium_tp_bind_weight)
            const ggml_metalium_tp_policy policy = metalium_tp_policy(ctx->device->get_mesh_device().get());
            const ggml_metalium_tp_uploads uploads = [&shape, &policy, ctx](const ggml_tensor * t, const ggml_metalium_tp_heads * heads) {
                ggml_metalium_tp_upload upload = ggml_metalium_tp_upload_placement(t->name, t->ne, {shape[0], shape[1]}, policy, heads);
                // a GGUF store's programs write BFLOAT16 (metalium_mul_mat_id_gguf) and add no bias: no partial is carried
                // past a MUL_MAT_ID over it
                upload.bf16_products = metalium_gguf_store(t, *ctx->device, upload);
                return upload;
            };
            // moe_decode_bias: a row-split one-token MUL_MAT_ID's bias goes on one chip, its sum reduced after the bias
            const bool decode_bias = ggml_metalium_moe_decode_bias_refusal(ggml_metalium_moe_decode_bias_switch(),
                                                                          ctx->dev_ctx->admission) == nullptr;
            std::shared_ptr<metalium_tp_split> split = std::make_shared<metalium_tp_split>();
            split->plan = ggml_metalium_tp_plan_graph(cgraph, {shape[0], shape[1]}, uses, uploads, partial_sum, held,
                                                      /*late_reduce=*/late_reduce, /*decode_bias=*/decode_bias,
                                                      /*split_gates=*/split_gates);
            split->split_gates = split->plan.split_gate_ops > 0;
            split->bank_pad = policy.pad_banks > 0 &&
                std::any_of(split->plan.placement.begin(), split->plan.placement.end(), [&](const auto & placed) {
                    const ggml_metalium_tp_role * role = ggml_metalium_tp_find_role(placed.first->name);
                    if (role == nullptr || !role->mlp || role->expert || placed.first->op != GGML_OP_NONE) {
                        return false;
                    }
                    ggml_metalium_tp_policy even = policy;
                    even.pad_banks = 0;
                    return !(ggml_metalium_tp_upload_placement(placed.first->name, placed.first->ne, {shape[0], shape[1]}, policy) ==
                             ggml_metalium_tp_upload_placement(placed.first->name, placed.first->ne, {shape[0], shape[1]}, even));
                });
            split->gate_vectors = policy.gate_vectors &&
                std::any_of(split->plan.placement.begin(), split->plan.placement.end(), [](const auto & placed) {
                    const ggml_metalium_tp_role * role = ggml_metalium_tp_find_role(placed.first->name);
                    return role != nullptr && role->gdn == ggml_metalium_tp_gdn_kind::head;
                });
            split->late_reduced = late_reduce && ggml_metalium_tp_late_reductions(split->plan) > 0;
            split->shadow = ggml_metalium_tp_shadow_graph(cgraph, split->plan, uses);
            split->use.planned = ++ctx->runtime->tp_serial;
            const ggml_metalium_tp_plan & plan = split->plan;
            // the twins and the added nodes not in place get their extras here, in the shadow buffer; the views of them and of the
            // bound KV roots at the first compute, once the graph's inputs are allocated; the weight views at each compute
            if(!plan.placement.empty()) {
                ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
                split->layout = ggml_metalium_tp_shadow_layout_of(split->shadow, ggml_backend_buft_get_alignment(buft),
                    [buft](const ggml_tensor * t) { return ggml_backend_buft_get_alloc_size(buft, t); });
                metalium_tp_arena_hold(*ctx->runtime, buft, split->layout.bytes);
                split->place(ctx->runtime->tp_arena.get());
            }
            // a split KV root's device cache per chip (BFLOAT16, [streams, heads, capacity, head_dim]) and whole
            size_t kv_chip = 0, kv_whole = 0;
            for(const ggml_tensor * root : plan.kv_roots) {
                kv_chip += 2 * static_cast<size_t>(ggml_nelements(split->shadow.local.at(root)));
                kv_whole += 2 * static_cast<size_t>(ggml_nelements(root));
            }
            std::string line = fmt::format("Metalium TP: {} placed over axis {} of {}x{} ({} partial sums{}), {} row-split matmuls, "
                "{} collectives, {} partitions, {} KV roots by head ({:.1f} of {:.1f} MiB a chip), {} recurrent stores by head",
                plan.placement.size(), plan.axis, shape[0], shape[1], ggml_metalium_partial_sum_name(partial_sum),
                late_reduce ? ", reduced late" : "", plan.sums.size(),
                plan.ccls.size(), plan.partitions.size(), plan.kv_roots.size(), kv_chip / 1048576.0, kv_whole / 1048576.0,
                plan.store_roots.size());
            if(plan.split_gate_ops > 0) {
                line += fmt::format(", {} delta-net gate ops split by value head", plan.split_gate_ops);
            }
            if(!plan.outer_views.empty()) {
                line += fmt::format(", {} views of split roots made in another split", plan.outer_views.size());
            }
            if(!plan.bias_carries.empty()) {
                line += fmt::format(", {} one-token expert biases on one chip, reduced after the bias (moe_decode_bias)",
                                    plan.bias_carries.size());
            }
            if(!plan.refusals.empty()) {
                line += fmt::format(" (refused: {})", plan.refusals.front().reason);
            }
            if(plan.mismatch) {
                line += fmt::format("; the graph does not run: {} ('{}')", plan.mismatch->reason, plan.mismatch->weight->name);
            }
            // a split leaf another split reads: a device split by the leaf's record, a CPU split read back from every chip holding a
            // distinct slice and joined, each pass
            for(const ggml_metalium_tp_host_read & read : plan.host_reads) {
                const auto placed = plan.placement.find(read.leaf);
                const auto ne = ggml_metalium_tp_local_ne(read.leaf, placed != plan.placement.end() ? placed->second
                    : ggml_metalium_split_state{}, plan.mesh);
                line += fmt::format("\nMetalium TP: '{}' ({:.1f} of {:.1f} MiB a chip) is read outside the graph through '{}': "
                    "as placed (a host read joins the chips' slices)", read.leaf->name, ggml_row_size(read.leaf->type, ne[0]) * ne[1] * ne[2] * ne[3] / 1048576.0,
                    ggml_nbytes(read.leaf) / 1048576.0, read.view->name);
            }
            if(line != ctx->runtime->tp_reported) {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "{}; shadow of {} nodes: {}", line, cgraph->n_nodes, split->shadow.graph->n_nodes);
                ctx->runtime->tp_reported = std::move(line);
            }
            found = splits.emplace(key, std::move(split)).first;
            std::unordered_set<const metalium_tp_split *> live;
            size_t layouts = 0;
            for(const auto & entry : splits) {
                layouts += live.insert(entry.second.get()).second && entry.second->arena != nullptr ? entry.second->layout.bytes : 0;
            }
            ctx->runtime->tp_layouts_peak = std::max(ctx->runtime->tp_layouts_peak, layouts);
        }
        // the roots the plan splits keep their placement with their storage, for every later graph that reads them
        const ggml_metalium_tp_plan & placed = found->second->plan;
        bool recorded = false;
        for(const std::vector<const ggml_tensor *> * roots : {&placed.kv_roots, &placed.store_roots}) {
            for(const ggml_tensor * root : *roots) {
                if(metalium_resident_leaf(root)) {
                    std::optional<ggml_metalium_tp_root> & record = static_cast<ggml_tensor_extra_metalium *>(root->extra)->tp_root;
                    const std::optional<ggml_metalium_tp_root> now = root_of(placed, root);
                    recorded = recorded || !(record == now);
                    record = now;
                    const auto local = found->second->shadow.local.find(root);
                    metalium_tp_charge_root(root, local != found->second->shadow.local.end() ? local->second : nullptr);
                }
            }
        }
        if(recorded) {
            splits.emplace(key_of(), found->second);
        }
        if(!found->second->plan.placement.empty() || found->second->plan.mismatch) {
            batch.splits.back().tp = found->second;
        }
    }

    stage.mark("tp");
    // the split counts toward the step's footprint in the order it runs (the planned peak, the batch's kept tensors); the
    // compiler is still bound to this split (analyzeGraph above, or the reorder's rebind)
    metalium_graph_footprint_account(*ctx, cgraph, batch.footprint);
    stage.mark("footprint");

    // Two walks over the readers. This one, without the inert fold, collects every producer's direct uses, views and last reader
    // in graph order, from which metalium_release_finalize_schedule decides what is releasable at all (structurally, and with
    // every use inside this split); ggml_metalium_release_last_readers below, with the fold, gives the position: the last
    // computed reader, a node folded into a fusion root read through to the root. A reader is every node the node loop computes,
    // an in-place result carrying view_src included.
    for(int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        for(int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * src = node->src[j];
            if(src != nullptr) {
                release_sched.metalium_direct_uses[src]++;
            }
        }
        if(is_view(node)) {
            ggml_tensor * producer = metalium_release_resolve_view(node);
            if(producer != nullptr) {
                release_sched.views_by_source[producer].push_back(node);
            }
        }
        if(!ggml_metalium_node_computes(node)) {
            continue;
        }
        for(int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * src = node->src[j];
            if(src == nullptr) {
                continue;
            }
            ggml_tensor * producer = metalium_release_resolve_view(src);
            if(producer != nullptr) {
                release_sched.last_reader[producer] = node;
            }
        }
    }

    stage.mark("readers");
    // The last computed reader of every producer, in the reordered graph (ggml_metalium_release_last_readers; the in-place
    // write-back counts as a reader).
    const auto last_pos = ggml_metalium_release_last_readers(cgraph,
        [&](const ggml_tensor * t) {
            return ctx->compiler != nullptr && ctx->compiler->isInert(t) && ctx->compiler->rootWriter(t) == nullptr;
        },
        [&](const ggml_tensor * t) { return ctx->compiler != nullptr ? ctx->compiler->rootReads(t) : nullptr; });
    for(const auto & item : last_pos) {
        ggml_tensor * producer = const_cast<ggml_tensor *>(item.first);
        ggml_tensor * reader = const_cast<ggml_tensor *>(item.second);
        release_sched.release_at[reader].push_back(producer);
        release_sched.release_reader[producer] = reader;
    }
}

// Test hook, declared locally by test-metalium-tp-layer: over the GGML_METALIUM_TP plans graph_optimize holds, how many, the
// KV roots they place by head, and how many do not run (the plan's mismatch).
extern "C" void ggml_backend_metalium_tp_plans(ggml_backend_t backend, size_t * plans, size_t * kv_roots, size_t * refused);
extern "C" void ggml_backend_metalium_tp_plans(ggml_backend_t backend, size_t * plans, size_t * kv_roots, size_t * refused) {
    GGML_ASSERT(ggml_backend_is_metalium(backend));
    const MetaliumBackendRuntime * runtime = ((ggml_backend_metalium_context *)backend->context)->runtime;
    *plans = runtime->tp_splits.size();
    *kv_roots = *refused = 0;
    for(const auto & entry : runtime->tp_splits) {
        *kv_roots += entry.second->plan.kv_roots.size();
        *refused += entry.second->plan.mismatch.has_value();
    }
}
