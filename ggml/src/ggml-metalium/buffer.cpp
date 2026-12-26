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
#include "kv_quant.hpp"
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
#include "moe_compute.hpp"
#include "tile_rows_scatter.hpp"
#include "expert_groups.hpp"
#include "moe-groups-tall.hpp"
#include "add-id-fold.hpp"
#include "moe-decode-bias.hpp"

// One upload's host time, tensor and bytes, in the ledger's upload list under GGML_METALIUM_TRACE_STATS.
class metalium_upload_span {
public:
    metalium_upload_span(const ggml_tensor * tensor, uint64_t bytes)
        : on_(g_debug_flags.print_trace_stats), tensor_(tensor), bytes_(bytes), start_(metalium_host_ledger::clock::now()) {}
    ~metalium_upload_span() {
        if (!on_) {
            return;
        }
        const metalium_host_ledger::clock::duration took = metalium_host_ledger::clock::now() - start_;
        std::lock_guard<std::mutex> lock(g_metalium_host_ledger.mutex);
        g_metalium_host_ledger.upload.calls++;
        g_metalium_host_ledger.upload.bytes += bytes_;
        g_metalium_host_ledger.upload.time += took;
        if (g_metalium_host_ledger.uploads.size() < 64) {
            g_metalium_host_ledger.uploads.push_back({tensor_->name, bytes_, took});
        }
    }
    metalium_upload_span(const metalium_upload_span &) = delete;
    metalium_upload_span & operator=(const metalium_upload_span &) = delete;
private:
    bool on_;
    const ggml_tensor * tensor_;
    uint64_t bytes_;
    metalium_host_ledger::clock::time_point start_;
};

// The ne one chip holds of `tensor`: a split weight's shard, any other tensor whole.
static std::array<int64_t, GGML_MAX_DIMS> metalium_tp_chip_ne(const ttnn::MeshDevice * mesh, const ggml_tensor * tensor) {
    if(mesh == nullptr) {
        return {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]};
    }
    const ttnn::MeshShape & shape = mesh->shape();
    return ggml_metalium_tp_local_ne(tensor, metalium_tp_upload(mesh, tensor).state, {shape[0], shape[1]});
}

// Keeps all base addresses unique
static size_t g_metalium_base_offset = 0;

struct metalium_host_timer {
    int64_t * into;
    metalium_host_phases::clock::time_point start;
    explicit metalium_host_timer(int64_t * into)
        : into(into), start(into != nullptr ? metalium_host_phases::clock::now() : metalium_host_phases::clock::time_point{}) {}
    ~metalium_host_timer() { if(into != nullptr) *into += metalium_host_phases::ns(start, metalium_host_phases::clock::now()); }
};

static size_t metalium_weight_chip_bytes(ttnn::MeshDevice * device, const ggml_tensor * tensor,
                                         const ggml_metalium_tp_upload & upload, bool dense_beside_expert_stacks) {
    const ttnn::MeshShape & shape = device->shape();
    const std::array<int64_t, GGML_MAX_DIMS> ne = ggml_metalium_tp_local_ne(tensor, upload.state, {shape[0], shape[1]});
    if (!metalium_gguf_store(tensor, *device, upload)) {
        return metalium_alloc_bytes(tensor, ne, dense_beside_expert_stacks);
    }
    const size_t shard_bytes = ggml_row_size(tensor->type, ne[0]) * static_cast<size_t>(ne[1] * ne[2] * ne[3]);
    const ggml_type records = *metalium_tensor_gguf_records(tensor, true);
    return std::max<size_t>(ttggml::gguf_linear_device_bytes(device, records, ne[1], gguf_records_k(records, ne[0]), ne[2],
                                                             metalium_gguf_collector_share(device)),
                            shard_bytes);
}

template <typename SrcType, typename DstType>
static tt::tt_metal::HostBuffer host_data_to_tt_host_buffer(const SrcType* src, size_t size) {
    // Converts GGML floating point (FP32, FP16, BF16) to TT floating point (FP32, BF16)
    using Src = std::remove_cv_t<std::remove_reference_t<SrcType>>;
    using Dst = std::remove_cv_t<std::remove_reference_t<DstType>>;
    static_assert(std::is_same_v<Src, float> || std::is_same_v<Src, ggml_bf16_t> || std::is_same_v<Src, ggml_fp16_t> || std::is_same_v<Src, int>);
    static_assert(std::is_same_v<Dst, float> || std::is_same_v<Dst, bfloat16> || std::is_same_v<Dst, uint32_t>);

    auto src_adaptor = [](const SrcType& src) -> float {
        if constexpr(std::is_same_v<Src, ggml_fp16_t>) {
            return ggml_fp16_to_fp32(src);
        }
        else if constexpr(std::is_same_v<Src, ggml_bf16_t>) {
            return ggml_bf16_to_fp32(src);
        }
        else if constexpr(std::is_same_v<Src, float>) {
            return src;
        }
        else if constexpr(std::is_same_v<Src, int>) {
            return static_cast<float>(src);
        }
        GGML_UNREACHABLE();
    };

    auto dst_adaptor = [](DstType& dst, float val) {
        if constexpr(std::is_same_v<Dst, bfloat16>) {
            dst = bfloat16(val);
        }
        else if constexpr(std::is_same_v<Dst, float>) {
            dst = val;
        }
        else if constexpr(std::is_same_v<Dst, int>) {
            dst = static_cast<int>(val);
        }
        else if constexpr(std::is_same_v<Dst, uint32_t>) {
            dst = static_cast<uint32_t>(val);
        }
        else {
            GGML_UNREACHABLE();
        }
    };

    // Avoids vec<float>(size)'s initialization and copy
    Dst* vec = new Dst[size];
    // same underlying type on both sides
    if constexpr(std::is_same_v<Src, Dst>
        || (std::is_same_v<Src, ggml_bf16_t> && std::is_same_v<Dst, bfloat16>)
        || (std::is_same_v<Src, int> && std::is_same_v<Dst, uint32_t>)) {
        static_assert(sizeof(Src) == sizeof(Dst), "Src and Dst must have the same size");
        memcpy((void*)vec, src, size * sizeof(Src));
    }
    // BF16 through ggml's converter, faster than TTNN's
    else if constexpr(std::is_same_v<Src, float> && std::is_same_v<Dst, bfloat16>) {
        metalium_from_float(GGML_TYPE_BF16)(src, vec, size);
    }
    else {
        for(size_t i = 0; i < size; i++) {
            dst_adaptor(vec[i], src_adaptor(src[i]));
        }
    }

    int* refcount = new int(0);
    tt::tt_metal::MemoryPin pin(
        [refcount]() mutable {
            (*refcount)++;
        },
        [refcount, vec]() mutable {
            assert(refcount != nullptr);
            (*refcount)--;
            if(*refcount == 0) {
                delete refcount;
                delete [] vec;
                refcount = nullptr;
            }
        }
    );
    auto storage = tt::tt_metal::HostBuffer(ttsl::Span<DstType>(vec, size), std::move(pin));

    return storage;
}

template <typename Fn>
static void metalium_host_parallel(size_t count, size_t grain, Fn fn);

template <typename DstType>
static tt::tt_metal::HostBuffer quantized_ggml_data_to_tt_host_buffer(const void* src, const ggml_tensor* tensor) {
    const ggml_type_traits* trait = ggml_get_type_traits(tensor->type);
    const size_t size = ggml_nelements(tensor);
    GGML_ASSERT(trait->to_float != NULL);

    if constexpr(std::is_same_v<DstType, float>) {
        std::shared_ptr<float[]> vec(new float[size]);
        // row ranges across the upload threads: a row is whole blocks, so each range is its rows' own to_float
        const size_t width = tensor->ne[0], row_bytes = ggml_row_size(tensor->type, width);
        metalium_host_parallel(size / width, 32, [&](size_t first, size_t last) {
            trait->to_float(static_cast<const char *>(src) + first * row_bytes, vec.get() + first * width, (int64_t) ((last - first) * width));
        });
        int* refcount = new int(0);
        float* vec_ptr = vec.get();
        tt::tt_metal::MemoryPin pin(
            [refcount]() mutable {
                (*refcount)++;
            },
            [refcount, vec=std::move(vec)]() mutable {
                assert(refcount != nullptr);
                (*refcount)--;
                if(*refcount == 0) {
                    delete refcount;
                    vec.reset();
                }
            }
        );
        return tt::tt_metal::HostBuffer(ttsl::Span<float>(vec_ptr, size), std::move(pin));
    }
    else if constexpr(std::is_same_v<DstType, bfloat16>) {
        std::shared_ptr<bfloat16[]> vec(new bfloat16[size]);
        size_t block_size_in_bytes = ggml_type_size(tensor->type);
        size_t block_size_in_elements = ggml_blck_size(tensor->type);
        std::vector<float> tmp(block_size_in_elements);

        const auto* bfp16trait = ggml_get_type_traits(GGML_TYPE_BF16);

        size_t idx = 0;
        const auto* data = (const std::byte*) src;
        for(size_t i=0;i<ggml_nbytes(tensor);i+=block_size_in_bytes) {
            trait->to_float(data+i, tmp.data(), block_size_in_elements);
            bfp16trait->from_float_ref(tmp.data(), vec.get() + idx, block_size_in_elements);
            idx += block_size_in_elements;
        }

        int* refcount = new int(0);
        bfloat16* vec_ptr = vec.get();
        tt::tt_metal::MemoryPin pin(
            [refcount]() mutable {
                (*refcount)++;
            },
            [refcount, vec=std::move(vec)]() mutable {
                assert(refcount != nullptr);
                (*refcount)--;
                if(*refcount == 0) {
                    delete refcount;
                    vec.reset();
                }
            }
        );
        return tt::tt_metal::HostBuffer(ttsl::Span<bfloat16>(vec_ptr, size), std::move(pin));
    }
    else {
        std::shared_ptr<float[]> vec(new float[size]);
        trait->to_float(src, vec.get(), size);
        return host_data_to_tt_host_buffer<float, DstType>(vec.get(), size);
    }
}

const char * ggml_backend_metalium_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metalium_buffer_type_context * ctx = (ggml_backend_metalium_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static size_t ggml_backend_metalium_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    // Not using this. Metalium's allication model is not compatible with GGML's allocator
    return 128;
    GGML_UNUSED(buft);
}

// NOTE: I might need to add a metalium tensor wrapper to work around TT tensors have hardware-tagged data types
//       and GGML tensors does not specify the data type during tensor creation.
static size_t ggml_backend_metalium_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_metalium_buffer_type_context * ctx = (ggml_backend_metalium_buffer_type_context *)buft->context;
    return ctx->device->num_dram_channels() * (size_t)ctx->device->dram_size_per_channel();
}

// The device bytes a leaf of `tensor`'s type holds as `ne` (one chip's): GGML's bytes of the elements held (a padded split's
// share rounded up to its type's bytes); a block-float weight at its store, the dense store beside expert stacks if requested.
size_t metalium_alloc_bytes(const ggml_tensor * tensor, const std::array<int64_t, GGML_MAX_DIMS> & ne,
                                   bool dense_beside_expert_stacks) {
    const int64_t held = ne[0] * ne[1] * ne[2] * ne[3], elements = ggml_nelements(tensor), block = ggml_blck_size(tensor->type);
    const size_t ggml_bytes = held == 0 ? ggml_nbytes(tensor)
        : elements % held == 0 ? ggml_nbytes(tensor) / static_cast<size_t>(elements / held)
        : static_cast<size_t>((held * static_cast<int64_t>(ggml_type_size(tensor->type)) + block - 1) / block);
    if (ggml_metalium_block_float_type(tensor->type)) {
        const std::optional<ggml_metalium_store> expert_store =
            dense_beside_expert_stacks ? std::nullopt : metalium_expert_stack_store(tensor);
        const ggml_metalium_store store = expert_store ? *expert_store
                                                       : metalium_block_float_store(tensor->type, dense_beside_expert_stacks);
        return ggml_metalium_block_float_alloc_size_bytes(ne.data(), store, ggml_bytes);
    }
    return ggml_bytes;
}

// Metalium allocates per tensor at upload, so this sizes GGML's virtual buffers, which alloc_buffer charges to the device:
// a block-float leaf at its store, never below the GGML bytes GGML's allocator needs; other types keep GGML's size.
// A leaf held plain pads its rows to 32, which is not charged. A weight held as its GGUF records takes the native op's
// placement. A weight split by GGML_METALIUM_TP reports one chip's shard; a head role before its layer's per-head tensors
// exist gets the even tile share.
static size_t metalium_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor, bool beside_expert_stacks) {
    const bool dense = beside_expert_stacks && !ggml_metalium_is_expert_stack(tensor);
    const auto * ctx = buft == nullptr ? nullptr : static_cast<const ggml_backend_metalium_buffer_type_context *>(buft->context);
    ttnn::MeshDevice * device = ctx == nullptr ? nullptr : ctx->device.get();
    if (device == nullptr) {
        return metalium_alloc_bytes(tensor, metalium_tp_chip_ne(device, tensor), dense);
    }
    const ggml_metalium_tp_upload upload = metalium_tp_upload(device, tensor);
    const size_t bytes = metalium_weight_chip_bytes(device, tensor, upload, dense);
    if (g_debug_flags.print_fit && tensor->op == GGML_OP_NONE && tensor->view_src == nullptr) {
        const ttnn::MeshShape & shape = device->shape();
        const std::array<int64_t, GGML_MAX_DIMS> ne = ggml_metalium_tp_local_ne(tensor, upload.state, {shape[0], shape[1]});
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium fit: '{}' {} [{}, {}, {}] held [{}, {}, {}] {}{}: {:.3f} MiB a chip", tensor->name,
                     ggml_type_name(tensor->type), tensor->ne[0], tensor->ne[1], tensor->ne[2], ne[0], ne[1], ne[2],
                     upload.state != ggml_metalium_split_state{} ? "split" : "whole",
                     metalium_gguf_store(tensor, *device, upload) ? " as GGUF" : "", bytes / 1048576.0);
    }
    return bytes;
}

static size_t ggml_backend_metalium_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return metalium_alloc_size(buft, tensor, metalium_dense_beside_expert_stacks(tensor));
}

// The bytes alloc_buffer_n gives the tensors that need storage (no data, no view), each padded to the alignment.
static size_t ggml_backend_metalium_buffer_type_get_alloc_size_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const bool stacks = ggml_metalium_holds_expert_stacks(tensors, n_tensors);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (int i = 0; i < n_tensors; i++) {
        if (tensors[i]->data == nullptr && tensors[i]->view_src == nullptr) {
            size += GGML_PAD(metalium_alloc_size(buft, tensors[i], stacks), alignment);
        }
    }
    return size;
}

static void
ggml_backend_metalium_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    metalium_queue_touch();
    ggml_backend_metalium_buffer_context * ctx = ( ggml_backend_metalium_buffer_context *)buffer->context;
    metalium_tensor_epoch_move();
    // The traces that read the buffer and its device tensors go under the lifetime lock, released while the device is open;
    // after its close the buffer is left to the exit (its tensors would deallocate on a closed mesh). An interrupt during
    // the frees runs the application's handler after them.
    const ggml_metalium_signal_defer defer_signals;
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    g_metalium_buffers.erase(ctx);
    if (metalium_device_closed_locked("a buffer free")) {
        return;
    }
    metalium_trace_release_buffer(ctx);
    delete ctx;
}

// Tile bytes of a device dtype as a program's circular buffers count them (tt::tile_size of its data format).
static uint32_t metalium_tile_bytes(tt::tt_metal::DataType dtype)
{
    switch(dtype) {
        case tt::tt_metal::DataType::BFLOAT16:  return tt::tile_size(tt::DataFormat::Float16_b);
        case tt::tt_metal::DataType::FLOAT32:   return tt::tile_size(tt::DataFormat::Float32);
        case tt::tt_metal::DataType::BFLOAT8_B: return tt::tile_size(tt::DataFormat::Bfp8_b);
        case tt::tt_metal::DataType::BFLOAT4_B: return tt::tile_size(tt::DataFormat::Bfp4_b);
        case tt::tt_metal::DataType::UINT32:    return tt::tile_size(tt::DataFormat::UInt32);
        case tt::tt_metal::DataType::INT32:     return tt::tile_size(tt::DataFormat::Int32);
        case tt::tt_metal::DataType::UINT16:    return tt::tile_size(tt::DataFormat::UInt16);
        case tt::tt_metal::DataType::UINT8:     return tt::tile_size(tt::DataFormat::UInt8);
        default:
            GGML_ABORT("metalium: no tile size for device dtype %d", static_cast<int>(dtype));
    }
}

// The host threads of an upload's conversion: GGML_METALIUM_UPLOAD_THREADS when set (at least 1), else half the hardware
// threads (an SMT host's cores), at most 32.
static size_t metalium_upload_threads()
{
    static const size_t threads = static_cast<size_t>(ggml_metalium_env_int("GGML_METALIUM_UPLOAD_THREADS",
        std::clamp<int64_t>(std::thread::hardware_concurrency() / 2, 1, 32), 1, 1024));
    return threads;
}

// fn(first, last) over [0, count) cut into one range per thread, at most metalium_upload_threads() and at least `grain`
// items a range (the host conversion of an upload); a single range runs on the calling thread.
template <typename Fn>
static void metalium_host_parallel(size_t count, size_t grain, Fn fn)
{
    const size_t threads = std::clamp<size_t>(metalium_upload_threads(), 1, std::max<size_t>(1, count / std::max<size_t>(grain, 1)));
    if(threads == 1) {
        fn(size_t{0}, count);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (size_t t = 0; t < threads; ++t) {
        workers.emplace_back(fn, count * t / threads, count * (t + 1) / threads);
    }
    for (auto & worker : workers) {
        worker.join();
    }
}

void metalium_host_parallel_each(size_t count, const std::function<void(size_t)> & fn)
{
    metalium_host_parallel(count, 1, [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            fn(i);
        }
    });
}

// `hosts` on the mesh: the one host tensor on every chip, or one per mesh coordinate in row-major order, split along
// ttnn dim `shard_dim` (ttnn::distributed::from_host_shards).
ttnn::Tensor metalium_hosts_to_device(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts, int32_t shard_dim)
{
    return hosts.size() == 1 ? hosts.front().to_device(device)
                             : ttnn::distributed::from_host_shards(hosts, device->shape(), shard_dim).to_device(device);
}

// The pieces of metalium_upload_tilized: column ranges of tiles of every row, each copied into its own ROW_MAJOR tensor, the
// last zero-filled to its tile multiple so no piece carries tile padding (ttnn::concat would otherwise untilize and retilize
// the whole row), tilized alone and joined along the row. A row whose width is not a tile multiple comes back one tile
// wider than logical; the view restores the logical width.
template <typename T>
static ttnn::Tensor metalium_upload_row_pieces(
        ttnn::MeshDevice * device,
        const std::vector<ttnn::Tensor> & hosts,
        int32_t shard_dim,
        tt::tt_metal::DataType final_type,
        uint32_t piece_tiles)
{
    const ttnn::Shape shape = hosts.front().logical_shape();
    GGML_ASSERT(shape.rank() == 4 && piece_tiles > 0);
    const uint32_t width = shape[-1];
    const uint32_t tiles_per_row = (width + 31) / 32;
    const size_t rows = static_cast<size_t>(shape.volume() / width);
    std::vector<ttnn::Tensor> pieces;
    pieces.reserve(ggml_metalium_tilize_piece_count(tiles_per_row, piece_tiles));
    for(uint32_t first = 0; first < tiles_per_row; first += piece_tiles) {
        const uint32_t tiles = std::min(piece_tiles, tiles_per_row - first);
        const uint32_t col0 = first * 32, cols = tiles * 32;
        const uint32_t held = std::min(cols, width - col0);   // the last piece's live columns
        ttnn::Shape piece_shape = shape;
        piece_shape[-1] = cols;
        std::vector<ttnn::Tensor> host_pieces;
        for(const ttnn::Tensor & host : hosts) {
            const ttsl::Span<const T> src = tt::tt_metal::host_buffer::get_as<T>(host);
            GGML_ASSERT(src.size() == rows * width);
            std::vector<T> data(rows * cols, T(0.0f));
            for(size_t r = 0; r < rows; ++r) {
                std::copy_n(src.data() + r * width + col0, held, data.data() + r * cols);
            }
            host_pieces.emplace_back(tt::tt_metal::HostBuffer(std::move(data)), piece_shape, host.dtype(), tt::tt_metal::Layout::ROW_MAJOR);
        }
        pieces.push_back(ttnn::tilize_with_zero_padding(metalium_hosts_to_device(device, host_pieces, shard_dim), std::nullopt, final_type));
    }
    ttnn::Tensor joined = ttnn::concat(pieces, 3);
    if(joined.logical_shape()[-1] != width) {
        joined = ttnn::experimental::view(joined, shape, joined.padded_shape());
    }
    return joined;
}

ttnn::Tensor metalium_upload_tilized(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts,
                                     tt::tt_metal::DataType final_type, int32_t shard_dim)
{
    GGML_ASSERT(device != nullptr && !hosts.empty() && (hosts.size() == 1 || hosts.size() == device->shape().mesh_size()));
    const ttnn::Tensor & host = hosts.front();
    GGML_ASSERT(host.layout() == tt::tt_metal::Layout::ROW_MAJOR);
    const uint32_t width = host.logical_shape()[-1];
    const uint32_t tiles_per_row = (width + 31) / 32;
    const uint32_t in_tile = metalium_tile_bytes(host.dtype()), out_tile = metalium_tile_bytes(final_type);
    const uint32_t l1_budget = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*device), metalium_l1_live_reserve(device));
    const uint32_t piece_tiles = ggml_metalium_tilize_piece_tiles(tiles_per_row, in_tile, out_tile, l1_budget);
    if(piece_tiles == 0) {
        GGML_ABORT("metalium: the tilize of one %u + %u B tile column does not fit this device's L1 budget of %u B "
                   "(the bank above the allocator base and the live L1 buffers); no upload row can be tiled",
                   in_tile, out_tile, l1_budget);
    }
    if(piece_tiles >= tiles_per_row) {
        return ttnn::tilize_with_zero_padding(metalium_hosts_to_device(device, hosts, shard_dim), std::nullopt, final_type);
    }
    switch(host.dtype()) {
        case tt::tt_metal::DataType::BFLOAT16:
            return metalium_upload_row_pieces<bfloat16>(device, hosts, shard_dim, final_type, piece_tiles);
        case tt::tt_metal::DataType::FLOAT32:
            return metalium_upload_row_pieces<float>(device, hosts, shard_dim, final_type, piece_tiles);
        default:
            GGML_ABORT("metalium: a %d-wide row of device dtype %d is uploaded in pieces, which the upload converts only "
                       "for BFLOAT16 and FLOAT32 hosts", width, static_cast<int>(host.dtype()));
    }
}

ttnn::Tensor metalium_upload_packed(ttnn::MeshDevice * device, const std::vector<ttnn::Tensor> & hosts,
                                    tt::tt_metal::DataType final_type, int32_t shard_dim)
{
    using namespace tt::tt_metal;
    GGML_ASSERT(device != nullptr && !hosts.empty() && (hosts.size() == 1 || hosts.size() == device->shape().mesh_size()));
    const ttnn::Shape & shape = hosts.front().logical_shape();
    GGML_ASSERT(metalium_block_float_dtype(final_type) && shape.rank() == 4 && shape.volume() > 0);
    const ggml_metalium_store store = final_type == DataType::BFLOAT4_B ? ggml_metalium_store::bfloat4_b : ggml_metalium_store::bfloat8_b;
    const size_t width = shape[-1], height = shape[-2];
    const size_t tile_rows = shape.volume() / (height * width) * ((height + 31) / 32);
    const TensorSpec spec(shape, TensorLayout(final_type, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    std::vector<ttnn::Tensor> packed;
    for(const ttnn::Tensor & host : hosts) {
        GGML_ASSERT(host.layout() == Layout::ROW_MAJOR && host.dtype() == DataType::FLOAT32 && host.logical_shape() == shape);
        std::vector<uint32_t> words(spec.compute_packed_buffer_size_bytes() / sizeof(uint32_t));
        GGML_ASSERT(words.size() == tile_rows * ((width + 31) / 32) * ggml_metalium_store_tile_bytes(store) / sizeof(uint32_t));
        const float * values = host_buffer::get_as<float>(host).data();
        metalium_host_parallel(tile_rows, 2, [&](size_t first, size_t last) {
            ggml_metalium_pack_block_float_tiles(values, height, width, store, first, last, words.data());
        });
        packed.emplace_back(HostBuffer(std::move(words)), spec);
    }
    return metalium_hosts_to_device(device, packed, shard_dim);
}

// A quantized weight's block-float store packed from its blocks: one host tensor a chip image (each chip's shard under TP,
// else the whole tensor), each upload thread dequantizing a band of up to 32 image rows, or one expert of a stack, into its
// own scratch and packing it; chips that cut the same rows share a band's dequantization. No whole-tensor FP32 copy; the
// buffers are not zero-filled (every word is packed).
static ttnn::Tensor metalium_upload_packed_quantized(ttnn::MeshDevice * device, const ggml_tensor * tensor, const void * data,
                                                     const std::vector<ggml_metalium_shard_image> & images, const ttnn::Shape & chip_shape,
                                                     tt::tt_metal::DataType final_type, bool stack_order, int32_t shard_dim)
{
    using namespace tt::tt_metal;
    GGML_ASSERT(ggml_metalium_encoded_type(tensor->type) && ggml_is_contiguous(tensor) && !images.empty() && metalium_block_float_dtype(final_type));
    const ggml_metalium_store store = final_type == DataType::BFLOAT4_B ? ggml_metalium_store::bfloat4_b : ggml_metalium_store::bfloat8_b;
    const ggml_type type = tensor->type;
    const int64_t ne0 = tensor->ne[0], ne1 = tensor->ne[1];
    const size_t matrices = static_cast<size_t>(tensor->ne[2] * tensor->ne[3]);
    const size_t held1 = chip_shape[-2], held0 = chip_shape[-1];
    const ttnn::Shape shape = stack_order ? metalium_expert_stack_shape(chip_shape, true) : chip_shape;
    const TensorSpec spec(shape, TensorLayout(final_type, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const size_t words = spec.compute_packed_buffer_size_bytes() / sizeof(uint32_t);
    std::vector<std::shared_ptr<uint32_t[]>> buffers;
    std::vector<uint32_t *> outs;
    std::vector<const ggml_metalium_shard_image *> all;
    for(const ggml_metalium_shard_image & image : images) {
        GGML_ASSERT(image.rows.size() == held1 && image.width() == held0);
        buffers.emplace_back(new uint32_t[words]);
        outs.push_back(buffers.back().get());
        all.push_back(&image);
    }
    if(stack_order) {
        const size_t fold = ggml_metalium_sparse_matmul_k_fold((int64_t) held0, (int64_t) held1);
        metalium_host_parallel(matrices, 1, [&](size_t first, size_t last) {
            std::vector<float> expert, shard, scratch;
            ggml_metalium_pack_quantized_expert_stack(data, type, ne0, ne1, all, fold, store, first, last, outs, expert, shard, scratch);
        });
    } else {
        const size_t tile_rows = matrices * ((held1 + 31) / 32);
        std::vector<bool> packed(images.size(), false);
        for(size_t c = 0; c < images.size(); ++c) {
            if(packed[c]) {
                continue;
            }
            std::vector<const ggml_metalium_shard_image *> group;
            std::vector<uint32_t *> group_outs;
            for(size_t d = c; d < images.size(); ++d) {
                if(!packed[d] && images[d].rows == images[c].rows) {
                    packed[d] = true;
                    group.push_back(&images[d]);
                    group_outs.push_back(outs[d]);
                }
            }
            metalium_host_parallel(tile_rows, 2, [&](size_t first, size_t last) {
                std::vector<float> rows, band;
                ggml_metalium_pack_quantized_tiles(data, type, ne0, ne1, group, store, first, last, group_outs, rows, band);
            });
        }
    }
    std::vector<ttnn::Tensor> hosts;
    for(size_t c = 0; c < images.size(); ++c) {
        hosts.emplace_back(HostBuffer(ttsl::Span<uint32_t>(outs[c], words), MemoryPin(std::shared_ptr<void>(buffers[c], outs[c]))), spec);
    }
    return metalium_hosts_to_device(device, hosts, shard_dim);
}

// An expert stack from the experts file, whose tiles are the device tensor's own bytes.
static ttnn::Tensor metalium_upload_file_stack(ttnn::MeshDevice * device, const ggml_metalium_experts_stack & stack)
{
    using namespace tt::tt_metal;
    const TensorSpec spec(ttnn::Shape({1, (uint32_t) stack.experts, (uint32_t) stack.k, (uint32_t) stack.n}),
                          TensorLayout(stack.store == ggml_metalium_store::bfloat8_b ? DataType::BFLOAT8_B : DataType::BFLOAT4_B,
                                       PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    GGML_ASSERT(spec.compute_packed_buffer_size_bytes() == stack.bytes);
    std::vector<uint32_t> words(stack.bytes / sizeof(uint32_t));
    std::memcpy(words.data(), stack.tiles, stack.bytes);
    return metalium_hosts_to_device(device, {ttnn::Tensor(HostBuffer(std::move(words)), spec)}, 0);
}

// Row-folded host contract. A folded cache is stored as [1, n_rows, dim/32, 32] (TILE), decoupled from GGML's declared
// [dim, n_rows]. Recurrent save/restore only touches WHOLE rows, so the host<->device bridge is a row-range slice plus
// the free row-major reshape [cells, dim] <-> [cells, dim/32, 32]; the byte order is identical.

static void ggml_backend_metalium_set_tensor_folded(ggml_backend_metalium_buffer_context * bufctx,
                                                ggml_tensor *tensor, ggml_tensor_extra_metalium * meta,
                                                const void *data, size_t offset, size_t size)
{
    const ggml_type ggtype = tensor->type;
    const uint32_t  dim    = (uint32_t)tensor->ne[0];
    const size_t    row_bytes = (size_t)dim * ggml_type_size(ggtype);
    // Recurrent save/restore writes whole rows only.
    GGML_ASSERT(row_bytes > 0 && offset % row_bytes == 0 && size % row_bytes == 0
        && "folded cache set_tensor must be whole-row aligned");
    GGML_ASSERT(dim % 32 == 0 && "folded cache inner dim must be tile aligned");
    const uint32_t head  = (uint32_t)(offset / row_bytes);
    const uint32_t cells = (uint32_t)(size   / row_bytes);
    if(cells == 0) {
        return;
    }

    // Host [cells, dim] bytes are bit-identical to [1, cells, dim/32, 32] row-major (free reshape). The chunk is built in the
    // store's dtype: a FLOAT32 store (the GDN state) keeps the rows exact.
    const tt::tt_metal::DataType store_type = meta->row_folded->dtype();
    const size_t n_elems = (size_t)cells * dim;
    auto stage = [&](auto * src) {
        using Src = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
        return store_type == tt::tt_metal::DataType::FLOAT32 ? host_data_to_tt_host_buffer<Src, float>(src, n_elems)
                                                            : host_data_to_tt_host_buffer<Src, bfloat16>(src, n_elems);
    };
    std::optional<tt::tt_metal::HostBuffer> storage;
    if(ggtype == GGML_TYPE_F32) {
        storage = stage((const float*)data);
    }
    else if(ggtype == GGML_TYPE_F16) {
        storage = stage((const ggml_fp16_t*)data);
    }
    else if(ggtype == GGML_TYPE_BF16) {
        storage = stage((const ggml_bf16_t*)data);
    }
    else {
        GGML_ASSERT(false && "Unsupported folded cache data type");
    }

    ttnn::Tensor chunk(std::move(*storage), ttnn::Shape({1, cells, dim / 32, 32}), store_type, tt::tt_metal::Layout::ROW_MAJOR);
    if(meta->is_tp_split()) {
        // a store split by head (GGML_METALIUM_TP): each chip its slice of every row (ggml_metalium_tp_shard_2d)
        const ttnn::MeshShape & shape = bufctx->device->shape();
        const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
        const uint32_t width = static_cast<uint32_t>(ggml_metalium_tp_local_ne(tensor, meta->tp_upload.state, mesh)[0]);
        std::vector<ttnn::Tensor> hosts;
        const auto shard = [&](auto element) {
            using T = decltype(element);
            const ttsl::Span<const T> values = tt::tt_metal::host_buffer::get_as<T>(chunk);
            for(const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
                hosts.emplace_back(tt::tt_metal::HostBuffer(ggml_metalium_tp_shard_2d(values.data(), static_cast<int64_t>(dim), static_cast<int64_t>(cells),
                    meta->tp_upload, mesh, {coord[0], coord[1]})), ttnn::Shape({1, cells, width / 32, 32}), store_type, tt::tt_metal::Layout::ROW_MAJOR);
            }
        };
        if(store_type == tt::tt_metal::DataType::FLOAT32) {
            shard(float{});
        } else {
            shard(bfloat16{});
        }
        chunk = metalium_upload_tilized(bufctx->device.get(), hosts, store_type, 2);
    } else {
        chunk = ttnn::tilize_with_zero_padding(chunk.to_device(bufctx->device.get()), std::nullopt, store_type);
    }

    // The row range [head, head + cells) of the folded store, in place (a captured trace keeps reading its address).
    ggml_metalium_rs_row_plan range;
    range.ok = true;
    range.first = head;
    range.count = cells;
    ggml_metalium_rs_write_rows(meta, range, chunk);
}

void ggml_backend_metalium_get_tensor_folded(const ggml_tensor *tensor, ggml_tensor_extra_metalium * meta,
                                                void *data, size_t offset, size_t size)
{
    const ggml_type ggtype = tensor->type;
    const uint32_t  dim    = (uint32_t)tensor->ne[0];
    const size_t    row_bytes = (size_t)dim * ggml_type_size(ggtype);
    GGML_ASSERT(row_bytes > 0 && offset % row_bytes == 0 && size % row_bytes == 0
        && "folded cache get_tensor must be whole-row aligned");
    GGML_ASSERT(dim % 32 == 0 && "folded cache inner dim must be tile aligned");
    const uint32_t head  = (uint32_t)(offset / row_bytes);
    const uint32_t cells = (uint32_t)(size   / row_bytes);
    if(cells == 0) {
        return;
    }

    const uint32_t dim_t = dim / 32;
    ttsl::SmallVector<uint32_t> begins{0, head, 0, 0};
    ttsl::SmallVector<uint32_t> ends{1, head + cells, dim_t, 32};
    ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
    if(meta->is_tp_split()) {
        // a store split by head: each chip's slice of the rows, joined (ggml_metalium_tp_unshard_2d)
        ends[2] = static_cast<uint32_t>(meta->row_folded->logical_shape()[2]);
        const ttnn::Tensor sliced = ggml_metalium_narrow_or_slice(*meta->row_folded, 1, head, cells, begins, ends, step);
        const ttnn::MeshShape & shape = sliced.device()->shape();
        const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
        const std::vector<std::array<uint32_t, 2>> reads = ggml_metalium_tp_host_reads(meta->tp_upload.state, mesh);
        std::vector<std::vector<float>> held(reads.size(), std::vector<float>(sliced.logical_volume()));
        std::vector<const float *> shards;
        for(size_t i = 0; i < reads.size(); i++) {
            if(sliced.dtype() == tt::tt_metal::DataType::FLOAT32) {
                copy_tt_tensor_to_host_pointer<float>(sliced, held[i].data(), GGML_TYPE_F32, reads[i]);
            } else {
                copy_tt_tensor_to_host_pointer<bfloat16>(sliced, held[i].data(), GGML_TYPE_F32, reads[i]);
            }
            shards.push_back(held[i].data());
        }
        const std::vector<float> rows = ggml_metalium_tp_unshard_2d(shards, static_cast<int64_t>(dim), static_cast<int64_t>(cells),
            meta->tp_upload, mesh);
        if(ggtype == GGML_TYPE_F32) {
            memcpy(data, rows.data(), size);
        } else if(ggtype == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(rows.data(), static_cast<ggml_bf16_t *>(data), static_cast<int64_t>(rows.size()));
        } else {
            GGML_ASSERT(ggtype == GGML_TYPE_F16);
            ggml_fp32_to_fp16_row(rows.data(), static_cast<ggml_fp16_t *>(data), static_cast<int64_t>(rows.size()));
        }
        return;
    }
    auto sliced = ggml_metalium_narrow_or_slice(*meta->row_folded, 1, head, cells, begins, ends, step);
    // Logical [1, cells, dim/32, 32] row-major order is exactly canonical [cells, dim]; read in the store's dtype.
    if(sliced.dtype() == tt::tt_metal::DataType::FLOAT32) {
        copy_tt_tensor_to_host_pointer<float>(sliced, data, ggtype);
    } else {
        copy_tt_tensor_to_host_pointer<bfloat16>(sliced, data, ggtype);
    }
}

// GGML_METALIUM_TRACE_RELEASE_VIEWS: unset follows the trace_release_views verdict, 1 makes a released result held as a
// ttnn view whose root buffer the pass allocated a temporary of the pass, 0 leaves it held by a capture. Read once; any other
// value aborts. `take` marks the path taken for a view the release schedule frees.
bool metalium_trace_release_views_on(const ttnn::IDevice * device, bool take)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_TRACE_RELEASE_VIEWS");
    if (setting == ggml_metalium_arch_switch::off) {
        return false;
    }
    const char * refusal = nullptr;
    if (!take) {
        std::vector<ggml_metalium_arch_path> unmarked;
        const ggml_metalium_taken_collector_scope quiet(unmarked);
        return ggml_metalium_trace_release_views_admits(setting, metalium_device_admission(device), &refusal);
    }
    const ggml_metalium_node_dispatch_scope counted;
    return ggml_metalium_trace_release_views_admits(setting, metalium_device_admission(device), &refusal);
}
// GGML_METALIUM_TRACE_OWN_HELD: unset follows the trace_own_held verdict, 1 makes a capture's state own the results its graph
// leaves alive in a held form and the per-pass RoPE table, so a compute-buffer reset keeps the trace; 0 leaves them to
// their extras. Read once; any other value aborts.
bool metalium_trace_own_held_on(const ttnn::IDevice * device)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_TRACE_OWN_HELD");
    const char * refusal = nullptr;
    return ggml_metalium_trace_own_held_admits(setting, metalium_device_admission(device), &refusal);
}

// Write an uploaded input into the device tensor it already holds: the host values are laid out to that tensor's own spec and
// written into its buffer, no program. Captured traces bake the tensor's address. False when the tensor cannot take the
// values as is; the caller then uploads normally.
uint64_t g_metalium_input_in_place_writes = 0;

// A step input written in place on one chip without a host tilize or a blocking write: the device tensor's pages laid out in a
// host copy kept per tensor (its tile padding zero, written once), the values placed into it and the copy written without
// waiting. The next step may overwrite the copy at once: tt-metal takes its bytes into the queue before the write returns.
static bool metalium_write_input_pages(const ttnn::Tensor & host, ttnn::Tensor & device, tt::tt_metal::DataType final_type,
                                       tt::tt_metal::Layout final_layout) {
    using tt::tt_metal::DataType;
    ttnn::MeshDevice * mesh = device.device();
    if(mesh == nullptr || mesh->num_devices() != 1 || !device.memory_config().is_dram() || host.layout() != tt::tt_metal::Layout::ROW_MAJOR) {
        return false;
    }
    const uint32_t element = final_type == DataType::BFLOAT16 ? 2 : final_type == DataType::FLOAT32 || final_type == DataType::UINT32 ||
        final_type == DataType::INT32 ? 4 : 0;
    const ttnn::Shape & logical = device.logical_shape();
    const ttnn::Shape & padded = device.padded_shape();
    const auto tile = device.tensor_spec().tile();
    if(element == 0 || logical.rank() < 2 || (final_layout == tt::tt_metal::Layout::TILE && element == 4 && final_type != DataType::FLOAT32) ||
       (final_layout == tt::tt_metal::Layout::TILE && (tile.get_height() != 32 || tile.get_width() != 32)) ||
       (final_layout == tt::tt_metal::Layout::ROW_MAJOR && logical != padded)) {
        return false;
    }
    const size_t bytes = device.tensor_spec().compute_packed_buffer_size_bytes();
    const std::byte * values = reinterpret_cast<const std::byte *>(
        final_type == DataType::BFLOAT16 ? static_cast<const void *>(tt::tt_metal::host_buffer::get_as<bfloat16>(host).data())
        : final_type == DataType::FLOAT32 ? static_cast<const void *>(tt::tt_metal::host_buffer::get_as<float>(host).data())
        : final_type == DataType::UINT32 ? static_cast<const void *>(tt::tt_metal::host_buffer::get_as<uint32_t>(host).data())
                                         : static_cast<const void *>(tt::tt_metal::host_buffer::get_as<int32_t>(host).data()));
    // the host copy of each written tensor: its address, bytes and shape name it
    static std::mutex mutex;
    static std::map<std::tuple<uint64_t, size_t, std::vector<uint32_t>>, std::vector<std::byte>> copies;
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<uint32_t> dims;
    for(size_t i = 0; i < logical.rank(); i++) {
        dims.push_back(logical[i]);
    }
    const uint64_t address = device.buffer()->address();
    if(copies.size() >= 512 && copies.find({address, bytes, dims}) == copies.end()) {
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        copies.clear();
    }
    std::vector<std::byte> & pages = copies[{address, bytes, std::move(dims)}];
    if(pages.size() != bytes) {
        pages.assign(bytes, std::byte{0});
    }
    if(final_layout == tt::tt_metal::Layout::ROW_MAJOR) {
        std::memcpy(pages.data(), values, logical.volume() * element);
    } else {
        // row h of plane p: 16-value face rows into tile ((p Ht + h / 32) Wt + w / 32), face (h % 32 / 16) 2 + w % 32 / 16
        const uint32_t W = logical[-1], H = logical[-2], Wt = padded[-1] / 32, Ht = padded[-2] / 32;
        const uint64_t planes = logical.volume() / (uint64_t(W) * H);
        for(uint64_t p = 0; p < planes; p++) {
            for(uint32_t h = 0; h < H; h++) {
                const std::byte * row = values + ((p * H + h) * W) * element;
                for(uint32_t w = 0; w < W; w += 16) {
                    const uint64_t tile = (p * Ht + h / 32) * Wt + w / 32;
                    const uint64_t at = tile * 1024 + (h % 32 / 16 * 2 + w % 32 / 16) * 256 + h % 16 * 16;
                    std::memcpy(pages.data() + at * element, row + uint64_t(w) * element, std::min<uint32_t>(16, W - w) * element);
                }
            }
        }
    }
    ttnn::copy_to_device(mesh->mesh_command_queue(), pages.data(), device);
    return true;
}

static bool metalium_write_input_in_place(
        const ttnn::Tensor& host,
        ttnn::Tensor& device,
        tt::tt_metal::DataType final_type,
        tt::tt_metal::Layout final_layout) {
    if(device.storage_type() != ttnn::StorageType::DEVICE
        || device.dtype() != final_type || host.dtype() != final_type
        || device.layout() != final_layout
        || device.logical_shape() != host.logical_shape()
        || device.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        return false;
    }
    if(final_layout == tt::tt_metal::Layout::TILE && ggml_metalium_write_input_tilized_on_device(host, device, final_type)) {
        g_metalium_input_in_place_writes++;
        return true;
    }
    if(metalium_write_input_pages(host, device, final_type, final_layout)) {
        g_metalium_input_in_place_writes++;
        return true;
    }
    const tt::tt_metal::TensorSpec& spec = device.tensor_spec();
    ttnn::Tensor laid_out;
    switch(final_type) {
        case tt::tt_metal::DataType::BFLOAT16:
            laid_out = ttnn::Tensor::from_span(tt::tt_metal::host_buffer::get_as<bfloat16>(host), spec);
            break;
        case tt::tt_metal::DataType::FLOAT32:
            laid_out = ttnn::Tensor::from_span(tt::tt_metal::host_buffer::get_as<float>(host), spec);
            break;
        case tt::tt_metal::DataType::UINT32:
            laid_out = ttnn::Tensor::from_span(tt::tt_metal::host_buffer::get_as<uint32_t>(host), spec);
            break;
        case tt::tt_metal::DataType::INT32:
            laid_out = ttnn::Tensor::from_span(tt::tt_metal::host_buffer::get_as<int32_t>(host), spec);
            break;
        default:
            return false;
    }
    ttnn::copy_to_device(laid_out, device);
    g_metalium_input_in_place_writes++;
    return true;
}

void metalium_upload_index_page(ttnn::MeshDevice * device, std::vector<int32_t> values, const ttnn::Shape & shape,
                                std::shared_ptr<ttnn::Tensor> & slot)
{
    ttnn::Tensor page(tt::tt_metal::HostBuffer(std::move(values)), shape, tt::tt_metal::DataType::INT32, tt::tt_metal::Layout::ROW_MAJOR);
    if(slot != nullptr && g_metalium_trace_enabled && !g_metalium_trace_capturing &&
       metalium_write_input_in_place(page, *slot, tt::tt_metal::DataType::INT32, tt::tt_metal::Layout::ROW_MAJOR)) {
        return;
    }
    page = page.to_device(device);
    GGML_ASSERT(page.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
                page.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM);
    if(slot == nullptr) {
        slot = std::make_shared<ttnn::Tensor>(std::move(page));
        return;
    }
    GGML_ASSERT(slot->logical_shape() == page.logical_shape() && slot->dtype() == page.dtype() && slot->layout() == page.layout());
    ttnn::copy(page, *slot);
}


// The [K, N] (ggml order; a stack's per expert) a chip holds of a weight leaf in its one device store: its upload, the
// DRAM-sharded, split-K or expert-stack form built from it, or its GGUF records. nullopt without exactly one store.
std::optional<std::array<int64_t, 2>> metalium_weight_store_held(const ggml_tensor_extra_metalium * meta, int64_t ne0,
                                                                        int64_t ne1) {
    if(meta != nullptr && meta->moe_compute != nullptr && meta->tensor == nullptr && meta->dram_sharded == nullptr &&
       meta->split_k == nullptr && meta->expert_stack == nullptr && meta->gguf == nullptr) {
        // an expert stack whose tiles live in its MoE layer's moe_compute weights: the [K, N] a chip held when they were
        // packed (each chip's share of a tensor-parallel split), which a reader outside the claim gets back
        const ggml_metalium_moe_compute_weights & w = *meta->moe_compute;
        const int64_t h = 32 * int64_t{w.shape.hidden_tiles}, f = 32 * int64_t{w.share_tiles};
        for(size_t i = 0; i < w.stacks.size(); ++i) {
            if(w.stacks[i] != nullptr && w.stacks[i]->extra == meta) {
                return i == 2 ? std::array<int64_t, 2>{f, h} : std::array<int64_t, 2>{h, (i == 0 && w.fused ? 2 : 1) * f};
            }
        }
        return std::nullopt;
    }
    if(meta == nullptr || (meta->tensor != nullptr) + (meta->dram_sharded != nullptr) + (meta->split_k != nullptr) +
                          (meta->expert_stack != nullptr) + (meta->gguf != nullptr) != 1) {
        return std::nullopt;
    }
    if(meta->tensor != nullptr) {
        const ttnn::Shape & shape = meta->tensor->logical_shape();
        return std::array<int64_t, 2>{shape[3], shape[2]};
    }
    if(meta->dram_sharded != nullptr) {
        const ttnn::Shape & shape = meta->dram_sharded->logical_shape();   // [1, 1, K, N]: the upload transposed
        return std::array<int64_t, 2>{shape[2], shape[3]};
    }
    if(meta->split_k != nullptr) {
        const ttnn::Shape & shape = meta->split_k->logical_shape();   // [1, S, N, K / S]
        return std::array<int64_t, 2>{shape[1] * shape[3], shape[2]};
    }
    if(meta->expert_stack != nullptr) {
        // [1, E, K' / s, N' s]: the extent and fold of ggml_metalium_expert_stack_geometry_for, whichever fold it holds
        const ttnn::Shape & shape = meta->expert_stack->logical_shape();
        for(bool fold_on_device : {true, false}) {
            const ggml_metalium_expert_stack_geometry g = ggml_metalium_expert_stack_geometry_for(ne0, ne1, fold_on_device);
            if((int64_t) shape[2] == g.k / g.fold && (int64_t) shape[3] == g.n * g.fold) {
                return std::array<int64_t, 2>{ne0, ne1};
            }
        }
        return std::array<int64_t, 2>{shape[2], shape[3]};
    }
    return std::array<int64_t, 2>{meta->gguf->k_held != 0 ? meta->gguf->k_held : meta->gguf->plan->k, meta->gguf->plan->n};
}

// A weight split at upload holds one device store of its chip's shard (`held_ne`), which metalium_tp_bind_weight reads.
static void metalium_tp_check_split_store(const ggml_tensor * tensor, const ggml_tensor_extra_metalium * meta,
                                          const std::array<int64_t, GGML_MAX_DIMS> & held_ne) {
    const std::optional<std::array<int64_t, 2>> held = metalium_weight_store_held(meta, held_ne[0], held_ne[1]);
    if(!held || (*held)[0] != held_ne[0] || (*held)[1] != held_ne[1]) {
        GGML_ABORT("metalium: '%s', split by GGML_METALIUM_TP at upload, holds %s", tensor->name,
                   held ? "a device store that is not its chip's shard" : "no single device store");
    }
}

// A head role is sized (get_alloc_size) before its layer's per-head tensors exist, at the even tile share; its layer's heads
// may place it otherwise (KV heads repeated over the chips, query heads the chips do not divide kept whole). The buffer's
// device charge takes the difference, which a device that cannot hold it refuses here: an upload cannot fail.
static void metalium_tp_charge_placement(ggml_backend_metalium_buffer_context * bufctx, ggml_tensor_extra_metalium * meta,
                                         const ggml_tensor * tensor, const ggml_metalium_tp_upload & upload) {
    if(!g_tp_switch) {
        return;
    }
    const ggml_metalium_mesh_shape mesh = {bufctx->device->shape()[0], bufctx->device->shape()[1]};
    const bool dense = metalium_dense_beside_expert_stacks(tensor);
    const int64_t extra = static_cast<int64_t>(metalium_weight_chip_bytes(bufctx->device.get(), tensor, upload, dense)) -
        static_cast<int64_t>(metalium_weight_chip_bytes(bufctx->device.get(), tensor,
                                                        ggml_metalium_tp_upload_placement(tensor->name, tensor->ne, mesh, metalium_tp_policy(bufctx->device.get())),
                                                        dense));
    if(extra != meta->tp_extra_charge) {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        const int64_t more = extra - meta->tp_extra_charge;
        const size_t capacity = metalium_buffer_capacity_bytes(*bufctx->device);
        const size_t held = metalium_buffer_bytes_held_locked(bufctx->device.get());
        if(more > 0 && held + static_cast<size_t>(more) > capacity) {
            GGML_ABORT("metalium: GGML_METALIUM_TP places '%s' by its layer's heads at %lld B a chip more than its buffer was sized "
                "for before those heads were known; the device's buffers hold %zu of the %zu B it leaves them", tensor->name,
                (long long) extra, held, capacity);
        }
        bufctx->ggml_buffer_size_bytes = static_cast<size_t>(static_cast<int64_t>(bufctx->ggml_buffer_size_bytes) + more);
        meta->tp_extra_charge = extra;
    }
}

void metalium_upload_bf16_rows(ttnn::MeshDevice * device, std::vector<bfloat16> values, const ttnn::Shape & shape,
                               std::shared_ptr<ttnn::Tensor> & slot)
{
    ttnn::Tensor rows(tt::tt_metal::HostBuffer(std::move(values)), shape, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR);
    if(slot != nullptr && g_metalium_trace_enabled && !g_metalium_trace_capturing &&
       metalium_write_input_in_place(rows, *slot, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR)) {
        return;
    }
    rows = rows.to_device(device);
    if(slot == nullptr) {
        slot = std::make_shared<ttnn::Tensor>(std::move(rows));
        return;
    }
    GGML_ASSERT(slot->logical_shape() == rows.logical_shape() && slot->dtype() == rows.dtype() && slot->layout() == rows.layout());
    ttnn::copy(rows, *slot);
}

// A write into a weight leaf (an upload in place, a clear) drops the tiles kept from it, and every trace that read its
// buffer goes (a replay reads the kept tiles at their addresses); the next pass makes them from the new values.
static void metalium_drop_kept_tiles(ggml_tensor_extra_metalium * meta, const ggml_backend_metalium_buffer_context * bufctx)
{
    if(meta == nullptr || meta->kept_tiles.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        metalium_trace_release_buffer(bufctx);
    }
    meta->kept_tiles.clear();
}

static bool metalium_write_part_in_place(ggml_backend_buffer_t buffer, ggml_tensor * tensor, size_t offset, size_t size);

void ggml_backend_metalium_buffer_set_tensor_impl(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size)
{
    // Here's the general logic of set_tensor
    // 1. Make a flat buffer and copy the data into it
    //    - If the data is quantized, convert it to BFLOAT16
    //    - Try to directly copy the data if it is already in the correct format
    // 2. Create a TT tensor from the flat buffer as ROW_MAJOR. Send it to the device and tile it
    // 3. If the data is quantized, pack its type's block-float store on the host instead and send that
    GGML_ASSERT(tensor->extra != NULL);

    ggml_backend_metalium_buffer_context * bufctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    GGML_ASSERT(bufctx != NULL);
    ggml_type ggtype = tensor->type;
    ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *)tensor->extra;
    metalium_drop_kept_tiles(meta, bufctx);
    if(ggtype == GGML_TYPE_F32 && ggml_is_vector(tensor)) {
        if(offset == 0 && size == ggml_nbytes(tensor)) {
            const float * values = static_cast<const float *>(data);
            std::vector<float> shadow(values, values + size / sizeof(float));
            if(shadow != meta->f32_vector_shadow) {
                meta->f32_vector_shadow = std::move(shadow);
                metalium_attention_sink_refresh(meta, bufctx->device.get());
                if(meta->f32_vector_exact != nullptr) {
                    metalium_f32_vector_exact_fill(meta, *meta->f32_vector_exact);
                }
            }
        } else {
            // A partial write leaves the values unknown until the next whole upload or a readback.
            meta->f32_vector_shadow.clear();
        }
    }

    // Row-folded store owns its own whole-row scatter path (supports nonzero offsets).
    if(meta->is_row_folded()) {
        ggml_backend_metalium_set_tensor_folded(bufctx, tensor, meta, data, offset, size);
        return;
    }

    if(metalium_kv_state(tensor) != nullptr) {
        // A whole flat alias re-uploads the root; any other range is state IO over the rows or elements it covers.
        if(metalium_upload_kv_tensor(bufctx->device.get(), tensor, data, offset, size)) {
            return;
        }
        metalium_write_kv_range(bufctx->device.get(), tensor, data, offset, size);
        return;
    }
    if(meta->prefill_attention_mask) {
        // A whole upload of a contiguous [n_kv, rows, 1, streams] mask is summarized for the prefill SDPA; anything else leaves the
        // summary invalid and the node runs the full mask.
        meta->prefill_mask_block_map.reset();
        meta->prefill_mask_block_map_chunks = {0, 0};
        meta->prefill_mask_form = {};
        if(offset == 0 && size == ggml_nbytes(tensor) && ggml_is_contiguous(tensor) &&
           (ggtype == GGML_TYPE_F16 || ggtype == GGML_TYPE_F32)) {
            const auto n_kv = static_cast<uint32_t>(tensor->ne[0]);
            const auto rows = static_cast<uint32_t>(tensor->ne[1]);
            const auto heads = static_cast<uint32_t>(tensor->ne[2]);
            const auto streams = static_cast<uint32_t>(tensor->ne[3]);
            meta->prefill_mask_form = ggtype == GGML_TYPE_F16
                ? ggml_metalium_prefill_mask_form_f16(static_cast<const uint16_t *>(data), n_kv, rows, heads, streams)
                : ggml_metalium_prefill_mask_form_f32(static_cast<const float *>(data), n_kv, rows, heads, streams);
        }
    }
    if(meta->attention_mask) {
        // The proof reads the shadow. A write at an offset or short of the tensor leaves no shadow and uploads like any plain leaf.
        if(offset != 0 || size != ggml_nbytes(tensor)) {
            meta->attention_mask_shadow.clear();
        } else {
            const int64_t count = ggml_nelements(tensor);
            meta->attention_mask_shadow.resize(static_cast<size_t>(count));
            if(ggtype == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(data), meta->attention_mask_shadow.data(), count);
            } else {
                GGML_ASSERT(ggtype == GGML_TYPE_F32);
                std::memcpy(meta->attention_mask_shadow.data(), data, size);
            }
        }
    }
    // A contiguous view of a plain contiguous leaf (llama's state IO through k_stream / v_stream) writes the leaf's bytes at the
    // view's offset.
    if(tensor->view_src != nullptr && tensor->view_src->extra != nullptr && tensor->type == tensor->view_src->type &&
       (ggml_blck_size(ggtype) == 1 || ttggml::kv_quant_type(ggtype)) && ggml_is_contiguous(tensor) &&
       ggml_is_contiguous(tensor->view_src)) {
        ggml_backend_metalium_buffer_set_tensor_impl(buffer, tensor->view_src, data, tensor->view_offs + offset, size);
        return;
    }
    // Part of a plain contiguous leaf: overlay the host staging copy of the whole tensor and upload the whole copy. A whole write
    // drops the copy; the next part seeds it from the device copy.
    const bool whole = offset == 0 && size == ggml_nbytes(tensor);
    const ggml_metalium_experts_stack * file_stack = metalium_file_stack(tensor);
    if(file_stack != nullptr) {
        if(!whole || bufctx->device->num_devices() != 1 || !ggml_metalium_encoded_type(ggtype)) {
            GGML_ABORT("metalium: the experts file cannot replace '%s': %s", tensor->name,
                       !whole ? "it is uploaded in pieces" : bufctx->device->num_devices() != 1 ? "it goes to several chips" : "it is not quantized");
        }
        metalium_file_stack_check(tensor, *file_stack, data, size);
#ifndef GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES
        if(file_stack->scales != nullptr) {
            metalium_file_stack_abort(tensor, "this build's tt-metal has no scale factors in moe_compute (expert_scales)");
        }
#endif
#ifndef GGML_METALIUM_HAVE_MOE_COMPUTE_BFP8
        if(file_stack->store == ggml_metalium_store::bfloat8_b) {
            metalium_file_stack_abort(tensor, "this build's tt-metal has no 8-bit expert step (BFLOAT8_B weights in moe_compute)");
        }
#endif
    }
    if(whole) {
        // Until a step judges it, a persistent F32 leaf keeps the bytes of a whole upload, which its device copy holds as BF16, and
        // a persistent Q8_0 / Q4_0 leaf (a KV cache's records are made from them) the bytes its block-float copy rounds.
        const bool unjudged = (ggtype == GGML_TYPE_F32 || ttggml::kv_quant_type(ggtype)) && metalium_persistent_leaf(tensor) == tensor &&
            !meta->shown_kind.has_value();
        if(unjudged) {
            meta->staged_host_bytes.assign(static_cast<const std::byte *>(data), static_cast<const std::byte *>(data) + size);
        } else {
            meta->staged_host_bytes.clear();
        }
    } else if(tensor->view_src == NULL && ggml_is_contiguous(tensor)) {
        GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
        if(ggml_metalium_stack_only_packed(meta) && ggml_metalium_expert_records(tensor)) {
            ggml_metalium_moe_compute_restore(meta);   // the records the rest of the leaf is read from
        }
        switch(ggml_metalium_partial_write_policy(!meta->staged_host_bytes.empty(),
                ggml_metalium_device_holds_leaf(meta->tensor != nullptr,
                    meta->is_expert_stack() || meta->is_dram_sharded() || meta->is_split_k(), meta->gguf != nullptr), ggtype,
                meta->gguf != nullptr && metalium_gguf_readback_refusal(meta) == nullptr)) {
            case ggml_metalium_partial_write::seed_from_device: {
                // read into its own vector: a staging copy of the whole size would answer the readback itself
                std::vector<std::byte> seed(ggml_nbytes(tensor));
                buffer->iface.get_tensor(buffer, tensor, seed.data(), 0, seed.size());
                meta->staged_host_bytes = std::move(seed);
                break;
            }
            case ggml_metalium_partial_write::overlay:
                meta->staged_host_bytes.resize(ggml_nbytes(tensor));
                break;
            case ggml_metalium_partial_write::refuse:
                GGML_ABORT("metalium: set_tensor of part of '%s' (%s): the device copy cannot seed a %s staging copy",
                    tensor->name, ggml_type_name(ggtype), ggml_type_name(ggtype));
        }
        std::memcpy(meta->staged_host_bytes.data() + offset, data, size);
        if(metalium_write_part_in_place(buffer, tensor, offset, size)) {
            return;
        }
        data = meta->staged_host_bytes.data();
        offset = 0;
        size = ggml_nbytes(tensor);
    }
    GGML_ASSERT(offset == 0);
    if(ggml_metalium_stack_only_packed(meta)) {
        ggml_metalium_moe_compute_restore(meta);   // a captured trace would go on reading the layer's packed weights
    }

    // GGML_METALIUM_TP: a weight split at upload goes up as each chip's shard of the converted host rows
    const ggml_metalium_tp_upload tp = metalium_tp_upload(bufctx->device.get(), tensor);
    const bool tp_split = tp.state != ggml_metalium_split_state{};
    const ggml_metalium_mesh_shape tp_mesh = {bufctx->device->shape()[0], bufctx->device->shape()[1]};
    const std::array<int64_t, GGML_MAX_DIMS> held_ne = ggml_metalium_tp_local_ne(tensor, tp.state, tp_mesh);
    if(g_debug_flags.print_fit && whole && tensor->view_src == nullptr && buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        const char * store = metalium_gguf_store(tensor, *bufctx->device, tp) ? "GGUF"
            : ggml_metalium_block_float_type(ggtype)
                ? ggml_metalium_store_name(file_stack != nullptr ? file_stack->store
                                                                 : metalium_block_float_store(ggtype, metalium_dense_beside_expert_stacks(tensor)))
            : ggml_type_name(ggtype);
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium: weight '{}' {} [{}, {}, {}] held [{}, {}, {}] {} as {}: {:.3f} MiB a chip", tensor->name,
                     ggml_type_name(ggtype), tensor->ne[0], tensor->ne[1], tensor->ne[2], held_ne[0], held_ne[1], held_ne[2],
                     tp_split ? "split" : "whole", store,
                     metalium_weight_chip_bytes(bufctx->device.get(), tensor, tp, metalium_dense_beside_expert_stacks(tensor)) /
                         1048576.0);
    }

    // A weight held as its GGUF records is packed and placed for the native op, not dequantized; split at upload, each chip's
    // shard of its blocks.
    if(metalium_gguf_store(tensor, *bufctx->device, tp)) {
        if(size == ggml_nbytes(tensor) && tensor->view_src == NULL) {
            if(ggml_metalium_keeps_set_bytes(ggtype, buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                const std::byte * bytes = static_cast<const std::byte *>(data);
                meta->set_bytes.assign(bytes, bytes + size);
            }
            const ggml_type records = *metalium_tensor_gguf_records(tensor, true);
            std::vector<uint8_t> repacked;
            meta->gguf_tq1_0_inexact = records != ggtype &&
                !gguf_tq1_0_is_canonical(static_cast<const uint8_t *>(data), ggml_nelements(tensor) / ggml_blck_size(ggtype));
            if(records != ggtype) {  // TQ1_0 under TQ2_0
                repacked.resize(ggml_row_size(records, tensor->ne[0]) * ggml_nrows(tensor));
                gguf_tq1_0_to_tq2_0(static_cast<const uint8_t *>(data), ggml_nelements(tensor) / ggml_blck_size(ggtype),
                                    repacked.data());
                data = repacked.data();
            }
            // a K shard short of whole decoder groups: each row's blocks, then zero blocks to the records' K
            const int64_t records_k = gguf_records_k(records, held_ne[0]);
            std::vector<std::vector<uint8_t>> shards;
            std::vector<const void *> chips = {data};
            if(tp_split) {  // each chip's shard on its own thread
                shards.resize(static_cast<size_t>(tp_mesh.rows) * tp_mesh.cols);
                metalium_host_parallel(shards.size(), 1, [&](size_t first, size_t last) {
                    for(size_t i = first; i < last; i++) {
                        const std::array<uint32_t, 2> coord = {static_cast<uint32_t>(i / tp_mesh.cols), static_cast<uint32_t>(i % tp_mesh.cols)};
                        shards[i] = ggml_metalium_tp_shard_blocks(static_cast<const uint8_t *>(data), tensor->ne[0],
                            tensor->ne[1], tensor->ne[2], ggml_blck_size(records), ggml_type_size(records), tp, tp_mesh, coord);
                        if(records_k != held_ne[0]) {
                            const size_t row = ggml_row_size(records, held_ne[0]), padded_row = ggml_row_size(records, records_k);
                            const size_t rows = static_cast<size_t>(held_ne[1] * held_ne[2]);
                            std::vector<uint8_t> padded(rows * padded_row, 0);
                            for(size_t r = 0; r < rows; r++) {
                                std::memcpy(padded.data() + r * padded_row, shards[i].data() + r * row, row);
                            }
                            shards[i] = std::move(padded);
                        }
                    }
                });
                chips.clear();
                for(const std::vector<uint8_t> & shard : shards) {
                    chips.push_back(shard.data());
                }
            }
            GGML_ASSERT(records_k == held_ne[0] || (tp_split && records_k > held_ne[0]));
            const ttggml::gguf_linear_weight * held = meta->gguf.get();
            if(held != nullptr && held->plan->type == records && held->plan->n == held_ne[1] && held->plan->k == records_k &&
               held->experts == held_ne[2]) {
                // the same records again: written in place, so a captured trace reads the new weight
                ttggml::gguf_linear_write(*held, chips, held_ne[1], records_k, held_ne[2], tensor->name,
                                          static_cast<unsigned>(metalium_upload_threads()));
            } else {
                ttggml::gguf_linear_weight uploaded = ttggml::gguf_linear_upload(
                    bufctx->device.get(), records, chips, held_ne[1], records_k, held_ne[2], tensor->name,
                    static_cast<unsigned>(metalium_upload_threads()), metalium_gguf_collector_share(bufctx->device.get()),
                    metalium_gguf_prep_split(bufctx->device.get()));
                uploaded.k_held = records_k != held_ne[0] ? static_cast<uint32_t>(held_ne[0]) : 0;
                meta->gguf = std::make_shared<const ttggml::gguf_linear_weight>(std::move(uploaded));
            }
            meta->tp_upload = tp;
            metalium_tp_charge_placement(bufctx, meta, tensor, tp);
            if(tp_split) {
                metalium_tp_check_split_store(tensor, meta, held_ne);
            }
        }
        return;
    }

    // Make sure we are not writing to a view tensor
    if(size != ggml_nbytes(tensor) || (meta->tensor && !metalium_tt_shape_is(*meta->tensor, held_ne))
        || tensor->view_src != NULL) {
        return;
    }

    if(ggml_metalium_keeps_set_bytes(ggtype, buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
        meta->set_bytes.assign(static_cast<const std::byte *>(data), static_cast<const std::byte *>(data) + size);
    }

    // The conversions below read ggml_nelements plain elements of shape ne: pack a strided layout
    // (the scheduler's copy of a view keeps the view's nb) into logical order first.
    std::vector<std::byte> packed;
    if(!ggml_is_contiguous(tensor)) {
        GGML_ASSERT(ggml_blck_size(ggtype) == 1 && "metalium: cannot pack a strided quantized tensor");
        packed.resize(ggml_nelements(tensor) * ggml_type_size(ggtype));
        ggml_metalium_pack_strided_elements(packed.data(), (const std::byte*)data, tensor->ne, tensor->nb, ggml_type_size(ggtype));
        data = packed.data();
        size = packed.size();
    }


    std::optional<tt::tt_metal::HostBuffer> storage;
    std::optional<ttnn::Tensor> fused;   // a quantized weight's block-float store, packed from its blocks and on the device
    tt::tt_metal::DataType intermidiate_type = tt::tt_metal::DataType::BFLOAT16;
    bool tilize = true;
    bool stack_order = false;   // the values are the leaf's expert stack, [.., E, K, N] (ggml_metalium_expert_to_stack_order)
    if(ggtype == GGML_TYPE_F32) {
        // An F32 tensor held FLOAT32 uploads its values as they are, since a consumer cannot recover precision rounded here.
        // Any other F32 tensor is BF16.
        if (ggml2tt_type_for_tensor(tensor, bufctx->device->arch()) == tt::tt_metal::DataType::FLOAT32) {
            storage = host_data_to_tt_host_buffer<float, float>((const float*)data, size / sizeof(float));
            intermidiate_type = tt::tt_metal::DataType::FLOAT32;
        } else {
            storage = host_data_to_tt_host_buffer<float, bfloat16>((const float*)data, size / sizeof(float));
        }
    }
    else if (ggtype == GGML_TYPE_F16) {
        // TT hardware claims to support FP16 but the API does not expose it. For now we use BF16 as it is close enough
        storage = host_data_to_tt_host_buffer<ggml_fp16_t, bfloat16>((const ggml_fp16_t*)data, size / sizeof(ggml_fp16_t));
    }
    else if (ggtype == GGML_TYPE_BF16) {
        storage = host_data_to_tt_host_buffer<ggml_bf16_t, bfloat16>((const ggml_bf16_t*)data, size / sizeof(ggml_bf16_t));
    }
    else if (ggtype == GGML_TYPE_I32) {
        storage = host_data_to_tt_host_buffer<int, uint32_t>((const int*)data, size / sizeof(int));
        intermidiate_type = tt::tt_metal::DataType::UINT32;
        tilize = false; // Integer tensors are indices - operations will want them untiled
    }
    else if (ggtype == GGML_TYPE_I64) {
        // I64 reaches the device as SET_ROWS row ids alone: held narrowed to the I32 index form, an id outside [0, 2^32) as
        // 2^32 - 1, which the row scatter skips.
        const int64_t * ids = static_cast<const int64_t *>(data);
        std::vector<uint32_t> narrowed(size / sizeof(int64_t));
        for(size_t i = 0; i < narrowed.size(); i++) {
            narrowed[i] = ids[i] >= 0 && ids[i] <= (int64_t) UINT32_MAX ? static_cast<uint32_t>(ids[i]) : UINT32_MAX;
        }
        storage = tt::tt_metal::HostBuffer(std::move(narrowed));
        intermidiate_type = tt::tt_metal::DataType::UINT32;
        tilize = false;
    }
    else if (ggml_metalium_encoded_type(ggtype)) {
        intermidiate_type = tt::tt_metal::DataType::FLOAT32;
        // The block-float store's rounding and packing happen on the host in one pass: the tiles are the bytes the device's truncating
        // packer makes of a pre-rounded row, written once at the store's size. A weight that uploads as its expert stack is put in
        // the stack's packing order, experts in parallel; a leaf that holds its ggml order keeps it.
        const ggml_metalium_admission & admission = bufctx->dev_ctx->admission;
        ggml_tensor chip = *tensor;   // a split stack's order is its chip's shard's
        std::copy(held_ne.begin(), held_ne.end(), chip.ne);
        stack_order = (meta->tensor == nullptr || meta->is_expert_stack()) &&
            ggml_metalium_uploads_expert_stack(&chip, buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                metalium_mul_mat_id_refusal(admission) == nullptr, metalium_mul_mat_id_fold_refusal(admission) == nullptr);
        // A block-float store, not a trace input written in place: packed from the blocks, each chip's shard under TP.
        const tt::tt_metal::DataType store_type = ggml2tt_type_for_tensor(tensor, bufctx->device->arch());
        const bool in_place = g_metalium_trace_enabled && !g_metalium_trace_capturing && !stack_order && meta->tensor != nullptr;
        if (file_stack != nullptr) {
            if (!stack_order) {
                GGML_ABORT("metalium: the experts file cannot replace '%s': the device does not hold it as an expert stack", tensor->name);
            }
            fused = metalium_upload_file_stack(bufctx->device.get(), *file_stack);
            metalium_file_stack_uploaded(*file_stack);
        } else if (!in_place && metalium_block_float_dtype(store_type) && ggml_metalium_tp_host_refusal(tp.state) == nullptr) {
            std::vector<ggml_metalium_shard_image> images;
            int32_t shard_dim = 0;
            if (tp_split) {
                GGML_ASSERT(tensor->ne[3] == 1 && "metalium: GGML_METALIUM_TP uploads a split weight only as 2-D shards of each matrix");
                const ttnn::MeshShape & mesh = bufctx->device->shape();
                for (const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh)) {
                    const ggml_metalium_tp_runs runs = ggml_metalium_tp_runs_of(tensor->ne[0], tensor->ne[1], tp, {mesh[0], mesh[1]},
                                                                                {coord[0], coord[1]});
                    ggml_metalium_shard_image image;
                    image.cols = runs.cols;
                    for (const auto & [first, count] : runs.rows) {
                        for (int64_t r = 0; r < count; ++r) {
                            image.rows.push_back(first < 0 ? -1 : first + r);
                        }
                    }
                    images.push_back(std::move(image));
                }
                shard_dim = tp.state[0].kind == ggml_metalium_axis_split_kind::split ? tp.state[0].dim : tp.state[1].dim;
                if (stack_order) {
                    shard_dim = 5 - shard_dim;   // the stack holds each matrix transposed
                }
            } else {
                images.push_back(ggml_metalium_whole_image(tensor->ne[0], tensor->ne[1]));
            }
            const ttnn::Shape chip_shape({static_cast<uint32_t>(tensor->ne[3]), static_cast<uint32_t>(tensor->ne[2]),
                                          static_cast<uint32_t>(held_ne[1]), static_cast<uint32_t>(held_ne[0])});
            fused = metalium_upload_packed_quantized(bufctx->device.get(), tensor, data, images, chip_shape, store_type, stack_order, shard_dim);
        } else {
            storage = quantized_ggml_data_to_tt_host_buffer<float>(data, tensor);
        }
        if (stack_order && !tp_split && !fused.has_value()) {
            const size_t rows = tensor->ne[1], width = tensor->ne[0];
            const size_t fold = ggml_metalium_sparse_matmul_k_fold(tensor->ne[0], tensor->ne[1]);
            float * values = storage->view_as<float>().data();
            metalium_host_parallel(tensor->ne[2] * tensor->ne[3], 1, [=](size_t first, size_t last) {
                std::vector<float> scratch;
                for (size_t e = first; e < last; ++e) {
                    ggml_metalium_expert_to_stack_order_unrounded(values + e * rows * width, rows, width, scratch, fold);
                }
            });
        }
    }
    else {
        metalium_log(GGML_LOG_LEVEL_ERROR, "Unsupported data type while uploading to device: {}, name '{}', op type: {}\n", ggml_type_name(ggtype), tensor->name, ggml_op_name(tensor->op));
        GGML_ASSERT(false && "Unsupported data type while uploading to device");
    }
    GGML_ASSERT((storage.has_value() || fused.has_value()) && "Failed to convert data to TT storage");

    // Convert GGML shape to TT shape
    ttsl::SmallVector<uint32_t> shape(GGML_MAX_DIMS, 1);
    for(int i = 0; i < GGML_MAX_DIMS; i++) {
        // GGML stores the shape in reverse order
        shape[i] = tensor->ne[GGML_MAX_DIMS - i - 1];
    }
    const ttnn::Shape upload_shape = stack_order && !tp_split ? metalium_expert_stack_shape(ttnn::Shape(shape), true) : ttnn::Shape(shape);

    ttnn::Tensor t = fused.has_value() ? std::move(*fused)
                                       : ttnn::Tensor(std::move(*storage), upload_shape, intermidiate_type, tt::tt_metal::Layout::ROW_MAJOR);

    tt::tt_metal::DataType final_type = ggtype == GGML_TYPE_I64 ? intermidiate_type
                                                                : ggml2tt_type_for_tensor(tensor, bufctx->device->arch());
    // Captured traces read this input at the address of the tensor it already holds: write the new values in place when they fit,
    // instead of uploading a fresh tensor.
    if(!fused.has_value() && g_metalium_trace_enabled && !g_metalium_trace_capturing && !stack_order && meta->tensor != nullptr
        && metalium_write_input_in_place(t, *meta->tensor, final_type,
            tilize ? tt::tt_metal::Layout::TILE : tt::tt_metal::Layout::ROW_MAJOR)) {
        return;
    }
    // A small compute input's first write (no device tensor yet: a fresh graph's input, a new row-bucket shadow's twin) is laid
    // out in tiles on the host into a tensor allocated for it, as later in-place writes are: the device tilize program
    // (metalium_upload_tilized) is built per shape, and a decode K/V bucket's mask takes a new shape at each bucket.
    bool host_tilized = false;
    if(tilize && !fused.has_value() && !tp_split && !stack_order && meta->tensor == nullptr &&
       buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !metalium_block_float_dtype(final_type) &&
       t.dtype() == final_type && !ggml_metalium_input_device_tilize_admits(ggml_nbytes(tensor))) {
        ttnn::Tensor device = ttnn::create_device_tensor(tt::tt_metal::TensorSpec(upload_shape, tt::tt_metal::TensorLayout(final_type,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)), bufctx->device.get());
        if(metalium_write_input_pages(t, device, final_type, tt::tt_metal::Layout::TILE)) {
            // GGML_METALIUM_FIRST_WRITE_VERIFY=1: the device tilize the write replaces runs too; spec and bytes must match
            static const bool verify = ggml_metalium_env_flag("GGML_METALIUM_FIRST_WRITE_VERIFY");
            if(verify) {
                const ttnn::Tensor ref = metalium_upload_tilized(bufctx->device.get(), {t}, final_type, 0);
                const ttnn::Tensor a = device.cpu(), b = ref.cpu();
                const bool same_bytes = final_type == tt::tt_metal::DataType::FLOAT32
                    ? std::ranges::equal(tt::tt_metal::host_buffer::get_as<float>(a), tt::tt_metal::host_buffer::get_as<float>(b),
                                         [](float x, float y) { return std::memcmp(&x, &y, sizeof(x)) == 0; })
                    : std::ranges::equal(tt::tt_metal::host_buffer::get_as<bfloat16>(a), tt::tt_metal::host_buffer::get_as<bfloat16>(b),
                                         [](bfloat16 x, bfloat16 y) { return std::memcmp(&x, &y, sizeof(x)) == 0; });
                if(device.tensor_spec() != ref.tensor_spec() || !same_bytes) {
                    GGML_ABORT("GGML_METALIUM_FIRST_WRITE_VERIFY: '%s' host-tiled first write differs from the device tilize (%s)",
                               tensor->name, device.tensor_spec() != ref.tensor_spec() ? "tensor spec" : "bytes");
                }
            }
            t = std::move(device);
            host_tilized = true;
        }
    }
    if(host_tilized) {
        // laid out above
    } else if(tilize && !fused.has_value()) {
        std::vector<ttnn::Tensor> hosts;
        if(tp_split) {
            if(const char * refusal = ggml_metalium_tp_host_refusal(tp.state)) {
                GGML_ABORT("metalium: set_tensor of '%s': %s", tensor->name, refusal);
            }
            GGML_ASSERT(tensor->ne[3] == 1 && "metalium: GGML_METALIUM_TP uploads a split weight only as 2-D shards of each matrix");
            const ttnn::MeshShape & mesh = bufctx->device->shape();
            // each chip's shard of every matrix of the stack, in stack order when the stack uploads in it
            const ttnn::Shape chip_shape({1, static_cast<uint32_t>(held_ne[2]), static_cast<uint32_t>(held_ne[1]),
                                          static_cast<uint32_t>(held_ne[0])});
            const auto shard = [&](auto element) {
                using T = decltype(element);
                const ttsl::Span<const T> values = tt::tt_metal::host_buffer::get_as<T>(t);
                const size_t rows = held_ne[1], width = held_ne[0];
                for(const auto & coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh)) {
                    std::vector<T> chip_values = ggml_metalium_tp_shard_stack(values.data(), tensor->ne[0], tensor->ne[1],
                        tensor->ne[2], tp, {mesh[0], mesh[1]}, {coord[0], coord[1]});
                    if constexpr(std::is_same_v<T, float>) {
                        if(stack_order) {
                            const size_t fold = ggml_metalium_sparse_matmul_k_fold(width, rows);
                            metalium_host_parallel(held_ne[2], 1, [&](size_t first, size_t last) {
                                std::vector<float> scratch;
                                for(size_t e = first; e < last; ++e) {
                                    ggml_metalium_expert_to_stack_order_unrounded(chip_values.data() + e * rows * width, rows,
                                                                                  width, scratch, fold);
                                }
                            });
                        }
                    }
                    hosts.emplace_back(tt::tt_metal::HostBuffer(std::move(chip_values)),
                        stack_order ? metalium_expert_stack_shape(chip_shape, true) : chip_shape, t.dtype(),
                        tt::tt_metal::Layout::ROW_MAJOR);
                }
            };
            if(t.dtype() == tt::tt_metal::DataType::FLOAT32) {
                shard(float{});
            } else {
                GGML_ASSERT(t.dtype() == tt::tt_metal::DataType::BFLOAT16 && !stack_order);
                shard(bfloat16{});
            }
        } else {
            hosts.push_back(t);
        }
        int32_t shard_dim = !tp_split ? 0
            : tp.state[0].kind == ggml_metalium_axis_split_kind::split ? tp.state[0].dim : tp.state[1].dim;
        if(tp_split && stack_order && shard_dim >= 2) {
            shard_dim = 5 - shard_dim;   // the stack holds each matrix transposed
        }
        t = metalium_block_float_dtype(final_type) ? metalium_upload_packed(bufctx->device.get(), hosts, final_type, shard_dim)
                                                   : metalium_upload_tilized(bufctx->device.get(), hosts, final_type, shard_dim);
    }
    else if(!fused.has_value()) {
        t = t.to_device(bufctx->device.get());
        GGML_ASSERT(t.dtype() == final_type && "Tensor dtype mismatch during tensor creation for row major tensors");
    }

    GGML_ASSERT(t.storage_type() == ttnn::StorageType::DEVICE);
    GGML_ASSERT(t.dtype() == final_type);
    GGML_ASSERT(stack_order ? t.logical_shape() == (tp_split ? metalium_expert_stack_shape(ttnn::Shape({1,
                    static_cast<uint32_t>(held_ne[2]), static_cast<uint32_t>(held_ne[1]), static_cast<uint32_t>(held_ne[0])}), true)
                                                             : upload_shape)
                            : metalium_tt_shape_is(t, held_ne));
    GGML_ASSERT(t.layout() == (tilize ? tt::tt_metal::Layout::TILE : tt::tt_metal::Layout::ROW_MAJOR));
    meta->tp_upload = tp;
    metalium_tp_charge_placement(bufctx, meta, tensor, tp);
    if(!stack_order) {
        ggml_metalium_store_tensor(meta, std::move(t));
    } else {
        // the leaf's expert stack: written into the one a captured trace reads, else replacing the leaf's device copies
        meta->row_folded.reset();
        if(!metalium_write_into_trace_anchor(meta, t, /*stack_order=*/ true, /*in_place=*/ false)) {
            meta->tensor.reset();
            meta->expert_stack = std::make_shared<ttnn::Tensor>(std::move(t));
        }
    }
    if(tp_split) {
        metalium_tp_check_split_store(tensor, meta, held_ne);
    }
}

// The rows of `tensor` a partial read of [offset, offset + size) slices on the device before the host conversion: along the
// outermost dimension above 1, the tile-aligned band of rows or the whole planes, when that is at most half of the tensor.
// Empty when the read converts the whole image: a band over half, a strided layout, a device copy not shaped like the tensor,
// or a block-float band that is not a narrow (ttnn's slice of a clipped band goes through ROW_MAJOR, which a block float cannot take).
struct metalium_read_band { int d; size_t first, last; };
static std::optional<metalium_read_band> metalium_read_band_sliced(const ggml_tensor * tensor, const ttnn::Tensor & device, size_t offset, size_t size)
{
    int d = GGML_MAX_DIMS - 1;
    while(d > 0 && tensor->ne[d] == 1) {
        d--;
    }
    if(d == 0 || !ggml_is_contiguous(tensor) || !ggml_tt_tensors_shape_equal(tensor, device)) {
        return std::nullopt;
    }
    const size_t unit = tensor->nb[d];
    size_t first = offset / unit, last = (offset + size + unit - 1) / unit;
    if(d == 1) {
        first -= first % tt::constants::TILE_HEIGHT;
        last = std::min<size_t>(tensor->ne[1], (last + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT * tt::constants::TILE_HEIGHT);
    }
    if(last <= first || 2 * (last - first) > (size_t) tensor->ne[d]) {
        return std::nullopt;
    }
    if(metalium_block_float_dtype(device.dtype()) &&
       !ggml_metalium_can_narrow_dram_interleaved(device, device.logical_shape().rank() - 1 - d, (uint32_t) first, (uint32_t) (last - first))) {
        return std::nullopt;
    }
    return metalium_read_band{d, first, last};
}

// The tile pages a readback of a plain device tensor copies straight from DRAM to the host when the allocator refuses the
// device route's transient: the tile rows of the image that cover the range. The image is [planes x padded rows, padded
// width] in tiles, one page per tile in row-major tile order, four 16 x 16 faces in row-major face order inside a tile, so a
// band of tile rows is one page range. Empty when the tensor cannot be read that way: strided, a device copy not shaped like
// the tensor, not TILE and interleaved, an unsupported dtype or ggml type, a non-32x32 tile, or a mesh of several devices.
struct metalium_direct_band {
    size_t page_size, width_tiles;     // bytes of one tile page; tiles per tile row of the image
    size_t tile_row_first, tile_rows;  // the covering tile rows of the image
    size_t row_first, row_last;        // the ggml rows [row_first, row_last) the range covers, counted over every plane
    size_t padded_rows;                // rows of one plane in the image
    ggml_metalium_page_conversion conversion;
};
static std::optional<metalium_direct_band> metalium_direct_read_band(const ggml_tensor * tensor, const ttnn::Tensor & device,
                                                                     size_t offset, size_t size, size_t mesh_devices)
{
    using tt::tt_metal::DataType;
    if(size == 0 || offset + size > ggml_nbytes(tensor) || mesh_devices != 1 || !ggml_is_contiguous(tensor) ||
       device.storage_type() != ttnn::StorageType::DEVICE || device.layout() != tt::tt_metal::Layout::TILE ||
       device.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
       !ggml_tt_tensors_shape_equal(tensor, device)) {
        return std::nullopt;
    }
    const DataType dtype = device.dtype();
    if(dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && !metalium_block_float_dtype(dtype)) {
        return std::nullopt;
    }
    const ggml_metalium_page_conversion conversion = ggml_metalium_page_readback_conversion(tensor->type,
        dtype == DataType::BFLOAT16 ? ggml_metalium_page_format::bfloat16 :
        dtype == DataType::FLOAT32  ? ggml_metalium_page_format::float32 : ggml_metalium_page_format::block_float);
    if(conversion == ggml_metalium_page_conversion::none) {
        return std::nullopt;
    }
    const tt::tt_metal::TensorSpec & spec = device.tensor_spec();
    const tt::tt_metal::Tile tile = spec.tile();
    const ttnn::Shape & padded = spec.padded_shape();
    if(padded.rank() < 2 || tile.get_tile_shape() != std::array<uint32_t, 2>{tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH} ||
       tile.get_face_shape() != std::array<uint32_t, 2>{tt::constants::FACE_HEIGHT, tt::constants::FACE_WIDTH} ||
       tile.get_transpose_within_face() || tile.get_transpose_of_faces()) {
        return std::nullopt;
    }
    const size_t planes = (size_t) tensor->ne[2] * tensor->ne[3], padded_rows = padded[-2], padded_width = padded[-1];
    const size_t width_tiles = padded_width / tt::constants::TILE_WIDTH, image_tile_rows = planes * padded_rows / tt::constants::TILE_HEIGHT;
    const tt::tt_metal::Buffer * buffer = device.buffer();
    if(spec.physical_shape().height() != planes * padded_rows || spec.physical_shape().width() != padded_width ||
       buffer->page_size() != spec.compute_page_size_bytes() || buffer->num_pages() != image_tile_rows * width_tiles) {
        return std::nullopt;
    }
    const size_t row_bytes = tensor->nb[1], rows = tensor->ne[1];
    const size_t row_first = offset / row_bytes, row_last = (offset + size + row_bytes - 1) / row_bytes;
    const size_t tile_row_first = (row_first / rows * padded_rows + row_first % rows) / tt::constants::TILE_HEIGHT;
    const size_t tile_row_last = ((row_last - 1) / rows * padded_rows + (row_last - 1) % rows) / tt::constants::TILE_HEIGHT + 1;
    return metalium_direct_band{buffer->page_size(), width_tiles, tile_row_first, tile_row_last - tile_row_first, row_first, row_last, padded_rows,
                                conversion};
}

// The read of `band`: its pages to the host in one transfer, then the covered rows gathered out of the tiles into ggml's
// elements (BF16 as BF16; F32 widened from BF16, copied, or taken from a block float's values), else through floats.
// A block-float band is unpacked to floats first, tile by tile.
static void metalium_read_band_direct(ttnn::MeshDevice * mesh, const ggml_tensor * tensor, const ttnn::Tensor & device,
                                      const metalium_direct_band & band, void * data, size_t offset, size_t size)
{
    using tt::tt_metal::DataType;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    using tt::constants::FACE_HEIGHT;
    using tt::constants::FACE_WIDTH;
    const size_t bytes = band.tile_rows * band.width_tiles * band.page_size;
    std::vector<uint32_t> pages(bytes / sizeof(uint32_t));
    tt::tt_metal::enqueue_read_tensor(mesh->mesh_command_queue(), device.device_storage().get_mesh_tensor(),
        reinterpret_cast<std::byte *>(pages.data()),
        tt::tt_metal::BufferRegion(band.tile_row_first * band.width_tiles * band.page_size, bytes), /*blocking=*/true);
    std::vector<float> unpacked;
    if(device.dtype() == DataType::BFLOAT8_B) {
        unpacked = unpack_bfp8_tiles_into_float_vec(ttsl::make_const_span(pages), /*row_major_output=*/true, /*is_exp_a=*/false, device.tensor_spec().tile());
    } else if(device.dtype() == DataType::BFLOAT4_B) {
        unpacked = unpack_bfp4_tiles_into_float_vec(ttsl::make_const_span(pages), /*row_major_output=*/true, /*is_exp_a=*/false, device.tensor_spec().tile());
    }
    const size_t width = tensor->ne[0], rows = band.row_last - band.row_first, row_bytes = tensor->nb[1];
    const bool whole_rows = offset % row_bytes == 0 && size % row_bytes == 0;
    std::vector<std::byte> covering(whole_rows ? 0 : rows * row_bytes);
    std::byte * out = whole_rows ? static_cast<std::byte *>(data) : covering.data();
    std::vector<float> values(band.conversion == ggml_metalium_page_conversion::elements ? 0 : rows * width);
    const bfloat16 * bf16 = reinterpret_cast<const bfloat16 *>(pages.data());
    const float * f32 = reinterpret_cast<const float *>(pages.data());
    for(size_t i = 0; i < rows; i++) {
        const size_t row = band.row_first + i;
        const size_t image_row = row / tensor->ne[1] * band.padded_rows + row % tensor->ne[1] - band.tile_row_first * TILE_HEIGHT;
        const size_t tiles = image_row / TILE_HEIGHT * band.width_tiles, r = image_row % TILE_HEIGHT;
        float * out_f32 = values.empty() ? reinterpret_cast<float *>(out + i * row_bytes) : values.data() + i * width;
        for(size_t c = 0; c < width; c += FACE_WIDTH) {
            const size_t n = std::min<size_t>(FACE_WIDTH, width - c);
            const size_t tile = (tiles + c / TILE_WIDTH) * TILE_HEIGHT * TILE_WIDTH, cc = c % TILE_WIDTH;
            if(!unpacked.empty()) {
                memcpy(out_f32 + c, unpacked.data() + tile + r * TILE_WIDTH + cc, n * sizeof(float));
                continue;
            }
            const size_t at = tile + r / FACE_HEIGHT * (FACE_HEIGHT * TILE_WIDTH) + cc / FACE_WIDTH * (FACE_HEIGHT * FACE_WIDTH) + r % FACE_HEIGHT * FACE_WIDTH;
            if(device.dtype() == DataType::FLOAT32) {
                memcpy(out_f32 + c, f32 + at, n * sizeof(float));
            } else if(!values.empty() || tensor->type == GGML_TYPE_F32) {
                for(size_t k = 0; k < n; k++) {
                    out_f32[c + k] = static_cast<float>(bf16[at + k]);
                }
            } else {
                memcpy(out + i * row_bytes + c * sizeof(bfloat16), bf16 + at, n * sizeof(bfloat16));
            }
        }
    }
    if(!values.empty()) {
        metalium_floats_to_ggml_rows(tensor->type, values.data(), out, rows, width);
    }
    if(!whole_rows) {
        memcpy(data, covering.data() + (offset - band.row_first * row_bytes), size);
    }
}

// A write of part of a plain input leaf (a BF16 or FP32 tile copy on one device, in the dtype a whole upload gives it)
// rewrites the tile rows the part covers, in place, from the host staging copy; the padding stays zero. False for any other
// leaf, which then uploads whole.
static bool metalium_write_part_in_place(ggml_backend_buffer_t buffer, ggml_tensor * tensor, size_t offset, size_t size)
{
    using tt::tt_metal::DataType;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    using tt::constants::FACE_HEIGHT;
    using tt::constants::FACE_WIDTH;
    auto * bufctx = static_cast<ggml_backend_metalium_buffer_context *>(buffer->context);
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(tensor->extra);
    ttnn::MeshDevice * mesh = bufctx->device.get();
    if(g_metalium_trace_capturing || buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || tensor->op != GGML_OP_NONE ||
       tensor->view_src != nullptr || ggml_is_vector(tensor) || mesh == nullptr || mesh->num_devices() != 1 ||
       meta->tensor == nullptr || meta->tensor.use_count() != 1 || meta->staged_host_bytes.size() != ggml_nbytes(tensor) ||
       meta->trace_anchor || meta->attention_mask || meta->prefill_attention_mask || meta->gguf != nullptr || meta->is_tp_split() ||
       meta->row_folded != nullptr || meta->slot_rows != nullptr || meta->group_rows != nullptr || meta->expert_stack != nullptr ||
       meta->dram_sharded != nullptr || meta->split_k != nullptr || meta->sibling_merged != nullptr || meta->stream_block != nullptr ||
       meta->l1_handoff != nullptr || meta->gdn_heads != nullptr || meta->heads_major != nullptr || meta->streams_rows != nullptr ||
       (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16)) {
        return false;
    }
    const ttnn::Tensor & device = *meta->tensor;
    if(device.storage_type() != ttnn::StorageType::DEVICE || device.dtype() != ggml2tt_type_for_tensor(tensor, mesh->arch()) ||
       (device.dtype() != DataType::BFLOAT16 && device.dtype() != DataType::FLOAT32)) {
        return false;
    }
    const std::optional<metalium_direct_band> band = metalium_direct_read_band(tensor, device, offset, size, mesh->num_devices());
    if(!band.has_value()) {
        return false;
    }
    const bool f32 = device.dtype() == DataType::FLOAT32;
    const size_t element = f32 ? sizeof(float) : sizeof(bfloat16);
    if(band->page_size != TILE_HEIGHT * TILE_WIDTH * element) {
        return false;
    }
    const size_t width = tensor->ne[0], rows = tensor->ne[1], row_bytes = tensor->nb[1];
    const std::byte * image = meta->staged_host_bytes.data();
    std::vector<std::byte> pages(band->tile_rows * band->width_tiles * band->page_size, std::byte{0});
    std::vector<float> values(width);
    for(size_t image_row = band->tile_row_first * TILE_HEIGHT; image_row < (band->tile_row_first + band->tile_rows) * TILE_HEIGHT; image_row++) {
        const size_t plane = image_row / band->padded_rows, r_plane = image_row % band->padded_rows;
        if(r_plane >= rows) {
            continue;   // padding rows stay zero
        }
        const std::byte * src = image + (plane * rows + r_plane) * row_bytes;
        switch(tensor->type) {
            case GGML_TYPE_F32:  memcpy(values.data(), src, width * sizeof(float)); break;
            case GGML_TYPE_F16:  ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), values.data(), width); break;
            default:             ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), values.data(), width); break;
        }
        const size_t local = image_row - band->tile_row_first * TILE_HEIGHT;
        const size_t tiles = local / TILE_HEIGHT * band->width_tiles, r = local % TILE_HEIGHT;
        for(size_t c = 0; c < width; c++) {
            const size_t cc = c % TILE_WIDTH;
            const size_t at = (tiles + c / TILE_WIDTH) * TILE_HEIGHT * TILE_WIDTH + r / FACE_HEIGHT * (FACE_HEIGHT * TILE_WIDTH) +
                              cc / FACE_WIDTH * (FACE_HEIGHT * FACE_WIDTH) + r % FACE_HEIGHT * FACE_WIDTH + cc % FACE_WIDTH;
            if(f32) {
                reinterpret_cast<float *>(pages.data())[at] = values[c];
            } else {
                reinterpret_cast<bfloat16 *>(pages.data())[at] = bfloat16(values[c]);
            }
        }
    }
    tt::tt_metal::enqueue_write_tensor(mesh->mesh_command_queue(), pages.data(), meta->tensor->device_storage().get_mesh_tensor(),
        tt::tt_metal::BufferRegion(band->tile_row_first * band->width_tiles * band->page_size, pages.size()));
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
    return true;
}

// Readbacks by route, for the summary line and the test hook: through the device and from the tile pages after a refusal.
std::atomic<uint64_t> g_metalium_readback_device_routes{0};
std::atomic<uint64_t> g_metalium_readback_page_fallbacks{0};

// A contiguous view of its storage's type is the storage's bytes from view_offs and reads through the storage's partial read.
// Not when the storage's readback is not its device bytes in ggml order (a KV root, a row-folded or row-held store, a
// prefix-stored ARGSORT, an F32 vector whose whole upload stands) or the view leaves in another dtype than its storage.
static bool metalium_view_reads_storage_bytes(const ggml_tensor * tensor, const ggml_tensor * storage, const ggml_tensor_extra_metalium * storage_meta)
{
    return (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE) &&
        ggml_is_contiguous(tensor) && ggml_is_contiguous(storage) && tensor->type == storage->type &&
        (ggml_blck_size(storage->type) == 1 || tensor->view_offs % ggml_type_size(storage->type) == 0) &&
        storage_meta != nullptr && !storage_meta->is_kv_cache() && !storage_meta->is_row_folded() &&
        !storage_meta->row_held && storage_meta->topk_prefix == 0 && storage_meta->f32_vector_shadow.empty() &&
        !ggml_metalium_gdn_view_takes_output_rows(storage, tensor);
}

// [offset, offset + size) of a weight leaf split by GGML_METALIUM_TP at upload: the shard of each chip holding a distinct
// slice read as floats, joined into the leaf's rows and converted to the leaf's type as a whole readback does.
void metalium_read_split_leaf(const ggml_tensor * tensor, void * data, size_t offset, size_t size)
{
    const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
    if(const char * refusal = ggml_metalium_tp_host_refusal(meta->tp_upload.state)) {
        GGML_ABORT("metalium: get_tensor of '%s': %s", tensor->name, refusal);
    }
    GGML_ASSERT(tensor->ne[2] == 1 && tensor->ne[3] == 1 && offset + size <= ggml_nbytes(tensor));
    // the store as each chip holds it: its shard's shape, not the leaf's (realize_ggml_view asserts the leaf's)
    std::shared_ptr<ttnn::Tensor> t = realize_ggml_view_impl(tensor);
    if(t->dtype() != tt::tt_metal::DataType::BFLOAT16 && t->dtype() != tt::tt_metal::DataType::FLOAT32) {
        t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, tt::tt_metal::DataType::BFLOAT16));
    }
    const ttnn::MeshShape & shape = t->device()->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const std::vector<std::array<uint32_t, 2>> reads = ggml_metalium_tp_host_reads(meta->tp_upload.state, mesh);
    std::vector<std::vector<float>> held(reads.size(), std::vector<float>(t->logical_volume()));
    std::vector<const float *> shards;
    for(size_t i = 0; i < reads.size(); i++) {
        if(t->dtype() == tt::tt_metal::DataType::FLOAT32) {
            copy_tt_tensor_to_host_pointer<float>(*t, held[i].data(), GGML_TYPE_F32, reads[i]);
        } else {
            copy_tt_tensor_to_host_pointer<bfloat16>(*t, held[i].data(), GGML_TYPE_F32, reads[i]);
        }
        shards.push_back(held[i].data());
    }
    const std::vector<float> rows = ggml_metalium_tp_unshard_2d(shards, tensor->ne[0], tensor->ne[1], meta->tp_upload, mesh);
    std::vector<std::byte> image(ggml_nbytes(tensor));
    if(tensor->type == GGML_TYPE_F32) {
        memcpy(image.data(), rows.data(), image.size());
    } else if(tensor->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(rows.data(), reinterpret_cast<ggml_bf16_t *>(image.data()), ggml_nelements(tensor));
    } else {
        metalium_floats_to_ggml_rows(tensor->type, rows.data(), image.data(), tensor->ne[1], tensor->ne[0]);
    }
    memcpy(data, image.data() + offset, size);
    g_metalium_readback_device_routes++;
}

// A whole readback whose device route the allocator cannot give a block reads the result's tile pages instead, the same
// bytes, nothing allocated. Not under a capture, and not for a result the pages cannot serve.
static bool metalium_readback_predicted_from_pages(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, const ttnn::Tensor & t,
                                                   void * data, size_t size)
{
    const auto * bufctx = static_cast<const ggml_backend_metalium_buffer_context *>(buffer->context);
    if(g_metalium_trace_capturing || bufctx->device == nullptr || t.storage_type() != ttnn::StorageType::DEVICE ||
       t.layout() != tt::tt_metal::Layout::TILE || size != ggml_nbytes(tensor)) {
        return false;
    }
    ttnn::MeshDevice * mesh = bufctx->device.get();
    const ttnn::Shape & padded = t.padded_shape();
    if(padded.rank() < 2 || padded[-1] == 0) {
        return false;
    }
    const bool block_float = metalium_block_float_dtype(t.dtype());
    const uint64_t element = t.dtype() == tt::tt_metal::DataType::FLOAT32 || t.dtype() == tt::tt_metal::DataType::UINT32 ? 4 : 2;
    const uint64_t rows = padded.volume() / padded[-1], row_bytes = padded[-1] * element;
    const uint64_t tile_pages = block_float ? padded.volume() / (tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH) : 0;
    const uint64_t banks = mesh->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const uint64_t alignment = mesh->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
    const uint64_t largest = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).largest_free_block_bytes;
    if(!ggml_metalium_readback_untilize_refused(rows, row_bytes, tile_pages, tt::constants::TILE_HW * sizeof(bfloat16), banks, alignment, largest)) {
        return false;
    }
    const std::optional<metalium_direct_band> band = metalium_direct_read_band(tensor, t, 0, size, mesh->num_devices());
    if(!band.has_value()) {
        return false;
    }
    metalium_read_band_direct(mesh, tensor, t, *band, data, 0, size);
    g_metalium_readback_page_fallbacks++;
    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: the readback of '{}' ({}) would untilize {} rows of {} B with a largest free DRAM block of {} B per bank "
        "across {} banks; read from its tile pages instead ({} B to the host, nothing allocated)",
        tensor->name, ggml_op_name(tensor->op), rows, row_bytes, largest, banks, band->tile_rows * band->width_tiles * band->page_size);
    return true;
}

// Why the GGUF records of `meta` cannot read back as the GGUF bytes; nullptr when they can.
const char * metalium_gguf_readback_refusal(const ggml_tensor_extra_metalium * meta) {
    if(const char * refusal = gguf_unpack_refusal(meta->gguf->plan->type)) {
        return refusal;
    }
    if(meta->gguf_tq1_0_inexact) {
        return "its TQ1_0 bytes are not in ggml's encoding, so its TQ2_0 records do not give them back";
    }
    return ggml_metalium_tp_host_refusal(meta->tp_upload.state);
}

// The GGUF bytes of a weight held as GGUF records: each chip's records read back and unpacked, a split's K pad dropped and
// its shards joined, TQ1_0 under TQ2_0 encoded back. Exactly the bytes of the last whole upload.
static std::vector<uint8_t> metalium_gguf_read(const ggml_tensor * tensor) {
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
    if(const char * refusal = metalium_gguf_readback_refusal(meta)) {
        GGML_ABORT("metalium: get_tensor of '%s', held as GGUF records: %s", tensor->name, refusal);
    }
    const ttggml::gguf_linear_weight & w = *meta->gguf;
    const ggml_type records = w.plan->type;
    const ttnn::MeshShape & shape = w.records.device()->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const bool split = meta->tp_upload.state != ggml_metalium_split_state{};
    const std::vector<std::array<uint32_t, 2>> reads = split ? ggml_metalium_tp_host_reads(meta->tp_upload.state, mesh)
                                                             : std::vector<std::array<uint32_t, 2>>{{0, 0}};
    std::vector<std::vector<uint8_t>> chips;
    for(const std::array<uint32_t, 2> & coord : reads) {
        std::vector<uint8_t> bytes = ttggml::gguf_linear_unplace(*w.plan, w.experts, metalium_device_shard(w.records, coord).to_vector<uint32_t>());
        if(w.k_held != 0) {  // each row's blocks, then the zero blocks to the records' K
            const size_t padded = ggml_row_size(records, w.plan->k), row = ggml_row_size(records, w.k_held);
            const size_t rows = static_cast<size_t>(w.plan->n) * w.experts;
            for(size_t r = 0; r < rows; r++) {
                std::memmove(bytes.data() + r * row, bytes.data() + r * padded, row);
            }
            bytes.resize(rows * row);
        }
        chips.push_back(std::move(bytes));
    }
    std::vector<uint8_t> image;
    if(split) {
        std::vector<const uint8_t *> shards;
        for(const std::vector<uint8_t> & chip : chips) {
            shards.push_back(chip.data());
        }
        image = ggml_metalium_tp_unshard_blocks(shards, tensor->ne[0], tensor->ne[1], tensor->ne[2], ggml_blck_size(records),
                                                ggml_type_size(records), meta->tp_upload, mesh);
    } else {
        image = std::move(chips[0]);
    }
    if(records != tensor->type) {
        GGML_ASSERT(tensor->type == GGML_TYPE_TQ1_0 && records == GGML_TYPE_TQ2_0);
        std::vector<uint8_t> tq1(ggml_nbytes(tensor));
        gguf_tq2_0_to_tq1_0(image.data(), ggml_nelements(tensor) / ggml_blck_size(records), tq1.data());
        image = std::move(tq1);
    }
    GGML_ASSERT(image.size() == ggml_nbytes(tensor));
    return image;
}

void ggml_backend_metalium_buffer_get_tensor_impl(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size)
{
    GGML_UNUSED(buffer);
    // Here's the general logic of get_tensor
    // 1. Get the TT tensor from the metadata
    // 2. If the TT tensor is quantized, cast it to BFLOAT16
    // 3. Call copy_tt_tensor_to_host_pointer to convert the TT tensor to GGML tensor
    //    - copy_tt_tensor_to_host_pointer internally handles the data type conversion
    GGML_ASSERT(tensor->extra != NULL);
    metalium_scaled_stack_guard(tensor, "it is read back to the host");

    // Row-folded store owns its own whole-row gather path (supports nonzero offsets / sub-ranges).
    {
        ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *)tensor->extra;
        metalium_heads_major_materialize(meta);
        // An op result its graph has not computed holds no device copy, and ggml leaves its bytes undefined until then: it reads as
        // zeros (ggml_backend_graph_copy reads every node before either backend computes it).
        if(tensor->op != GGML_OP_NONE && tensor->view_src == nullptr && !meta->released && meta->tensor == nullptr &&
           meta->row_folded == nullptr && meta->expert_stack == nullptr && meta->dram_sharded == nullptr &&
           meta->split_k == nullptr && meta->kv_cache == nullptr && meta->f32_vector_shadow.empty() && meta->set_bytes.empty() &&
           meta->staged_host_bytes.empty()) {
            memset(data, 0, size);
            return;
        }
        if(meta->is_row_folded()) {
            ggml_backend_metalium_get_tensor_folded(tensor, meta, data, offset, size);
            return;
        }
        // A Q8_0 / Q4_0 leaf not judged yet reads as the bytes it was given, not as its block-float copy.
        if(const ggml_tensor * leaf = ggml_metalium_storage_leaf(tensor); leaf != nullptr && ttggml::kv_quant_type(tensor->type) &&
           tensor->type == leaf->type && ggml_is_contiguous(tensor) && leaf->extra != nullptr) {
            const auto * leaf_meta = static_cast<const ggml_tensor_extra_metalium *>(leaf->extra);
            const size_t at = (tensor == leaf ? 0 : tensor->view_offs) + offset;
            if(leaf_meta->staged_host_bytes.size() == ggml_nbytes(leaf) && at + size <= ggml_nbytes(leaf)) {
                std::memcpy(data, leaf_meta->staged_host_bytes.data() + at, size);
                return;
            }
        }
        // KV cache bytes leave the device as the root's image: a partial range is state IO, a view is the scheduler's
        // layout-preserving copy of a reader operand. A whole-root download reads the device, so pending ranged writes go first.
        // So is a root whose chips hold slices of its heads.
        if(const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(tensor)) {
            if(state->records != nullptr || offset != 0 || size != ggml_nbytes(tensor) || state->placement != ggml_metalium_split_state{} ||
               !ggml_metalium_kv_plan_view(tensor, state->image).flat) {
                metalium_read_kv_range(tensor, data, offset, size);
                return;
            }
            metalium_kv_flush_pending();
        }
    }
    // An F32 vector uploaded whole keeps its F32 values on the host (the attention sinks and RoPE tables read them exactly) and
    // reads back as those values, not as the BF16 device copy rounded back. A device write into the vector drops the shadow
    // first, so a readback is never stale.
    if(tensor->view_src == nullptr && tensor->type == GGML_TYPE_F32 && ggml_is_vector(tensor)) {
        const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
        if(!meta->f32_vector_shadow.empty()) {
            GGML_ASSERT(meta->f32_vector_shadow.size() * sizeof(float) == ggml_nbytes(tensor) &&
                        offset + size <= ggml_nbytes(tensor));
            memcpy(data, reinterpret_cast<const std::byte *>(meta->f32_vector_shadow.data()) + offset, size);
            return;
        }
    }
    // A block-quantized or index leaf, or a view into one, reads the bytes of its last whole write.
    {
        const ggml_tensor * storage = tensor->view_src != nullptr ? tensor->view_src : tensor;
        auto * storage_meta = static_cast<ggml_tensor_extra_metalium *>(storage->extra);
        if(storage_meta != nullptr && !storage_meta->set_bytes.empty()) {
            GGML_ASSERT(tensor->view_offs + offset + size <= storage_meta->set_bytes.size());
            memcpy(data, storage_meta->set_bytes.data() + tensor->view_offs + offset, size);
            return;
        }
        if(ggml_metalium_stack_only_packed(storage_meta) && ggml_metalium_expert_records(storage)) {
            ggml_metalium_moe_compute_restore(storage_meta);   // records that live in the layer's moe_compute weights
        }
        // a weights buffer keeps no host copy: the records read back
        if(storage_meta != nullptr && storage_meta->gguf != nullptr) {
            const std::vector<uint8_t> image = metalium_gguf_read(storage);
            GGML_ASSERT(tensor->view_offs + offset + size <= image.size());
            memcpy(data, image.data() + tensor->view_offs + offset, size);
            return;
        }
        // a weight split at upload: its chips' shards joined; a view of it reads its byte range of the leaf below
        if(storage_meta != nullptr && storage_meta->is_tp_split()) {
            if(tensor == storage) {
                metalium_read_split_leaf(tensor, data, offset, size);
                return;
            }
            if(!metalium_view_reads_storage_bytes(tensor, storage, storage_meta)) {
                GGML_ABORT("metalium: get_tensor of '%s': a view of '%s', which GGML_METALIUM_TP holds as one shard per chip, "
                           "reads back only as a byte range of it", tensor->name, storage->name);
            }
        }
    }
    // A graph output whose rows its pass copied (metalium_stage_output_rows): one read of them, widened to F32 on the host.
    // Rows padded to whole tiles are read into a scratch and their values taken from it.
    {
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
        const std::shared_ptr<ttnn::Tensor> rows = meta->readback_rows;
        const bool bf16 = rows != nullptr && rows->dtype() == tt::tt_metal::DataType::BFLOAT16;
        const uint64_t width = rows != nullptr ? rows->logical_shape()[-1] : 0;
        const uint64_t n_rows = width != 0 ? rows->logical_shape().volume() / width : 0;
        if(rows != nullptr && tensor->view_src == nullptr && meta->readback_rows_of == meta->tensor.get() && !meta->row_held &&
           meta->held_rotation == 0 && offset == 0 && size == ggml_nbytes(tensor) && ggml_is_contiguous(tensor) &&
           (tensor->type == GGML_TYPE_F32 || (bf16 && tensor->type == GGML_TYPE_BF16)) &&
           n_rows * (uint64_t) tensor->ne[0] == (uint64_t) ggml_nelements(tensor) &&
           (width == (uint64_t) tensor->ne[0] || width == (uint64_t) GGML_PAD(tensor->ne[0], tt::constants::TILE_WIDTH))) {
            auto & queue = rows->device()->mesh_command_queue();
            // GGML_METALIUM_TRACE_STATS splits the read: the device's pass first, then the copy and the widen alone
            const bool timed_rows = g_debug_flags.print_trace_stats;
            metalium_host_phases & h = g_metalium_host_phases;
            metalium_host_phases::clock::time_point t0{}, t1{}, t2{};
            if(timed_rows) {
                t0 = metalium_host_phases::clock::now();
                tt::tt_metal::distributed::Finish(queue);
                t1 = metalium_host_phases::clock::now();
            }
            if(width != (uint64_t) tensor->ne[0]) {
                const size_t element = bf16 ? sizeof(bfloat16) : sizeof(float);
                thread_local std::vector<std::byte> padded;
                padded.resize(n_rows * width * element);
                ttnn::copy_to_host(queue, *rows, padded.data());
                if(timed_rows) t2 = metalium_host_phases::clock::now();
                const size_t out_element = ggml_type_size(tensor->type);
                for(uint64_t r = 0; r < n_rows; r++) {
                    const std::byte * from = padded.data() + r * width * element;
                    std::byte * to = static_cast<std::byte *>(data) + r * tensor->ne[0] * out_element;
                    if(bf16 && tensor->type == GGML_TYPE_F32) {
                        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(from), reinterpret_cast<float *>(to), tensor->ne[0]);
                    } else {
                        std::memcpy(to, from, tensor->ne[0] * out_element);
                    }
                }
            } else if(bf16 && tensor->type == GGML_TYPE_F32) {
                ttnn::copy_to_host(queue, *rows, static_cast<std::byte *>(data) + size / 2);
                if(timed_rows) t2 = metalium_host_phases::clock::now();
                ggml_metalium_widen_bf16_in_place(static_cast<float *>(data), ggml_nelements(tensor));
            } else {
                ttnn::copy_to_host(queue, *rows, static_cast<std::byte *>(data));
                if(timed_rows) t2 = metalium_host_phases::clock::now();
            }
            if(timed_rows) {
                const auto t3 = metalium_host_phases::clock::now();
                h.rows_wait_ns += metalium_host_phases::ns(t0, t1);
                h.rows_copy_ns += metalium_host_phases::ns(t1, t2);
                h.rows_widen_ns += metalium_host_phases::ns(t2, t3);
            }
            g_metalium_readback_device_routes++;
            return;
        }
    }
    // A view of a plain storage is the storage's bytes from view_offs: a contiguous view of the storage's type reads its range
    // through the storage's own partial read below, never realized in the realizer's flat form. A view without a device plan
    // (the scheduler's copy of a refused op's operand) takes the same ranged read: the host copy carries the view's strides.
    if(tensor->view_src != nullptr && metalium_kv_root(tensor) == nullptr) {
        const ggml_tensor * storage = tensor->view_src;
        const ggml_tensor_extra_metalium * storage_meta = static_cast<const ggml_tensor_extra_metalium *>(storage->extra);
        const bool unplanned = metalium_plan_view_realization(tensor) != MetaliumViewRealization::realizable;
        const bool byte_range = metalium_view_reads_storage_bytes(tensor, storage, storage_meta);
        // A planned VIEW of whole rows whose range the storage's read would serve from the whole image (over half of the rows) is
        // realized instead: the realizer narrows its rows on the device and the readback converts the rows, not every element.
        // A view of the whole storage and a view of a block-float storage stay here (a block float's row slice has no ROW_MAJOR form).
        const bool realize_rows = byte_range && !unplanned && tensor->op == GGML_OP_VIEW && storage_meta->tensor != nullptr &&
            !storage_meta->is_tp_split() &&
            !metalium_block_float_dtype(storage_meta->tensor->dtype()) &&
            ggml_nbytes(tensor) < ggml_nbytes(storage) && tensor->view_offs % storage->nb[1] == 0 && ggml_nbytes(tensor) % storage->nb[1] == 0 &&
            !metalium_read_band_sliced(storage, *storage_meta->tensor, tensor->view_offs + offset, size).has_value();
        if((unplanned || byte_range) && !realize_rows) {
            // The device holds a quantized storage as a block float and re-quantizes it on readback: the CPU consumer would compute on
            // different weight bytes than a CPU-only run. Refused until calibrated.
            if(unplanned && ggml_blck_size(storage->type) != 1) {
                GGML_ABORT("metalium: view '%s' of quantized storage '%s' (%s) has no device plan and its readback "
                           "would re-quantize the storage; refused", tensor->name, storage->name,
                           ggml_type_name(storage->type));
            }
            GGML_ASSERT(ggml_is_contiguous(storage) && tensor->view_offs + offset + size <= ggml_nbytes(storage));
            const size_t begin = tensor->view_offs + offset;
            // A row-folded store reads whole rows only: the covering rows, then the range out of them.
            if(storage_meta != nullptr && storage_meta->is_row_folded() && (begin % storage->nb[1] != 0 || size % storage->nb[1] != 0)) {
                const size_t row = storage->nb[1], first = begin / row * row;
                std::vector<std::byte> rows((begin + size + row - 1) / row * row - first);
                ggml_backend_metalium_buffer_get_tensor_impl(buffer, storage, rows.data(), first, rows.size());
                memcpy(data, rows.data() + (begin - first), size);
                return;
            }
            ggml_backend_metalium_buffer_get_tensor_impl(buffer, storage, data, begin, size);   // inside the guarded readback: the outer call recovers
            return;
        }
    }
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));

    ggml_type dst_ggtype = tensor->type;

    // Realize the tensor in its own logical order (a permute or transpose runs on the device), then scatter the dense result into
    // the layout nb describes: the mirror of set_tensor's pack. A result held as rows ([1, 1, rows, width]) reads back in
    // row-major order, rotated rows put back in ggml's flat order on the host.
    std::shared_ptr<ttnn::Tensor> t = metalium_row_held_rows(tensor);
    const int64_t held_rotation = t != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(tensor->extra)->held_rotation : 0;
    GGML_ASSERT((t == nullptr || !static_cast<const ggml_tensor_extra_metalium *>(tensor->extra)->state_in_store ||
                 offset + size <= t->logical_volume() * ggml_type_size(tensor->type)) &&
                "metalium: a read of the state rows of a fused SSM_SCAN or GDN result, which live in the recurrent store");
    GGML_ASSERT((t == nullptr || !static_cast<const ggml_tensor_extra_metalium *>(tensor->extra)->output_rows_unwritten) &&
                "metalium: a read of a GDN result whose output rows its gated-norm root took head-major");
    if(t == nullptr) {
        metalium_transfer_make_room_for_window((ggml_backend_metalium_buffer_context *) buffer->context, tensor);
        t = realize_ggml_view(tensor);
    }
    if(t->storage_type() == ttnn::StorageType::DEVICE && t->is_sharded()) {
        t = std::make_shared<ttnn::Tensor>(metalium_readback_interleaved(*t));
    }
    // A range inside the tensor is copied out of the host image of the slab that covers it: the band metalium_read_band_sliced
    // names, sliced on the device and converted below like a whole read, else the whole tensor.
    std::vector<std::byte> slab;   // empty: a whole read lands in data
    size_t slab_offset = 0;
    if(size != ggml_nbytes(tensor)) {
        if(const std::optional<metalium_read_band> band = metalium_read_band_sliced(tensor, *t, offset, size)) {
            const ttnn::Shape shape = t->logical_shape();
            const uint32_t tt_dim = shape.rank() - 1 - band->d;
            ttsl::SmallVector<uint32_t> begins(shape.rank(), 0), ends(shape.rank(), 0), step(shape.rank(), 1);
            for(uint32_t i = 0; i < shape.rank(); ++i) {
                ends[i] = shape[i];
            }
            begins[tt_dim] = (uint32_t) band->first;
            ends[tt_dim] = (uint32_t) band->last;
            t = std::make_shared<ttnn::Tensor>(ggml_metalium_narrow_or_slice(*t, tt_dim, (uint32_t) band->first, (uint32_t) (band->last - band->first), begins, ends, step));
            slab_offset = band->first * tensor->nb[band->d];
            slab.resize((band->last - band->first) * tensor->nb[band->d]);
        } else {
            slab.resize(ggml_nbytes(tensor));
        }
    }
    std::byte * image = slab.empty() ? static_cast<std::byte *>(data) : slab.data();
    std::vector<std::byte> packed;
    void * out = image;
    if(!ggml_is_contiguous(tensor)) {
        GGML_ASSERT(ggml_blck_size(dst_ggtype) == 1 && "metalium: cannot scatter into a strided quantized tensor");
        packed.resize(ggml_nelements(tensor) * ggml_type_size(dst_ggtype));
        out = packed.data();
    }
    if(slab.empty() && packed.empty() && held_rotation == 0 && metalium_readback_predicted_from_pages(buffer, tensor, *t, data, size)) {
        return;
    }
    if(t->dtype() != tt::tt_metal::DataType::BFLOAT16 && t->dtype() != tt::tt_metal::DataType::FLOAT32 && t->dtype() != tt::tt_metal::DataType::UINT32) {
        t = std::make_shared<ttnn::Tensor>(ttnn::typecast(*t, tt::tt_metal::DataType::BFLOAT16));
    }

    // TODO: Proper handling of data types
    GGML_ASSERT(dst_ggtype != GGML_TYPE_F64 && dst_ggtype != GGML_TYPE_I16 && dst_ggtype != GGML_TYPE_I8);
    switch(t->dtype()) {
        case tt::tt_metal::DataType::BFLOAT16:
            copy_tt_tensor_to_host_pointer<bfloat16>(*t, (float*)out, dst_ggtype);
            break;
        case tt::tt_metal::DataType::FLOAT32:
            copy_tt_tensor_to_host_pointer<float>(*t, (float*)out, dst_ggtype);
            break;
        case tt::tt_metal::DataType::UINT32:
            copy_tt_tensor_to_host_pointer<uint32_t>(*t, (int*)out, dst_ggtype);
            break;
        default:
            GGML_ASSERT(false && "Unsupported data type in TT tensor when converting to GGML tensor");
            break;
    }
    if(held_rotation != 0) {
        const size_t rows = t->logical_shape()[2], row_bytes = (size_t) t->logical_shape()[3] * ggml_type_size(dst_ggtype);
        std::byte * held = static_cast<std::byte *>(out);
        std::rotate(held, held + (rows - (size_t) held_rotation) * row_bytes, held + rows * row_bytes);
    }
    if(!packed.empty()) {
        ggml_metalium_scatter_strided_elements(image, packed.data(), tensor->ne, tensor->nb, ggml_type_size(dst_ggtype));
    }
    if(!slab.empty()) {
        memcpy(data, slab.data() + (offset - slab_offset), size);
    }
    g_metalium_readback_device_routes++;
}

static void * ggml_backend_metalium_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_metalium_buffer_context * ctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    return (uint8_t*)0xdeadbeef + ctx->base_offset;
}

static enum ggml_status
ggml_backend_metalium_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                     ggml_tensor *tensor)
{
    metalium_queue_touch();
    ggml_backend_metalium_buffer_context * bufctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    metalium_tensor_epoch_move();

    // Graph allocation visits a node's sources before the node itself. A SWIGLU node therefore provides the consumer edge needed to
    // mark its F32 inputs/producers without a GGML context pointer. An existing source's metadata is updated at once; the set
    // covers a tensor initialized after its GLU node.
    if (bufctx->device != nullptr) {
        metalium_mark_f32_operands(bufctx->dev_ctx->admission, metalium_router_policy(*bufctx->device),
            tensor, bufctx->swiglu_f32_tensors, [](ggml_tensor * marked) {
                if (marked->extra != nullptr) {
                    ((ggml_tensor_extra_metalium *) marked->extra)->swiglu_f32 = true;
                }
            });
    }

    std::unique_ptr<ggml_tensor_extra_metalium> & owned = bufctx->metadata_to_free[tensor];
    if(owned != nullptr && owned->holds_device_storage_alone()) {
        bufctx->metadata_replaced.push_back(std::move(owned));
    }
    owned = std::make_unique<ggml_tensor_extra_metalium>();
    ggml_tensor_extra_metalium* meta = owned.get();
    tensor->extra = meta;
    meta->swiglu_f32 = bufctx->swiglu_f32_tensors.count(tensor) != 0;

    // Sources are initialized before their node, and the scheduler has already swapped the mask for its input copy in this
    // backend's compute buffer, so the mark lands on the tensor set_tensor sees. Only a compute or hand-allocated input can be
    // a mask. The proof reads the mask through the shadow set_tensor fills for a marked leaf: the node's src[3], or the float leaf
    // a chain of value-moving ops reads it from. Only a decode node's mask is proven, and a prompt's over K/V rows (src[5]);
    // any other prefill mask is uploaded without a shadow.
    if(tensor->op == GGML_OP_FLASH_ATTN_EXT && (tensor->src[0]->ne[1] == 1 || tensor->src[5] != nullptr) &&
       tensor->src[3] != nullptr) {
        std::vector<const ggml_tensor *> leaves;
        if(!ggml_metalium_decode_mask_leaves(tensor->src[3], leaves)) {
            leaves.clear();
        }
        for(const ggml_tensor * leaf : leaves) {
            if(leaf->extra != nullptr && leaf->buffer != nullptr &&
               leaf->buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name &&
               (leaf->type == GGML_TYPE_F16 || leaf->type == GGML_TYPE_F32)) {
                GGML_ASSERT(leaf->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                static_cast<ggml_tensor_extra_metalium *>(leaf->extra)->attention_mask = true;
            }
        }
    }
    // A prefill node's mask (more than one query row) keeps only what its upload shows, which the prefill SDPA reads to skip
    // masked work; any other form uploads as is and runs the full mask.
    if(tensor->op == GGML_OP_FLASH_ATTN_EXT && tensor->src[0]->ne[1] > 1 &&
       tensor->src[3] != nullptr && tensor->src[3]->extra != nullptr &&
       tensor->src[3]->buffer != nullptr &&
       tensor->src[3]->buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name &&
       tensor->src[3]->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        auto * mask_meta = static_cast<ggml_tensor_extra_metalium *>(tensor->src[3]->extra);
        mask_meta->prefill_attention_mask = true;
        mask_meta->prefill_mask_form = {};
    }

    return GGML_STATUS_SUCCESS;
}

// Zero GGUF records written in place: zero blocks pack to zero records, and ggml decodes zero blocks of every decoder format
// to zeros, as the native op does.
static void metalium_gguf_clear(ggml_tensor_extra_metalium * meta) {
    const ttggml::gguf_linear_weight & w = *meta->gguf;
    const std::vector<uint8_t> zeros(ggml_row_size(w.plan->type, w.plan->k) * w.plan->n * w.experts, 0);
    const size_t chips = meta->tp_upload.state != ggml_metalium_split_state{} ? w.records.device()->shape().mesh_size() : 1;
    ttggml::gguf_linear_write(w, std::vector<const void *>(chips, zeros.data()), w.plan->n, w.plan->k, w.experts);
    meta->gguf_tq1_0_inexact = false;
}

// Every tensor of the buffer reads zeros after a clear: a KV cache, a store's row fold, an expert stack, a DRAM-sharded store
// and GGUF records in place (each is its leaf's only device copy, and a captured trace bakes its address), a plain tensor
// through the store, and the host copies beside them.
static void ggml_backend_metalium_buffer_clear(ggml_backend_buffer_t buffer,
                                                        uint8_t value)
{
    GGML_ASSERT(value == 0 && "Metalium KV cache only supports zero clear");
    const metalium_device_call call;
    if(call.process_exiting()) return;
    auto * bufctx = static_cast<ggml_backend_metalium_buffer_context *>(buffer->context);
    GGML_ASSERT(bufctx != nullptr);
    std::vector<ggml_tensor_extra_metalium *> extras;
    for(const auto & kv : bufctx->metadata_to_free) extras.push_back(kv.second.get());
    for(const auto & replaced : bufctx->metadata_replaced) extras.push_back(replaced.get());
    // On a mesh of more than one chip a clear (llama_memory_clear: a new sequence) gives back every trace that reads the buffer,
    // so each key's next pass runs eagerly and captures again: a TP trace captured in one sequence and replayed first thing in
    // the next gives NaN logits.
    if(bufctx->device != nullptr && bufctx->device->shape().mesh_size() > 1) {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        metalium_trace_release_buffer(bufctx);
    }
    for(ggml_tensor_extra_metalium * owned_meta : extras) {
        metalium_drop_kept_tiles(owned_meta, bufctx);
        if(owned_meta->is_kv_cache()) {
            metalium_clear_kv_cache(*owned_meta->kv_cache);
        }
        if(owned_meta->row_folded != nullptr) {
            ttnn::copy(ttnn::zeros_like(*owned_meta->row_folded), *owned_meta->row_folded);
        }
        if(owned_meta->expert_stack != nullptr) {
            ttnn::copy(ttnn::zeros_like(*owned_meta->expert_stack), *owned_meta->expert_stack);
        }
        if(owned_meta->dram_sharded != nullptr) {
            ttggml::copy_tile_pages_transposed(ttnn::zeros_like(metalium_dram_sharded_upload(*owned_meta->dram_sharded)),
                                               *owned_meta->dram_sharded);
        }
        if(owned_meta->split_k != nullptr) {
            ttnn::copy(ttnn::zeros_like(*owned_meta->split_k), *owned_meta->split_k);
        }
        if(owned_meta->tensor != nullptr) {
            ggml_metalium_store_tensor(owned_meta, ttnn::zeros_like(*owned_meta->tensor), /*in_place=*/true);
        }
        if(owned_meta->gguf != nullptr) {
            metalium_gguf_clear(owned_meta);
        }
        std::fill(owned_meta->staged_host_bytes.begin(), owned_meta->staged_host_bytes.end(), std::byte{0});
        std::fill(owned_meta->set_bytes.begin(), owned_meta->set_bytes.end(), std::byte{0});
        if(!owned_meta->f32_vector_shadow.empty()) {
            std::fill(owned_meta->f32_vector_shadow.begin(), owned_meta->f32_vector_shadow.end(), 0.0f);
            metalium_attention_sink_refresh(owned_meta, bufctx->device.get());
            if(owned_meta->f32_vector_exact != nullptr) {
                metalium_f32_vector_exact_fill(owned_meta, *owned_meta->f32_vector_exact);
            }
        }
    }
}

// Test hook: the type of the GGUF records that hold `tensor`, GGML_TYPE_COUNT when none do.
extern "C" int ggml_backend_metalium_test_gguf_records(const ggml_tensor * tensor);
extern "C" int ggml_backend_metalium_test_gguf_records(const ggml_tensor * tensor) {
    const ttggml::gguf_linear_weight * w = metalium_gguf_weight(tensor);
    return w != nullptr ? w->plan->type : GGML_TYPE_COUNT;
}

// Test hook: the extras a buffer holds, one per tensor address it initialized, and of those replaced at their address the
// ones kept for the device storage they alone hold.
extern "C" void ggml_backend_metalium_buffer_extras(ggml_backend_buffer_t buffer, size_t * extras, size_t * replaced_kept);
extern "C" void ggml_backend_metalium_buffer_extras(ggml_backend_buffer_t buffer, size_t * extras, size_t * replaced_kept) {
    const auto * bufctx = static_cast<const ggml_backend_metalium_buffer_context *>(buffer->context);
    if(extras != nullptr) *extras = bufctx->metadata_to_free.size();
    if(replaced_kept != nullptr) *replaced_kept = bufctx->metadata_replaced.size();
}

static bool
ggml_backend_metalium_buffer_cpy_tensor_impl(ggml_backend_buffer_t buffer,
                                    const ggml_tensor *src,
                                    ggml_tensor *dst)
{
    GGML_ASSERT(dst->extra != NULL);
    // A source another backend or another device holds takes ggml_backend_tensor_copy's host round trip.
    if(!metalium_resident_leaf(src) ||
       ((ggml_backend_metalium_buffer_context *)src->buffer->context)->device !=
       ((ggml_backend_metalium_buffer_context *)buffer->context)->device) {
        return false;
    }

    ggml_tensor_extra_metalium * src_meta = (ggml_tensor_extra_metalium *)src->extra;
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *)dst->extra;

    // Only a whole stored tensor copies on the device. A KV cache alias, a row-folded store or an expert stack has no stored
    // tensor of its own, and a result held as rows is not stored in its node's shape and order; those take
    // ggml_backend_tensor_copy's host round trip.
    if(src_meta->tensor == nullptr || src_meta->row_held || metalium_kv_state(dst) != nullptr || dst_meta->is_row_folded()) {
        return false;
    }
    ttnn::Tensor& src_tensor = *src_meta->tensor;

    ttnn::Tensor ret = metalium_keep_leaf_float32(dst, ttnn::identity(src_tensor));
    GGML_ASSERT(ret.storage_type() == ttnn::StorageType::DEVICE);
    ggml_metalium_store_tensor(dst_meta, std::move(ret));
    // The destination's F32 values are the source's: the whole-upload shadow follows the device copy.
    if(dst->type == GGML_TYPE_F32 && ggml_is_vector(dst)) {
        dst_meta->f32_vector_shadow = src->type == GGML_TYPE_F32 && ggml_is_vector(src)
            ? src_meta->f32_vector_shadow : std::vector<float>{};
    }
    dst_meta->set_bytes = dst->type == src->type ? src_meta->set_bytes : std::vector<std::byte>{};
    return true;
}

static uint64_t g_metalium_buffer_generation = 0;
std::atomic<uint64_t> g_metalium_tensor_epoch{0};

static void ggml_backend_metalium_buffer_reset(ggml_backend_buffer_t buffer) {
    metalium_queue_touch();
    ggml_backend_metalium_buffer_context * bufctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    metalium_tensor_epoch_move();
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    if (metalium_device_closed_locked("a buffer reset")) {
        return;   // the extras it frees hold device tensors
    }
    // The scheduler resets its compute buffers on every graph allocation, re-planned or not. The buffer and its addresses stay;
    // the extras below go and init_tensor makes them again. The traces reading a compute buffer are kept: the state owns every
    // address the trace baked, and the hit re-validates the content, re-anchors the inputs and binds the outputs into the fresh
    // extras. A trace whose capture left a live buffer the state does not own goes with the extra that owned it; a buffer of any
    // other usage releases every trace that read it. A replay still queued is unaffected; a released one is Finished first.
    metalium_trace_reset_buffer(bufctx, buffer->usage);
    if(buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) bufctx->reset_in_place = true;
    // A compute-buffer reset starts a new allocation epoch for the KV proof. bufctx->generation is a different clock: it also
    // moves when a buffer is created and the trace hazard compares it per buffer.
    metalium_kv_next_allocation_epoch();
    bufctx->generation = ++g_metalium_buffer_generation;
    const bool report = buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE && g_debug_flags.print_reorder_mem;
    if(report) metalium_dram_holders_report_locked(bufctx->device.get(), "compute buffer reset, before");
    bufctx->metadata_to_free.clear();
    bufctx->metadata_replaced.clear();
    bufctx->swiglu_f32_tensors.clear();
    if(report) metalium_dram_holders_report_locked(bufctx->device.get(), "compute buffer reset, after");
}

// Every DRAM Out of Memory the backend caught (an eager node, a capture pass, a host transfer), recovered or not. Process-wide,
// since a transfer has no runtime: the stats line and the counters hook report the total over every backend.
std::atomic<uint64_t> g_metalium_unexpected_ooms{0};


template <typename Body>
static auto metalium_transfer_recovering(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, const char * what, Body && body) {
    ggml_backend_metalium_buffer_context * bufctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    for(size_t round = 0; ; round++) {
        try {
            // Judged by the allocation guard (trace-reserve.hpp) outside a capture, whose recovery is its own.
            std::optional<metalium_allocation_guard_scope> judged;
            if(!g_metalium_trace_capturing) judged.emplace();
            return body();
        } catch(const std::exception & e) {
            if(!metalium_transfer_recover_oom(bufctx, e, what, tensor, round)) {
                throw;
            }
        }
    }
}

// The results the scheduler copies out for one node of another backend, by the release schedule that holds them.
struct MetaliumReleaseScheduler;
std::mutex g_metalium_copy_out_mutex;
std::unordered_map<const ggml_tensor *, MetaliumReleaseScheduler *> g_metalium_copy_out;

static void ggml_backend_metalium_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const metalium_host_call_timer timed(metalium_host_times::set);
    metalium_count_foreign_call();
    const metalium_device_call call;
    if(call.process_exiting()) return;
    const metalium_host_timer phases_timed(g_debug_flags.print_trace_stats ? &g_metalium_host_phases.upload_ns : nullptr);
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(tensor->extra);
    const bool held_input = !g_metalium_held_inputs.empty() && g_metalium_held_inputs.count(tensor) != 0 &&
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    if(meta != nullptr && (meta->unread_input || held_input) && offset == 0 && size == ggml_nbytes(tensor)) {
        const std::byte * bytes = static_cast<const std::byte *>(data);
        meta->deferred_input.assign(bytes, bytes + size);
        metalium_queue_untouched(call.serial);
        return;
    }
    if(meta != nullptr && !meta->deferred_input.empty()) {
        // a part written over waiting bytes: they go up first
        std::vector<std::byte> waiting = std::move(meta->deferred_input);
        meta->deferred_input.clear();
        metalium_transfer_recovering(buffer, tensor, "the upload of",
            [&]() { ggml_backend_metalium_buffer_set_tensor_impl(buffer, tensor, waiting.data(), 0, waiting.size()); });
    }
    const metalium_upload_span span(tensor, size);
    metalium_transfer_recovering(buffer, tensor, "the upload of", [&]() { ggml_backend_metalium_buffer_set_tensor_impl(buffer, tensor, data, offset, size); });
}

void metalium_settle_unread_inputs(const ggml_cgraph * graph, metalium_graph_seen * seen) {
    // a leaf of a compute buffer: a step input (the scheduler's copies carry no GGML_TENSOR_FLAG_INPUT)
    const auto is_input = [](const ggml_tensor * src) {
        return src->op == GGML_OP_NONE && src->extra != nullptr && src->buffer != nullptr &&
            src->buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name &&
            ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS && metalium_kv_state(src) == nullptr;
    };
    std::vector<std::pair<ggml_tensor *, bool>> found;
    const std::vector<std::pair<ggml_tensor *, bool>> * inputs = seen != nullptr && seen->inputs ? &*seen->inputs : nullptr;
    if(inputs == nullptr) {
        std::unordered_map<ggml_tensor *, size_t> at;
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            for(ggml_tensor * src : node->src) {
                while(src != nullptr && src->view_src != nullptr) {
                    src = src->view_src;
                }
                if(src != nullptr && is_input(src)) {
                    const auto [it, fresh] = at.try_emplace(src, found.size());
                    if(fresh) found.emplace_back(src, false);
                    found[it->second].second |= (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
                }
            }
        }
        if(seen != nullptr) seen->inputs = found;
        inputs = &found;
    }
    for(const auto & [input, is_read] : *inputs) {
        // a kept input checked again: an input adopted since (a KV root, a recurrent store) is no input any more
        if(inputs != &found && !is_input(input)) {
            continue;
        }
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(input->extra);
        if(!is_read) {
            meta->unread_input = true;
            continue;
        }
        meta->unread_input = false;
        if(!meta->deferred_input.empty()) {
            std::vector<std::byte> bytes = std::move(meta->deferred_input);
            meta->deferred_input.clear();
            ggml_backend_metalium_buffer_set_tensor(input->buffer, input, bytes.data(), 0, bytes.size());
        }
    }
}

std::unordered_set<const ggml_tensor *> g_metalium_held_inputs;

// A pass that cannot run its shadow runs the graph itself: the bound inputs' waiting bytes go up into the graph's own leaves
// the way an unheld input's do (the settle after this reads its kept input list and need not reach them), so its KV writers
// find the ids' host values and its readers this step's values.
static void metalium_row_bucket_release_inputs(const ggml_metalium_row_bucket_binding & binding) {
    for(const ggml_metalium_row_bucket_binding::input & in : binding.inputs) {
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(in.tensor->extra);
        if(meta == nullptr || meta->deferred_input.empty() || in.tensor->buffer == nullptr) {
            continue;
        }
        std::vector<std::byte> bytes = std::move(meta->deferred_input);
        meta->deferred_input.clear();
        metalium_transfer_recovering(in.tensor->buffer, in.tensor, "the upload of", [&]() {
            ggml_backend_metalium_buffer_set_tensor_impl(in.tensor->buffer, in.tensor, bytes.data(), 0, bytes.size());
        });
    }
}

std::atomic<uint64_t> g_metalium_row_bucket_passes{0};
std::atomic<uint64_t> g_metalium_row_bucket_refused{0};

bool metalium_row_bucket_write_inputs(const ggml_metalium_row_bucket_binding & binding) {
    // GGML_METALIUM_ROW_BUCKET_REFUSE_PASSES=1 (diagnosis): every bucket pass takes the fallback
    static const bool refuse_all = ggml_metalium_env_flag("GGML_METALIUM_ROW_BUCKET_REFUSE_PASSES");
    for(const ggml_metalium_row_bucket_binding::input & in : binding.inputs) {
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(in.tensor->extra);
        if(refuse_all || (!in.written && (meta == nullptr || meta->deferred_input.size() != ggml_nbytes(in.tensor)))) {
            if(!refuse_all) {
                metalium_log_once(fmt::format("Metalium row bucket: a pass runs at its own rows: input '{}' ({} [{}, {}, {}, {}]) {}",
                    in.tensor->name, ggml_type_name(in.tensor->type), in.tensor->ne[0], in.tensor->ne[1], in.tensor->ne[2],
                    in.tensor->ne[3], meta == nullptr ? "has no extra" : meta->deferred_input.empty() ? "was not written this step"
                                                                                                    : "was written in part"));
            }
            metalium_host_step("bucket_refused");   // GGML_METALIUM_TRACE_STATS: one per pass that falls back to its own rows
            g_metalium_row_bucket_refused++;
            metalium_row_bucket_release_inputs(binding);
            return false;
        }
    }
    for(const ggml_metalium_row_bucket_binding::input & in : binding.inputs) {
        if(in.written) {
            continue;
        }
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(in.tensor->extra);
        std::vector<std::byte> bytes = std::move(meta->deferred_input);
        meta->deferred_input.clear();
        int64_t ne[GGML_MAX_DIMS] = {in.tensor->ne[0], in.tensor->ne[1], in.tensor->ne[2], in.tensor->ne[3]};
        if(in.kv_bucket > in.kv_cells) {
            bytes = in.tensor->type == GGML_TYPE_I32 ? ggml_metalium_row_bucket_pad_ids(bytes, in.kv_cells, in.kv_bucket, in.kv_pad_id)
                                                     : ggml_metalium_row_bucket_pad_cells(bytes, in.tensor->type, in.kv_cells, in.kv_bucket);
            ne[0] = in.kv_bucket;
        }
        if(in.axis >= 0) {
            bytes = ggml_metalium_row_bucket_pad(bytes, ne, ggml_type_size(in.tensor->type), in.axis, binding.rows, binding.bucket);
        }
        if(in.row_ids && binding.bucket < binding.rows && in.tensor->type == GGML_TYPE_I32) {
            bytes = ggml_metalium_row_bucket_shift_ids(bytes, binding.rows, binding.bucket);
        }
        GGML_ASSERT(bytes.size() == ggml_nbytes(in.twin));
        ggml_backend_tensor_set(in.twin, bytes.data(), 0, bytes.size());
    }
    g_metalium_row_bucket_passes++;
    return true;
}

void metalium_row_bucket_bind_outputs(const ggml_metalium_row_bucket_binding & binding) {
    for(const auto & [output, twin] : binding.outputs) {
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(output->extra);
        const auto * twin_meta = static_cast<const ggml_tensor_extra_metalium *>(twin->extra);
        GGML_ASSERT(meta != nullptr && twin_meta != nullptr);
        *meta = *twin_meta;
    }
}

// A partial readback whose transient the DRAM allocator or the allocation guard refused reads the storage's tile pages
// instead: nothing allocated, no retained trace evicted, the same bytes. A result held as rows reads its range from the held
// rows where the range is one range of them. false when the pages cannot serve the readback (a whole read, a KV root, a
// folded store, a range across a held result's sections, an expert stack, an ARGSORT prefix, a sharded or row-major copy, a
// larger mesh); the transfer then recovers as every transfer does.
static bool metalium_readback_from_pages(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size,
                                         const std::exception & e)
{
    ggml_backend_metalium_buffer_context * bufctx = (ggml_backend_metalium_buffer_context *)buffer->context;
    ggml_metalium_dram_request request;
    if(g_metalium_trace_capturing || bufctx->device == nullptr || !ggml_metalium_parse_dram_out_of_memory(e.what(), request)) {
        return false;
    }
    const ggml_tensor * storage = tensor->view_src != nullptr ? tensor->view_src : tensor;
    const ggml_tensor_extra_metalium * meta = static_cast<const ggml_tensor_extra_metalium *>(storage->extra);
    const size_t begin = tensor->view_src != nullptr ? tensor->view_offs + offset : offset;
    if(tensor->view_src != nullptr) {
        const bool held_bytes = meta != nullptr && meta->row_held && ggml_is_contiguous(tensor) && tensor->type == storage->type &&
            !ggml_metalium_gdn_view_takes_output_rows(storage, tensor) && !ggml_metalium_ssm_scan_view_takes_output_rows(storage, tensor);
        if(metalium_kv_root(tensor) != nullptr || !(held_bytes || metalium_view_reads_storage_bytes(tensor, storage, meta))) {
            return false;
        }
    }
    // A whole read keeps the eviction path: its untilize is the device's own, and the pages would double the host's bytes.
    if(size >= ggml_nbytes(storage) || meta == nullptr || meta->tensor == nullptr || meta->is_kv_cache() || meta->is_row_folded() ||
       meta->state_in_store || meta->topk_prefix != 0 || meta->expert_stack != nullptr) {
        return false;
    }
    // The held rows read as a [width, rows] matrix of the storage's type, the range at its place in them.
    ggml_tensor held_image{};
    const ggml_tensor * image = storage;
    size_t image_begin = begin;
    if(meta->row_held) {
        const ttnn::Shape & shape = meta->tensor->logical_shape();
        const ggml_metalium_held_rows held{shape[3], shape[2], meta->held_rotation};
        const size_t row_bytes = (size_t) held.width * ggml_type_size(storage->type);
        const size_t first_row = begin / row_bytes, last_row = (begin + size + row_bytes - 1) / row_bytes;
        const std::optional<int64_t> first = ggml_metalium_held_first_row(held, (int64_t) first_row, (int64_t) (last_row - first_row));
        if(!first.has_value()) {
            return false;
        }
        held_image = *storage;
        held_image.ne[0] = held.width;
        held_image.ne[1] = held.rows;
        held_image.ne[2] = held_image.ne[3] = 1;
        held_image.nb[1] = row_bytes;
        held_image.nb[2] = held_image.nb[3] = row_bytes * (size_t) held.rows;
        image = &held_image;
        image_begin = (size_t) *first * row_bytes + begin % row_bytes;
    }
    const std::optional<metalium_direct_band> band = metalium_direct_read_band(image, *meta->tensor, image_begin, size, bufctx->device->num_devices());
    if(!band.has_value()) {
        return false;
    }
    metalium_read_band_direct(bufctx->device.get(), image, *meta->tensor, *band, data, image_begin, size);
    g_metalium_unexpected_ooms++;   // served here, the refusal never reaches metalium_transfer_recover_oom
    g_metalium_readback_page_fallbacks++;
    metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: the readback of '{}' ({}): {} {} B ({} B per bank across {} banks), with {} B free in blocks of at most {} B per bank; read from the tile pages of '{}' instead ({} B of pages to the host, nothing allocated, nothing evicted)",
        tensor->name, ggml_op_name(tensor->op), ggml_metalium_dram_refusal_words(request), request.bytes, request.per_bank, request.banks,
        request.free_per_bank, request.largest_free_block,
        storage->name, band->tile_rows * band->width_tiles * band->page_size);
    return true;
}

static void ggml_backend_metalium_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const metalium_host_call_timer timed(metalium_host_times::get);
    const metalium_device_call call;
    if(call.process_exiting()) return;
    const metalium_host_timer phases_timed(g_debug_flags.print_trace_stats ? &g_metalium_host_phases.readback_ns : nullptr);
    const metalium_host_span span(&metalium_host_ledger::readback, size);
    // an input whose upload waits: its values are the waiting bytes
    if(const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
       meta != nullptr && !meta->deferred_input.empty() && tensor->view_src == nullptr && offset + size <= meta->deferred_input.size()) {
        std::memcpy(data, meta->deferred_input.data() + offset, size);
        return;
    }
    metalium_transfer_recovering(buffer, tensor, "the readback of", [&]() {
        try {
            ggml_backend_metalium_buffer_get_tensor_impl(buffer, tensor, data, offset, size);
        } catch(const std::exception & e) {
            if(!metalium_readback_from_pages(buffer, tensor, data, offset, size, e)) {
                throw;
            }
        }
    });
    // the scheduler's whole copy of a result into the copy the one outside node that reads it reads
    std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
    const auto it = g_metalium_copy_out.find(tensor);
    if(it != g_metalium_copy_out.end() && offset == 0 && size == ggml_nbytes(tensor) && it->second->copy_targets.count(data) != 0) {
        it->second->copied_out.insert(tensor);
    }
}

static bool ggml_backend_metalium_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    const metalium_device_call call;
    if(call.process_exiting()) return true;   // nothing to copy at the exit: false would send ggml to get and set
    return metalium_transfer_recovering(buffer, dst, "the copy into", [&]() { return ggml_backend_metalium_buffer_cpy_tensor_impl(buffer, src, dst); });
}

static struct ggml_backend_buffer_i ggml_backend_metalium_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_metalium_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_metalium_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_metalium_buffer_init_tensor,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ ggml_backend_metalium_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_metalium_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ ggml_backend_metalium_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_metalium_buffer_clear,
    /* .reset           = */ ggml_backend_metalium_buffer_reset,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};



// One device's allocatable DRAM. get_statistics gives the same figure but walks every block.
size_t metalium_dram_bytes(ttnn::IDevice & device) {
    return (size_t) device.allocator()->get_bank_size(tt::tt_metal::BufferType::DRAM) * device.num_dram_channels();
}

// What buffers may hold on one device: its DRAM less the runtime reserve. Every weight is uploaded whole to each device of a
// mesh, so the figure is one device's.
size_t metalium_buffer_capacity_bytes(ttnn::MeshDevice & device) {
    const size_t dram = metalium_dram_bytes(device);
    const size_t reserve = metalium_trace_bytes_bound(device);
    return dram > reserve ? dram - reserve : 0;
}

// What the live buffers on `device` hold: their GGML sizes, which get_alloc_size makes a weight's device bytes. Device tensors
// are made at upload, so this counts a buffer before its tensors exist. Under the lifetime lock.
size_t metalium_buffer_bytes_held_locked(const ttnn::MeshDevice * device) {
    size_t held = 0;
    for (const ggml_backend_metalium_buffer_context * live : g_metalium_buffers) {
        if (live->device.get() == device) {
            held += live->ggml_buffer_size_bytes;
        }
    }
    return held;
}

static ggml_backend_buffer_t
ggml_backend_metalium_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                           size_t size) {
    metalium_count_foreign_call();
    metalium_queue_touch();
    ggml_backend_metalium_buffer_type_context * buft_ctx = (ggml_backend_metalium_buffer_type_context *)buft->context;

    // A buffer the device cannot hold fails here, where the caller can place it elsewhere or shrink the run, rather than
    // at an upload, which cannot fail.
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    const size_t capacity = metalium_buffer_capacity_bytes(*buft_ctx->device);
    const size_t held = metalium_buffer_bytes_held_locked(buft_ctx->device.get());
    // sizes are one chip's; a buffer of 1 GiB or more (any under GGML_METALIUM_PRINT_FIT) says its fit before it is granted
    const ttnn::MeshShape & mesh = buft_ctx->device->shape();
    const bool fits = size <= capacity && held <= capacity - size;
    if (!fits || size >= (size_t(1) << 30) || g_debug_flags.print_fit) {
        metalium_log(fits ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR, "Metalium: {} a {:.1f} MiB buffer a chip ({}x{} mesh): buffers already hold {} MiB of the {} MiB "
                     "a chip leaves them, {} MiB free after it{}", fits ? "allocates" : "cannot allocate", size / 1048576.0,
                     mesh[0], mesh[1], held >> 20, capacity >> 20,
                     fits ? (capacity - held - size) >> 20 : 0,
                     fits ? "" : "; the levers are a mesh of more dies (GGML_METALIUM_MESH_SHAPE), a smaller ubatch (-ub) or context (-c)");
    }
    if (!fits) {
        return nullptr;
    }
    for (const ggml_backend_metalium_buffer_context * live : g_metalium_buffers) {
        if (live->device == buft_ctx->device && !live->unwritable_kv_root.empty()) {
            metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium: cannot allocate a {:.1f} MiB buffer: the device cannot write the {} KV cache; "
                         "use -ctk/-ctv f16 or bf16, or --no-kv-offload", size / 1048576.0, live->unwritable_kv_root);
            return nullptr;
        }
    }

    // FIXME: GGML unit tests fails if I don't add some additional memory to the buffer beyond the requested size
    size_t alloc_size = size + 4096 * 1024;
    // real allocation is deferred until the first tensor is set because we don't know the underlying tensor type yet
    ggml_backend_metalium_buffer_context* ctx = new ggml_backend_metalium_buffer_context {
        .ggml_buffer_size_bytes = size,
        .name = buft_ctx->name,
        .device = buft_ctx->device,
        .dev_ctx = static_cast<const ggml_backend_metalium_device_context *>(buft->device->context),
        .base_offset = g_metalium_base_offset,
        .generation = ++g_metalium_buffer_generation,

        .metadata_to_free = {},
        .metadata_replaced = {},
        .tp_root_credit = {},
        .swiglu_f32_tensors = {}
    };
    g_metalium_buffers.insert(ctx);
    metalium_tensor_epoch_move();
    g_metalium_base_offset += alloc_size;
    return ggml_backend_buffer_init(buft, ggml_backend_metalium_buffer_interface, ctx, alloc_size);
}

// One buffer for a context's tensors that knows whether it holds expert stacks before any tensor is sized or initialized, so a
// dense weight beside them is charged and uploaded at its own store. Laid out as GGML's default allocator does, without
// its split at the maximum size.
static ggml_backend_buffer_t ggml_backend_metalium_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft,
                                                                               ggml_tensor ** tensors, int n_tensors) {
    metalium_queue_touch();
    const size_t size = ggml_backend_metalium_buffer_type_get_alloc_size_n(buft, tensors, n_tensors);
    if (size == 0) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (buffer == nullptr) {
        return nullptr;
    }
    const bool stacks = ggml_metalium_holds_expert_stacks(tensors, n_tensors);
    static_cast<ggml_backend_metalium_buffer_context *>(buffer->context)->holds_expert_stacks = stacks;
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    char * next = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        enum ggml_status status = GGML_STATUS_SUCCESS;
        if (t->data == nullptr && t->view_src == nullptr) {
            status = ggml_backend_tensor_alloc(buffer, t, next);
            next += GGML_PAD(metalium_alloc_size(buft, t, stacks), alignment);
        } else if (t->view_src != nullptr && t->buffer == nullptr) {
            status = ggml_backend_view_init(t);
        }
        if (status != GGML_STATUS_SUCCESS) {
            metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium: failed to initialize tensor {}", t->name);
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
    }
    return buffer;
}

static bool ggml_backend_metalium_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static ggml_backend_buffer_type_i ggml_backend_metalium_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_metalium_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_metalium_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ ggml_backend_metalium_buffer_type_alloc_buffer_n,
    /* .get_alignment    = */ ggml_backend_metalium_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_metalium_buffer_type_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_metalium_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ ggml_backend_metalium_buffer_type_get_alloc_size_n,
    /* .is_host          = */ ggml_backend_metalium_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_metalium_buffer_type(ggml_backend_dev_t dev) {
    auto * dev_ctx = (ggml_backend_metalium_device_context *)dev->context;
    auto device_id = dev_ctx->device_id;

    static std::map<int, ggml_backend_buffer_type> buffer_type_map;
    static std::set<std::unique_ptr<ggml_backend_metalium_buffer_type_context>> buffer_type_context_deleter;
    auto it = buffer_type_map.find(device_id);
    if(it != buffer_type_map.end()) {
        return &it->second;
    }

    auto bufctx = std::make_unique<ggml_backend_metalium_buffer_type_context>(
        ggml_backend_metalium_buffer_type_context{
            .device = dev_ctx->device,
            // the device name, as CUDA0 and Vulkan0: Ollama reads "<device> model buffer size" lines as one token
            .name = dev_ctx->name,
        });
    auto* bufctx_ptr = bufctx.get();
    buffer_type_context_deleter.insert(std::move(bufctx));

    buffer_type_map[device_id] = {
        /* .iface    = */ ggml_backend_metalium_buffer_type_interface,
        /* .device   = */ dev,
        /* .context  = */ bufctx_ptr,
    };
    return &buffer_type_map[device_id];
}
