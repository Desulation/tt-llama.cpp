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
#include "trace-l1-guard.hpp"
#include "exit-close.hpp"
#include "process-exit-guard.hpp"
#include "signal-defer.hpp"
#include "runtime-probe.hpp"
#include "node-ids.hpp"
#include "ggml-metalium-admission-table.inc"
#include "bank_stream_matmul.hpp"
#include "glu_row.hpp"
#include "norm_row0.hpp"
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
#include <set>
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
#include <tt-metalium/experimental/realtime_profiler.hpp>
#include <tt-metalium/distributed_context.hpp>
#include <immintrin.h>
#include <execinfo.h>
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
#include "ssm_conv_step.hpp"
#include "gdn_prefill_io.hpp"
#include "gdn_prefill_glue.hpp"
#include "gdn_prefill_fused.hpp"
#include "gdn_gated_norm.hpp"
#include "tile_rows_gather.hpp"
#include "slot_gather.hpp"
#include "tile_row_readback.hpp"
#include "head_rows.hpp"
#include "gguf-pack.hpp"
#include "gguf_linear.hpp"
#include "moe-ffn.hpp"
#include "tile_rows_scatter.hpp"
#include "expert_groups.hpp"
#include "moe-groups-tall.hpp"
#include "add-id-fold.hpp"
#include "moe-decode-bias.hpp"
#include "moe_compute.hpp"

#ifdef GGML_METALIUM_EMBED_KERNELS
extern void metalium_register_all_kernel();
#endif

// The opened devices' contexts, for code that holds a device but not its context.
static std::vector<const ggml_backend_metalium_device_context *> g_metalium_device_contexts;

const ggml_metalium_admission & metalium_device_admission(const ttnn::IDevice * device)
{
    for (const ggml_backend_metalium_device_context * ctx : g_metalium_device_contexts) {
        if (static_cast<const ttnn::IDevice *>(ctx->device.get()) == device) {
            return ctx->admission;
        }
    }
    GGML_ABORT("Metalium: no opened device context for device %p", (const void *) device);
}

struct ggml_backend_metalium_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

// SWIGLU and the clamped SWIGLU_OAI share the F32 residency contract.
bool metalium_is_swiglu_node(const ggml_tensor * tensor) {
    return tensor != nullptr && tensor->op == GGML_OP_GLU &&
        ggml_metalium_swiglu_form(ggml_get_glu_op(tensor));
}

// GGML_METALIUM_DECODE_SWIGLU_BF16: unset follows the path verdict, 1 keeps a decode SWIGLU in BFLOAT16, 0 keeps the
// swiglu_f32 contract. Any other value aborts.
ggml_metalium_arch_switch metalium_decode_swiglu_bf16_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_DECODE_SWIGLU_BF16");
    return setting;
}

// GGML_METALIUM_PREFILL_GLU_BF16: unset follows the path verdict, 1 keeps a prefill GLU of the shape rule's widening in
// BFLOAT16, 0 leaves it to the swiglu_f32 contract.
static ggml_metalium_arch_switch metalium_prefill_glu_bf16_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_GLU_BF16");
    return setting;
}

// GGML_METALIUM_PREFILL_GLU_ACT_MULTIPLY: unset follows the path verdict, 1 runs a prefill GLU's gate activation in its
// multiply, 0 in its gate matmul.
static ggml_metalium_arch_switch metalium_prefill_glu_act_multiply_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_GLU_ACT_MULTIPLY");
    return setting;
}

// Whether `glu` is a prefill GLU kept in BFLOAT16 on `admission`'s device. Projection weights held as their GGUF records
// run the native op into BFLOAT16 there (ggml_metalium_prefill_glu); GGML_METALIUM_PREFILL_GLU_GGUF=0 keeps such a GLU in
// FLOAT32.
bool ggml_metalium_prefill_glu_bf16_takes(const ggml_metalium_admission & admission, const ggml_tensor * glu)
{
    const char * reason = nullptr;
    if (!ggml_metalium_prefill_glu_form(glu) ||
        !ggml_metalium_prefill_glu_bf16_admits(metalium_prefill_glu_bf16_switch(), admission, &reason)) {
        return false;
    }
    static const bool gguf_projections = [] {
        const char * v = std::getenv("GGML_METALIUM_PREFILL_GLU_GGUF");
        if (v == nullptr || std::strcmp(v, "1") == 0) {
            return true;
        }
        GGML_ASSERT(std::strcmp(v, "0") == 0 && "GGML_METALIUM_PREFILL_GLU_GGUF must be 0 or 1");
        return false;
    }();
    if (!gguf_projections &&
        (ggml_metalium_holds_gguf(glu->src[0]->src[0]) || ggml_metalium_holds_gguf(glu->src[1]->src[0]))) {
        metalium_log_once(fmt::format("prefill_glu_bf16 keeps a [{} -> {}] GLU in FLOAT32: a projection weight is held as "
                                      "its GGUF records", glu->src[0]->src[1]->ne[0], glu->ne[0]));
        return false;
    }
    if (const char * refusal = ggml_metalium_prefill_glu_bf16_shape_refusal(glu); refusal != nullptr) {
        metalium_log_once(fmt::format("prefill_glu_bf16 keeps a [{} -> {}] GLU in FLOAT32: {}", glu->src[0]->src[1]->ne[0],
                                      glu->ne[0], refusal));
        return false;
    }
    return true;
}

// `ttensor` holds `ne` in ggml's order (dims past either shape's own count are 1).
bool metalium_tt_shape_is(const ttnn::Tensor & ttensor, const std::array<int64_t, GGML_MAX_DIMS> & ne)
{
    const ttnn::Shape& shape = ttensor.logical_shape();
    for(size_t i = 0; i < std::min<size_t>(GGML_MAX_DIMS, shape.size()); i++) {
        if(ne[GGML_MAX_DIMS - i - 1] != shape[i]) {
            return false;
        }
    }

    if(shape.size() > GGML_MAX_DIMS) {
        for(size_t i = GGML_MAX_DIMS; i < shape.size(); i++) {
            if(shape[i] != 1) {
                return false;
            }
        }
    }
    else if(shape.size() < GGML_MAX_DIMS) {
        for(size_t i = shape.size(); i < GGML_MAX_DIMS; i++) {
            if(ne[GGML_MAX_DIMS - i - 1] != 1) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_tt_tensors_shape_equal(const ggml_tensor* ggtensor, const ttnn::Tensor& ttensor)
{
    return metalium_tt_shape_is(ttensor, {ggtensor->ne[0], ggtensor->ne[1], ggtensor->ne[2], ggtensor->ne[3]});
}

// BFLOAT8_B weight matmul accumulation: FP32 destination by default; GGML_METALIUM_BF8_MATMUL_ACCUMULATION=BF16 selects
// the BF16 destination path (for A/B comparison only; the scheduler does not admit it).
ggml_metalium_bf8_matmul_accumulation ggml_metalium_bf8_matmul_accumulation_policy()
{
    using accumulation_t = ggml_metalium_bf8_matmul_accumulation;
    static const accumulation_t mode = [] {
        constexpr const char * name = "GGML_METALIUM_BF8_MATMUL_ACCUMULATION";
        const accumulation_t parsed = ggml_metalium_env_enum(name, accumulation_t::fp32_destination,
            {{"FP32", accumulation_t::fp32_destination}, {"BF16", accumulation_t::bf16_destination}});
        if (ggml_metalium_env_set_value(name) != nullptr) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: BFLOAT8_B matmul accumulation -> {}",
                         parsed == accumulation_t::bf16_destination ? "BF16" : "FP32");
        }
        return parsed;
    }();
    return mode;
}

// K-block contract for decode-shaped matmuls: unset follows the path verdict; GGML_METALIUM_DECODE_MATMUL_BLOCKS=L1 fits
// the block to L1, =TTNN leaves ttnn's own program config.
static ggml_metalium_decode_matmul_blocks_mode ggml_metalium_decode_matmul_blocks_policy_mode()
{
    using blocks_t = ggml_metalium_decode_matmul_blocks_mode;
    static const blocks_t mode = [] {
        const blocks_t parsed = ggml_metalium_env_enum("GGML_METALIUM_DECODE_MATMUL_BLOCKS", blocks_t::arch_default,
            {{"L1", blocks_t::l1_fit}, {"TTNN", blocks_t::ttnn_default}});
        if (parsed != blocks_t::arch_default) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: decode matmul K block -> {}",
                         parsed == blocks_t::l1_fit ? "L1 fit" : "ttnn default");
        }
        return parsed;
    }();
    return mode;
}

// GGML_METALIUM_PREC_F32: what a GGML_PREC_F32 matmul request runs as. Unset follows the path verdict; 0 keeps the
// default policy; 1 honours it at the architecture's fidelity; HiFi3 / HiFi4 at that fidelity. Any other value aborts.
static ggml_metalium_prec_f32_switch ggml_metalium_prec_f32_policy_switch()
{
    static const ggml_metalium_prec_f32_switch setting = [] {
        constexpr const char * name = "GGML_METALIUM_PREC_F32";
        const ggml_metalium_prec_f32_switch parsed = ggml_metalium_env_value(name, ggml_metalium_prec_f32_switch::arch_default,
            ggml_metalium_parse_prec_f32, "1, 0, HiFi3 or HiFi4");
        if (const char * value = ggml_metalium_env_set_value(name)) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: GGML_PREC_F32 request -> {}", value);
        }
        return parsed;
    }();
    return setting;
}


// GGML_METALIUM_BF4_MATMUL_FIDELITY / GGML_METALIUM_BF8_MATMUL_FIDELITY: the switch of a `weight_dtype` store, nullopt
// when unset or for any other dtype. Any other value aborts.
static std::optional<ggml_metalium_matmul_fidelity> metalium_store_fidelity_switch(tt::tt_metal::DataType weight_dtype)
{
    static const auto read = [](const char * name) {
        const std::optional<ggml_metalium_matmul_fidelity> fidelity =
            ggml_metalium_env_optional(name, ggml_metalium_parse_fidelity, ggml_metalium_fidelity_values);
        if (fidelity.has_value()) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: {} -> {}", name, ggml_metalium_matmul_fidelity_name(*fidelity));
        }
        return fidelity;
    };
    static const std::optional<ggml_metalium_matmul_fidelity> bf4 = read("GGML_METALIUM_BF4_MATMUL_FIDELITY");
    static const std::optional<ggml_metalium_matmul_fidelity> bf8 = read("GGML_METALIUM_BF8_MATMUL_FIDELITY");
    return weight_dtype == tt::tt_metal::DataType::BFLOAT4_B ? bf4
        : weight_dtype == tt::tt_metal::DataType::BFLOAT8_B ? bf8 : std::nullopt;
}

// The fidelity a matmul over a block-float weight leaf (an uploaded store, not a view such as a cache) runs at: the
// switch's value or the path verdict; nullopt for any other weight.
static std::optional<ggml_metalium_matmul_fidelity> metalium_store_fidelity(const ggml_metalium_admission & admission,
                                                                            tt::tt_metal::DataType weight_dtype,
                                                                            const ggml_tensor * weight)
{
    const std::optional<ggml_metalium_matmul_fidelity> setting = metalium_store_fidelity_switch(weight_dtype);
    if (ggml_metalium_matmul_weight_leaf(weight) == nullptr) {
        return std::nullopt;
    }
    if (weight_dtype == tt::tt_metal::DataType::BFLOAT4_B) {
        return ggml_metalium_store_fidelity_resolve(setting, GGML_METALIUM_BF4_STORE_FIDELITY, admission);
    }
    if (weight_dtype == tt::tt_metal::DataType::BFLOAT8_B) {
        return ggml_metalium_store_fidelity_resolve(setting, GGML_METALIUM_BF8_STORE_FIDELITY, admission);
    }
    return std::nullopt;
}

ttnn::DeviceComputeKernelConfig make_matmul_compute_kernel_config(
    ttnn::IDevice* device,
    tt::tt_metal::DataType weight_dtype,
    const ggml_tensor * weight,
    bool swiglu_f32_producer,
    ggml_prec prec)
{
    GGML_ASSERT(ggml_metalium_admits_matmul_prec(prec));
    ttnn::DeviceComputeKernelConfig cfg;
    if (device->arch() == tt::ARCH::WORMHOLE_B0 || device->arch() == tt::ARCH::BLACKHOLE) {
        const ggml_metalium_admission & admission = metalium_device_admission(device);
        const auto policy = ggml_metalium_matmul_policy(
            admission,
            ggml_metalium_matmul_weight_fp32_accumulated(
                admission,
                metalium_block_float_dtype(weight_dtype), weight),
            swiglu_f32_producer,
            ggml_metalium_bf8_matmul_accumulation_policy(),
            prec,
            ggml_metalium_prec_f32_policy_switch(),
            metalium_store_fidelity(admission, weight_dtype, weight));
        if (prec == GGML_PREC_F32) {
            // One line per process for the census tooling; the guard keeps the resolve off every later request.
            static bool logged = false;
            if (!logged) {
                logged = true;
                const auto request = ggml_metalium_prec_f32_resolve(ggml_metalium_prec_f32_policy_switch(), admission);
                metalium_log_once(request.honoured
                    ? fmt::format("Metalium: a GGML_PREC_F32 matmul request takes the FP32 destination and partials at {}",
                                  request.fidelity == ggml_metalium_matmul_fidelity::hifi3 ? "HiFi3" : "HiFi4")
                    : fmt::format("Metalium: a GGML_PREC_F32 matmul request keeps the default accumulation: {}", request.reason));
            }
        }
        cfg = ttnn::WormholeComputeKernelConfig{
            .math_fidelity = policy.fidelity == ggml_metalium_matmul_fidelity::lofi ? tt::tt_metal::MathFidelity::LoFi
                : policy.fidelity == ggml_metalium_matmul_fidelity::hifi2 ? tt::tt_metal::MathFidelity::HiFi2
                : policy.fidelity == ggml_metalium_matmul_fidelity::hifi3 ? tt::tt_metal::MathFidelity::HiFi3
                : tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = policy.fp32_dest_acc_en,
            .packer_l1_acc = policy.packer_l1_acc
        };
    }
    else {
        metalium_log(GGML_LOG_LEVEL_ERROR,"Unsupported device arch {} in make_matmul_compute_kernel_config", device->arch());
        abort();
    }
    return cfg;
}

// The span the live L1 buffers hold at the top of the bank when a program is issued: the bank top minus the lowest
// occupied L1 address, 0 with nothing live.
uint32_t metalium_l1_live_reserve(ttnn::IDevice* device)
{
    const tt::tt_metal::Allocator& allocator = *device->allocator();
    const uint32_t l1_bank_top =
        static_cast<uint32_t>(allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::L1)) +
        static_cast<uint32_t>(allocator.get_bank_size(tt::tt_metal::BufferType::L1));
    const std::optional<tt::tt_metal::DeviceAddr> lowest_live_l1 = device->lowest_occupied_compute_l1_address();
    return lowest_live_l1.has_value() && *lowest_live_l1 < l1_bank_top
        ? l1_bank_top - static_cast<uint32_t>(*lowest_live_l1)
        : 0u;
}

std::optional<ttnn::operations::matmul::MatmulProgramConfig> make_decode_matmul_program_config(
    const ttnn::Tensor& activation,
    const ttnn::Tensor& weight,
    std::optional<tt::tt_metal::DataType> output_dtype,
    std::optional<tt::tt_metal::DataType> bias_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_config,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config)
{
    using tt::tt_metal::BufferType;
    using tt::tt_metal::TensorMemoryLayout;
    auto interleaved_dram = [](const ttnn::Tensor& t) {
        return t.storage_type() == ttnn::StorageType::DEVICE && t.layout() == tt::tt_metal::Layout::TILE &&
            t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            t.memory_config().buffer_type() == BufferType::DRAM;
    };
    if (!interleaved_dram(activation) || !interleaved_dram(weight) ||
        (output_memory_config.has_value() &&
         (output_memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED ||
          output_memory_config->buffer_type() != BufferType::DRAM))) {
        return std::nullopt;
    }
    // [1, 1, M, K] x [1, 1, N, K]^T only: batched heads keep ttnn's choice.
    const auto a = activation.padded_shape().to_array_4D();
    const auto w = weight.padded_shape().to_array_4D();
    const auto tile = activation.tensor_spec().tile();
    if (a[0] != 1 || a[1] != 1 || w[0] != 1 || w[1] != 1 || a[3] != w[3] ||
        tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
        return std::nullopt;
    }
    ttnn::IDevice* device = activation.device();
    const auto grid = device->compute_with_storage_grid_size();
    const auto blocks = ggml_metalium_decode_matmul_blocks_policy(
        metalium_device_admission(device),
        ggml_metalium_decode_matmul_blocks_policy_mode(),
        a[2] / tile.get_height(), a[3] / tile.get_width(), w[2] / tile.get_height(),
        grid.x * grid.y,
        tt::tt_metal::tile_size(activation.dtype()),
        tt::tt_metal::tile_size(weight.dtype()),
        tt::tt_metal::tile_size(output_dtype.value_or(activation.dtype())),
        bias_dtype.has_value() ? tt::tt_metal::tile_size(*bias_dtype) : 0u,
        compute_config.fp32_dest_acc_en,
        static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1)),
        metalium_l1_live_reserve(device));
    if (!blocks.has_value()) {
        return std::nullopt;
    }
    return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = grid,
        .in0_block_w = blocks->in0_block_w,
        .out_subblock_h = 1,
        .out_subblock_w = blocks->out_subblock_w,
        .out_block_h = 1,
        .out_block_w = blocks->per_core_N,
        .per_core_M = 1,
        .per_core_N = blocks->per_core_N,
        .fuse_batch = false,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
    };
}

// L1 handoff counts: results stored as handoffs, operands read in place, handoffs copied to DRAM interleaved, handoffs
// copied into another L1 layout. Device tests read them through get_proc_address.
std::array<std::atomic<size_t>, 4> g_l1_handoff_counts{};

static void ggml_backend_metalium_l1_handoff_counts(size_t * counts)
{
    for (size_t i = 0; i < g_l1_handoff_counts.size(); i++) {
        counts[i] = g_l1_handoff_counts[i].load();
    }
}

// GGML_METALIUM_L1_HANDOFFS: unset follows the path verdict; 1 hands one-row decode results between width-sharded L1
// programs, 0 stores them in DRAM.
// GGML_METALIUM_GLU_ROW, tri-state: the glu_row path (glu_row.hpp).
static const ggml_metalium_arch_switch g_glu_row_switch = ggml_metalium_env_switch("GGML_METALIUM_GLU_ROW");
// GGML_METALIUM_NORM_GGUF_HANDOFF, tri-state: the norm_gguf_handoff path (policy-matmul.hpp ggml_metalium_plan_l1_handoffs).
static const ggml_metalium_arch_switch g_norm_gguf_handoff_switch = ggml_metalium_env_switch("GGML_METALIUM_NORM_GGUF_HANDOFF");
// GGML_METALIUM_NORM_NARROW_HANDOFF, tri-state: the norm_narrow_handoff path (policy-matmul.hpp ggml_metalium_plan_l1_handoffs);
// unset follows its admission row (uncalibrated: off), 1 runs it.
static const ggml_metalium_arch_switch g_norm_narrow_handoff_switch = ggml_metalium_env_switch("GGML_METALIUM_NORM_NARROW_HANDOFF");
static const ggml_metalium_arch_switch g_l1_handoffs_switch =
    ggml_metalium_env_switch("GGML_METALIUM_L1_HANDOFFS");

// GGML_METALIUM_NORM_SHARDED, read once: the rms_norm_sharded switch and its core cap.
static const ggml_metalium_norm_sharded_setting & metalium_norm_sharded_setting()
{
    static const ggml_metalium_norm_sharded_setting setting = ggml_metalium_env_value("GGML_METALIUM_NORM_SHARDED",
        ggml_metalium_norm_sharded_setting{}, ggml_metalium_parse_norm_sharded,
        "1, true, yes, on, 0, false, no, off (any case) or a core count of 2 or more");
    return setting;
}

// GGML_METALIUM_PREFILL_MATMUL: unset follows the path verdict, 1 runs every matmul the plan takes on its 2D program,
// 0 keeps ttnn's config. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_matmul_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_MATMUL");
    return setting;
}

// GGML_METALIUM_MATMUL_MODEL: unset follows the path verdict; 1 plans every matmul of two or more tile rows with the cost
// model; exact does so at the K block of the plan it replaces; 0 keeps the fixed rules. Any other value aborts.
enum class metalium_matmul_model_mode : uint8_t { verdict, on, exact, off };

static metalium_matmul_model_mode metalium_matmul_model_switch()
{
    using model_t = metalium_matmul_model_mode;
    static const model_t mode = ggml_metalium_env_enum("GGML_METALIUM_MATMUL_MODEL", model_t::verdict,
        {{"1", model_t::on}, {"exact", model_t::exact}, {"0", model_t::off}});
    return mode;
}

// The architecture's cost-model coefficients, with GGML_METALIUM_MATMUL_MODEL_COEFFS ("name=value,...") over them. A bad
// value aborts.
static const ggml_metalium_matmul_cost_model & metalium_matmul_cost_model(ttnn::IDevice * device)
{
    const auto read = [](ggml_metalium_matmul_cost_model model) {
        const char * value = ggml_metalium_env_string("GGML_METALIUM_MATMUL_MODEL_COEFFS");
        if (!ggml_metalium_matmul_cost_model_parse(value, &model)) {
            GGML_ABORT("GGML_METALIUM_MATMUL_MODEL_COEFFS: bad entry in '%s'", value);
        }
        return model;
    };
    static const ggml_metalium_matmul_cost_model blackhole = read(ggml_metalium_matmul_cost_model_blackhole());
    static const ggml_metalium_matmul_cost_model wormhole = read(ggml_metalium_matmul_cost_model_wormhole());
    return device->arch() == tt::ARCH::BLACKHOLE ? blackhole : wormhole;
}

// GGML_METALIUM_PREFILL_STORE_VIEW: unset follows the path verdict, 1 lets a matmul of two or more tile rows read a
// DRAM-sharded store through its page view, 0 keeps the in-place and copy reads. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_store_view_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_STORE_VIEW");
    return setting;
}

// GGML_METALIUM_PREFILL_STORE_K_BLOCK: unset follows the path verdict, 1 keeps the store's plan at a K block of at least
// GGML_METALIUM_STORE_K_BLOCK_FLOOR tiles where L1 allows, 0 the unfloored plan. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_store_k_block_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_STORE_K_BLOCK");
    return setting;
}

// The sweep's override (get_proc_address "ggml_backend_metalium_matmul_plan_force"): family -1 none, 0 the fixed rules,
// 1 the planner's choice, 2 the in-place sharded candidate of rank `rank`, 3 the store's transient copy then the
// interleaved candidate of that rank, 4 the interleaved candidate, 5 the store's page-view candidate, 6 the fixed
// in-place plan over the store's page view. The last plan taken is exposed as "ggml_backend_metalium_matmul_plan_last".
static std::atomic<int> g_matmul_force_family{-1};
static std::atomic<int> g_matmul_force_rank{0};
static std::mutex g_matmul_last_mutex;
static std::string g_matmul_last;
static std::string g_matmul_last_sharded;  // last plan over a DRAM-sharded store since the override was set

static void ggml_backend_metalium_matmul_plan_force(int family, int rank)
{
    std::lock_guard<std::mutex> lock(g_matmul_last_mutex);
    g_matmul_force_family = family;
    g_matmul_force_rank = rank;
    g_matmul_last.clear();
    g_matmul_last_sharded.clear();
}

// "<sharded record> || <last record>" where a matmul over a store was planned since the override was set, else the last
// record.
static size_t ggml_backend_metalium_matmul_plan_last(char * buf, size_t size)
{
    std::lock_guard<std::mutex> lock(g_matmul_last_mutex);
    const std::string text = g_matmul_last_sharded.empty() || g_matmul_last_sharded == g_matmul_last
        ? g_matmul_last : g_matmul_last_sharded + " || " + g_matmul_last;
    if (buf != nullptr && size != 0) {
        std::snprintf(buf, size, "%s", text.c_str());
    }
    return text.size();
}

static void metalium_matmul_plan_record(std::string line)
{
    std::lock_guard<std::mutex> lock(g_matmul_last_mutex);
    if (line.rfind("site=sharded", 0) == 0) {
        g_matmul_last_sharded = line;
    }
    g_matmul_last = std::move(line);
}

// Whether the cost model plans this device's matmuls (and whether at the replaced plan's K block).
static bool metalium_matmul_model_takes(ttnn::IDevice * device, bool * exact)
{
    *exact = false;
    const int family = g_matmul_force_family.load();
    if (family >= 0) {
        return family != 0 && family != 6;
    }
    const metalium_matmul_model_mode mode = metalium_matmul_model_switch();
    *exact = mode == metalium_matmul_model_mode::exact;
    const char * reason = nullptr;
    return ggml_metalium_matmul_model_admits(
        mode == metalium_matmul_model_mode::off ? ggml_metalium_arch_switch::off
            : mode == metalium_matmul_model_mode::verdict ? ggml_metalium_arch_switch::arch_default : ggml_metalium_arch_switch::on,
        metalium_device_admission(device), &reason);
}

// The ranked candidates of one problem, cached (a graph asks the same shapes once per layer).
static const std::vector<ggml_metalium_matmul_candidate> & metalium_matmul_candidates(
    const ggml_metalium_matmul_problem & p, const ggml_metalium_matmul_cost_model & model, bool allow_copy, bool allow_view)
{
    static std::mutex mutex;
    static std::unordered_map<std::string, std::vector<ggml_metalium_matmul_candidate>> cache;
    const std::string key = fmt::format("{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}", p.m_tiles, p.k_tiles, p.n_tiles, p.grid_x,
        p.grid_y, p.shard_tiles, p.act_tile_bytes, p.weight_tile_bytes, p.out_tile_bytes, p.fp32_output, p.fp32_dest_acc,
        p.packer_l1_acc, p.fidelity_phases, p.l1_budget, p.required_k_block, allow_copy * 2 + allow_view, (const void *) &model);
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it == cache.end()) {
        using read = ggml_metalium_matmul_read;
        it = cache.emplace(key, p.shard_tiles == 0 ? ggml_metalium_matmul_plan_candidates(p, model, {read::interleaved})
            : allow_copy && allow_view ? ggml_metalium_matmul_plan_candidates(p, model, {read::sharded, read::sharded_copy, read::sharded_view})
            : allow_copy ? ggml_metalium_matmul_plan_candidates(p, model, {read::sharded, read::sharded_copy})
            : allow_view ? ggml_metalium_matmul_plan_candidates(p, model, {read::sharded, read::sharded_view})
                         : ggml_metalium_matmul_plan_candidates(p, model, {read::sharded})).first;
    }
    return it->second;
}

// The candidate a matmul takes: the forced family's candidate of the forced rank (clamped), else the model's first.
static std::optional<ggml_metalium_matmul_candidate> metalium_matmul_pick(const std::vector<ggml_metalium_matmul_candidate> & candidates,
                                                                          bool sharded_site, size_t * rank_out, size_t * family_count)
{
    const int family = g_matmul_force_family.load();
    std::optional<ggml_metalium_matmul_read> want;
    if (family == 2 && sharded_site) {
        want = ggml_metalium_matmul_read::sharded;
    } else if (family == 3 && sharded_site) {
        want = ggml_metalium_matmul_read::sharded_copy;
    } else if (family == 5 && sharded_site) {
        want = ggml_metalium_matmul_read::sharded_view;
    } else if ((family == 3 || family == 4 || family == 5) && !sharded_site) {
        want = ggml_metalium_matmul_read::interleaved;
    }
    const size_t rank = want.has_value() ? (size_t) std::max(0, g_matmul_force_rank.load()) : 0;
    size_t seen = 0;
    std::optional<ggml_metalium_matmul_candidate> pick;
    for (const ggml_metalium_matmul_candidate & c : candidates) {
        if (want.has_value() && c.read != *want) {
            continue;
        }
        if (seen <= rank) {
            pick = c;
            *rank_out = seen;
        }
        seen++;
    }
    *family_count = seen;
    return pick;
}

// Whether the planner's own choice runs (no override, or the sweep's model family); other families force one candidate.
static bool metalium_matmul_chooses()
{
    return g_matmul_force_family.load() < 2;
}

// The interleaved plan a store site chose for its transient copy, keyed by the problem: the interleaved site that runs
// on the copy next takes it and drops any other.
struct metalium_matmul_copy_plan { std::string key; ggml_metalium_matmul_candidate plan; };
static thread_local std::optional<metalium_matmul_copy_plan> g_matmul_copy_plan;

static std::string metalium_matmul_copy_key(const ggml_metalium_matmul_problem & p)
{
    return fmt::format("{} {} {} {} {} {} {}", p.m_tiles, p.k_tiles, p.n_tiles, p.act_tile_bytes, p.weight_tile_bytes, p.out_tile_bytes,
                       p.fidelity_phases);
}

// Whether the store's transient copy fits beside the matmul's output in a bank's largest free DRAM block.
static bool metalium_matmul_copy_fits(ttnn::IDevice * device, const ggml_metalium_matmul_problem & p)
{
    using tt::tt_metal::BufferType;
    const auto & allocator = device->allocator();
    return ggml_metalium_matmul_copy_fits(p, allocator->get_num_banks(BufferType::DRAM), allocator->get_alignment(BufferType::DRAM),
                                          allocator->get_statistics(BufferType::DRAM).largest_free_block_bytes);
}

static uint32_t metalium_fidelity_phases(tt::tt_metal::MathFidelity fidelity)
{
    // MathFidelity numbers HiFi2..HiFi4 by their phases; LoFi (one phase) is 0.
    return std::max<uint32_t>(static_cast<uint32_t>(fidelity), 1);
}

// One record of a plan taken: the problem, how it was chosen, the plan and its estimate.
static std::string metalium_matmul_plan_line(const char * site, const char * chosen, const ggml_metalium_matmul_problem & p,
                                             ggml_metalium_matmul_candidate c, const ggml_metalium_matmul_cost_model & model,
                                             size_t rank, size_t count)
{
    ggml_metalium_matmul_plan_cost(p, model, c);
    return fmt::format("site={} chosen={} M={} K={} N={} gx={} gy={} shard={} act={} wt={} out={} fp32out={} fp32dest={} l1acc={} "
                       "phases={} budget={} kreq={} rank={} count={} {}", site, chosen, p.m_tiles, p.k_tiles, p.n_tiles, p.grid_x, p.grid_y,
                       p.shard_tiles,
                       p.act_tile_bytes, p.weight_tile_bytes, p.out_tile_bytes, (int) p.fp32_output, (int) p.fp32_dest_acc,
                       (int) p.packer_l1_acc, p.fidelity_phases, p.l1_budget, p.required_k_block, rank, count,
                       ggml_metalium_matmul_plan_describe(c));
}

// GGML_METALIUM_PREFILL_MATMUL_DEEP_K: unset follows the path verdict. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_matmul_deep_k_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_MATMUL_DEEP_K");
    return setting;
}

// The 2D program config of a matmul of two or more tile rows, [1, 1, M, K] x [1, 1, N, K]^T over interleaved DRAM
// operands and output, with `fused_activation` in its program; nullopt keeps ttnn's choice.
static std::optional<ttnn::operations::matmul::MatmulProgramConfig> make_prefill_matmul_program_config(
    const ttnn::Tensor& activation,
    const ttnn::Tensor& weight,
    std::optional<tt::tt_metal::DataType> output_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_config,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& fused_activation = std::nullopt)
{
    using tt::tt_metal::BufferType;
    using tt::tt_metal::TensorMemoryLayout;
    auto interleaved_dram = [](const ttnn::Tensor& t) {
        return t.storage_type() == ttnn::StorageType::DEVICE && t.layout() == tt::tt_metal::Layout::TILE &&
            t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            t.memory_config().buffer_type() == BufferType::DRAM;
    };
    if (!interleaved_dram(activation) || !interleaved_dram(weight) ||
        (output_memory_config.has_value() &&
         (output_memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED ||
          output_memory_config->buffer_type() != BufferType::DRAM))) {
        return std::nullopt;
    }
    const auto a = activation.padded_shape().to_array_4D();
    const auto w = weight.padded_shape().to_array_4D();
    const auto tile = activation.tensor_spec().tile();
    if (a[0] != 1 || a[1] != 1 || w[0] != 1 || w[1] != 1 || a[3] != w[3] ||
        tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH ||
        a[2] < 2 * tt::constants::TILE_HEIGHT) {
        return std::nullopt;
    }
    ttnn::IDevice* device = activation.device();
    const auto grid = device->compute_with_storage_grid_size();
    const tt::tt_metal::DataType out_dtype = output_dtype.value_or(activation.dtype());
    const uint32_t l1_bank = static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1));
    const uint32_t l1_reserve = metalium_l1_live_reserve(device);
    const auto fixed_plan = [&] {
        // Asked only where the plan applies it: at ggml_metalium_prefill_matmul_deep_k_min_rows tile rows or more.
        const char * deep_refusal = nullptr;
        const bool deep_k = static_cast<uint32_t>(a[2] / tile.get_height()) >= ggml_metalium_prefill_matmul_deep_k_min_rows &&
            metalium_prefill_matmul_deep_k_switch() != ggml_metalium_arch_switch::off &&
            ggml_metalium_prefill_matmul_deep_k_admits(metalium_prefill_matmul_deep_k_switch(), metalium_device_admission(device),
                                                       &deep_refusal);
        return ggml_metalium_prefill_matmul_plan_for(
            a[2] / tile.get_height(), a[3] / tile.get_width(), w[2] / tile.get_height(), grid.x, grid.y,
            tt::tt_metal::tile_size(activation.dtype()), tt::tt_metal::tile_size(weight.dtype()), tt::tt_metal::tile_size(out_dtype),
            out_dtype == tt::tt_metal::DataType::FLOAT32, compute_config.fp32_dest_acc_en, l1_bank, l1_reserve, deep_k);
    };
    const uint32_t above = ggml_metalium_l1_budget_above_tenants(l1_bank, l1_reserve);
    ggml_metalium_matmul_problem problem;
    problem.m_tiles = static_cast<uint32_t>(a[2] / tile.get_height());
    problem.k_tiles = static_cast<uint32_t>(a[3] / tile.get_width());
    problem.n_tiles = static_cast<uint32_t>(w[2] / tile.get_height());
    problem.grid_x = static_cast<uint32_t>(grid.x);
    problem.grid_y = static_cast<uint32_t>(grid.y);
    problem.act_tile_bytes = static_cast<uint32_t>(tt::tt_metal::tile_size(activation.dtype()));
    problem.weight_tile_bytes = static_cast<uint32_t>(tt::tt_metal::tile_size(weight.dtype()));
    problem.out_tile_bytes = static_cast<uint32_t>(tt::tt_metal::tile_size(out_dtype));
    problem.fp32_output = out_dtype == tt::tt_metal::DataType::FLOAT32;
    problem.fp32_dest_acc = compute_config.fp32_dest_acc_en;
    problem.packer_l1_acc = compute_config.packer_l1_acc;
    problem.fidelity_phases = metalium_fidelity_phases(compute_config.math_fidelity);
    problem.l1_budget = above;
    const ggml_metalium_matmul_cost_model & model = metalium_matmul_cost_model(device);
    auto config_of = [&](const ggml_metalium_matmul_candidate & c) -> ttnn::operations::matmul::MatmulProgramConfig {
        return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig{
            .compute_with_storage_grid_size = tt::tt_metal::CoreCoord(c.columns, c.rows),
            .in0_block_w = c.in0_block_w,
            .out_subblock_h = c.out_subblock_h,
            .out_subblock_w = c.out_subblock_w,
            .out_block_h = c.out_block_h,
            .out_block_w = c.out_block_w,
            .per_core_M = c.per_core_M,
            .per_core_N = c.per_core_N,
            .transpose_mcast = false,
            .fused_activation = fused_activation,
            .fuse_batch = false,
        };
    };
    bool exact = false;
    if (metalium_matmul_model_takes(device, &exact)) {
        // The fixed plan competes where its path runs; ttnn's own config has no estimate, so the model's pick runs there.
        const bool fixed_runs = ggml_metalium_arch_switch_on(metalium_prefill_matmul_switch(), ggml_metalium_arch_path::prefill_matmul_2d,
                                                             metalium_device_admission(device));
        const auto fixed = exact || fixed_runs ? fixed_plan() : std::nullopt;
        if (!exact || fixed.has_value()) {
            problem.required_k_block = exact ? fixed->in0_block_w : 0u;
            const auto & candidates = metalium_matmul_candidates(problem, model, false, false);
            size_t rank = 0, count = candidates.size();
            std::optional<ggml_metalium_matmul_candidate> pick;
            if (metalium_matmul_chooses()) {
                const auto handed = std::exchange(g_matmul_copy_plan, std::nullopt);
                if (handed.has_value() && handed->key == metalium_matmul_copy_key(problem)) {
                    pick = handed->plan;   // the store's copy: the plan its site chose
                } else {
                    ggml_metalium_matmul_cost_model interleaved = model;
                    interleaved.fixed_margin = model.interleaved_margin;
                    pick = ggml_metalium_matmul_plan_choose(problem, interleaved, candidates,
                        fixed_runs && fixed.has_value() ? std::optional(ggml_metalium_matmul_candidate_of(*fixed)) : std::nullopt, std::nullopt, false);
                }
            } else {
                pick = metalium_matmul_pick(candidates, false, &rank, &count);
            }
            if (pick.has_value()) {
                const std::string line = metalium_matmul_plan_line("interleaved", "model", problem, *pick, model, rank, count);
                metalium_log_once(fmt::format("matmul plan: {}", line));
                metalium_matmul_plan_record(line);
                return config_of(*pick);
            }
        }
    }
    const char * refusal = nullptr;
    if (!ggml_metalium_prefill_matmul_admits(metalium_prefill_matmul_switch(), metalium_device_admission(device), &refusal)) {
        metalium_matmul_plan_record(fmt::format("site=interleaved chosen=ttnn M={} K={} N={}", problem.m_tiles, problem.k_tiles,
                                                problem.n_tiles));
        return std::nullopt;
    }
    const auto plan = fixed_plan();
    if (!plan.has_value()) {
        return std::nullopt;
    }
    const ggml_metalium_matmul_candidate c = ggml_metalium_matmul_candidate_of(*plan);
    metalium_log_once(fmt::format("an interleaved weight read at {} tile rows (K {} tiles, N {} tiles): {} x {} cores, K block {}, "
                                  "output block {} rows x {} columns", problem.m_tiles, problem.k_tiles, problem.n_tiles, c.columns,
                                  c.rows, c.in0_block_w, c.out_block_h, c.out_block_w));
    metalium_matmul_plan_record(metalium_matmul_plan_line("interleaved", "fixed", problem, c, model, 0, 0));
    return config_of(c);
}

std::optional<ttnn::operations::matmul::MatmulProgramConfig> ggml_metalium_prefill_matmul_program_config(
    const ttnn::Tensor& activation,
    const ttnn::Tensor& weight,
    std::optional<tt::tt_metal::DataType> output_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_config,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config)
{
    return make_prefill_matmul_program_config(activation, weight, output_dtype, compute_config, output_memory_config);
}

// GGML_METALIUM_NORM_ROW0_HEADS and GGML_METALIUM_NORM_ROW0_W<D> (W2816S: the row times a constant), tri-state: the norm_row0
// paths (norm_row0.hpp), per head and one per row width (5120 and plain 2816 lost to the sharded norm in kernel time); GGML_METALIUM_NORM_ROW0 sets those left unset. With
// GGML_METALIUM_NORM_ROW0_POISON=1 (op tests) x's tile padding is filled with NaN first, so a read past row 0 fails.
static std::atomic<size_t> g_norm_row0_runs{0};
extern "C" size_t ggml_backend_metalium_norm_row0_runs(void);
extern "C" size_t ggml_backend_metalium_norm_row0_runs(void) {
    return g_norm_row0_runs.load();
}

// The path of a shape the NORM_ROW0 op tests cover (the gate models' one-token norms), COUNT for any other.
static ggml_metalium_arch_path metalium_norm_row0_path(const ttggml::norm_row0_args & a, bool weighted)
{
    using path = ggml_metalium_arch_path;
    if(a.heads == 1) {
        if(!weighted) return path::COUNT;
        if(a.scale != 1.0f) return a.head_dim == 2816 ? ggml_metalium_arch_path::norm_row0_w2816s : path::COUNT;
        switch(a.head_dim) {
            case 512: return ggml_metalium_arch_path::norm_row0_w512;
            case 768: return ggml_metalium_arch_path::norm_row0_w768;
            case 2048: return ggml_metalium_arch_path::norm_row0_w2048;
            case 2304: return ggml_metalium_arch_path::norm_row0_w2304;
            default: return path::COUNT;
        }
    }
    static constexpr std::array<std::array<uint32_t, 2>, 7> heads = {{{256, 24}, {256, 4}, {256, 16}, {256, 2}, {256, 8}, {512, 16}, {512, 2}}};
    return a.scale == 1.0f && std::find(heads.begin(), heads.end(), std::array<uint32_t, 2>{a.head_dim, a.heads}) != heads.end()
        ? ggml_metalium_arch_path::norm_row0 : path::COUNT;
}

static ggml_metalium_arch_switch metalium_norm_row0_switch(ggml_metalium_arch_path p)
{
    using path = ggml_metalium_arch_path;
    static const ggml_metalium_arch_switch all = ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0");
    static const std::map<path, ggml_metalium_arch_switch> own = {
        {ggml_metalium_arch_path::norm_row0, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_HEADS")},
        {ggml_metalium_arch_path::norm_row0_w512, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_W512")},
        {ggml_metalium_arch_path::norm_row0_w768, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_W768")},
        {ggml_metalium_arch_path::norm_row0_w2048, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_W2048")},
        {ggml_metalium_arch_path::norm_row0_w2304, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_W2304")},
        {ggml_metalium_arch_path::norm_row0_w2816s, ggml_metalium_env_switch("GGML_METALIUM_NORM_ROW0_W2816S")},
    };
    const ggml_metalium_arch_switch s = own.at(p);
    return s != ggml_metalium_arch_switch::arch_default ? s : all;
}

std::optional<ttnn::Tensor> metalium_norm_row0(ttnn::IDevice * device, const ttnn::Tensor & x, const ttnn::Tensor * weight,
                                               const ttggml::norm_row0_args & args, const tt::tt_metal::MemoryConfig & out)
{
    const ggml_metalium_admission & admission = metalium_device_admission(device);
    const ggml_metalium_arch_path path = metalium_norm_row0_path(args, weight != nullptr);
    if(path == ggml_metalium_arch_path::COUNT || !ggml_metalium_arch_switch_on(metalium_norm_row0_switch(path), path, admission) ||
       ttggml::norm_row0_refusal(x, nullptr, args, out) != nullptr) {
        return std::nullopt;
    }
    std::optional<ttnn::Tensor> w;
    if(weight != nullptr) {
        const std::shared_ptr<ttnn::Tensor> packed = ttggml::norm_row0_weight(*weight, x.dtype());
        if(packed == nullptr) {
            metalium_log_once("norm_row0: a weight first seen under a trace capture; the sharded norm runs");
            return std::nullopt;
        }
        w = *packed;
    }
    if(const char * refusal = ttggml::norm_row0_refusal(x, w.has_value() ? &*w : nullptr, args, out)) {
        metalium_log_once(fmt::format("norm_row0: {}; the sharded norm runs", refusal));
        return std::nullopt;
    }
    static const bool poison = ggml_metalium_env_flag("GGML_METALIUM_NORM_ROW0_POISON");
    const ttnn::Tensor xs = poison ? ttnn::fill_implicit_tile_padding(x, ggml_metalium_pad_value{std::nanf("")}) : x;
    ttnn::Tensor y = ttggml::norm_row0(xs, w, args, out);
    g_norm_row0_runs.fetch_add(1);
    admission.mark_taken(path);
    metalium_log_once(fmt::format("norm_row0: {} x {}{}{}, {} {} from {} into {}", args.heads, args.head_dim, w.has_value() ? ", weight" : "",
                                  args.scale != 1.0f ? ", scale" : "", x.dtype(), x.logical_shape(), x.is_sharded() ? "L1 shards" : "interleaved",
                                  out.is_sharded() ? "L1 shards" : "interleaved"));
    return y;
}

// The per-head form of a norm's x: a one-token projection row read at offset + h * stride for head h.
std::optional<metalium_norm_row0_heads> metalium_norm_row0_heads_of(const ggml_tensor * x)
{
    const ggml_tensor * row = x->view_src;
    if((x->op != GGML_OP_VIEW && x->op != GGML_OP_RESHAPE) || row == nullptr || x->type != GGML_TYPE_F32 ||
       row->type != GGML_TYPE_F32 || x->ne[1] < 2 || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
       row->ne[1] != 1 || row->ne[2] != 1 || row->ne[3] != 1 || !ggml_is_contiguous(row) || x->view_offs % sizeof(float) != 0) {
        return std::nullopt;
    }
    return metalium_norm_row0_heads{row, static_cast<uint32_t>(x->view_offs / sizeof(float)),
                                    static_cast<uint32_t>(x->nb[1] / sizeof(float))};
}

ttnn::Tensor metalium_rms_norm(
    ttnn::IDevice* device,
    const ttnn::Tensor& x,
    float eps,
    const std::optional<const ttnn::Tensor>& weight,
    const std::optional<const ttnn::Tensor>& bias,
    bool keep_sharded,
    const ttnn::Tensor* stored_weight)
{
    using tt::tt_metal::tile_size;
    const ggml_metalium_norm_sharded_setting & norm_sharded = metalium_norm_sharded_setting();
    GGML_ASSERT(
        device->arch() == tt::ARCH::WORMHOLE_B0 ||
        device->arch() == tt::ARCH::BLACKHOLE);
    // FP32 destination and exact rsqrt at every width: ttnn::rms_norm's default (BF16 destination, approximate rsqrt)
    // sums the row's squares in BF16 and spills the sum to a BF16 CB between blocks, which drops low bits.
    const ttnn::DeviceComputeKernelConfig config = ttnn::WormholeComputeKernelConfig{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    const bool one_row = x.layout() == tt::tt_metal::Layout::TILE && x.logical_volume() == x.logical_shape()[-1];
    const ttggml::norm_row0_args row0{.heads = 1, .head_dim = x.logical_shape()[-1], .eps = eps};
    // packed by the stored weight's buffer: a per-call typecast is a new buffer each pass, never found under a trace capture
    const ttnn::Tensor * row0_weight = stored_weight != nullptr ? stored_weight : weight.has_value() ? &*weight : nullptr;
    if(one_row && !keep_sharded && !bias.has_value()) {
        if(std::optional<ttnn::Tensor> y = metalium_norm_row0(device, x, row0_weight, row0,
                                                              x.is_sharded() ? ttnn::DRAM_MEMORY_CONFIG : x.memory_config())) {
            return *y;
        }
    }
    // The sharded program takes TILE input only (ROW_MAJOR input is interleaved-only).
    const ggml_metalium_admission & admission = metalium_device_admission(device);
    if (ggml_metalium_dense_decode_switch_on(norm_sharded.mode, ggml_metalium_arch_path::rms_norm_sharded, admission) &&
            x.layout() == tt::tt_metal::Layout::TILE) {
        const tt::tt_metal::Tile tile = x.tensor_spec().tile();
        const uint32_t width = x.padded_shape()[-1];
        const uint32_t m_tiles = static_cast<uint32_t>(x.physical_volume() / width / tile.get_height());
        const tt::tt_metal::CoreCoord grid = device->compute_with_storage_grid_size();
        const uint32_t live_l1 = metalium_l1_live_reserve(device);
        auto plan_within = [&](uint32_t l1_reserve) {
            return ggml_metalium_norm_shard_plan_for(
                m_tiles, width / tile.get_width(), x.logical_shape()[-1] % tile.get_width() != 0, grid.x, grid.y, norm_sharded.max_cores,
                tile_size(x.dtype()), tile_size(x.dtype()),
                weight.has_value() ? tile_size(weight->dtype()) : 0u, bias.has_value() ? tile_size(bias->dtype()) : 0u,
                true, ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*device), l1_reserve));
        };
        const auto plan = plan_within(live_l1);
        if (!plan.has_value() && plan_within(0).has_value()) {
            metalium_log_once(fmt::format("RMS norm {} x {} tiles: interleaved, the live L1 buffers ({} B) leave no room for the shards",
                m_tiles, width / tile.get_width(), live_l1));
        }
        const char * reason = nullptr;
        if (plan.has_value() && ggml_metalium_rms_norm_sharded_admitted(norm_sharded.mode, admission, &reason)) {
            metalium_log_once(fmt::format("RMS norm {} x {} tiles: width-sharded over {} cores ({} x {}, {} tiles each)",
                m_tiles, width / tile.get_width(), plan->cores, plan->grid_x, plan->grid_y, plan->block_w));
            const tt::tt_metal::MemoryConfig sharded(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1,
                tt::tt_metal::ShardSpec(
                    tt::tt_metal::num_cores_to_corerangeset(plan->cores, tt::tt_metal::CoreCoord{plan->grid_x, plan->grid_y}, true),
                    {m_tiles * tile.get_height(), plan->block_w * tile.get_width()},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            if (one_row && keep_sharded && !bias.has_value()) {
                if (std::optional<ttnn::Tensor> y = metalium_norm_row0(device, x, row0_weight, row0, sharded)) {
                    return *y;
                }
            }
            if (x.memory_config() == sharded) {
                g_l1_handoff_counts[1]++;
            }
            ttnn::Tensor y = ttnn::rms_norm(
                x.memory_config() == sharded ? x : ttnn::to_memory_config(x, sharded), eps, weight, bias, std::nullopt, sharded,
                ttnn::prim::LayerNormShardedMultiCoreProgramConfig{
                    .compute_with_storage_grid_size = grid,
                    .subblock_w = plan->subblock_w,
                    .block_h = m_tiles,
                    .block_w = plan->block_w,
                    .inplace = false,
                },
                config);
            return keep_sharded ? y : ttnn::to_memory_config(y, x.is_sharded() ? ttnn::DRAM_MEMORY_CONFIG : x.memory_config());
        }
    }
    if (x.is_sharded()) {
        return ttnn::rms_norm(ttnn::to_memory_config(x, ttnn::DRAM_MEMORY_CONFIG), eps, weight, bias, std::nullopt, std::nullopt,
                              std::nullopt, config);
    }
    if (!bias.has_value()) {
        if (std::optional<ttnn::Tensor> wide = ggml_metalium_rms_norm_wide(device, x, eps, weight)) {
            return *wide;
        }
    }
    return ttnn::rms_norm(x, eps, weight, bias, std::nullopt, std::nullopt, std::nullopt, config);
}

// HiFi4 without fp32 destination accumulation: with it the cross-core combine of the sdpa_decode kernel is wrong.
ttnn::DeviceComputeKernelConfig make_attention_compute_kernel_config(ttnn::IDevice* device)
{
    GGML_ASSERT(
        device->arch() == tt::ARCH::WORMHOLE_B0 ||
        device->arch() == tt::ARCH::BLACKHOLE);
    return ttnn::WormholeComputeKernelConfig{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = GGML_METALIUM_SDPA_DECODE_FP32_DEST,
        .packer_l1_acc = false
    };
}

const ggml_backend_metalium_debug_flags g_debug_flags = []() {
    return ggml_backend_metalium_debug_flags {
        .print_rejected_ops = ggml_metalium_env_flag("GGML_METALIUM_PRINT_REJECTED_OPS"),
        .disable_program_cache = ggml_metalium_env_flag("GGML_METALIUM_DISABLE_PROGRAM_CACHE"),
        .disable_graph_compiler = ggml_metalium_env_flag("GGML_METALIUM_DISABLE_GRAPH_COMPILER"),
        .print_trace_mem = ggml_metalium_env_flag("GGML_METALIUM_TRACE_MEM"),
        .release_activations = ggml_metalium_env_flag("GGML_METALIUM_RELEASE_ACTIVATIONS"),
        .print_reorder_mem = ggml_metalium_env_flag("GGML_METALIUM_REORDER_MEM"),
        .no_reorder = !ggml_metalium_env_flag("GGML_METALIUM_REORDER", true),
        .trace_verify = ggml_metalium_env_flag("GGML_METALIUM_TRACE_VERIFY"),
        .trace_verify_every = (uint64_t) ggml_metalium_env_int("GGML_METALIUM_TRACE_VERIFY_EVERY", 1, 1, INT64_MAX),
        .print_trace_stats = ggml_metalium_env_flag("GGML_METALIUM_TRACE_STATS"),
        .print_fit = ggml_metalium_env_flag("GGML_METALIUM_PRINT_FIT")
    };
}();

metalium_host_ledger g_metalium_host_ledger;

metalium_host_times g_metalium_host_times;

static void metalium_host_mark(metalium_host_times::clock::time_point & at) {
    if(g_debug_flags.print_trace_stats) at = metalium_host_times::clock::now();
}

// The host fields of a stats line: this pass's microseconds in graph_compute by stage, the gap since the previous line,
// and the backend calls inside that gap (us/calls); the call counters start over.
static std::string metalium_host_times_fields() {
    metalium_host_times & h = g_metalium_host_times;
    const auto now = metalium_host_times::clock::now();
    const auto us = [](metalium_host_times::clock::time_point a, metalium_host_times::clock::time_point b) {
        return a.time_since_epoch().count() == 0 || b < a ? -1.0 : std::chrono::duration<double, std::micro>(b - a).count();
    };
    std::string out = fmt::format(" | host us={:.0f} [prelude {:.0f} kv {:.0f} release {:.0f} dispatch {:.0f}] gap={:.0f}",
        us(h.enter, now), us(h.enter, h.prelude), us(h.prelude, h.kv), us(h.kv, h.release), us(h.release, now),
        us(h.last_line, h.enter));
    static const char * const names[metalium_host_times::calls] = {"set", "get", "sync", "supports", "optimize"};
    for(int i = 0; i < metalium_host_times::calls; i++) {
        out += fmt::format(" {}={:.0f}/{}", names[i], h.ns[i].exchange(0) / 1000.0, h.count[i].exchange(0));
    }
    h.last_line = now;
    return out;
}

// GGML_METALIUM_ADD_ID: unset follows the path verdict; 0 keeps ADD_ID on the CPU, 1 runs it (the DRAM share below
// still bounds each node).
static const ggml_metalium_arch_switch g_add_id_switch = ggml_metalium_env_switch("GGML_METALIUM_ADD_ID");
static const std::optional<double> g_add_id_max_dram_fraction_set = ggml_metalium_env_optional(
    "GGML_METALIUM_ADD_ID_MAX_DRAM_FRACTION", ggml_metalium_parse_fraction, "a number in (0, 1]");
static const double g_add_id_max_dram_fraction = g_add_id_max_dram_fraction_set.value_or(ggml_metalium_add_id_default_max_dram_fraction);
// The share a node kept for its bias fold may take: the fold's own, or the fraction set when it is smaller.
static const double g_add_id_fold_max_dram_fraction =
    std::min(ggml_metalium_add_id_fold_max_dram_fraction, g_add_id_max_dram_fraction_set.value_or(1.0));
// GGML_METALIUM_SOFT_MAX_FP32: unset follows the path verdict; 1 computes every SOFT_MAX in FP32, 0 keeps ttnn::softmax.
static const ggml_metalium_arch_switch g_soft_max_fp32_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SOFT_MAX_FP32");
// 0 keeps the SSM_CONV chain, the GDN core, the SSM_SCAN lowering or the WKV7 recurrence on the CPU; unset, 1 or
// calibrate runs each wherever its predicate admits the node.
static const ggml_metalium_ssm_conv_switch g_ssm_conv_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SSM_CONV", true);
// GGML_METALIUM_SSM_CONV_STEP: unset follows the ssm_conv_step verdict, 1 runs the one-token conv window as one program,
// 0 keeps the composed chain; nested under GGML_METALIUM_SSM_CONV.
static const ggml_metalium_arch_switch g_ssm_conv_step_switch = ggml_metalium_env_switch("GGML_METALIUM_SSM_CONV_STEP");
// GGML_METALIUM_SSM_SCAN_GATE: unset follows the ssm_scan_gate verdict, 1 takes Mamba-2's D skip and SiLU(z) gate into the
// one-token fused scan, 0 keeps them composed.
static const ggml_metalium_arch_switch g_ssm_scan_gate_switch = ggml_metalium_env_switch("GGML_METALIUM_SSM_SCAN_GATE");
static const ggml_metalium_gdn_switch g_gdn_switch = ggml_metalium_env_switch("GGML_METALIUM_GDN", true);
static const ggml_metalium_wkv7_switch g_wkv7_switch = ggml_metalium_env_switch("GGML_METALIUM_WKV7", true);
static const ggml_metalium_ssm_scan_switch g_ssm_scan_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SSM_SCAN", true);
// GGML_METALIUM_SSM_SCAN_FUSED: which lowering the SSM_SCAN lowering takes; nested under GGML_METALIUM_SSM_SCAN.
static const ggml_metalium_ssm_scan_fused_switch g_ssm_scan_fused_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SSM_SCAN_FUSED");
// GGML_METALIUM_SSM_SCAN_FUSED_LOOP: whether the fused lowering runs its token loop; nested under the switch above.
static const ggml_metalium_ssm_scan_fused_loop_switch g_ssm_scan_fused_loop_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SSM_SCAN_FUSED_LOOP");
// The MUL_MAT_ID lowering needs ttnn::sparse_matmul's `indices` operand (CMake probes the header).
#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
static constexpr bool g_have_indexed_sparse_matmul = true;
#else
static constexpr bool g_have_indexed_sparse_matmul = false;
#endif
// GGML_METALIUM_MUL_MAT_ID: unset follows the path verdict; 0 keeps MUL_MAT_ID and its expert weights on the CPU, 1 (or
// calibrate) runs it.
static const ggml_metalium_mul_mat_id_switch g_mul_mat_id_switch = ggml_metalium_env_switch("GGML_METALIUM_MUL_MAT_ID", true);
// GGML_METALIUM_MUL_MAT_ID_GROUPS: unset follows the path verdict; 0 keeps the batched and rows forms, 1 offers the
// expert-groups form to the shape rule.
ggml_metalium_arch_switch metalium_mul_mat_id_groups_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_MUL_MAT_ID_GROUPS");
    return setting;
}
// The switches of the paths an ADD_ID over its DRAM share needs to fold its bias into the expert-groups matmul.
static const ggml_metalium_add_id_fold_switches & metalium_add_id_fold_switches()
{
    static const ggml_metalium_add_id_fold_switches switches = {
        ggml_metalium_moe_groups_bias_switch(), metalium_mul_mat_id_groups_switch(), metalium_moe_glu_groups_switch(),
        metalium_moe_combine_switch(), metalium_moe_combine_rows_switch(),
    };
    return switches;
}

// Why the device MUL_MAT_ID path is off on this device, or nullptr where it runs: the one answer for the node and for
// the expert weight leaf it reads.
const char * metalium_mul_mat_id_refusal(const ggml_metalium_admission & admission) {
    return ggml_metalium_mul_mat_id_refusal(g_mul_mat_id_switch, admission, g_have_indexed_sparse_matmul);
}

// Why a multi-token MUL_MAT_ID stays off on a wormhole_b0 device while the expert-groups form is on there: a K of more
// tiles than the compute grid has cores gave inf outputs (cause open). nullptr on any other device, for one token, with
// the form off, and for a K the grid covers.
static const char * metalium_mul_mat_id_groups_device_refusal(const ttnn::IDevice * device, const ggml_tensor * op) {
    if(device->arch() != tt::ARCH::WORMHOLE_B0 || op->src[2]->ne[1] <= 1 ||
       ggml_metalium_mul_mat_id_groups_refusal(metalium_mul_mat_id_groups_switch(), metalium_device_admission(device)) != nullptr) {
        return nullptr;
    }
    const tt::tt_metal::CoreCoord grid = device->compute_with_storage_grid_size();
    return op->src[0]->ne[0] / (int64_t) ggml_metalium_tile_side > (int64_t) (grid.x * grid.y)
        ? "the expert-groups form on wormhole_b0 at a K of more tiles than the compute grid has cores"
        : nullptr;
}

// Why a one-tile-wide MUL_MAT_ID that folds its K into N stays off on this device, or nullptr where it runs.
const char * metalium_mul_mat_id_fold_refusal(const ggml_metalium_admission & admission) {
    return ggml_metalium_mul_mat_id_fold_refusal(g_mul_mat_id_switch, admission);
}

// GGML_METALIUM_MUL_MAT_BATCH_FOLD: unset follows the path verdict (src1's batch dims folded into rows over a
// one-matrix weight); 0 keeps the batched lowering, 1 folds.
static const ggml_metalium_arch_switch g_mul_mat_batch_fold_switch =
    ggml_metalium_env_switch("GGML_METALIUM_MUL_MAT_BATCH_FOLD");

// GGML_METALIUM_SPARSE_INDEXER: the sparse attention indexer on the device (0: the CPU).
static const ggml_metalium_arch_switch g_sparse_indexer_switch =
    ggml_metalium_env_switch("GGML_METALIUM_SPARSE_INDEXER");

// Why an SSM_SCAN node keeps the composed lowering on this device, or nullptr where the fused program may take it.
static const char * metalium_ssm_scan_fused_refusal(const ggml_metalium_admission & admission) {
    return ggml_metalium_ssm_scan_fused_refusal(g_ssm_scan_fused_switch, g_ssm_scan_switch, admission);
}

// The cores the fused program splits its units over: the device's compute grid.
static uint32_t metalium_ssm_scan_fused_cores(const ttnn::IDevice & device) {
    const auto grid = device.compute_with_storage_grid_size();
    return static_cast<uint32_t>(grid.x * grid.y);
}


// Whether `root` is a recurrent store held here as its row fold, from the graph entry of the split that `uses` belong to
// on: one adopted, or a plain persistent leaf whose uses there show a store the fold takes.
static bool metalium_store_held(const ggml_tensor * root, const std::vector<const ggml_tensor *> & uses)
{
    const ggml_metalium_leaf_kind kind = metalium_leaf_kind(root);
    if(kind != ggml_metalium_leaf_kind::plain || metalium_persistent_leaf(root) != root || root->extra == nullptr) {
        return kind == ggml_metalium_leaf_kind::store;
    }
    return ggml_metalium_leaf_form_of(root, uses.data(), uses.size()).kind == ggml_metalium_leaf_kind::store &&
        ggml_metalium_rs_store_refusal(root->type, static_cast<uint32_t>(root->ne[0]), static_cast<uint32_t>(root->ne[1])) == nullptr;
}

// What the compiler's fused SSM_SCAN pattern reads of this device: the switches, L1 of one core, its cores, and whether
// a store is held as its row fold.
static MetaliumSsmScanFusedFacts metalium_ssm_scan_fused_facts(const ttnn::IDevice & device, const ggml_metalium_admission & admission) {
    MetaliumSsmScanFusedFacts facts{metalium_ssm_scan_fused_refusal(admission) == nullptr,
            ggml_metalium_ssm_scan_fused_loop_refusal(g_ssm_scan_fused_loop_switch, admission) == nullptr,
            metalium_l1_budget_bytes(device), metalium_ssm_scan_fused_cores(device), metalium_store_held};
    facts.conv_step_on = ggml_metalium_ssm_conv_on_device(g_ssm_conv_switch) &&
        ggml_metalium_arch_switch_on(g_ssm_conv_step_switch, ggml_metalium_arch_path::ssm_conv_step, admission);
    facts.gate_on = facts.switched_on &&
        ggml_metalium_arch_switch_on(g_ssm_scan_gate_switch, ggml_metalium_arch_path::ssm_scan_gate, admission);
    return facts;
}

// GGML_METALIUM_GDN_FUSED: which step the GDN core takes for one token; nested under GGML_METALIUM_GDN.
static const ggml_metalium_gdn_fused_switch g_gdn_fused_switch =
    ggml_metalium_env_switch("GGML_METALIUM_GDN_FUSED");
// GGML_METALIUM_GDN_FUSED_LAYER: whether the fused step takes the layer around it too.
static const ggml_metalium_gdn_fused_layer_switch g_gdn_fused_layer_switch =
    ggml_metalium_env_switch("GGML_METALIUM_GDN_FUSED_LAYER");
// GGML_METALIUM_GDN_FUSED_LAYER_TOKENS: the most tokens the fused layer runs one at a time.
static const int64_t g_gdn_fused_layer_tokens = ggml_metalium_env_int("GGML_METALIUM_GDN_FUSED_LAYER_TOKENS",
    ggml_metalium_gdn_fused_layer_tokens_default, 1, ggml_metalium_gdn_fused_layer_tokens_limit);

// GGML_METALIUM_GDN_FUSED_LAYER_LOOP: whether the fused layer runs a ubatch's tokens as one program.
static const bool g_gdn_fused_layer_loop = ggml_metalium_env_flag("GGML_METALIUM_GDN_FUSED_LAYER_LOOP", true);
// The fused layer's program switches: unset follows the path verdict.
// GGML_METALIUM_GDN_SNAPSHOT_ROWS: the fused layer writes the snapshot rows itself.
static const ggml_metalium_arch_switch g_gdn_snapshot_rows = ggml_metalium_env_switch("GGML_METALIUM_GDN_SNAPSHOT_ROWS");
// GGML_METALIUM_GDN_DEST_CHAIN: the one-token fused layer keeps its chain in DEST.
static const ggml_metalium_arch_switch g_gdn_dest_chain = ggml_metalium_env_switch("GGML_METALIUM_GDN_DEST_CHAIN");
// GGML_METALIUM_GDN_READER_ROWS: the one-token fused layer's reader builds its tiles by face rows.
static const ggml_metalium_arch_switch g_gdn_reader_rows = ggml_metalium_env_switch("GGML_METALIUM_GDN_READER_ROWS");
// GGML_METALIUM_GDN_FAST_FEED: the one-token fused layer's fast path: its reader reads the heads first and the units behind
// the head tiles, the q / k kernel taps from the leaf's taps copy, and its compute's vector-tile SFPU ops run over their
// value rows / columns.
static const ggml_metalium_arch_switch g_gdn_fast_feed = ggml_metalium_env_switch("GGML_METALIUM_GDN_FAST_FEED");
// GGML_METALIUM_GDN_KDA_STEP: the one-token fused GDN step takes the per-key-column (KDA) gate.
static const ggml_metalium_arch_switch g_gdn_kda_step = ggml_metalium_env_switch("GGML_METALIUM_GDN_KDA_STEP");
// GGML_METALIUM_GDN_UNIT_FUSED: one-token fused GDN layer: the unit chain as fused SFPU passes over rep tiles in half-sync sections
static const ggml_metalium_arch_switch g_gdn_unit_fused = ggml_metalium_env_switch("GGML_METALIUM_GDN_UNIT_FUSED");
// GGML_METALIUM_KERNEL_CONFIG_RING: open the device with twice the kernel config ring (policy-recurrent.hpp)
static const ggml_metalium_arch_switch g_kernel_config_ring = ggml_metalium_env_switch("GGML_METALIUM_KERNEL_CONFIG_RING");
// GGML_METALIUM_GDN_LEAN_NORM: one-token fused GDN layer: q / k L2 norms over the rows that carry them
static const ggml_metalium_arch_switch g_gdn_lean_norm = ggml_metalium_env_switch("GGML_METALIUM_GDN_LEAN_NORM");
// GGML_METALIUM_GDN_QK_RELAY: one-token fused GDN layer: q / k tap tiles built once a key head and relayed to its other cores
static const ggml_metalium_arch_switch g_gdn_qk_relay = ggml_metalium_env_switch("GGML_METALIUM_GDN_QK_RELAY");
// GGML_METALIUM_GDN_LEAN_TAIL: one-token fused GDN layer: output gate inputs ahead of the sums exchange, lean scale
static const ggml_metalium_arch_switch g_gdn_lean_tail = ggml_metalium_env_switch("GGML_METALIUM_GDN_LEAN_TAIL");
// GGML_METALIUM_GDN_SLOT_COPIES: the fused layer's snapshot form also over one conv CPY per slot.
static const ggml_metalium_arch_switch g_gdn_slot_copies = ggml_metalium_env_switch("GGML_METALIUM_GDN_SLOT_COPIES");

// The kernel config buffer of one Tensix core: tt-metal's ring of runtime arguments, semaphores, circular buffer configs
// and kernel binaries, i.e. the unreserved L1 a core would have with no ring less the L1 it has.
static uint64_t metalium_kernel_config_bytes(const ttnn::IDevice & device) {
    return tt::tt_metal::hal::get_max_worker_l1_unreserved_size() - metalium_l1_budget_bytes(device);
}

// The fused GDN layer's output gate for the unary op on z the compiler matched.
static ttggml::gdn_layer_fused_device::output_gate metalium_gdn_output_gate(ggml_unary_op gate) {
    GGML_ASSERT((gate == GGML_UNARY_OP_SILU || gate == GGML_UNARY_OP_SIGMOID) && "metalium: the fused GDN layer gates by SiLU or sigmoid");
    return gate == GGML_UNARY_OP_SIGMOID ? ttggml::gdn_layer_fused_device::output_gate::sigmoid
                                         : ttggml::gdn_layer_fused_device::output_gate::silu;
}

// The kernel config buffer the fused GDN layer program takes on `device` at a geometry and output gate, measured at the
// geometry's first plan on a thread of its own so its placeholder tensors stay out of the calling pass's allocation log
// (a graph tracker is per thread). A failed computation is a program the plan does not take.
static uint64_t metalium_gdn_layer_fused_program_bytes(ttnn::IDevice & device, uint32_t head_width, uint32_t value_heads, uint32_t key_heads,
                                                       ggml_unary_op gate) {
    static std::mutex mutex;
    static std::map<std::tuple<const ttnn::IDevice *, uint32_t, uint32_t, uint32_t, ggml_unary_op>, uint64_t> measured;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_tuple(&device, head_width, value_heads, key_heads, gate);
    if(const auto it = measured.find(key); it != measured.end()) return it->second;
    uint64_t bytes = UINT64_MAX;
    std::string failure;
    std::thread([&] {
        try {
            bytes = ttggml::gdn_layer_fused_config_bytes(*device.get_mesh_device(), head_width, value_heads, key_heads,
                                                         metalium_gdn_output_gate(gate));
        } catch(const std::exception & e) {
            failure = e.what();
        }
    }).join();
    if(!failure.empty()) {
        metalium_log_once(fmt::format("the fused GDN layer program at S {}, {} value heads over {} key heads ({} gate) could not be "
            "measured against the kernel config buffer, so the plan keeps the fused step: {}", head_width, value_heads, key_heads,
            ggml_unary_op_name(gate), failure));
    }
    return measured.emplace(key, bytes).first->second;
}

// GGML_METALIUM_GDN_PREFILL_ROWS: unset follows the path verdict, 1 runs the token-major conv and GDN core, 0 keeps the
// composed lowerings. Any other value aborts.
static ggml_metalium_arch_switch metalium_gdn_prefill_rows_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_PREFILL_ROWS");
    return setting;
}

// GGML_METALIUM_GDN_HEADS_NORM: unset follows the path verdict, 1 keeps the chunked core's output head-major into its
// gated norm, 0 the token-major rows. Any other value aborts.
static ggml_metalium_arch_switch metalium_gdn_heads_norm_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_HEADS_NORM");
    return setting;
}

// What the compiler's fused GDN step and layer patterns read of this device: the switches, L1 and cores, whether a store
// is held as its FLOAT32 row fold, and the kernel config buffer of one core with the bytes the layer program takes.
static MetaliumGdnStepFusedFacts metalium_gdn_step_fused_facts(ttnn::IDevice & device, const ggml_metalium_admission & admission) {
    const bool prefill_rows_on =
        ggml_metalium_arch_switch_on(metalium_gdn_prefill_rows_switch(), ggml_metalium_arch_path::gdn_prefill_rows, admission);
    const auto grid = device.compute_with_storage_grid_size();
    MetaliumGdnStepFusedFacts facts{ggml_metalium_gdn_fused_refusal(g_gdn_fused_switch, g_gdn_switch, admission) == nullptr,
            metalium_l1_budget_bytes(device), metalium_ssm_scan_fused_cores(device),
            metalium_store_held,
            ggml_metalium_gdn_fused_layer_refusal(g_gdn_fused_layer_switch, g_gdn_fused_switch, g_gdn_switch, admission) == nullptr,
            metalium_kernel_config_bytes(device),
            [&device](uint32_t head_width, uint32_t value_heads, uint32_t key_heads, ggml_unary_op gate) {
                return metalium_gdn_layer_fused_program_bytes(device, head_width, value_heads, key_heads, gate);
            },
            g_gdn_fused_layer_tokens, g_gdn_fused_layer_loop,
            [&admission] {
                const char * refusal = nullptr;
                return ggml_metalium_gdn_snapshot_rows_admits(g_gdn_snapshot_rows, admission, &refusal);
            },
            [&admission](bool take) {
                const char * refusal = nullptr;
                return take ? ggml_metalium_gdn_slot_copies_admits(g_gdn_slot_copies, admission, &refusal) :
                              ggml_metalium_arch_switch_on(g_gdn_slot_copies, ggml_metalium_arch_path::gdn_slot_copies, admission);
            }};
    facts.prefill_rows_on = prefill_rows_on;
    facts.kda_step_on = ggml_metalium_arch_switch_on(g_gdn_kda_step, ggml_metalium_arch_path::gdn_kda_step, admission);
    facts.heads_norm_on = prefill_rows_on &&
        ggml_metalium_arch_switch_on(metalium_gdn_heads_norm_switch(), ggml_metalium_arch_path::gdn_heads_norm, admission);
    // GGML_METALIUM_GDN_HEADS_SIGMOID_GATE: unset follows the path verdict.
    static const ggml_metalium_arch_switch heads_gate_forms = ggml_metalium_env_switch("GGML_METALIUM_GDN_HEADS_SIGMOID_GATE");
    facts.heads_gate_forms_on = facts.heads_norm_on &&
        ggml_metalium_arch_switch_on(heads_gate_forms, ggml_metalium_arch_path::gdn_heads_sigmoid_gate, admission);
    facts.head_cores = static_cast<uint32_t>(grid.x * grid.y);
    return facts;
}

// The MoE router's calibration stages: the k-ids selection through ttnn::topk, the gather's multi-core program, the
// grouped router's nodes. GGML_METALIUM_ROUTER_WORMHOLE: unset follows the path verdict, 0 refuses the family's gated
// members, 1 admits them. GGML_METALIUM_MOE_GROUPS does the same for the grouped router's nodes.
static const ggml_metalium_topk_ids_mode g_topk_ids_mode = ggml_metalium_env_value("GGML_METALIUM_TOPK_IDS",
    ggml_metalium_topk_ids_mode::off, ggml_metalium_parse_topk_ids, "1, true, yes, on, 0, false, no, off (any case) or multicore");
// GGML_METALIUM_MESH_SHAPE: the mesh to open, "<rows>x<cols>" (tt-metal's MeshShape(rows, cols)); nullopt when unset.
static const std::optional<ggml_metalium_mesh_shape> & metalium_mesh_shape_request() {
    static const std::optional<ggml_metalium_mesh_shape> shape = ggml_metalium_env_optional("GGML_METALIUM_MESH_SHAPE",
        ggml_metalium_parse_mesh_shape, "<rows>x<cols>, e.g. 1x2, 2x2, 2x4, 8x4");
    return shape;
}
// GGML_METALIUM_TP: place each weight at upload by its role name and plan each split over a mesh's one axis of several
// chips; a graph that reads a split weight otherwise does not run. 1 splits every role, mlp the dense FFN only. Unset:
// 1 on a GGML_METALIUM_MESH_SHAPE of more than one chip, off on one chip. GGML_METALIUM_TP_EXPERTS: how expert stacks
// split, tp (default) inside every expert, ep by whole experts. GGML_METALIUM_TP_RECURRENT: a gated delta-net mixer by
// key head (heads, default) or whole on every chip.
static const std::optional<ggml_metalium_tp_policy> g_tp = [] {
    const std::optional<ggml_metalium_mesh_shape> & mesh = metalium_mesh_shape_request();
    const uint64_t chips = mesh ? static_cast<uint64_t>(mesh->rows) * mesh->cols : 1;
    using scope_t = std::optional<ggml_metalium_tp_scope>;
    const scope_t scope = ggml_metalium_env_enum("GGML_METALIUM_TP", ggml_metalium_tp_default_scope(chips),
        {{"0", scope_t()}, {"1", scope_t(ggml_metalium_tp_scope::all)}, {"mlp", scope_t(ggml_metalium_tp_scope::mlp)}});
    if(!scope) {
        return std::optional<ggml_metalium_tp_policy>();
    }
    ggml_metalium_tp_policy policy{*scope};
    policy.experts = ggml_metalium_env_enum("GGML_METALIUM_TP_EXPERTS", ggml_metalium_tp_experts::tp,
        {{"tp", ggml_metalium_tp_experts::tp}, {"ep", ggml_metalium_tp_experts::ep}});
    policy.recurrent = ggml_metalium_env_enum("GGML_METALIUM_TP_RECURRENT", ggml_metalium_tp_recurrent::heads,
        {{"heads", ggml_metalium_tp_recurrent::heads}, {"whole", ggml_metalium_tp_recurrent::whole}});
    return std::optional<ggml_metalium_tp_policy>(policy);
}();
const bool g_tp_switch = g_tp.has_value();
// GGML_METALIUM_TP's policy on `device`: g_tp with the gate vectors split where the tp_gate_vectors path admits them.
// Upload, charge and plan read the same policy.
ggml_metalium_tp_policy metalium_tp_policy(const ttnn::IDevice * device) {
    static const ggml_metalium_arch_switch gate_vectors = ggml_metalium_env_switch("GGML_METALIUM_TP_GATE_VECTORS");
    ggml_metalium_tp_policy policy = *g_tp;
    const char * refusal = nullptr;
    policy.gate_vectors = ggml_metalium_tp_gate_vectors_admits(gate_vectors, metalium_device_admission(device), &refusal);
    static const ggml_metalium_arch_switch bank_pad = ggml_metalium_env_switch("GGML_METALIUM_TP_BANK_PAD");
    if (ggml_metalium_tp_bank_pad_admits(bank_pad, metalium_device_admission(device), &refusal)) {
        // tt-metal reads a DRAM-sharded bank with up to 3 workers on Blackhole, 1 elsewhere
        policy.pad_banks = static_cast<uint32_t>(device->dram_grid_size().x);
        policy.pad_readers = device->arch() == tt::ARCH::BLACKHOLE ? 3u : 1u;
    }
    return policy;
}
ggml_metalium_tp_upload metalium_tp_upload(const ttnn::MeshDevice * mesh, const ggml_tensor * tensor) {
    if(!g_tp_switch || mesh == nullptr || tensor->op != GGML_OP_NONE || tensor->view_src != nullptr) {
        return {};
    }
    const ttnn::MeshShape & shape = mesh->shape();
    const ggml_backend_buffer_t buffer = tensor->buffer;
    const std::optional<ggml_metalium_tp_heads> heads = buffer != nullptr && buffer->context != nullptr &&
        buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name
        ? ggml_metalium_tp_weight_heads(tensor->name,
              std::views::keys(static_cast<const ggml_backend_metalium_buffer_context *>(buffer->context)->metadata_to_free))
        : std::nullopt;
    return ggml_metalium_tp_upload_placement(tensor->name, tensor->ne, {shape[0], shape[1]}, metalium_tp_policy(mesh),
                                             heads ? &*heads : nullptr);
}

static const ggml_metalium_arch_switch g_moe_groups_switch = ggml_metalium_env_switch("GGML_METALIUM_MOE_GROUPS");
static const ggml_metalium_router_switch g_router_switch =
    ggml_metalium_env_switch("GGML_METALIUM_ROUTER_WORMHOLE");
static_assert(ggml_metalium_topk_multi_core_min_width == ttnn::prim::constants::multi_core_min_width,
              "the topk multi-core width restated in compute-policy.hpp drifted from the linked tt-metal");
static_assert(ggml_metalium_topk_min_width == ttnn::prim::constants::min_dim_per_core,
              "the topk minimum width restated in compute-policy.hpp drifted from the linked tt-metal");

// The GGML_METALIUM_DECODE_ATTENTION, _DECODE_WINDOW, _ATTENTION_MLA, _ATTENTION_SOFTCAP, _ATTENTION_STREAMS,
// _DECODE_EXPLICIT_STREAMS and _ATTENTION_ROWS switches: unset follows the path verdict; 0 keeps the path off, 1 runs it.
// Resolved per node against the device's admission.
const ggml_metalium_attention_switches g_attention_switches{
    .decode_attention = ggml_metalium_env_switch("GGML_METALIUM_DECODE_ATTENTION"),
    .decode_window = ggml_metalium_env_switch("GGML_METALIUM_DECODE_WINDOW"),
    .attention_mla = ggml_metalium_env_switch("GGML_METALIUM_ATTENTION_MLA"),
    .attention_softcap = ggml_metalium_env_switch("GGML_METALIUM_ATTENTION_SOFTCAP"),
    .attention_streams = ggml_metalium_env_switch("GGML_METALIUM_ATTENTION_STREAMS"),
    .decode_explicit_streams = ggml_metalium_env_switch("GGML_METALIUM_DECODE_EXPLICIT_STREAMS"),
    .attention_rows = ggml_metalium_env_switch("GGML_METALIUM_ATTENTION_ROWS"),
};

// Decode attention nodes run on the CPU for a pass; printed with the trace stats.
uint64_t g_metalium_host_attention_passes = 0;

void metalium_log_once(const std::string & message)
{
    static std::mutex mutex;
    static std::unordered_set<std::string> seen;
    std::lock_guard<std::mutex> lock(mutex);
    if(seen.insert(message).second) {
        if(ggml_metalium_diagnostics_to_stderr(g_debug_flags.print_rejected_ops)) {
            METALIUM_DIAG("Metalium: %s\n", message.c_str());
        } else {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: {}", message);
        }
    }
}

// The rows the admission resolves from: the built-in table generated from admission/admission.json at configure, or the
// file GGML_METALIUM_ADMISSION names (same schema), which replaces the whole built-in table. A missing or unreadable
// file, or a key the schema does not allow, aborts: an override never narrows silently.
struct metalium_admission_rows {
    std::deque<std::string> strings;   // the rows' string fields (a deque keeps the pointers stable)
    std::vector<ggml_metalium_admission_row> rows;
    std::string source;
};

static const metalium_admission_rows & metalium_admission_row_source()
{
    static const metalium_admission_rows loaded = []() {
        metalium_admission_rows out;
        const char * override_path = ggml_metalium_env_string("GGML_METALIUM_ADMISSION");
        if(override_path == nullptr || override_path[0] == '\0') {
            out.rows.assign(GGML_METALIUM_ADMISSION_ROWS, GGML_METALIUM_ADMISSION_ROWS + GGML_METALIUM_ADMISSION_ROW_COUNT);
            out.source = fmt::format("built-in admission.json sha256 {}", std::string(GGML_METALIUM_ADMISSION_SOURCE_SHA256).substr(0, 12));
            return out;
        }
        std::ifstream file(override_path);
        if(!file) {
            GGML_ABORT("GGML_METALIUM_ADMISSION=%s: the file cannot be read", override_path);
        }
        nlohmann::json document;
        try {
            document = nlohmann::json::parse(file);
        } catch(const std::exception & error) {
            GGML_ABORT("GGML_METALIUM_ADMISSION=%s: not JSON: %s", override_path, error.what());
        }
        auto fail = [&](const std::string & key, const char * what) {
            GGML_ABORT("GGML_METALIUM_ADMISSION=%s: %s: %s", override_path, key.c_str(), what);
        };
        if(!document.is_object() || document.value("schema", "") != "ggml-metalium.admission" || document.value("schema_version", 0) != 1) {
            fail("schema", "must be ggml-metalium.admission version 1");
        }
        if(!document.contains("paths") || !document["paths"].is_object()) {
            fail("paths", "must be an object keyed by path");
        }
        auto intern = [&](const std::string & value) { out.strings.push_back(value); return out.strings.back().c_str(); };
        for(size_t index = 0; index < GGML_METALIUM_ARCH_PATH_NAMES.size(); ++index) {
            const char * name = GGML_METALIUM_ARCH_PATH_NAMES[index];
            if(!document["paths"].contains(name) || !document["paths"][name].is_object()) {
                fail(std::string("paths.") + name, "every path of the enum needs an object");
            }
            for(const char * architecture : {"blackhole", "wormhole_b0"}) {
                const std::string key = std::string("paths.") + name + "." + architecture;
                const nlohmann::json & entry = document["paths"][name].contains(architecture) ? document["paths"][name][architecture] : nlohmann::json();
                if(!entry.is_object() || !entry.contains("verdict") || !entry["verdict"].is_string() ||
                   !entry.contains("decided_by") || !entry["decided_by"].is_string()) {
                    fail(key, "needs verdict and decided_by strings");
                }
                const std::string verdict_name = entry["verdict"].get<std::string>();
                ggml_metalium_admission_verdict verdict = ggml_metalium_admission_verdict::uncalibrated;
                if(verdict_name == "admitted") verdict = ggml_metalium_admission_verdict::admitted;
                else if(verdict_name == "refused") verdict = ggml_metalium_admission_verdict::refused;
                else if(verdict_name == "uncalibrated") verdict = ggml_metalium_admission_verdict::uncalibrated;
                else fail(key + ".verdict", "must be admitted, refused or uncalibrated");
                std::string classes;
                if(entry.contains("die_classes")) {
                    if(!entry["die_classes"].is_array()) fail(key + ".die_classes", "must be an array");
                    for(const nlohmann::json & item : entry["die_classes"]) {
                        if(!item.is_object() || !item.contains("die_class") || !item["die_class"].is_string()) {
                            fail(key + ".die_classes", "every item needs a die_class string");
                        }
                        classes += (classes.empty() ? "" : ",") + item["die_class"].get<std::string>();
                    }
                }
                const std::string run_id = entry.contains("run_id") && entry["run_id"].is_string() ? entry["run_id"].get<std::string>() : std::string();
                out.rows.push_back({static_cast<ggml_metalium_arch_path>(index), intern(architecture), verdict, intern(run_id),
                                    intern(entry["decided_by"].get<std::string>()), intern(classes)});
            }
        }
        for(auto it = document["paths"].begin(); it != document["paths"].end(); ++it) {
            ggml_metalium_arch_path path;
            if(!ggml_metalium_arch_path_from_name(it.key(), &path)) {
                fail(std::string("paths.") + it.key(), "not a path of this backend's enum");
            }
        }
        out.source = std::string(override_path);
        return out;
    }();
    return loaded;
}

// The die class, computed from device facts and never from board names: <arch>-<worker grid>-<dram GiB>g.
static std::string metalium_die_class(const ttnn::MeshDevice & device)
{
    const auto grid = device.compute_with_storage_grid_size();
    const uint64_t dram_bytes = static_cast<uint64_t>(device.num_dram_channels()) * device.dram_size_per_channel();
    const uint64_t gib = (dram_bytes + (uint64_t(1) << 29)) >> 30;
    return fmt::format("{}-{}x{}-{}g", device.arch() == tt::ARCH::BLACKHOLE ? "blackhole" : "wormhole_b0", grid.x, grid.y, gib);
}

// The path admission of one device, resolved once at open from the rows and GGML_METALIUM_ADMIT, printed as one summary
// line (and one line per path that is not admitted under GGML_METALIUM_PRINT_REJECTED_OPS).
static ggml_metalium_admission metalium_resolve_admission(const ttnn::MeshDevice & device)
{
    const metalium_admission_rows & source = metalium_admission_row_source();
    static const char * const admit = ggml_metalium_env_string("GGML_METALIUM_ADMIT");
    std::array<int8_t, static_cast<size_t>(ggml_metalium_arch_path::COUNT)> overrides{};
    if(const char * bad = ggml_metalium_admit_overrides(admit, overrides)) {
        GGML_ABORT("GGML_METALIUM_ADMIT: '%s' is not <path>=on|off over the path names", bad);
    }
    const std::string architecture = device.arch() == tt::ARCH::BLACKHOLE ? "blackhole" : "wormhole_b0";
    ggml_metalium_admission admission = ggml_metalium_admission_resolve(
        architecture, metalium_die_class(device), source.rows.data(), source.rows.size(), source.source, admit,
        g_debug_flags.print_rejected_ops);
    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: admission {} from {} (rules {}): {} admitted, {} refused, {} uncalibrated",
        admission.die_class, admission.source, GGML_METALIUM_ADMISSION_RULES,
        admission.count(ggml_metalium_admission_verdict::admitted), admission.count(ggml_metalium_admission_verdict::refused),
        admission.count(ggml_metalium_admission_verdict::uncalibrated));
    if(g_debug_flags.print_rejected_ops) {
        for(size_t index = 0; index < admission.paths.size(); ++index) {
            if(admission.paths[index].verdict != ggml_metalium_admission_verdict::admitted) {
                METALIUM_DIAG("Metalium: admission %s\n", std::string(admission.paths[index].reason).c_str());
            }
        }
    }
    return admission;
}

// The worker L1 size the device opens with (0 = tt-metal's default): the wider kernel config ring where
// GGML_METALIUM_KERNEL_CONFIG_RING and the architecture's kernel_config_ring verdict admit it. Resolved before the open
// from the architecture's rows (a verdict does not depend on the die class).
static size_t metalium_open_worker_l1_size(bool blackhole)
{
    const metalium_admission_rows & source = metalium_admission_row_source();
    const ggml_metalium_admission admission = ggml_metalium_admission_resolve(blackhole ? "blackhole" : "wormhole_b0", "before open",
        source.rows.data(), source.rows.size(), source.source, ggml_metalium_env_string("GGML_METALIUM_ADMIT"));
    const char * reason = nullptr;
    const bool on = ggml_metalium_kernel_config_ring_admits(g_kernel_config_ring, admission, &reason);
    return ggml_metalium_worker_l1_size(on, blackhole, tt::tt_metal::hal::get_max_worker_l1_unreserved_size());
}

// The router family's admission inputs: the device's resolution of GGML_METALIUM_ROUTER_WORMHOLE for the gated members,
// the calibration switches, the compute grid and L1 of one core as the topk and gather factories read them, and the
// allocatable DRAM the sort's working set takes a share of.
// GGML_METALIUM_TOPK_LARGE_ROWS=1 lets a wide TOP_K take ttnn::topk on Blackhole: chunked (k <= 64, exact in the row's dtype) or
// its wide-row route (BFLOAT16 rows, k up to 2048). Unset or 0 keeps such rows on the sort path: one vocabulary row in tiles
// carries 32 times its data through the chunking, and backend-sampling decode measured slower than top-k on the host.
static const ggml_metalium_arch_switch g_topk_large_rows_switch = ggml_metalium_env_switch("GGML_METALIUM_TOPK_LARGE_ROWS");

ggml_metalium_router_policy metalium_router_policy(ttnn::IDevice & device)
{
    const auto grid = device.compute_with_storage_grid_size();
    const ggml_metalium_admission & admission = metalium_device_admission(&device);
    return {
        .arch_refusal = ggml_metalium_router_arch_refusal(g_router_switch, admission),
        .topk_ids = g_topk_ids_mode,
        .moe_groups = g_moe_groups_switch,
        .geometry = {(int64_t) grid.x, (int64_t) grid.y, (int64_t) device.l1_size_per_core(),
                     (int64_t) metalium_dram_bytes(device),
                     device.arch() == tt::ARCH::BLACKHOLE && g_topk_large_rows_switch == ggml_metalium_arch_switch::on},
        .admission = &admission,
    };
}

// A refused router node, with its reason, once per node and reason under GGML_METALIUM_PRINT_REJECTED_OPS.
static bool metalium_router_reject(const ggml_tensor * op, const char * reason)
{
    if(g_debug_flags.print_rejected_ops) {
        metalium_log_once(fmt::format("MoE router: {} '{}' is not run on the device: {}", ggml_op_name(op->op), op->name, reason));
    }
    return false;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////
// Backend internal state tracking because GGML API does not allow
///////////////////////////////////////////////////////////////////////////////////////////////////////

// Mutable so a test can set it via ggml_backend_metalium_set_tracing() before the device opens (the trace region mode
// is chosen at open). Default on: a pass that cannot replay runs eagerly, so the switch only changes speed.
bool g_metalium_trace_enabled = ggml_metalium_env_flag("GGML_METALIUM_TRACE", true);
// GGML_METALIUM_TRACE_RESERVE=0 leaves the DRAM a capture pass allocated and freed to the allocator: a buffer allocated
// after a capture can then be overwritten by a replay. With it off a capture holds every result its graph releases
// instead of freeing it. Mutable for the same test hook reason.
static bool g_metalium_trace_reserve_enabled = ggml_metalium_env_flag("GGML_METALIUM_TRACE_RESERVE", true);
// Test hook only: a capture frees and logs as with the reservation on, but nothing is reserved afterwards.
static bool g_metalium_trace_test_skip_reservation = false;
// The command buffer slot is the backend's own placement of a capture's command buffer, on with tracing;
// GGML_METALIUM_TRACE_SLOT=0 seats none and tt-metal places the buffer where it falls. Mutable for the same reason.
static bool g_metalium_trace_slot_enabled = ggml_metalium_env_flag("GGML_METALIUM_TRACE_SLOT", true);
// Test hook only: bytes per bank for the next seat, in place of the bound (0: the bound).
static uint64_t g_metalium_test_trace_slot_bytes = 0;

thread_local bool g_metalium_trace_capturing = false;

// The thread whose capture window is open, and the calls into the backend's buffer allocation, upload and graph compute
// from another thread while one is: tt-metal tracks the window's DRAM marks per bank manager and the allocation log per
// thread, so such a call could move a mark the log does not see.
static std::atomic<std::thread::id> g_metalium_capture_window_owner{};
static std::atomic<uint64_t> g_metalium_capture_window_foreign{0};
void metalium_count_foreign_call() {
    const std::thread::id owner = g_metalium_capture_window_owner.load(std::memory_order_relaxed);
    if(owner != std::thread::id() && owner != std::this_thread::get_id()) g_metalium_capture_window_foreign++;
}

extern "C" {
void ggml_backend_metalium_set_tracing(bool enable) {
    g_metalium_trace_enabled = enable;
}
bool ggml_backend_metalium_tracing_enabled(void) {
    return g_metalium_trace_enabled;
}
// Test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): the reservation of a capture's freed ranges.
void ggml_backend_metalium_set_trace_reserve(bool enable);
void ggml_backend_metalium_set_trace_reserve(bool enable) {
    g_metalium_trace_reserve_enabled = enable;
}
// Test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): the command buffer slot.
void ggml_backend_metalium_set_trace_slot(bool enable);
void ggml_backend_metalium_set_trace_slot(bool enable) {
    g_metalium_trace_slot_enabled = enable;
}
// Test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): bytes per bank for the next seat.
void ggml_backend_metalium_test_trace_slot_bytes(size_t bytes_per_bank);
void ggml_backend_metalium_test_trace_slot_bytes(size_t bytes_per_bank) {
    g_metalium_test_trace_slot_bytes = bytes_per_bank;
}
// Test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): skip the reservation after a capture.
void ggml_backend_metalium_test_skip_trace_reservation(bool skip);
void ggml_backend_metalium_test_skip_trace_reservation(bool skip) {
    g_metalium_trace_test_skip_reservation = skip;
}
}

// The mesh device can close under a context still in teardown: an exit() on another thread runs the exit handler while
// the main thread tears its context down. Every teardown path that reaches the mesh command queue, a device trace or a
// device tensor holds this lock: against an open device it does its work; after the close it makes no device call and
// frees nothing that holds one. The exit handler only tries the lock (a hung device must not turn the exit into a hang)
// and sets the flag all the same, so later teardown calls skip the device. The flag is atomic for that one write outside
// the lock. The compute path is outside the lock and counted instead (metalium_device_call): the exit handler skips the
// close while a call is under way, and a call that begins after the handler ran does nothing.
std::mutex g_metalium_device_lifetime_mutex;
std::atomic<bool> g_metalium_devices_closed{false};
std::atomic<int> g_metalium_device_calls{0};
std::atomic<uint64_t> g_metalium_queue_serial{0};
std::atomic<uint64_t> g_metalium_queue_drained{0};
std::atomic<bool> g_metalium_process_exiting{false};
metalium_host_phases g_metalium_host_phases;
metalium_host_steps g_metalium_host_steps;

// The count is taken before the exit mark is read, and the handler sets the mark before it reads the count, so either the
// handler sees the call or the call sees the mark.
thread_local int t_metalium_device_calls = 0;
static const MetaliumRopeTables & metalium_rope_tables(ggml_backend_metalium_context * ctx, const ggml_tensor * node,
        const ggml_metalium_rope_params & params, const ggml_metalium_rope_lowering & lowering);
// The ids 0 .. n - 1 a view write names its rows by, a host-built constant like the RoPE tables.
static ttnn::Tensor metalium_view_write_ids(ggml_backend_metalium_context * ctx, uint32_t n);

///////////////////////////////////////////////////////////////////////////////////////////////////////
// Actual backend code
///////////////////////////////////////////////////////////////////////////////////////////////////////

// Live buffers; alloc_buffer charges each to its device.
std::unordered_set<ggml_backend_metalium_buffer_context *> g_metalium_buffers;

// The DRAM channel count the graph footprint, the capture budget hook and the split reorder's byte model round a
// tensor's tiles to: not the allocator's bank count, so the node order the reorder picks does not move with the trace
// plan.
uint64_t metalium_storage_channels(tt::ARCH arch) {
    return arch == tt::ARCH::WORMHOLE_B0 ? 6 : 8;
}

// What the overrides name for a block-float type: the block-float store, and the type of the GGUF records that hold it
// off Blackhole and on it, none without one. Aborts on an override that is no storage type, or TQ2_0 for a type other
// than TQ1_0.
struct metalium_type_override {
    std::optional<ggml_metalium_store> store;
    std::optional<ggml_type> gguf;
    std::optional<ggml_type> gguf_blackhole;
    bool named = false;   // an override names a store for the type (the storage rule is off)
};

static const metalium_type_override & metalium_storage_override(ggml_type type) {
    static const std::array<metalium_type_override, GGML_TYPE_COUNT> overrides = [] {
        std::array<metalium_type_override, GGML_TYPE_COUNT> resolved{};
        const char * general_value = ggml_metalium_env_string("GGML_METALIUM_QUANT_STORAGE_DTYPE");
        const ggml_metalium_storage_override general = ggml_metalium_parse_storage_override(general_value);
        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            if (!ggml_metalium_block_float_type((ggml_type) t)) {
                continue;
            }
            const std::string own_name = "GGML_METALIUM_" + ggml_metalium_type_name_upper((ggml_type) t) + "_STORAGE_DTYPE";
            const char * own_value = ggml_metalium_env_string(own_name.c_str());
            const ggml_metalium_storage_override own = ggml_metalium_parse_storage_override(own_value);
            const ggml_metalium_storage_override named = own_value != nullptr ? own : general;
            const char * name = own_value != nullptr ? own_name.c_str() : "GGML_METALIUM_QUANT_STORAGE_DTYPE";
            if (named == ggml_metalium_storage_override::invalid) {
                GGML_ABORT("%s must be BFLOAT4_B, BFLOAT8_B, GGUF or TQ2_0 (TQ1_0 only), found '%s'", name,
                           own_value != nullptr ? own_value : general_value);
            }
            if (named == ggml_metalium_storage_override::tq2_0 && t != GGML_TYPE_TQ1_0) {
                GGML_ABORT("%s=TQ2_0: TQ2_0 is a store of TQ1_0 only (GGML_METALIUM_TQ1_0_STORAGE_DTYPE), not of %s",
                           name, ggml_type_name((ggml_type) t));
            }
            resolved[t] = {ggml_metalium_block_float_override_store((ggml_type) t, own, general),
                           ggml_metalium_gguf_store_records_type((ggml_type) t, own, general, false),
                           ggml_metalium_gguf_store_records_type((ggml_type) t, own, general, true),
                           named != ggml_metalium_storage_override::none};
        }
        return resolved;
    }();
    return overrides[type];
}

// Set at device open: the open device is a Blackhole one, whose storage rule keeps some types' GGUF records.
static std::atomic<bool> g_metalium_blackhole{false};

// The type of the GGUF records that hold `type`'s weights on a Blackhole device or another, none for a block-float store.
std::optional<ggml_type> metalium_gguf_records(ggml_type type, bool blackhole) {
    const metalium_type_override & o = metalium_storage_override(type);
    return blackhole ? o.gguf_blackhole : o.gguf;
}

static std::optional<ggml_metalium_store> metalium_block_float_override(ggml_type type) {
    return metalium_storage_override(type).store;
}

// GGML_METALIUM_DENSE_GGUF (policy-footprint.hpp ggml_metalium_gguf_dense_rule): default on; 0 keeps the block-float store
// of dense Q4_K / Q5_K weights (BFLOAT4_B, BFLOAT8_B beside expert stacks).
static const bool g_dense_gguf = ggml_metalium_env_flag("GGML_METALIUM_DENSE_GGUF", true);
// GGML_METALIUM_GGUF_ROWS16: a dense native GGUF weight whose 32-row activation block exceeds L1 is held where 16 rows fit.
static const ggml_metalium_arch_switch g_gguf_rows16 = ggml_metalium_env_switch("GGML_METALIUM_GGUF_ROWS16");
// GGML_METALIUM_GGUF_COLLECTOR_SHARE: dense GGUF weights give the activation collector a lighter share under writer prep.
static const ggml_metalium_arch_switch g_gguf_collector_share = ggml_metalium_env_switch("GGML_METALIUM_GGUF_COLLECTOR_SHARE");

// GGML_METALIUM_GGUF_PREP_SPLIT: dense GGUF weights under writer scale prep have the reader prepare every other group.
static const ggml_metalium_arch_switch g_gguf_prep_split = ggml_metalium_env_switch("GGML_METALIUM_GGUF_PREP_SPLIT");

bool metalium_gguf_prep_split(const ttnn::IDevice * device) {
    const char * reason = nullptr;
    return ggml_metalium_gguf_prep_split_admits(g_gguf_prep_split, metalium_device_admission(device), &reason);
}

bool metalium_gguf_collector_share(const ttnn::IDevice * device) {
    const char * reason = nullptr;
    return ggml_metalium_gguf_collector_share_admits(g_gguf_collector_share, metalium_device_admission(device), &reason);
}

// GGML_METALIUM_EXPERTS_FILE: expert stacks as device tiles in place of the model's (experts-file.hpp).
static const ggml_metalium_experts_file * metalium_experts_file() {
    static const std::unique_ptr<ggml_metalium_experts_file> file = [] {
        const char * path = ggml_metalium_env_string("GGML_METALIUM_EXPERTS_FILE");
        std::unique_ptr<ggml_metalium_experts_file> opened;
        if (path != nullptr && *path != '\0') {
            std::string error;
            opened = ggml_metalium_experts_file::open(path, error);
            if (opened == nullptr) {
                GGML_ABORT("metalium: %s", error.c_str());
            }
#ifdef GGML_METALIUM_HAVE_MOE_COMPUTE_BFP8
            for (const auto & stack : opened->stacks()) {
                if (stack.store == ggml_metalium_store::bfloat8_b) {
                    ggml_metalium_moe_tiles8 = true;
                }
            }
#endif
        }
        return opened;
    }();
    return file.get();
}

const ggml_metalium_experts_stack * metalium_file_stack(const ggml_tensor * tensor) {
    const ggml_metalium_experts_file * file = metalium_experts_file();
    if (file == nullptr || tensor == nullptr) {
        return nullptr;
    }
    while (tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    return tensor->op == GGML_OP_NONE && tensor->ne[2] > 1 ? file->find(tensor->name) : nullptr;
}

static std::mutex g_file_stacks_mutex;
static std::unordered_set<std::string> g_file_stacks_uploaded;                   // by name
static std::unordered_map<std::string, std::string> g_scaled_stacks_refused;   // by name: why the layer has no fused step

void metalium_file_stack_uploaded(const ggml_metalium_experts_stack & stack) {
    std::lock_guard<std::mutex> lock(g_file_stacks_mutex);
    g_file_stacks_uploaded.insert(stack.name);
}

void metalium_file_stack_check(const ggml_tensor * tensor, const ggml_metalium_experts_stack & stack, const void * data, size_t size) {
    if (const auto refusal = metalium_experts_file()->refusal(stack, tensor->ne, data, size)) {
        GGML_ABORT("metalium: %s", refusal->c_str());
    }
}

// {0, 1, 2, 5} as "0-2, 5"
static std::string metalium_layer_spans(const std::set<int> & numbers) {
    std::string spans;
    for (auto first = numbers.begin(); first != numbers.end();) {
        auto last = first;
        for (auto next = std::next(last); next != numbers.end() && *next == *last + 1; ++next) {
            last = next;
        }
        spans += fmt::format("{}{}", spans.empty() ? "" : ", ", *first);
        if (last != first) {
            spans += fmt::format("-{}", *last);
        }
        first = std::next(last);
    }
    return spans;
}

void metalium_file_report() {
    static std::atomic<bool> reported{false};
    const ggml_metalium_experts_file * file = metalium_experts_file();
    if (file == nullptr || reported.exchange(true)) {
        return;
    }
    std::set<int> scaled, eight;
    for (const auto & stack : file->stacks()) {
        const int layer = std::atoi(stack.name.c_str() + 4);   // blk.N
        if (stack.scales != nullptr) {
            scaled.insert(layer);
        }
        if (stack.store == ggml_metalium_store::bfloat8_b) {
            eight.insert(layer);
        }
    }
    std::lock_guard<std::mutex> lock(g_file_stacks_mutex);
    metalium_log(GGML_LOG_LEVEL_INFO, "Metalium: experts file {} ({}): {} of {} stacks on the card, {}{}", file->path(), file->source(),
        g_file_stacks_uploaded.size(), file->stacks().size(),
        scaled.empty() ? "no scale factors" : "layers " + metalium_layer_spans(scaled) + " with scale factors",
        eight.empty() ? "" : ", layers " + metalium_layer_spans(eight) + " in BFLOAT8_B");
    for (const auto & stack : file->stacks()) {
        if (g_file_stacks_uploaded.count(stack.name) == 0) {
            GGML_ABORT("metalium: %s of the experts file %s is not on the card (%zu of %zu stacks are): the model has no such stack, or keeps it on the CPU (-ngl)",
                       stack.name.c_str(), file->path().c_str(), g_file_stacks_uploaded.size(), file->stacks().size());
        }
    }
}

void metalium_file_stack_abort(const ggml_tensor * stack, const char * why) {
    const ggml_metalium_experts_stack * held = metalium_file_stack(stack);
    GGML_ABORT("metalium: '%s' from %s%s: %s", held != nullptr ? held->name.c_str() : stack->name, metalium_experts_file()->path().c_str(),
               held != nullptr && held->scales == nullptr ? ": the fused expert step does not take it"
                                                          : " has scale factors that only the fused expert step applies", why);
}

void metalium_file_stack_refused(const ggml_tensor * stack, const char * why) {
    const ggml_metalium_experts_stack * held = metalium_file_stack(stack);
    if (held == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_file_stacks_mutex);
    if (held->scales != nullptr) {
        g_scaled_stacks_refused[held->name] = why;
        return;
    }
    if (g_file_stacks_uploaded.count(held->name) == 0) {
        return;   // llama.cpp plans a graph before it loads, with its log off, to see whether the model fits
    }
    static std::unordered_set<std::string> warned;   // by layer
    const std::string layer = held->name.substr(0, held->name.find(".ffn_"));
    if (warned.insert(layer).second) {
        metalium_log(GGML_LOG_LEVEL_WARN, "Metalium experts file: {} runs without the fused step (slower): {}", layer, why);
    }
}

void metalium_scaled_stack_guard(const ggml_tensor * tensor, const char * reader) {
    const ggml_metalium_experts_stack * held = metalium_file_stack(tensor);
    if (held == nullptr || held->scales == nullptr) {
        return;
    }
    std::string why = "no fused step for this graph";
    {
        std::lock_guard<std::mutex> lock(g_file_stacks_mutex);
        if (const auto known = g_scaled_stacks_refused.find(held->name); known != g_scaled_stacks_refused.end()) {
            why = known->second;
        }
    }
    metalium_file_stack_abort(tensor, fmt::format("{} ({})", why, reader).c_str());
}

std::optional<ggml_type> metalium_tensor_gguf_records(const ggml_tensor * tensor, bool blackhole) {
    if (metalium_file_stack(tensor) != nullptr) {
        return std::nullopt;   // held as the experts file's tiles
    }
    // the type rule's types: some for expert stacks only (ggml_metalium_gguf_rule_stack); an override names them all
    const std::optional<ggml_type> records = metalium_gguf_records(tensor->type, blackhole);
    if (records && (metalium_storage_override(tensor->type).named || ggml_metalium_gguf_rule_stack(tensor->type, tensor->ne[2]))) {
        return records;
    }
    const bool named = ggml_metalium_block_float_type(tensor->type) && metalium_block_float_override(tensor->type).has_value();
    return ggml_metalium_gguf_dense_rule(tensor->type, tensor->ne[2] * tensor->ne[3], named, blackhole, g_dense_gguf)
        ? std::optional<ggml_type>(tensor->type) : std::nullopt;
}

// A dense weight the dense rule names for GGUF records that the native op does not take keeps its block-float store; said
// once per weight.
static void metalium_dense_gguf_refused(const ggml_tensor * tensor, const char * reason) {
    if (metalium_gguf_records(tensor->type, true)) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_set<std::string> said;
    std::lock_guard<std::mutex> lock(mutex);
    if (said.insert(tensor->name).second) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium runtime storage policy: '{}' ({} [{}, {}]) keeps its block-float store, not GGUF: {}",
                     tensor->name, ggml_type_name(tensor->type), tensor->ne[0], tensor->ne[1], reason);
    }
}

// A weight held as its GGUF records (ttggml::gguf_linear_upload) instead of a block-float store: a model weight (a name
// ending in .weight) of a type held as GGUF records that the native op takes, on Blackhole, within the device's L1
// budget. Either 2-D, read by MUL_MAT, or an expert stack read by MUL_MAT_ID, whose expert-groups plan must fit at every
// token count (checked at 2^16 tokens of 32 slots). Type, shape and name only, like the block-float store. No other op
// reads such a weight. A weight GGML_METALIUM_TP splits at upload is held as one chip's shard of its records; a K cut
// must fall on block boundaries of the type and of its records, else the block-float store is kept.
bool metalium_gguf_store(const ggml_tensor * tensor, ttnn::IDevice & device, const ggml_metalium_tp_upload & upload) {
    const tt::ARCH arch = device.arch();
    const std::optional<ggml_type> held_records = metalium_tensor_gguf_records(tensor, arch == tt::ARCH::BLACKHOLE);
    if (!ggml_metalium_block_float_type(tensor->type) || !held_records) {
        return false;
    }
    const ggml_type records = *held_records;
    const std::string_view name = tensor->name, suffix = ".weight";
    const ttnn::MeshShape & shape = device.get_mesh_device()->shape();
    const ggml_metalium_mesh_shape mesh = {shape[0], shape[1]};
    const std::array<int64_t, GGML_MAX_DIMS> ne = ggml_metalium_tp_local_ne(tensor, upload.state, mesh);
    const bool split = upload.state != ggml_metalium_split_state{};
    // a split's K shard that is whole blocks but not whole decoder groups is held zero-padded to them
    const int64_t width = split ? gguf_records_k(records, ne[0]) : ne[0], out_width = ne[1], experts = ne[2];
    // a K cut inside a block of the type or of its records, or a shard the decoder cannot take
    if (split && (ggml_metalium_tp_cuts_blocks(tensor->ne[0], tensor->ne[1], upload, mesh, ggml_blck_size(tensor->type)) ||
                  ggml_metalium_tp_cuts_blocks(tensor->ne[0], tensor->ne[1], upload, mesh, ggml_blck_size(records)) ||
                  width == 0 || !ttggml::gguf_linear_supports(records, out_width, width))) {
        if (g_debug_flags.print_rejected_ops) {
            metalium_log_once(fmt::format("'{}' ({} [{}, {}]) keeps the block-float store under GGML_METALIUM_TP: its "
                                          "[{}, {}] shard a chip is not whole blocks of the GGUF decoder", tensor->name,
                                          ggml_type_name(tensor->type), tensor->ne[0], tensor->ne[1], width, out_width));
        }
        metalium_dense_gguf_refused(tensor, "its GGML_METALIUM_TP shard is not whole blocks of the GGUF decoder");
        return false;
    }
    static std::array<std::atomic<bool>, GGML_TYPE_COUNT> announced{};
    if (!announced[tensor->type].load(std::memory_order_relaxed) && !announced[tensor->type].exchange(true)) {
        if (arch == tt::ARCH::BLACKHOLE) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime storage policy: GGML_TYPE_{} -> {}",
                         ggml_metalium_type_name_upper(tensor->type),
                         records == tensor->type ? "GGUF" : ggml_metalium_type_name_upper(records));
        } else {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", ggml_metalium_storage_policy_line(tensor->type,
                metalium_block_float_override(tensor->type).value_or(ggml_metalium_block_float_rule_store(tensor->type))));
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime storage policy reason: GGML_TYPE_{}: the GGUF store is Blackhole only",
                         ggml_metalium_type_name_upper(tensor->type));
        }
    }
    if (arch == tt::ARCH::BLACKHOLE && !ggml_metalium_gguf_store_admits_stack(tensor->ne[2], name)) {
        static std::array<std::atomic<bool>, GGML_TYPE_COUNT> kept{};
        if (!kept[tensor->type].load(std::memory_order_relaxed) && !kept[tensor->type].exchange(true)) {
            // a stack is never a dense weight beside expert stacks
            const ggml_metalium_store store = metalium_block_float_override(tensor->type)
                .value_or(ggml_metalium_block_float_rule_store(tensor->type));
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime storage policy reason: GGML_TYPE_{}: stacks that are no expert stack "
                         "(first '{}') keep {}: a batched MUL_MAT reads them, which the native op does not take",
                         ggml_metalium_type_name_upper(tensor->type), tensor->name, ggml_metalium_store_name(store));
        }
        return false;
    }
    const uint64_t l1 = metalium_l1_budget_bytes(device);
    if (arch != tt::ARCH::BLACKHOLE || tensor->ne[3] != 1 || name.size() < suffix.size() ||
        name.substr(name.size() - suffix.size()) != suffix) {
        return false;
    }
    if (!ttggml::gguf_linear_supports(records, out_width, width)) {
        metalium_dense_gguf_refused(tensor, "the native op does not take its shape");
        return false;
    }
    if (experts == 1) {
        const char * refusal = nullptr;
        const bool fits = ggml_metalium_dense_gguf_l1_fits(g_gguf_rows16, metalium_device_admission(&device),
            ttggml::gguf_linear_l1_bytes(records, width), ttggml::gguf_linear_l1_bytes(records, width, 0, 16), l1, &refusal);
        if (!fits) {
            metalium_dense_gguf_refused(tensor, refusal);
        }
        return fits;
    }
    const auto grid = device.compute_with_storage_grid_size();
    const uint32_t cores = static_cast<uint32_t>(grid.x * grid.y);
    const uint32_t width_tiles = static_cast<uint32_t>(width / ggml_metalium_tile_side);
    const ggml_metalium_mul_mat_id_groups_geometry g =
        ggml_metalium_mul_mat_id_groups_geometry_for(65536, 32, experts, static_cast<uint32_t>(experts));
    const uint64_t row_bytes = 4 * std::max(width, out_width);  // FLOAT32 rows at most
    return ggml_metalium_admits_expert_stack(tensor) && width % ggml_metalium_tile_side == 0 &&
        out_width % ggml_metalium_tile_side == 0 &&
        ttggml::gguf_linear_l1_bytes(records, width, static_cast<uint32_t>(experts)) <= l1 &&
        ggml_metalium_mul_mat_id_groups_split_for(g, experts, 32, row_bytes, cores, l1).has_value() &&
        ggml_metalium_rows_tilize_split_for(g.per_call, width_tiles, 4096, 4096, cores, l1).has_value();
}

// metalium_gguf_store at `tensor`'s placement at upload.
bool metalium_gguf_store(const ggml_tensor * tensor, ttnn::IDevice & device) {
    return metalium_gguf_store(tensor, device, metalium_tp_upload(device.get_mesh_device().get(), tensor));
}


// The GGUF records the root of `tensor` holds, null for any other tensor.
const ttggml::gguf_linear_weight * metalium_gguf_weight(const ggml_tensor * tensor) {
    while (tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(tensor->extra);
    return meta != nullptr ? meta->gguf.get() : nullptr;
}

// The extent and fold MUL_MAT_ID `node` holds its expert stack at on `device`; a stack held as GGUF records keeps ggml's.
ggml_metalium_expert_stack_geometry metalium_mul_mat_id_geometry(const ttnn::IDevice * device, const ggml_tensor * node)
{
    const ggml_tensor * as = node->src[0];
    if(metalium_gguf_weight(as) != nullptr) {
        return {as->ne[0], as->ne[1], 1};
    }
    return ggml_metalium_expert_stack_geometry_for(as->ne[0], as->ne[1],
                                                   metalium_mul_mat_id_fold_refusal(metalium_device_admission(device)) == nullptr);
}

// The store of a block-float type, or of its dense weights beside expert stacks: its override, else the storage rule.
// The policy line is printed once per run at the first query, unless the type is held as GGUF records (its line is
// printed by metalium_gguf_store).
ggml_metalium_store metalium_block_float_store(ggml_type type, bool dense_beside_expert_stacks) {
    const ggml_metalium_store store = metalium_block_float_override(type)
        .value_or(ggml_metalium_block_float_rule_store(type, dense_beside_expert_stacks));
    static std::array<std::array<std::atomic<bool>, 2>, GGML_TYPE_COUNT> announced{};
    std::atomic<bool> & once = announced[type][dense_beside_expert_stacks];
    if (!metalium_gguf_records(type, g_metalium_blackhole.load(std::memory_order_relaxed)) && !once.load(std::memory_order_relaxed) && !once.exchange(true)) {
        metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", ggml_metalium_storage_policy_line(type, store, dense_beside_expert_stacks));
    }
    return store;
}

// GGML_METALIUM_MOE_COMPUTE_EXPERTS_BF4 (policy-storage.hpp ggml_metalium_expert_stack_bf4_requant): default on, 0 turns it off.
static const bool g_moe_compute_experts_bf4 = ggml_metalium_env_flag("GGML_METALIUM_MOE_COMPUTE_EXPERTS_BF4", true);
std::optional<ggml_metalium_store> metalium_expert_stack_store(const ggml_tensor * tensor) {
    const ggml_tensor * storage = tensor->view_src != nullptr ? tensor->view_src : tensor;
    if (const ggml_metalium_experts_stack * held = metalium_file_stack(tensor)) {
        return held->store;
    }
    if (storage->type != GGML_TYPE_Q6_K) {
        return std::nullopt;
    }
    static const ggml_metalium_arch_switch moe_compute_switch = ggml_metalium_env_switch("GGML_METALIUM_MOE_COMPUTE");
    const bool blackhole = g_metalium_blackhole.load(std::memory_order_relaxed);
    if (!ggml_metalium_expert_stack_bf4_requant(g_moe_compute_experts_bf4, moe_compute_switch, blackhole, storage->type,
            ggml_metalium_is_expert_stack(storage),
            metalium_block_float_override(storage->type).has_value() || metalium_gguf_records(storage->type, blackhole))) {
        return std::nullopt;
    }
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime storage policy: GGML_TYPE_Q6_K expert stacks -> BFLOAT4_B (moe_compute)");
    }
    return ggml_metalium_store::bfloat4_b;
}

static tt::tt_metal::DataType metalium_store_dtype(ggml_metalium_store store) {
    switch (store) {
        case ggml_metalium_store::bfloat4_b: return tt::tt_metal::DataType::BFLOAT4_B;
        case ggml_metalium_store::bfloat8_b: return tt::tt_metal::DataType::BFLOAT8_B;
        case ggml_metalium_store::bfloat16:  return tt::tt_metal::DataType::BFLOAT16;
    }
    GGML_ABORT("metalium: no device dtype for store %d", static_cast<int>(store));
}

bool metalium_resident_leaf(const ggml_tensor * tensor) {
    return tensor->buffer != nullptr && tensor->buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name &&
        tensor->extra != nullptr;
}

// A tensor that is no expert stack, held in a buffer of this backend allocated with expert stacks. A view is judged by
// its storage.
bool metalium_dense_beside_expert_stacks(const ggml_tensor * tensor) {
    const ggml_tensor * storage = tensor->view_src != nullptr ? tensor->view_src : tensor;
    const ggml_backend_buffer_t buffer = storage->buffer;
    return buffer != nullptr && buffer->buft->iface.get_name == ggml_backend_metalium_buffer_type_name &&
        buffer->context != nullptr &&
        static_cast<const ggml_backend_metalium_buffer_context *>(buffer->context)->holds_expert_stacks &&
        !ggml_metalium_is_expert_stack(storage);
}

tt::tt_metal::DataType ggml2tt_type_internal(ggml_type ggtype, tt::ARCH arch) {
    // Maps GGML types to TT types during tensor creation
    if(arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE) {
        // The table size is deduced from its entries (not GGML_TYPE_COUNT) so that new GGML types fall past the end and map
        // to INVALID instead of being silently treated as BFLOAT16. Block-quantized types with a dequantizer read
        // BFLOAT8_B here as their storage class and take their store below. Q8_1 and Q8_K are activation formats and
        // the integer widths other than I32 and F64 have no device format.
        static constexpr tt::tt_metal::DataType table[] = {
            /*GGML_TYPE_F32        = */ tt::tt_metal::DataType::BFLOAT16,
            /*GGML_TYPE_F16        = */ tt::tt_metal::DataType::BFLOAT16,
            /*GGML_TYPE_Q4_0       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q4_1       = */ tt::tt_metal::DataType::BFLOAT8_B,
            tt::tt_metal::DataType::INVALID,
            tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_Q5_0       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q5_1       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q8_0       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q8_1       = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_Q2_K       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q3_K       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q4_K       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q5_K       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q6_K       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q8_K       = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_IQ2_XXS    = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ2_XS     = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ3_XXS    = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ1_S      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ4_NL     = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ3_S      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ2_S      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ4_XS     = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_I8         = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_I16        = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_I32        = */ tt::tt_metal::DataType::UINT32, // no int32 tilize on device
            /*GGML_TYPE_I64        = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_F64        = */ tt::tt_metal::DataType::INVALID,
            /*GGML_TYPE_IQ1_M      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_BF16       = */ tt::tt_metal::DataType::BFLOAT16,
            /*GGML_TYPE_Q4_0_4_4   = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_Q4_0_4_8   = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_Q4_0_8_8   = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_TQ1_0      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_TQ2_0      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_IQ4_NL_4_4 = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_IQ4_NL_4_8 = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_IQ4_NL_8_8 = */ tt::tt_metal::DataType::INVALID, // Support removed from GGML
            /*GGML_TYPE_MXFP4      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_NVFP4      = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q1_0       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_Q2_0       = */ tt::tt_metal::DataType::BFLOAT8_B,
            /*GGML_TYPE_F8_E4M3    = */ tt::tt_metal::DataType::BFLOAT8_B,
        };
        // The table may be shorter than GGML_TYPE_COUNT but never longer; types past its end are unsupported.
        static_assert(std::size(table) <= GGML_TYPE_COUNT, "Type conversion table is out of sync with ggml_type");
        if((size_t)ggtype >= std::size(table)) {
            return tt::tt_metal::DataType::INVALID;
        }
        tt::tt_metal::DataType type = table[ggtype];
        if (ggml_metalium_block_float_type(ggtype)) {
            type = metalium_store_dtype(metalium_block_float_store(ggtype));
        }
        return type;
    }
    GGML_ASSERT(false && "Unsupported Tenstorrent card architecture");
}

static bool numpy_broadcast_rule(const ggml_tensor* t, const ggml_tensor* q)
{
    int tdim = ggml_n_dims(t);
    int qdim = ggml_n_dims(q);

    int min_dim = tdim < qdim ? tdim : qdim;
    for(int i = 0; i < min_dim; i++) {
        if(t->ne[i] != q->ne[i] && t->ne[i] != 1 && q->ne[i] != 1) {
            return false;
        }
    }
    return true;
}

tt::tt_metal::DataType ggml2tt_type(ggml_type ggtype, tt::ARCH arch)
{
    tt::tt_metal::DataType type = ggml2tt_type_internal(ggtype, arch);
    if(type == tt::tt_metal::DataType::INVALID) {
        metalium_log(GGML_LOG_LEVEL_ERROR, "Unsupported data type: {}", ggml_type_name(ggtype));
        GGML_ASSERT(false && "Unsupported data type");
    }
    return type;

}

// A tensor's device dtype: FLOAT32 for an F32 KV root or recurrent store held plain (or a view of one) or under the F32
// mark, the dense store of a block-float weight beside expert stacks, else its type's.
tt::tt_metal::DataType ggml2tt_type_for_tensor(
        const ggml_tensor * tensor, tt::ARCH arch) {
    if (tensor != nullptr) {
        const ggml_tensor * storage = ggml_metalium_storage_leaf(tensor);
        const bool plain_state = storage != nullptr && metalium_resident_leaf(storage) && metalium_leaf_plain_state(storage);
        const bool f32_mark = tensor->extra != nullptr && static_cast<const ggml_tensor_extra_metalium *>(tensor->extra)->swiglu_f32;
        if (ggml_metalium_holds_float32(tensor->type, plain_state, f32_mark, ggml_metalium_precise_mode())) {
            return tt::tt_metal::DataType::FLOAT32;
        }
        if (ggml_metalium_block_float_type(tensor->type) && metalium_dense_beside_expert_stacks(tensor)) {
            return metalium_store_dtype(metalium_block_float_store(tensor->type, true));
        }
        if (const auto store = metalium_expert_stack_store(tensor)) {
            return metalium_store_dtype(*store);
        }
    }
    return ggml2tt_type(tensor->type, arch);
}

static bool is_ggml_type_supported_by_metalium(ggml_type ggtype, tt::ARCH arch) {
    return ggml2tt_type_internal(ggtype, arch) != tt::tt_metal::DataType::INVALID;
}

// The store the row gather reads a table from: its block-float store, BFLOAT16 for a float type.
ggml_metalium_store ggml_metalium_tensor_store(const ggml_tensor * tensor) {
    if (const auto store = metalium_expert_stack_store(tensor)) {
        return *store;
    }
    return ggml_metalium_block_float_type(tensor->type)
        ? metalium_block_float_store(tensor->type, metalium_dense_beside_expert_stacks(tensor)) : ggml_metalium_store::bfloat16;
}

std::optional<ggml_type> ggml_metalium_expert_records(const ggml_tensor * stack) {
    const ggml_tensor * leaf = stack != nullptr ? ggml_metalium_matmul_weight_leaf(stack) : nullptr;
    const auto * meta = leaf != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(leaf->extra) : nullptr;
    if (meta == nullptr) {
        return std::nullopt;
    }
    if (meta->gguf != nullptr) {
        return meta->gguf->plan->type;
    }
    if (ggml_metalium_stack_only_packed(meta)) {
        for (size_t i = 0; i < meta->moe_compute->stacks.size(); ++i) {
            if (meta->moe_compute->stacks[i] == leaf) {
                return meta->moe_compute->records[i];
            }
        }
    }
    return std::nullopt;
}

static bool public_metalium_arch(
        tt::ARCH arch,
        enum ggml_backend_metalium_arch * public_arch) {
    switch (arch) {
        case tt::ARCH::WORMHOLE_B0:
            *public_arch = GGML_BACKEND_METALIUM_ARCH_WORMHOLE_B0;
            return true;
        case tt::ARCH::BLACKHOLE:
            *public_arch = GGML_BACKEND_METALIUM_ARCH_BLACKHOLE;
            return true;
        default:
            return false;
    }
}

extern "C" bool ggml_backend_metalium_supports_type(
        enum ggml_type type,
        enum ggml_backend_metalium_arch arch) {
    switch (arch) {
        case GGML_BACKEND_METALIUM_ARCH_WORMHOLE_B0:
            return is_ggml_type_supported_by_metalium(type, tt::ARCH::WORMHOLE_B0);
        case GGML_BACKEND_METALIUM_ARCH_BLACKHOLE:
            return is_ggml_type_supported_by_metalium(type, tt::ARCH::BLACKHOLE);
    }
    return false;
}

// The F32 row converter to `type`, or null. A GGML_BACKEND_DL module links ggml-base only, so it takes ggml-base's
// reference converters (the same bits as the CPU backend's for BF16 and I32; F16 and the quantized types can round
// differently).
ggml_from_float_t metalium_from_float(ggml_type type) {
#ifdef GGML_BACKEND_DL
    if (type == GGML_TYPE_I32) {
        return [](const float * x, void * y, int64_t n) {
            for (int64_t i = 0; i < n; ++i) {
                static_cast<int32_t *>(y)[i] = x[i];
            }
        };
    }
    return ggml_get_type_traits(type)->from_float_ref;
#else
    return ggml_get_type_traits_cpu(type)->from_float;
#endif
}

// Floats to `type`'s bytes, `rows` rows of `width` elements: ggml's plain row converter where there is one, else ggml's
// general quantizer.
void metalium_floats_to_ggml_rows(ggml_type type, const float * src, void * dst, int64_t rows, int64_t width)
{
    GGML_ASSERT((ggml_metalium_encoded_type(type) || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_I32) && width > 0);
    if(const ggml_from_float_t from_float = metalium_from_float(type)) {
        from_float(src, dst, rows * width);
    } else {
        ggml_metalium_requantize_rows(type, src, dst, rows, width);
    }
}

ttnn::Tensor metalium_device_shard(const ttnn::Tensor & tensor, std::array<uint32_t, 2> coord)
{
    if(tensor.storage_type() != ttnn::StorageType::DEVICE || tensor.device()->num_devices() == 1) {
        GGML_ASSERT(coord[0] == 0 && coord[1] == 0);
        return tensor;
    }
    const tt::tt_metal::distributed::MeshCoordinate at(coord[0], coord[1]);
    for(const ttnn::Tensor & shard : ttnn::distributed::get_device_tensors(tensor)) {
        if(shard.device_storage().get_coords().front() == at) {
            return shard;
        }
    }
    GGML_ABORT("metalium: the mesh holds no shard at coordinate (%u, %u)", coord[0], coord[1]);
}

// Sharded device tensors read back through a DRAM-interleaved copy: an untilize keeps its input's shard spec, and
// tt-metal refuses the program when the shard holds more tile rows than the tensor.
std::atomic<uint64_t> g_metalium_readback_sharded{0};
ttnn::Tensor metalium_readback_interleaved(const ttnn::Tensor & tensor) {
    if(tensor.storage_type() != ttnn::StorageType::DEVICE || !tensor.is_sharded()) {
        return tensor;
    }
    g_metalium_readback_sharded++;
    return ttnn::to_memory_config(tensor, ttnn::DRAM_MEMORY_CONFIG);
}

// Copies the content of the TT tensor into memory pointed by `dst` as `dst_ggtype`, converting through FP32 when the
// tensor is not already in that format. On a mesh it reads the shard of the chip at `coord` (row, col): a replicated
// tensor's whole value from one chip.
template <typename SrcType>
void copy_tt_tensor_to_host_pointer(const ttnn::Tensor& tensor, void* dst, ggml_type dst_ggtype,
                                           std::array<uint32_t, 2> coord) {
    ttnn::Shape shape = tensor.logical_shape();
    ttnn::Shape padded_shape = tensor.padded_shape();

    // only these types are read from a TT tensor
    static_assert(std::is_same_v<SrcType, float> || std::is_same_v<SrcType, bfloat16> || std::is_same_v<SrcType, uint32_t>);

    // Tile -> row-major on device, then one chip's shard to host.
    const ttnn::Tensor source = metalium_readback_interleaved(tensor);
    const ttnn::Tensor row_major_device =
        metalium_device_shard(source.layout() == ttnn::TILE_LAYOUT ? ttnn::untilize(source) : source, coord);

    // An interleaved row-major buffer of exactly the logical elements is read straight into dst when ggml takes the
    // device's type, and into dst's upper half widened in place when ggml takes F32 of BF16: no host tensor per read.
    const bool same_type = (std::is_same_v<SrcType, float> && dst_ggtype == GGML_TYPE_F32) ||
                           (std::is_same_v<SrcType, bfloat16> && dst_ggtype == GGML_TYPE_BF16) ||
                           (std::is_same_v<SrcType, uint32_t> && dst_ggtype == GGML_TYPE_I32);
    const bool widen = std::is_same_v<SrcType, bfloat16> && dst_ggtype == GGML_TYPE_F32;
    const size_t logical_bytes = shape.volume() * sizeof(SrcType);
    if((same_type || widen) && logical_bytes > 0 && row_major_device.storage_type() == ttnn::StorageType::DEVICE
        && row_major_device.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED
        && row_major_device.device()->num_devices() == 1
        && row_major_device.mesh_buffer().device_local_size() == logical_bytes) {
        std::byte * host = static_cast<std::byte *>(dst) + (widen ? logical_bytes : 0);
        ttnn::copy_to_host(row_major_device.device()->mesh_command_queue(), row_major_device, host);
        if(widen) {
            ggml_metalium_widen_bf16_in_place(static_cast<float *>(dst), shape.volume());
        }
        return;
    }

    const ttnn::Tensor row_major_tensor = row_major_device.cpu();
    GGML_ASSERT(row_major_tensor.storage_type() == ttnn::StorageType::HOST);
    GGML_ASSERT(row_major_tensor.layout() == ttnn::ROW_MAJOR_LAYOUT);


    // The one shard read
    const ttsl::Span<const SrcType> view = tt::tt_metal::host_buffer::get_as<SrcType>(row_major_tensor);
    const SrcType* buf = view.data();
    size_t buf_size = view.size();
    GGML_ASSERT(buf != nullptr);

    // Conversion strategy
    void* intermid = nullptr;                // buffer holding the intermediate data (if needed)
    bool need_quantized_conversion = false;  // the value must be quantized for GGML afterwards
    bool src_dst_same = false;               // TT and GGML hold the same type: memcpy

    std::vector<std::byte> intermid_buf;

    if(dst_ggtype == GGML_TYPE_F32 && !std::is_same_v<SrcType, float>) {
        intermid = dst;
        need_quantized_conversion = false;
        src_dst_same = false;
    }
    else if (same_type) {
        intermid = dst;
        need_quantized_conversion = false;
        src_dst_same = true;
    }
    else {
        intermid_buf.resize(shape.volume() * sizeof(float));
        intermid = intermid_buf.data();
        need_quantized_conversion = true;
        src_dst_same = false;
    }

    auto src_adaptor = [](const SrcType& src) -> float {
        if constexpr(std::is_same_v<SrcType, bfloat16>) {
            return static_cast<float>(src);
        }
        if constexpr (std::is_same_v<SrcType, float>) {
            return src;
        }
        if constexpr (std::is_same_v<SrcType, uint32_t>) {
            return src;
        }
        GGML_UNREACHABLE();
    };

    // TT shapes to GGML 4-dim right-aligned shapes.
    std::array<size_t, 4> nshape {1, 1, 1, 1};
    for(size_t i = 0; i < shape.size(); i++) {
        nshape[4 - shape.size() + i] = shape[i];
    }
    std::array<size_t, 4> npadded {1, 1, 1, 1};
    for(size_t i = 0; i < padded_shape.size(); i++) {
        npadded[4 - padded_shape.size() + i] = padded_shape[i];
    }

    // The untilized host buffer is either logical (unpadded) or tile-padded; pick the stride basis that matches its
    // element count so indexing stays in bounds.
    const size_t padded_volume = npadded[0] * npadded[1] * npadded[2] * npadded[3];
    const size_t logical_volume = nshape[0] * nshape[1] * nshape[2] * nshape[3];
    // Fail loud if the host buffer is neither (e.g. a partially padded sharded readback).
    GGML_ASSERT((buf_size == padded_volume || buf_size == logical_volume) &&
        "readback: host buffer volume is neither logical nor tile-padded");
    const std::array<size_t, 4>& basis = (buf_size == padded_volume) ? npadded : nshape;
    std::array<size_t, 4> stride = {1, 1, 1, 1};
    size_t cumulative_stride = 1;
    for(int i = 3; i >= 0; i--) {
        stride[i] = cumulative_stride;
        cumulative_stride *= basis[i];
    }

    static_assert(GGML_MAX_DIMS == 4, "Looping depth is hardcoded to 4");
    GGML_ASSERT(((src_dst_same && !need_quantized_conversion) || !src_dst_same) && "src and dst should be the same type if src_dst_same is true");

    // Large block copy if the row-major data is contiguous
    if(nshape[3] % 32 == 0 && ((nshape[0] == 1 && nshape[1] == 1) || nshape[2] % 32 == 0)) {
        if(src_dst_same && !need_quantized_conversion) {
            memcpy(dst, buf, sizeof(SrcType) * logical_volume);
            return;
        }
        // TT side is already FP32: use its buffer directly
        if(std::is_same_v<SrcType, float> && need_quantized_conversion) {
            intermid = const_cast<void*>(static_cast<const void*>(buf));
        }
        else {
            for(size_t i = 0; i < logical_volume; i++) {
                ((float*)intermid)[i] = src_adaptor(buf[i]);
            }
        }
    }
    // Block by block when the 2nd dimension is not divisible by 32
    else if(nshape[0] % 32 == 0 && nshape[1] % 32 != 0) {
        const size_t src_block_size = nshape[2] * nshape[3];
        const size_t src_block_stride = stride[1];
        if(src_dst_same) {
            for(size_t w = 0; w < nshape[0]; w++) {
                for(size_t z = 0; z < nshape[1]; z++) {
                    const size_t dst_base = (w * nshape[1] + z) * src_block_size;
                    const size_t src_base = w * stride[0] + z * src_block_stride;
                    memcpy((SrcType*)intermid + dst_base, buf + src_base, sizeof(SrcType) * src_block_size);
                }
            }
        }
        else {
            ggml_metalium_copy_strided_blocks_to_float(
                static_cast<float *>(intermid),
                buf,
                nshape[0],
                nshape[1],
                src_block_size,
                stride[0],
                src_block_stride,
                src_adaptor);
        }
    }
    // Row by row; raw copies only when not copying into FP32 (the fallback loop asserts FP32)
    else if(src_dst_same && !need_quantized_conversion && (shape[3] >= 4 || !std::is_same_v<SrcType, float>)) {
        const size_t dst_stride = nshape[3];
        for(size_t i = 0; i < nshape[0] * nshape[1]; i++) {
            for(size_t j = 0; j < nshape[2]; j++) {
                const size_t src_idx = i * stride[1] + j * stride[2];
                memcpy((SrcType*)intermid + j * dst_stride + i * nshape[2] * dst_stride, buf + src_idx, sizeof(SrcType) * nshape[3]);
            }
        }
    }
    // Slow path: different types or non-contiguous data
    else {
        size_t idx = 0;
        for(size_t w = 0; w < nshape[0]; w++) {
            for(size_t z = 0; z < nshape[1]; z++) {
                for(size_t y = 0; y < nshape[2]; y++) {
                    for(size_t x = 0; x < nshape[3]; x++) {
                        const size_t src_idx = w * stride[0] + z * stride[1] + y * stride[2] + x * stride[3];
                        GGML_ASSERT(src_idx < buf_size);
                        if(!src_dst_same) {
                            ((float*)intermid)[idx] = src_adaptor(buf[src_idx]);
                        }
                        else {
                            const SrcType* src_ptr = buf + src_idx;
                            SrcType* dst_ptr = (SrcType*)intermid + idx;
                            *dst_ptr = *src_ptr;
                        }
                        idx++;
                    }
                }
            }
        }
    }

    if (need_quantized_conversion) {
        GGML_ASSERT(intermid_buf.size() != 0 && nshape[3] > 0 && shape.volume() % nshape[3] == 0);
        metalium_floats_to_ggml_rows(dst_ggtype, (const float*)intermid, dst, (int64_t) (shape.volume() / nshape[3]), (int64_t) nshape[3]);
    }
}
template void copy_tt_tensor_to_host_pointer<float>(const ttnn::Tensor &, void *, ggml_type, std::array<uint32_t, 2>);
template void copy_tt_tensor_to_host_pointer<bfloat16>(const ttnn::Tensor &, void *, ggml_type, std::array<uint32_t, 2>);
template void copy_tt_tensor_to_host_pointer<uint32_t>(const ttnn::Tensor &, void *, ggml_type, std::array<uint32_t, 2>);

bool is_view(const ggml_tensor* tensor)
{
    return tensor->view_src != nullptr ||
        tensor->op == GGML_OP_VIEW ||
        tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_TRANSPOSE ||
        tensor->op == GGML_OP_PERMUTE;
}

bool is_integer_type(ggml_type type)
{
    std::array<ggml_type, 4> integer_types = {GGML_TYPE_I32, GGML_TYPE_I16, GGML_TYPE_I8, GGML_TYPE_I64};
    return std::find(integer_types.begin(), integer_types.end(), type) != integer_types.end();
}

// GGML_METALIUM_HEAD_ROWS: unset follows the path verdict, 1 takes every split and join of fewer tokens than a tile's
// rows the program admits, 0 keeps ttnn::reshape. Any other value aborts.
static ggml_metalium_arch_switch metalium_head_rows_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_HEAD_ROWS");
    return setting;
}

bool metalium_head_rows_taken(const ttnn::Tensor & src)
{
    const char * refusal = nullptr;
    return ttggml::head_rows_operand_ok(src) && src.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
        ggml_metalium_head_rows_admits(metalium_head_rows_switch(), metalium_device_admission(src.device()), &refusal);
}

// The decode head split [1, 1, S, H x D] -> [1, S, H, D] and join (S below a tile's rows, D a tile multiple, H > 1) as
// one row-moving program; nullopt for any other reshape.
static std::optional<ttnn::Tensor> metalium_head_rows_reshape(const ttnn::Tensor & src, const std::array<uint32_t, GGML_MAX_DIMS> & to)
{
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    if(src.logical_shape().rank() != 4) {
        return std::nullopt;
    }
    const auto in = src.logical_shape().to_array_4D();
    const bool split = in[0] == 1 && in[1] == 1 && to[0] == 1 && to[1] == in[2] && to[2] > 1 &&
        (uint64_t) to[2] * to[3] == in[3] && to[3] % tile == 0;
    const bool join = in[0] == 1 && to[0] == 1 && to[1] == 1 && to[2] == in[1] && in[2] > 1 &&
        (uint64_t) in[2] * in[3] == to[3] && in[3] % tile == 0;
    const uint32_t S = split ? in[2] : in[1];
    if((!split && !join) || S >= tile || !metalium_head_rows_taken(src)) {
        return std::nullopt;
    }
    metalium_log_once(fmt::format("decode_head_rows: {} of {} tokens, {} heads of {}", split ? "split" : "join", S,
        split ? to[2] : in[2], split ? to[3] : in[3]));
    return split ? ttggml::split_head_rows(src, to[2], to[3], 0, to[3]) : ttggml::join_head_rows(src);
}

ttnn::Tensor reshape_tt_tensor_into_ggml(const ttnn::Tensor& tensor, const struct ggml_tensor * node)
{
    if(ggml_tt_tensors_shape_equal(node, tensor)) {
        return tensor;
    }

    std::array<uint32_t, GGML_MAX_DIMS> target_shape;
    for(int i = 0; i < GGML_MAX_DIMS; i++) {
        target_shape[i] = node->ne[GGML_MAX_DIMS - i - 1];
    }

    if(std::optional<ttnn::Tensor> heads = metalium_head_rows_reshape(tensor, target_shape)) {
        return std::move(*heads);
    }
    return ttnn::reshape(tensor, ttnn::Shape(target_shape));
}

bool metalium_block_float_dtype(tt::tt_metal::DataType dtype)
{
    return dtype == tt::tt_metal::DataType::BFLOAT8_B || dtype == tt::tt_metal::DataType::BFLOAT4_B;
}

// Transposes an expert stack between [.., E, N, K] (the ggml upload) and [.., E, K, N] (what sparse_matmul reads input B
// in), one expert at a time into a destination held whole: expert e's tile pages are copied out of the source,
// transposed, and copied into expert e's pages of the destination. A block-float expert goes through BFLOAT16 (no
// verified device transpose for BFLOAT4_B) and is requantized on the way back when the destination is block float; the
// exponent blocks then run along the other axis. A block-float weight skips this: it uploads as its stack, built on the
// host. Transient DRAM is two copies of one expert, whatever the expert count. A folded stack holds the canonical
// expert's tile pages in the order of the transpose of its own expert. A padded stack holds each expert at a larger
// [K', N']: into it the transposed expert is padded with zeros, out of it sliced back to [K, N].
static void metalium_transpose_expert_stack_into(const ttnn::Tensor & source, ttnn::Tensor & destination, bool into_stack)
{
    using Vec = ttsl::SmallVector<uint32_t>;
    const tt::tt_metal::DataType src_dtype = source.dtype(), dst_dtype = destination.dtype();
    const ttnn::Shape src_shape = source.padded_shape(), dst_shape = destination.padded_shape();
    const size_t rank = src_shape.rank();
    GGML_ASSERT(rank >= 2 && dst_shape.rank() == rank);
    GGML_ASSERT(source.layout() == tt::tt_metal::Layout::TILE && destination.layout() == tt::tt_metal::Layout::TILE);
    uint64_t experts = 1;
    ttnn::Shape piece_shape = src_shape;
    for(size_t d = 0; d + 2 < rank; ++d) {
        GGML_ASSERT(src_shape[d] == dst_shape[d]);
        experts *= src_shape[d];
        piece_shape[d] = 1;
    }
    const uint32_t dst_rows = dst_shape[rank - 2], dst_cols = dst_shape[rank - 1];
    GGML_ASSERT(src_shape[rank - 2] % tt::constants::TILE_HEIGHT == 0 && src_shape[rank - 1] % tt::constants::TILE_WIDTH == 0 &&
                dst_rows % tt::constants::TILE_HEIGHT == 0 && dst_cols % tt::constants::TILE_WIDTH == 0);
    const uint32_t src_pages = (src_shape[rank - 2] / tt::constants::TILE_HEIGHT) * (src_shape[rank - 1] / tt::constants::TILE_WIDTH);
    const uint32_t dst_pages = (dst_rows / tt::constants::TILE_HEIGHT) * (dst_cols / tt::constants::TILE_WIDTH);
    const bool padded = src_pages != dst_pages;
    if(into_stack && !padded) {
        piece_shape[rank - 2] = dst_cols;
        piece_shape[rank - 1] = dst_rows;
    }
    // the transposed piece's rows and columns
    const uint32_t turned_rows = piece_shape[rank - 1], turned_cols = piece_shape[rank - 2];
    GGML_ASSERT(!padded || (into_stack ? turned_rows <= dst_rows && turned_cols <= dst_cols
                                       : dst_rows <= turned_rows && dst_cols <= turned_cols));
    const bool widen = metalium_block_float_dtype(src_dtype);
    for(uint64_t e = 0; e < experts; ++e) {
        std::optional<ttnn::Tensor> piece = ttnn::empty(piece_shape, src_dtype, tt::tt_metal::Layout::TILE,
                                                        source.device(), source.memory_config());
        ttggml::copy_tile_pages(source, static_cast<uint32_t>(e * src_pages), *piece, 0, src_pages);
        std::optional<ttnn::Tensor> wide = widen ? ttnn::typecast(*piece, tt::tt_metal::DataType::BFLOAT16) : std::move(*piece);
        piece.reset();
        std::optional<ttnn::Tensor> turned = ttnn::transpose(*wide, -2, -1);
        wide.reset();
        if(padded && into_stack) {
            ttsl::SmallVector<std::array<uint32_t, 2>> padding(rank, {0, 0});
            padding[rank - 2] = {0, dst_rows - turned_rows};
            padding[rank - 1] = {0, dst_cols - turned_cols};
            turned = ttnn::pad(*turned, padding, 0.0f);
        } else if(padded) {
            Vec begins(rank, 0), ends(rank, 1), step(rank, 1);
            ends[rank - 2] = dst_rows;
            ends[rank - 1] = dst_cols;
            turned = ttnn::slice(*turned, begins, ends, step);
        }
        std::optional<ttnn::Tensor> back = turned->dtype() == dst_dtype ? std::move(*turned) : ttnn::typecast(*turned, dst_dtype);
        turned.reset();
        ttggml::copy_tile_pages(*back, 0, destination, static_cast<uint32_t>(e * dst_pages), dst_pages);
    }
}

// The expert stack sparse_matmul reads for a canonical [.., E, N, K] upload: [.., E, K', N'] at the held extent and fold,
// a folded expert as [.., E, K' / s, N' s].
ttnn::Shape metalium_expert_stack_shape(ttnn::Shape shape, bool fold_on_device)
{
    const size_t rank = shape.rank();
    GGML_ASSERT(rank >= 2);
    const ggml_metalium_expert_stack_geometry g =
        ggml_metalium_expert_stack_geometry_for(shape[rank - 1], shape[rank - 2], fold_on_device);
    shape[rank - 2] = static_cast<uint32_t>(g.k / g.fold);
    shape[rank - 1] = static_cast<uint32_t>(g.n * g.fold);
    return shape;
}

// The transpose above into a new tensor of `shape` and `dtype`: the stack in its own dtype for MUL_MAT_ID, or the
// canonical shape out of it, BFLOAT16 for a host reader of a block-float stack.
ttnn::Tensor metalium_transpose_expert_stack(const ttnn::Tensor & source, const ttnn::Shape & shape,
                                                    tt::tt_metal::DataType dtype, bool into_stack)
{
    ttnn::Tensor destination = ttnn::empty(shape, dtype, tt::tt_metal::Layout::TILE, source.device(), source.memory_config());
    metalium_transpose_expert_stack_into(source, destination, into_stack);
    return destination;
}

// GGML_METALIUM_DECODE_MATMUL_DRAM_SHARDED: unset follows the dense decode set's verdicts, 1 runs the matmuls of a
// weight leaf wider than the grid over its DRAM-sharded store, 0 keeps the interleaved store. Any other value aborts.
static ggml_metalium_arch_switch metalium_dram_sharded_switch()
{
    static const ggml_metalium_arch_switch setting = [] {
        const ggml_metalium_arch_switch parsed = ggml_metalium_env_switch("GGML_METALIUM_DECODE_MATMUL_DRAM_SHARDED");
        if (parsed != ggml_metalium_arch_switch::arch_default) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: matmul weight store -> {}",
                         parsed == ggml_metalium_arch_switch::on ? "DRAM-sharded" : "interleaved");
        }
        return parsed;
    }();
    return setting;
}

// GGML_METALIUM_BANK_STREAM_MATMUL: unset follows the path verdict; 1 runs the bank-stream program for a matmul over the
// DRAM-sharded store that no ttnn program fits (and stores such a weight), 0 keeps that weight interleaved.
static const ggml_metalium_arch_switch g_bank_stream_switch =
    ggml_metalium_env_switch("GGML_METALIUM_BANK_STREAM_MATMUL");

// GGML_METALIUM_DECODE_MATMUL_PIPELINE: unset follows the path verdict, 1 runs a one-tile-row matmul over the
// DRAM-sharded store on ttnn's multi-core pipeline wherever it plans, 0 keeps the single-reader program.
static ggml_metalium_arch_switch metalium_decode_matmul_pipeline_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_DECODE_MATMUL_PIPELINE");
    return setting;
}

// GGML_METALIUM_DECODE_SHARD_TUNE (on by default, =0 turns it off): a one-tile-row matmul over the DRAM-sharded store takes the shape
// rule ggml_metalium_decode_shard_plan_for (activation grid, K block, readers a bank), and that rule also admits the
// weights the store otherwise leaves interleaved or to the bank-stream program.
static bool metalium_decode_shard_tune_on()
{
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_DECODE_SHARD_TUNE", true);
    return on;
}

// The cores of a width-sharded L1 activation of one tile row in ROW_MAJOR shards (K / its shard width), else 0.
static uint32_t metalium_decode_shard_arrived_cores(const ttnn::Tensor & input, uint32_t k_tiles)
{
    using namespace tt::tt_metal;
    if (!input.is_sharded() || input.memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
        input.memory_config().buffer_type() != BufferType::L1 || !input.shard_spec().has_value()) {
        return 0;
    }
    const ShardSpec & spec = *input.shard_spec();
    const uint32_t width = spec.shape[1] / tt::constants::TILE_WIDTH;
    if (spec.orientation != ShardOrientation::ROW_MAJOR || spec.shape[0] != tt::constants::TILE_HEIGHT || width == 0 ||
        k_tiles % width != 0 || spec.grid.num_cores() != k_tiles / width) {
        return 0;
    }
    return k_tiles / width;
}

// DRAM-sharded store counts: weight leaves stored, matmuls over a store on the 2D program, transient copies in the
// upload's order, matmuls on the bank-stream program. Device tests read them through get_proc_address.
std::array<std::atomic<size_t>, 4> g_dram_sharded_counts{};

// Raised each time a leaf's DRAM-sharded store is built or dropped; the leaf keeps the value it raised it to, and a
// trace key the value at which its last eager pass began.
static std::atomic<uint64_t> g_metalium_store_generation{0};

static void ggml_backend_metalium_dram_sharded_counts(size_t * counts)
{
    for (size_t i = 0; i < g_dram_sharded_counts.size(); i++) {
        counts[i] = g_dram_sharded_counts[i].load();
    }
}

// The store, [1, 1, K, N] in transposed tiles width-sharded over the DRAM banks, back to the [1, 1, N, K] upload's order.
// Each tile moves unchanged.
ttnn::Tensor metalium_dram_sharded_upload(const ttnn::Tensor & store)
{
    using namespace tt::tt_metal;
    const auto shape = store.padded_shape().to_array_4D();
    ttnn::Tensor upload = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, shape[3], shape[2]}), TensorLayout(store.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        store.device());
    ttggml::copy_tile_pages_transposed(store, upload);
    return upload;
}

// The store's buffer as an ND-sharded tensor of the same bytes: one [K, shard] shard on each bank that holds one, shard b
// on bank b. ttnn's 2D program reads such an in1 a page at a time through its TensorAccessor, as an interleaved one, so
// every plan of the interleaved program reads the store in place. Host objects only; it shares the store's memory.
static ttnn::Tensor metalium_dram_sharded_store_view(const ttnn::Tensor & store)
{
    using namespace tt::tt_metal;
    const ShardSpec & shard = store.shard_spec().value();
    const uint32_t shards = (store.padded_shape()[-1] + shard.shape[1] - 1) / shard.shape[1];
    const MemoryConfig paged(BufferType::DRAM, NdShardSpec{ttnn::Shape({shard.shape[0], shard.shape[1]}),
        CoreRangeSet(CoreRange({0, 0}, {shards - 1, 0})), ShardOrientation::ROW_MAJOR, ShardDistributionStrategy::CONTIGUOUS_1D});
    const TensorSpec spec(store.logical_shape(), TensorLayout(store.dtype(), store.tensor_spec().page_config(), paged));
    const distributed::MeshBuffer & buffer = store.device_storage().get_mesh_buffer();
    auto view = distributed::MeshBuffer::create(buffer.global_config(), buffer.device_local_config(), buffer.device(), buffer.address());
    return ttnn::Tensor(ttnn::DeviceStorage(store.device_storage(),
        mesh_tensor_from_buffer_with_topology(std::move(*view), spec, store.tensor_topology())));
}

// A weight leaf's [1, 1, N, K] upload into its DRAM-sharded store, `shard_tiles` columns a bank; the store replaces the
// upload as the leaf's device copy.
static void metalium_dram_sharded_build_store(ggml_tensor_extra_metalium * meta, uint32_t shard_tiles)
{
    using namespace tt::tt_metal;
    const ttnn::Tensor & upload = *meta->tensor;
    const uint32_t banks = upload.device()->dram_grid_size().x;
    const auto shape = upload.padded_shape().to_array_4D();
    const MemoryConfig sharded(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM,
        ShardSpec(CoreRangeSet(CoreRange({0, 0}, {banks - 1, 0})), {shape[3], shard_tiles * tt::constants::TILE_WIDTH},
                  ShardOrientation::ROW_MAJOR));
    auto stored = std::make_shared<ttnn::Tensor>(ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, shape[3], shape[2]}),
                   TensorLayout(upload.dtype(), PageConfig(Layout::TILE, Tile({tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}, true)), sharded)),
        upload.device()));
    ttggml::copy_tile_pages_transposed(upload, *stored);
    meta->dram_sharded = std::move(stored);
    meta->tensor.reset();
    meta->store_generation = ++g_metalium_store_generation;
    g_dram_sharded_counts[0]++;
}

// The L1 layout a DRAM-sharded matmul reads a K-tile activation in: rows x cols cores from core (0, 0), K / (rows x cols)
// tiles each.
static tt::tt_metal::MemoryConfig metalium_dram_sharded_in0_layout(uint32_t k_tiles, uint32_t rows, uint32_t cols)
{
    using namespace tt::tt_metal;
    return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
        ShardSpec(CoreRangeSet(CoreRange({0, 0}, {cols - 1, rows - 1})),
                  {tt::constants::TILE_HEIGHT, k_tiles / (rows * cols) * tt::constants::TILE_WIDTH}, ShardOrientation::ROW_MAJOR));
}

std::optional<tt::tt_metal::MemoryConfig> metalium_matmul_handoff_layout(ttnn::IDevice * device, uint32_t k_tiles,
                                                                         const ttnn::Tensor & a, const ttnn::Tensor & b)
{
    const auto grid = device->compute_with_storage_grid_size();
    const auto grids = ggml_metalium_dram_sharded_in0_grids(k_tiles, grid.x, grid.y);
    if (grids.empty()) {
        return std::nullopt;
    }
    const tt::tt_metal::MemoryConfig planned = metalium_dram_sharded_in0_layout(k_tiles, grids.front().rows, grids.front().cols);
    // binary_ng copies each L1 operand held in another layout than its L1-sharded output to DRAM first; a DRAM output
    // reads those shards in place and the matmul copies the one result into its layout
    const auto elsewhere = [&](const ttnn::Tensor & t) {
        return t.is_sharded() && t.memory_config().buffer_type() == tt::tt_metal::BufferType::L1 &&
            t.memory_config() != planned;
    };
    return elsewhere(a) || elsewhere(b) ? ttnn::DRAM_MEMORY_CONFIG : planned;
}

// GGML_METALIUM_PREFILL_SHARDED_BLOCKS: unset follows the path verdict, 1 takes the row-blocks plan over a DRAM-sharded
// store, 0 the even split. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_sharded_blocks_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_SHARDED_BLOCKS");
    return setting;
}

// GGML_METALIUM_PREFILL_SHARDED_GRID: unset follows the path verdict, 1 takes the wide-grid plan over a DRAM-sharded
// store, 0 one column a bank shard. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_sharded_grid_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_SHARDED_GRID");
    return setting;
}

// GGML_METALIUM_PREFILL_ACT_BF8: unset follows the path verdict, 1 reads every BFLOAT16 prefill activation of a weight
// matmul as BFLOAT8_B, 0 keeps BFLOAT16. Any other value aborts.
static ggml_metalium_arch_switch metalium_prefill_act_bf8_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_PREFILL_ACT_BF8");
    return setting;
}

// Whether ggml_metalium_prefill_act_bf8 casts `activation`.
static bool metalium_prefill_act_bf8_takes(const ttnn::Tensor & activation)
{
    using namespace tt::tt_metal;
    const char * reason = nullptr;
    return activation.storage_type() == ttnn::StorageType::DEVICE && activation.dtype() == DataType::BFLOAT16 &&
        activation.layout() == Layout::TILE && !activation.is_sharded() &&
        activation.memory_config().buffer_type() == BufferType::DRAM &&
        activation.padded_shape()[-2] >= 2 * tt::constants::TILE_HEIGHT &&
        ggml_metalium_prefill_act_bf8_admits(metalium_prefill_act_bf8_switch(), metalium_device_admission(activation.device()), &reason);
}

// A weight matmul's activation of two or more tile rows (DRAM interleaved, TILE, BFLOAT16) as BFLOAT8_B where the
// prefill_act_bf8 path runs, by one typecast; the matmul keeps a BFLOAT16 result. nullopt keeps the activation.
std::optional<ttnn::Tensor> ggml_metalium_prefill_act_bf8(const ttnn::Tensor & activation)
{
    if (!metalium_prefill_act_bf8_takes(activation)) {
        return std::nullopt;
    }
    metalium_device_admission(activation.device()).mark_taken(ggml_metalium_arch_path::prefill_act_bf8);
    return ttnn::typecast(activation, tt::tt_metal::DataType::BFLOAT8_B);
}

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
    std::optional<ttnn::Tensor> * in0_read)
{
    using namespace tt::tt_metal;
    // A tensor-parallel shadow's bound view of a split weight reads its leaf's store as it is (its ne are the chip's
    // shard, the store's shape), so it is the weight here; the decisions below key on its ne.
    if (metalium_dram_sharded_switch() == ggml_metalium_arch_switch::off ||
        ggml_metalium_matmul_weight_leaf(weight) == nullptr || weight->extra == nullptr || weight->ne[2] != 1 ||
        weight->ne[3] != 1 || weight->ne[0] % tt::constants::TILE_WIDTH != 0 ||
        weight->ne[1] % tt::constants::TILE_HEIGHT != 0) {
        return std::nullopt;
    }
    const auto a = input.padded_shape().to_array_4D();
    // an L1 handoff: one tile row width-sharded in L1, in its producer's layout
    const bool in_l1 = input.is_sharded();
    if (input.storage_type() != ttnn::StorageType::DEVICE || input.layout() != Layout::TILE ||
        a[0] != 1 || a[1] != 1 || a[3] != static_cast<uint32_t>(weight->ne[0]) ||
        input.tensor_spec().tile().get_height() != tt::constants::TILE_HEIGHT ||
        (in_l1 && (input.memory_config().memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
                   input.memory_config().buffer_type() != BufferType::L1 || a[2] != tt::constants::TILE_HEIGHT))) {
        return std::nullopt;
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(weight->extra);
    const std::shared_ptr<ttnn::Tensor> & held = meta->is_dram_sharded() ? meta->dram_sharded : meta->tensor;
    if (held == nullptr || meta->is_expert_stack() || meta->is_row_folded() ||
        (!meta->is_dram_sharded() && (ggml_metalium_trace_anchor_holds(meta) ||
                                      g_metalium_trace_capturing || held->is_sharded() ||
                                      held->memory_config().buffer_type() != BufferType::DRAM || held->layout() != Layout::TILE))) {
        return std::nullopt;
    }
    ttnn::IDevice * device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t m_tiles = a[2] / tt::constants::TILE_HEIGHT, k_tiles = a[3] / tt::constants::TILE_WIDTH;
    const uint32_t n_tiles = static_cast<uint32_t>(weight->ne[1]) / tt::constants::TILE_HEIGHT;
    const bool is_blackhole = device->arch() == tt::ARCH::BLACKHOLE;
    const char * refusal = nullptr;
    const uint32_t l1_bank_early = static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1));
    const bool tune_plans = metalium_decode_shard_tune_on() && m_tiles == 1 &&
        (held->dtype() == DataType::BFLOAT4_B || held->dtype() == DataType::BFLOAT8_B) &&
        ggml_metalium_decode_shard_plan_for(k_tiles, n_tiles, device->dram_grid_size().x, grid.x, grid.y, 0, tile_size(input.dtype()),
            tile_size(held->dtype()), tile_size(output_dtype.value_or(input.dtype())), true, l1_bank_early,
            metalium_l1_live_reserve(device)).has_value();
    if (!meta->is_dram_sharded() && (m_tiles != 1 || !ggml_metalium_dram_sharded_store_admits(metalium_dram_sharded_switch(),
            metalium_device_admission(device), tune_plans ? std::max<uint32_t>(n_tiles, grid.x * grid.y + 1) : n_tiles,
            grid.x * grid.y, &refusal))) {
        // Only a one-tile-high matmul converts, and only a weight the store admits.
        if (refusal != nullptr) {
            metalium_log_once(fmt::format("a [{} x {}] {} weight keeps the interleaved store: {}", weight->ne[1], weight->ne[0],
                                          ggml_type_name(weight->type), refusal));
        }
        return std::nullopt;
    }
    const DataType out_dtype = output_dtype.value_or(input.dtype());
    const ttnn::DeviceComputeKernelConfig compute_config =
        make_matmul_compute_kernel_config(device, held->dtype(), weight, swiglu_f32_producer, prec);
    const uint32_t l1_bank = static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1));
    const uint32_t l1_reserve = metalium_l1_live_reserve(device);
    const MemoryConfig out_config = output_memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    // Where no ttnn program over the store fits, the bank-stream program reads it.
    const auto stream_plan = [&]() -> std::optional<ggml_metalium_bank_stream_plan> {
        if (out_config.is_sharded()) {
            return std::nullopt;
        }
        // GGML_METALIUM_BANK_STREAM_READERS: the readers a bank. Unset: 2 on Blackhole (more readers contend for the bank: a
        // one-row Qwen3-30B-A3B Q projection ran 29.4 µs on 2 against 34.8 µs on 4), every free core east of each bank's reader
        // elsewhere; 0 takes every free core; N takes at most N.
        // A store of at least GGML_METALIUM_BANK_STREAM_WIDE_MIB (default 512) MiB takes 3 readers a bank on Blackhole: with 2,
        // Qwen3.8's 1.35 GB LM head ran either ~3.0 or ~4.68 ms from one process to the next (same placement, 1350 MHz), with
        // 3 a steady 2.93 ms, with every free core 2.88, with 1 5.66.
        static const int64_t readers_set = ggml_metalium_env_int("GGML_METALIUM_BANK_STREAM_READERS", -1, 0, 64);
        static const int64_t wide_mib = ggml_metalium_env_int("GGML_METALIUM_BANK_STREAM_WIDE_MIB", 512, 0, INT64_MAX);
        const uint32_t readers_max = ttggml::bank_stream_readers_per_bank(device);
        const uint64_t store_bytes = static_cast<uint64_t>(held->buffer()->size());
        const int64_t readers_cap = readers_set >= 0 ? readers_set
            : device->arch() == tt::ARCH::BLACKHOLE
                ? ggml_metalium_bank_stream_blackhole_readers(store_bytes, static_cast<uint64_t>(wide_mib) << 20) : 0;
        uint32_t readers = readers_cap > 0 ? std::min<uint32_t>((uint32_t) readers_cap, readers_max) : readers_max;
        // GGML_METALIUM_BANK_STREAM_WIDE_MATH_BOUND (default 1): on Blackhole a narrower store whose default readers would be
        // math-bound at its fidelity takes the wide reader count too where that reaches DRAM (Inkling 2 Mini's 492 MB LM head:
        // interleaved 2.69 ms, the bank-stream program with 3 readers 1.11 ms); 0 keeps the size rule alone.
        static const bool widen_math_bound = ggml_metalium_env_int("GGML_METALIUM_BANK_STREAM_WIDE_MATH_BOUND", 1, 0, 1) != 0;
        if (widen_math_bound && readers_set < 0 && device->arch() == tt::ARCH::BLACKHOLE &&
            readers < GGML_METALIUM_BANK_STREAM_BLACKHOLE_WIDE_READERS) {
            const uint32_t phases = std::max<uint32_t>(static_cast<uint32_t>(compute_config.math_fidelity), 1);
            const uint32_t banks = static_cast<uint32_t>(device->dram_grid_size().x);
            const uint32_t wide = std::min<uint32_t>(GGML_METALIUM_BANK_STREAM_BLACKHOLE_WIDE_READERS, readers_max);
            const auto reaches = [&](uint32_t r) {
                return ggml_metalium_dram_sharded_reaches_dram(r, tile_size(held->dtype()), banks, phases,
                                                               GGML_METALIUM_BLACKHOLE_DRAM_BYTES_PER_KILOCYCLE);
            };
            if (!reaches(readers) && reaches(wide)) {
                readers = wide;
            }
        }
        const auto stream = ggml_metalium_bank_stream_plan_for(m_tiles, k_tiles, readers,
            tile_size(input.dtype()), tile_size(held->dtype()), tile_size(out_dtype), compute_config.fp32_dest_acc_en,
            tt::tt_metal::hal::get_noc_max_burst_size_bytes(), l1_bank, l1_reserve);
        const char * interleaved_reason = nullptr;
        return stream.has_value() &&
                ggml_metalium_bank_stream_admitted(g_bank_stream_switch, metalium_device_admission(device), &interleaved_reason)
            ? stream : std::nullopt;
    };
    const auto stream_matmul = [&](const ggml_metalium_bank_stream_plan & p) {
        g_dram_sharded_counts[3]++;
        metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::bank_stream_matmul);
        // The program reads its activation from DRAM interleaved: an arriving L1 handoff takes one DRAM copy.
        const ttnn::Tensor in = !input.is_sharded() ? input
            : input_node != nullptr ? *realize_ggml_view(input_node) : ttnn::to_memory_config(input, ttnn::DRAM_MEMORY_CONFIG);
        if (in0_read != nullptr) {
            *in0_read = in;
        }
        const ttnn::Tensor out = ttggml::bank_stream_matmul(in, *meta->dram_sharded, {
            .n_tiles = n_tiles, .readers_per_bank = p.readers_per_bank, .k_block = p.k_block, .chunk = p.chunk, .rows = p.rows,
            .output_dtype = out_dtype, .output_memory_config = out_config, .math_fidelity = compute_config.math_fidelity,
            .fp32_dest_acc_en = compute_config.fp32_dest_acc_en, .math_approx_mode = compute_config.math_approx_mode});
        // The program has no activation stage: a fused activation runs as its own program.
        return fused_activation.has_value()
            ? ttnn::unary_chain(out, {ttnn::operations::unary::EltwiseUnaryWithParam(fused_activation->op_type, fused_activation->params)},
                                out_config)
            : out;
    };
    if (m_tiles != 1) {
        // One rule list decides the read (in place over the bank shards, or the page view); the cost model, where it runs,
        // replaces that plan only where it beats it and may take the transient copy, which the caller runs on a nullopt
        // here. Without a plan: the bank-stream program, else the copy.
        const ttnn::Tensor & store = *meta->dram_sharded;
        const uint32_t shard_tiles = store.shard_spec()->shape[1] / tt::constants::TILE_WIDTH;
        const ggml_metalium_admission & admission = metalium_device_admission(device);
        const char * refusal_unused = nullptr;
        const int forced = g_matmul_force_family.load();
        ggml_metalium_store_rules rules;
        rules.row_blocks = ggml_metalium_prefill_sharded_blocks_admits(metalium_prefill_sharded_blocks_switch(), admission, &refusal_unused);
        rules.wide_grid = ggml_metalium_prefill_sharded_grid_admits(metalium_prefill_sharded_grid_switch(), admission, &refusal_unused);
        const char * k_block_refusal = nullptr;
        rules.k_block_floor = ggml_metalium_store_k_block_floor(
            ggml_metalium_prefill_store_k_block_admits(metalium_prefill_store_k_block_switch(), admission, &refusal_unused),
            is_blackhole, &k_block_refusal);
        if (k_block_refusal != nullptr) {
            metalium_log_once(k_block_refusal);
        }
        // the page view under its switch or verdict (and the sweep's arms), or forced
        rules.view = !out_config.is_sharded() && (forced == 5 || forced == 6 ||
            (forced <= 1 && ggml_metalium_prefill_store_view_admits(metalium_prefill_store_view_switch(), admission, &refusal_unused)));
        // the activation a 2D program reads: BFLOAT8_B where the prefill_act_bf8 path runs
        const bool act_bf8 = metalium_prefill_act_bf8_takes(input);
        std::optional<ttnn::Tensor> act_cast;
        const auto act = [&]() -> const ttnn::Tensor & {
            if (act_bf8 && !act_cast.has_value()) {
                act_cast = ggml_metalium_prefill_act_bf8(input);
            }
            return act_cast.has_value() ? *act_cast : input;
        };
        const auto run = [&](const ggml_metalium_matmul_candidate & c) {
            g_dram_sharded_counts[1]++;
            metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::decode_matmul_dram_sharded);
            const bool view = c.read == ggml_metalium_matmul_read::sharded_view;
            if (view) {
                metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::prefill_store_view);
            } else if (c.per_core_N != shard_tiles) {
                metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::prefill_sharded_wide_grid);
            }
            return ttnn::operations::matmul::matmul(
                act(), view ? metalium_dram_sharded_store_view(store) : store, false, false, out_config,
                std::optional<const DataType>(out_dtype),
                ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig{
                    .compute_with_storage_grid_size = CoreCoord(c.columns, c.rows), .in0_block_w = c.in0_block_w,
                    .out_subblock_h = c.out_subblock_h, .out_subblock_w = c.out_subblock_w, .out_block_h = c.out_block_h,
                    .out_block_w = c.out_block_w, .per_core_M = c.per_core_M, .per_core_N = c.per_core_N, .transpose_mcast = false,
                    .fused_activation = fused_activation, .fuse_batch = true},
                std::nullopt, compute_config);
        };
        ggml_metalium_matmul_problem problem;
        problem.m_tiles = m_tiles;
        problem.k_tiles = k_tiles;
        problem.n_tiles = n_tiles;
        problem.grid_x = static_cast<uint32_t>(grid.x);
        problem.grid_y = static_cast<uint32_t>(grid.y);
        problem.shard_tiles = shard_tiles;
        problem.act_tile_bytes = static_cast<uint32_t>(tile_size(act_bf8 ? DataType::BFLOAT8_B : input.dtype()));
        problem.weight_tile_bytes = static_cast<uint32_t>(tile_size(store.dtype()));
        problem.out_tile_bytes = static_cast<uint32_t>(tile_size(out_dtype));
        problem.fp32_output = out_dtype == DataType::FLOAT32;
        problem.fp32_dest_acc = compute_config.fp32_dest_acc_en;
        problem.packer_l1_acc = compute_config.packer_l1_acc;
        problem.fidelity_phases = metalium_fidelity_phases(compute_config.math_fidelity);
        problem.l1_budget = ggml_metalium_l1_budget_above_tenants(l1_bank, l1_reserve);
        const uint32_t banks = static_cast<uint32_t>(device->dram_grid_size().x);
        const auto fixed = ggml_metalium_store_fixed_plan(problem, banks, l1_bank, l1_reserve, rules);
        const ggml_metalium_matmul_cost_model & model = metalium_matmul_cost_model(device);
        // The sweep's reader A/B: the in-place fixed plan, read through the page view.
        if (rules.view && forced == 6) {
            ggml_metalium_store_rules in_place = rules;
            in_place.view = false;
            if (auto c = ggml_metalium_store_fixed_plan(problem, banks, l1_bank, l1_reserve, in_place)) {
                c->read = ggml_metalium_matmul_read::sharded_view;
                metalium_matmul_plan_record(metalium_matmul_plan_line("sharded", "fixed", problem, *c, model, 0, 0));
                return run(*c);
            }
        }
        // The cost model's plan: in place, over the page view, or (not under exact) the transient copy. Its rivals: the
        // fixed plan above and, over the copy, the interleaved site's fixed plan.
        bool exact = false;
        if (!out_config.is_sharded() && metalium_matmul_model_takes(device, &exact) && (!exact || fixed.has_value())) {
            problem.required_k_block = exact ? fixed->in0_block_w : 0u;
            const auto & candidates = metalium_matmul_candidates(problem, model, !exact, rules.view);
            size_t rank = 0, count = candidates.size();
            std::optional<ggml_metalium_matmul_candidate> pick;
            if (metalium_matmul_chooses()) {
                const bool copy_fits = !exact && metalium_matmul_copy_fits(device, problem);
                if (!exact && !copy_fits) {
                    metalium_log_once(fmt::format("a [{} x {}] {} weight's transient copy does not fit beside the output in the largest "
                                                  "free DRAM block at {} tile rows: the planner reads the store in place",
                                                  weight->ne[1], weight->ne[0], ggml_type_name(weight->type), m_tiles));
                }
                const auto copy_fixed = ggml_metalium_arch_switch_on(metalium_prefill_matmul_switch(),
                                                                     ggml_metalium_arch_path::prefill_matmul_2d, admission)
                    ? ggml_metalium_prefill_matmul_plan_for(m_tiles, k_tiles, n_tiles, grid.x, grid.y, problem.act_tile_bytes,
                          problem.weight_tile_bytes, problem.out_tile_bytes, problem.fp32_output, problem.fp32_dest_acc, l1_bank,
                          l1_reserve)
                    : std::nullopt;
                pick = ggml_metalium_matmul_plan_choose(problem, model, candidates, fixed,
                    copy_fixed.has_value() ? std::optional(ggml_metalium_matmul_candidate_of(*copy_fixed)) : std::nullopt, copy_fits);
            } else {
                pick = metalium_matmul_pick(candidates, true, &rank, &count);
            }
            if (pick.has_value()) {
                const std::string line = metalium_matmul_plan_line("sharded", "model", problem, *pick, model, rank, count);
                metalium_log_once(fmt::format("matmul plan: {}", line));
                metalium_matmul_plan_record(line);
                if (pick->read == ggml_metalium_matmul_read::sharded_copy) {
                    if (metalium_matmul_chooses()) {
                        ggml_metalium_matmul_candidate plan = *pick;
                        plan.read = ggml_metalium_matmul_read::interleaved;
                        g_matmul_copy_plan = metalium_matmul_copy_plan{metalium_matmul_copy_key(problem), plan};
                    }
                    return std::nullopt;
                }
                return run(*pick);
            }
        }
        if (!fixed.has_value()) {
            const auto stream = stream_plan();
            metalium_log_once(stream.has_value()
                ? fmt::format("a [{} x {}] {} weight's DRAM-sharded store read at {} tile rows by the bank-stream program, {} rows a "
                              "pass", weight->ne[1], weight->ne[0], ggml_type_name(weight->type), m_tiles, stream->rows)
                : fmt::format("a [{} x {}] {} weight's DRAM-sharded store: no 2D program with a K block of 2 to 8 tiles (K {} tiles) "
                              "fits {} B of L1 at {} tile rows; the matmul reads a transient copy", weight->ne[1], weight->ne[0],
                              ggml_type_name(weight->type), k_tiles, problem.l1_budget, m_tiles));
            return stream.has_value() ? std::optional<ttnn::Tensor>(stream_matmul(*stream)) : std::nullopt;
        }
        if (rules.k_block_floor > 2 && fixed->read != ggml_metalium_matmul_read::sharded_view) {
            ggml_metalium_store_rules unfloored = rules;
            unfloored.k_block_floor = 2;
            const auto before = ggml_metalium_store_fixed_plan(problem, banks, l1_bank, l1_reserve, unfloored);
            if (before.has_value() && before->in0_block_w != fixed->in0_block_w) {
                metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::prefill_store_k_block);
                metalium_log_once(fmt::format("a [{} x {}] {} weight's DRAM-sharded store at {} tile rows keeps a K block of {} (was {}): "
                                              "{} rows a core in {}-row blocks (was {} in {})", weight->ne[1], weight->ne[0],
                                              ggml_type_name(weight->type), m_tiles, fixed->in0_block_w, before->in0_block_w,
                                              fixed->per_core_M, fixed->out_block_h, before->per_core_M, before->out_block_h));
            }
        }
        const std::string line = metalium_matmul_plan_line("sharded", "fixed", problem, *fixed, model, 0, 0);
        metalium_log_once(fmt::format("a [{} x {}] {} weight's DRAM-sharded store read at {} tile rows{}: {} x {} cores, K block {}, "
                                      "output block {} rows x {} columns, {} activation", weight->ne[1], weight->ne[0],
                                      ggml_type_name(weight->type), m_tiles,
                                      fixed->read == ggml_metalium_matmul_read::sharded_view ? " through its page view" : "",
                                      fixed->columns, fixed->rows, fixed->in0_block_w, fixed->out_block_h, fixed->out_block_w,
                                      act_bf8 ? "BFLOAT8_B" : "unconverted"));
        metalium_matmul_plan_record(line);
        return run(*fixed);
    }
    // tt-metal reads a bank with up to 3 workers on Blackhole, 1 elsewhere
    const uint32_t banks = device->dram_grid_size().x;
    // the reader's layout for an L1 handoff of the result (whole shards only), else 0
    const uint32_t layout_shard = handoff.has_value()
        ? ggml_metalium_handoff_shard_tiles(*handoff, n_tiles, grid.x, grid.y, metalium_norm_sharded_setting().max_cores) : 0;
    const uint32_t out_shard = layout_shard != 0 && n_tiles % layout_shard == 0 ? layout_shard : 0;
    // the columns a bank: the built store's, else the rule's
    const uint32_t store_shard = meta->is_dram_sharded()
        ? static_cast<uint32_t>(meta->dram_sharded->shard_spec()->shape[1] / tt::constants::TILE_WIDTH)
        : (n_tiles + banks - 1) / banks;
    auto plan = ggml_metalium_dram_sharded_matmul_plan(
        k_tiles, n_tiles, banks, is_blackhole ? 3u : 1u, grid.x, grid.y, tile_size(input.dtype()), tile_size(held->dtype()),
        tile_size(out_dtype), compute_config.fp32_dest_acc_en, l1_bank, l1_reserve, out_shard, store_shard);
    // GGML_METALIUM_DECODE_SHARD_TUNE: the shape rule replaces the plan over a store of ceil(N / banks) columns a bank
    bool tuned = false, tuned_in_place = false;
    if (metalium_decode_shard_tune_on() && store_shard == (n_tiles + banks - 1) / banks &&
        (held->dtype() == DataType::BFLOAT4_B || held->dtype() == DataType::BFLOAT8_B)) {
        const uint32_t arrived_cores = metalium_decode_shard_arrived_cores(input, k_tiles);
        const auto tune = ggml_metalium_decode_shard_plan_for(k_tiles, n_tiles, banks, grid.x, grid.y, arrived_cores,
            tile_size(input.dtype()), tile_size(held->dtype()), tile_size(out_dtype), compute_config.fp32_dest_acc_en, l1_bank,
            l1_reserve, out_shard);
        if (tune.has_value()) {
            tuned = true;
            tuned_in_place = tune->in_place;
            plan = tune->plan;
            const uint32_t cores = tune->in_place ? arrived_cores : tune->plan.in0_rows * tune->plan.in0_cols;
            metalium_log_once(fmt::format("decode-shard tune: a [{} x {}] {} weight ({} store): activation {} {} cores, K block {} "
                                          "({} blocks), {} readers a bank, {} result tiles a core{}", weight->ne[1], weight->ne[0],
                                          ggml_type_name(weight->type),
                                          held->dtype() == DataType::BFLOAT4_B ? "BFLOAT4_B" : held->dtype() == DataType::BFLOAT8_B ? "BFLOAT8_B" : "other",
                                          tune->in_place ? "read in place on its" : "copied to",
                                          cores, tune->plan.in0_block_w, k_tiles / tune->plan.in0_block_w, tune->plan.readers_per_bank,
                                          tune->plan.per_core_N, out_shard != 0 ? " (L1 handoff)" : ""));
        } else {
            metalium_log_once(fmt::format("decode-shard tune: a [{} x {}] {} weight keeps the default plan (no tuned plan fits)",
                                          weight->ne[1], weight->ne[0], ggml_type_name(weight->type)));
        }
    }
    // A plan streaming too few K blocks to pay leaves a weight short in K: where the short-K path admits it, the
    // bank-stream program reads its store at one row instead.
    static const ggml_metalium_arch_switch short_k_switch = ggml_metalium_env_switch("GGML_METALIUM_DECODE_SHORT_K_BANK_STREAM");
    const char * short_k_refusal = nullptr;
    const bool short_k = !tuned && plan.has_value() && !ggml_metalium_dram_sharded_pays(*plan, k_tiles, tile_size(held->dtype())) &&
        ggml_metalium_short_k_bank_stream_admits(short_k_switch, metalium_device_admission(device), &short_k_refusal);
    // No DRAM-sharded program holds its result in L1: the bank-stream program reads the same store at every height.
    const auto stream = plan.has_value() && !short_k ? std::nullopt : stream_plan();
    const uint32_t shard_tiles = store_shard;
    const uint32_t readers = stream.has_value() ? stream->readers_per_bank : plan.has_value() ? plan->readers_per_bank : 0;
    // MathFidelity numbers HiFi2..HiFi4 by their phases; LoFi (one phase) is 0
    const uint32_t phases = std::max<uint32_t>(static_cast<uint32_t>(compute_config.math_fidelity), 1);
    const bool reaches_dram = readers != 0 && ggml_metalium_dram_sharded_reaches_dram(readers, tile_size(held->dtype()), banks, phases,
        is_blackhole ? GGML_METALIUM_BLACKHOLE_DRAM_BYTES_PER_KILOCYCLE : GGML_METALIUM_WORMHOLE_DRAM_BYTES_PER_KILOCYCLE);
    // Whether a taller matmul at this config reads the store (the bank-stream program, else the 2D program), and why not.
    const auto reads_2d = [&] {
        return stream.has_value() || ggml_metalium_dram_sharded_prefill_plan_for(2, k_tiles, n_tiles, shard_tiles, grid.x, grid.y,
            tile_size(input.dtype()), tile_size(held->dtype()), tile_size(out_dtype), out_dtype == DataType::FLOAT32,
            compute_config.fp32_dest_acc_en, l1_bank, l1_reserve).has_value();
    };
    const auto refusal_2d = [&] {
        const uint32_t columns = (n_tiles + shard_tiles - 1) / shard_tiles;
        return columns > grid.x
            ? fmt::format("ttnn's 2D program needs a sender column for each of its {} bank shards, the grid has {} columns", columns, grid.x)
            : fmt::format("no 2D program with a K block of 2 to 8 tiles fits {} B of L1 at 2 tile rows",
                          ggml_metalium_l1_budget_above_tenants(l1_bank, l1_reserve));
    };
    if (readers == 0) {
        return std::nullopt;
    }
    if (!meta->is_dram_sharded()) {
        if (!reaches_dram) {
            metalium_log_once(fmt::format("a [{} x {}] {} weight keeps the interleaved store: {} readers a bank at {} phases a tile "
                                          "would be math-bound", weight->ne[1], weight->ne[0], ggml_type_name(weight->type),
                                          readers, phases));
            return std::nullopt;
        }
        if (!tuned && plan.has_value() && !stream.has_value() && !ggml_metalium_dram_sharded_pays(*plan, k_tiles, tile_size(held->dtype()))) {
            metalium_log_once(fmt::format("a [{} x {}] {} weight keeps the interleaved store: {} K blocks of {} tiles, fewer than the {} "
                                          "the store pays from at its tile", weight->ne[1], weight->ne[0], ggml_type_name(weight->type),
                                          k_tiles / plan->in0_block_w, plan->in0_block_w,
                                          ggml_metalium_dram_sharded_min_k_blocks(tile_size(held->dtype()))));
            return std::nullopt;
        }
        if (!reads_2d()) {
            metalium_log_once(fmt::format("a [{} x {}] {} weight keeps the interleaved store: {}", weight->ne[1], weight->ne[0],
                                          ggml_type_name(weight->type), refusal_2d()));
            return std::nullopt;
        }
        if (stream.has_value()) {
            // The bank-stream store is allocated beside the upload: keep the interleaved store where a bank has no free
            // block for its shard.
            const uint64_t shard_bytes = (uint64_t) k_tiles * shard_tiles * tile_size(held->dtype());
            const size_t largest_free = device->allocator()->get_statistics(BufferType::DRAM).largest_free_block_bytes;
            if (shard_bytes > largest_free) {
                metalium_log_once(fmt::format("a [{} x {}] {} weight keeps the interleaved store: its {} B bank shard does not fit the "
                                              "{} B largest free DRAM block", weight->ne[1], weight->ne[0], ggml_type_name(weight->type),
                                              shard_bytes, largest_free));
                return std::nullopt;
            }
        }
        metalium_log_once(!stream.has_value()
            ? fmt::format("a [{} x {}] {} weight stored DRAM-sharded: {} tiles a bank, {} readers a bank, activation grid {} x {}, {} K blocks of {} tiles",
                          weight->ne[1], weight->ne[0], ggml_type_name(weight->type), shard_tiles, readers, plan->in0_rows,
                          plan->in0_cols, k_tiles / plan->in0_block_w, plan->in0_block_w)
            : fmt::format("a [{} x {}] {} weight stored DRAM-sharded: {} tiles a bank, read by the bank-stream program, {} readers "
                          "a bank, K block {}", weight->ne[1], weight->ne[0], ggml_type_name(weight->type), shard_tiles, readers,
                          stream->k_block));
        metalium_dram_sharded_build_store(meta, shard_tiles);
    }
    metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::decode_matmul_dram_sharded);
    if (stream.has_value()) {
        if (short_k) {
            metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::decode_short_k_bank_stream);
        }
        return stream_matmul(*stream);
    }
    const ttnn::Tensor & store = *meta->dram_sharded;
    // An arriving L1 handoff in the plan's own layout is read in place; in another it is copied into that layout once.
    const MemoryConfig in0_config = tuned_in_place ? input.memory_config()
        : metalium_dram_sharded_in0_layout(k_tiles, plan->in0_rows, plan->in0_cols);
    const std::shared_ptr<ttnn::Tensor> arrived = realize_ggml_handoff_as(input_node, in0_config);
    const ttnn::Tensor in0 = arrived != nullptr ? *arrived
        : input.is_sharded() && input.memory_config() == in0_config ? input : ttnn::to_memory_config(input, in0_config);
    if (in0_read != nullptr) {
        *in0_read = in0;
    }
    // ttnn's multi-core pipeline reads the same store with 3 workers a bank, where the device admits it, the call has no
    // fused activation and the pinned tt-metal reads the store's transposed tiles; else the single-reader program.
    const auto pipeline = [&]() -> std::optional<ggml_metalium_dram_sharded_pipeline_plan> {
        const char * reason = nullptr;
        if (tuned || fused_activation.has_value() ||
            !ggml_metalium_decode_matmul_pipeline_admits(metalium_decode_matmul_pipeline_switch(), metalium_device_admission(device),
                                                         &reason)) {
            return std::nullopt;
        }
#ifdef GGML_METALIUM_HAVE_DRAM_SHARDED_PIPELINE_TRANSPOSED_B
        return ggml_metalium_dram_sharded_pipeline_plan_for(k_tiles, n_tiles, banks, 3, is_blackhole, grid.x * grid.y,
            k_tiles / (plan->in0_rows * plan->in0_cols), plan->per_core_N, tile_size(input.dtype()), tile_size(store.dtype()),
            tile_size(out_dtype), compute_config.fp32_dest_acc_en, l1_bank, l1_reserve);
#else
        metalium_log_once("the multi-core DRAM-sharded pipeline is admitted, but the pinned tt-metal's takes no transposed weight "
                          "tiles: the DRAM-sharded store keeps the single-reader program");
        metalium_device_admission(device).mark_build_refused(ggml_metalium_arch_path::decode_matmul_pipeline,
                                                             "dram_sharded refused: transposed tiles");
        return std::nullopt;
#endif
    }();
    if (pipeline.has_value()) {
        metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::decode_matmul_pipeline);
        metalium_log_once(fmt::format("a [{} x {}] {} weight's one-row matmul runs ttnn's multi-core DRAM-sharded pipeline: {} "
                                      "workers a bank, K block {}", weight->ne[1], weight->ne[0], ggml_type_name(weight->type),
                                      pipeline->workers_per_bank, pipeline->k_block));
    }
    ttnn::Tensor out = ttnn::operations::matmul::matmul(
        in0, store, false, false, MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1), output_dtype,
        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig{
            .in0_block_w = pipeline.has_value() ? pipeline->k_block : plan->in0_block_w, .per_core_M = 1,
            .per_core_N = plan->per_core_N, .fused_activation = fused_activation,
            .num_workers_per_dram_bank = pipeline.has_value() ? pipeline->workers_per_bank : plan->readers_per_bank,
            .use_multicore_pipeline = pipeline.has_value()},
        std::nullopt, compute_config);
    return out_shard != 0 ? out : ttnn::to_memory_config(out, out_config);
}

// GGML_METALIUM_DECODE_MATMUL_SPLIT_K: unset follows the path verdict, 1 runs the one-tile-high matmuls of a weight leaf
// the split-K plan takes over its split-K store, 0 keeps the interleaved store. Any other value aborts.
static ggml_metalium_arch_switch metalium_split_k_switch()
{
    static const ggml_metalium_arch_switch setting = [] {
        const ggml_metalium_arch_switch parsed = ggml_metalium_env_switch("GGML_METALIUM_DECODE_MATMUL_SPLIT_K");
        if (parsed != ggml_metalium_arch_switch::arch_default) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium runtime compute policy: narrow decode matmul -> {}",
                         parsed == ggml_metalium_arch_switch::on ? "split-K" : "interleaved");
        }
        return parsed;
    }();
    return setting;
}

// The split-K store [1, S, N, K / S] back to the [1, 1, N, K] upload's order.
ttnn::Tensor metalium_split_k_upload(const ttnn::Tensor & store)
{
    using namespace tt::tt_metal;
    const auto padded = store.padded_shape().to_array_4D();
    const ttnn::Shape logical = store.logical_shape();
    ttnn::Tensor upload = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, logical[logical.rank() - 2], padded[1] * padded[3]}),
                   TensorLayout(store.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        store.device());
    ttggml::copy_tile_blocks_transposed(store, upload, padded[1], padded[2] / tt::constants::TILE_HEIGHT,
                                        padded[3] / tt::constants::TILE_WIDTH);
    return upload;
}

// A weight leaf's [1, 1, N, K] upload into its split-K store of `groups` K-groups; the store replaces the upload as the
// leaf's device copy.
static void metalium_split_k_build_store(ggml_tensor_extra_metalium * meta, uint32_t groups)
{
    using namespace tt::tt_metal;
    const ttnn::Tensor & upload = *meta->tensor;
    const auto padded = upload.padded_shape().to_array_4D();
    const ttnn::Shape logical = upload.logical_shape();
    auto stored = std::make_shared<ttnn::Tensor>(ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, groups, logical[logical.rank() - 2], padded[3] / groups}),
                   TensorLayout(upload.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        upload.device()));
    ttggml::copy_tile_blocks_transposed(upload, *stored, padded[2] / tt::constants::TILE_HEIGHT, groups,
                                        padded[3] / tt::constants::TILE_WIDTH / groups);
    meta->split_k = std::move(stored);
    meta->tensor.reset();
    meta->store_generation = ++g_metalium_store_generation;
}

std::optional<ttnn::Tensor> metalium_split_k_matmul(
    const ggml_tensor * weight,
    const ttnn::Tensor & input,
    std::optional<tt::tt_metal::DataType> output_dtype,
    bool swiglu_f32_producer,
    ggml_prec prec,
    const std::optional<tt::tt_metal::MemoryConfig> & output_memory_config)
{
    using namespace tt::tt_metal;
    if (metalium_split_k_switch() == ggml_metalium_arch_switch::off || weight == nullptr || weight->op != GGML_OP_NONE ||
        weight->view_src != nullptr || weight->extra == nullptr || weight->ne[2] != 1 || weight->ne[3] != 1 ||
        weight->ne[0] % tt::constants::TILE_WIDTH != 0) {
        return std::nullopt;
    }
    const auto a = input.padded_shape().to_array_4D();
    if (input.storage_type() != ttnn::StorageType::DEVICE || input.layout() != Layout::TILE || input.is_sharded() ||
        a[0] != 1 || a[1] != 1 || a[2] != tt::constants::TILE_HEIGHT || a[3] != static_cast<uint32_t>(weight->ne[0]) ||
        input.tensor_spec().tile().get_height() != tt::constants::TILE_HEIGHT) {
        return std::nullopt;
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(weight->extra);
    const std::shared_ptr<ttnn::Tensor> & held = meta->is_split_k() ? meta->split_k : meta->tensor;
    if (held == nullptr || meta->is_expert_stack() || meta->is_row_folded() || meta->is_dram_sharded() ||
        (!meta->is_split_k() && (ggml_metalium_trace_anchor_holds(meta) ||
                                 g_metalium_trace_capturing || held->is_sharded() ||
                                 held->memory_config().buffer_type() != BufferType::DRAM || held->layout() != Layout::TILE))) {
        return std::nullopt;
    }
    ttnn::IDevice * device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t k_tiles = a[3] / tt::constants::TILE_WIDTH;
    const uint32_t n_tiles = static_cast<uint32_t>((weight->ne[1] + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT);
    const ttnn::DeviceComputeKernelConfig compute_config =
        make_matmul_compute_kernel_config(device, held->dtype(), weight, swiglu_f32_producer, prec);
    const uint32_t l1_bank = static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1));
    // GGML_METALIUM_DECODE_MATMUL_SPLIT_K_MAX_N: the widest weight (tile columns) the split-K store takes (default 3)
    static const uint32_t max_n_tiles = [] {
        const char * v = std::getenv("GGML_METALIUM_DECODE_MATMUL_SPLIT_K_MAX_N");
        return v != nullptr && std::atoi(v) > 0 ? static_cast<uint32_t>(std::atoi(v)) : GGML_METALIUM_SPLIT_K_MAX_N_TILES;
    }();
    const auto plan = ggml_metalium_split_k_matmul_plan(
        1, k_tiles, n_tiles, grid.x * grid.y, tile_size(input.dtype()), tile_size(held->dtype()),
        compute_config.fp32_dest_acc_en, ggml_metalium_l1_budget_above_tenants(l1_bank, metalium_l1_live_reserve(device)),
        max_n_tiles);
    if (!plan.has_value() || (meta->is_split_k() && held->padded_shape()[1] != plan->groups)) {
        return std::nullopt;
    }
    const char * refusal = nullptr;
    if (!meta->is_split_k()) {
        if (!ggml_metalium_split_k_store_admits(metalium_split_k_switch(), metalium_device_admission(device), &refusal)) {
            return std::nullopt;
        }
        metalium_log_once(fmt::format("a [{} x {}] {} weight stored split-K: {} groups of {} K tiles, K block {}",
                                      weight->ne[1], weight->ne[0], ggml_type_name(weight->type), plan->groups,
                                      k_tiles / plan->groups, plan->in0_block_w));
        metalium_split_k_build_store(meta, plan->groups);
    }
    metalium_device_admission(device).mark_taken(ggml_metalium_arch_path::decode_matmul_split_k);
    // One tile row: the [1, 1, 32, K] activation's pages are the [1, S, 32, K / S] groups' pages in order.
    const uint32_t group_width = k_tiles / plan->groups * tt::constants::TILE_WIDTH;
    const ttnn::Shape rows = input.logical_shape();
    const ttnn::Tensor grouped = ttnn::experimental::view(input,
        ttnn::Shape({1, plan->groups, rows[rows.rank() - 2], group_width}),
        ttnn::Shape({1, plan->groups, tt::constants::TILE_HEIGHT, group_width}));
    const ttnn::Tensor partials = ttnn::operations::matmul::matmul(
        grouped, *meta->split_k, false, true, ttnn::DRAM_MEMORY_CONFIG, DataType::FLOAT32,
        ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig{
            .compute_with_storage_grid_size = grid, .in0_block_w = plan->in0_block_w, .out_subblock_h = 1,
            .out_subblock_w = plan->out_subblock_w, .per_core_M = 1, .per_core_N = n_tiles},
        std::nullopt, compute_config);
    // A tile sum over the groups: the padded rows of one partial never meet another partial's rows.
    const std::array<int32_t, 1> group_dim{1};
    const MemoryConfig out_config = output_memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    const ttnn::Tensor sum = ttnn::experimental::reduction::fast_reduce_nc(
        partials, ttsl::Span<const int32_t>(group_dim.data(), group_dim.size()), std::nullopt,
        out_config.is_sharded() ? ttnn::DRAM_MEMORY_CONFIG : out_config,
        ttnn::WormholeComputeKernelConfig{.math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false,
                                          .fp32_dest_acc_en = true, .packer_l1_acc = false},
        std::nullopt, output_dtype.value_or(input.dtype()));
    // fast_reduce_nc gives its result the partials' padded shape as its logical one, [1, 1, 32, N tiles x 32]: view the same
    // pages at the 1D program's shape, the activation's with N last.
    ttnn::Shape logical = rows, padded = input.padded_shape();
    logical[logical.rank() - 1] = static_cast<uint32_t>(weight->ne[1]);
    padded[padded.rank() - 1] = n_tiles * tt::constants::TILE_WIDTH;
    const ttnn::Tensor out = ttnn::experimental::view(sum, logical, padded);
    return out_config.is_sharded() ? ttnn::to_memory_config(out, out_config) : out;
}

// A tensor a captured trace reads as an input keeps its address: a new value is written into the existing buffer when
// its representation matches, whichever overload the op stores through. Every other result is adopted (a copy would be
// one extra program per op). A leaf MUL_MAT_ID has read holds that buffer as its expert stack, in the order
// sparse_matmul reads, so a re-upload in the ggml order is compared with the stack's representation (last two dims
// swapped) and written into it one expert at a time; adopting the upload instead would leave the replay reading the old
// stack. A DRAM-sharded weight store takes the same path through its tile transpose. A stack built on the host
// (`stack_order`) is in the stack's order already and is copied as it is. A leaf's in-place write-back (`in_place`) is
// written under capture too, recorded in the trace.
bool metalium_write_into_trace_anchor(ggml_tensor_extra_metalium* meta, const ttnn::Tensor& value, bool stack_order,
                                             bool in_place)
{
    const bool anchored = meta->trace_anchor && (!g_metalium_trace_capturing || in_place);
    if(anchored && meta->tensor.get() == &value) return true;
    const bool stack = meta->expert_stack != nullptr || meta->dram_sharded != nullptr || meta->split_k != nullptr;
    const std::shared_ptr<ttnn::Tensor>& cur = meta->expert_stack != nullptr ? meta->expert_stack
        : meta->dram_sharded != nullptr ? meta->dram_sharded : meta->split_k != nullptr ? meta->split_k : meta->tensor;
    // the representation the value takes in the anchor: as it is, or a canonical upload transposed into the stack's order
    const bool transpose = stack && !stack_order;
    ttnn::Shape incoming_shape = value.logical_shape();
    if(transpose && meta->expert_stack != nullptr) {
        // the stack's extent and fold, which the transpose pads into
        const ttnn::Shape held = cur->logical_shape();
        incoming_shape = held.rank() == incoming_shape.rank() ? held : metalium_expert_stack_shape(incoming_shape, true);
    } else if(transpose && meta->split_k != nullptr && incoming_shape.rank() == 4) {
        const uint32_t groups = meta->split_k->padded_shape()[1];
        incoming_shape = ttnn::Shape({incoming_shape[0], groups, incoming_shape[2], incoming_shape[3] / groups});
    } else if(transpose && incoming_shape.rank() >= 2) {
        std::swap(incoming_shape[incoming_shape.rank() - 2], incoming_shape[incoming_shape.rank() - 1]);
    }
    const bool same_representation = cur != nullptr
        && cur->storage_type()  == ttnn::StorageType::DEVICE
        && value.storage_type() == ttnn::StorageType::DEVICE
        && cur->dtype()         == value.dtype()
        && cur->layout()        == value.layout()
        && cur->logical_shape() == incoming_shape;
    switch(ggml_metalium_anchor_store_policy(meta->trace_anchor, g_metalium_trace_capturing, transpose, same_representation, in_place)) {
        case ggml_metalium_anchor_store::write_tensor:
            ttnn::copy(value, *cur);
            return true;
        case ggml_metalium_anchor_store::write_expert_stack:
            if(meta->dram_sharded != nullptr) {
                ttggml::copy_tile_pages_transposed(value, *cur);
            } else if(meta->split_k != nullptr) {
                const auto store = cur->padded_shape().to_array_4D();
                ttggml::copy_tile_blocks_transposed(value, *cur, store[2] / tt::constants::TILE_HEIGHT, store[1],
                                                    store[3] / tt::constants::TILE_WIDTH);
            } else {
                metalium_transpose_expert_stack_into(value, *cur, /*into_stack=*/ true);
            }
            return true;
        case ggml_metalium_anchor_store::adopt:
            break;
    }
    if(anchored && g_debug_flags.print_trace_stats) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace anchor   ] result adopted, not copied: {} dtype {}->{} layout {}->{} shape {}->{}",
            cur == nullptr ? "no current tensor" : "representation differs",
            cur ? (int)cur->dtype() : -1, (int)value.dtype(), cur ? (int)cur->layout() : -1, (int)value.layout(),
            cur ? fmt::format("{}", cur->logical_shape()) : "-", fmt::format("{}", incoming_shape));
    }
    return false;
}

// A value that did not go into a trace anchor replaces the leaf's device copies, an expert stack or a DRAM-sharded or
// split-K store included (the next MUL_MAT_ID pass or matmul builds it again from the new upload).
void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, ttnn::Tensor value, bool in_place)
{
    meta->row_folded.reset();
    meta->slot_rows.reset();
    meta->group_rows.reset();
    meta->readers_hold_rows = false;
    meta->expert_slab = false;
    meta->l1_handoff.reset();
    meta->l1_handoff_copies.clear();
    meta->gdn_heads.reset();
    meta->heads_major.reset();
    meta->streams_rows.reset();
    meta->output_rows_unwritten = false;
    if(!metalium_write_into_trace_anchor(meta, value, false, in_place)) {
        meta->expert_stack.reset();
        if(meta->dram_sharded != nullptr || meta->split_k != nullptr || meta->sibling_merged != nullptr ||
           meta->stream_block != nullptr) {
            meta->dram_sharded.reset();
            meta->split_k.reset();
            meta->sibling_merged.reset();
            meta->stream_block.reset();
            meta->stream_block_fold.reset();
            meta->store_generation = ++g_metalium_store_generation;
        }
        meta->tensor = std::make_shared<ttnn::Tensor>(std::move(value));
    }
}

void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, std::shared_ptr<ttnn::Tensor> value)
{
    meta->row_folded.reset();
    meta->slot_rows.reset();
    meta->group_rows.reset();
    meta->readers_hold_rows = false;
    meta->expert_slab = false;
    meta->l1_handoff.reset();
    meta->l1_handoff_copies.clear();
    meta->gdn_heads.reset();
    meta->heads_major.reset();
    meta->streams_rows.reset();
    meta->output_rows_unwritten = false;
    if(!metalium_write_into_trace_anchor(meta, *value, false, false)) {
        meta->expert_stack.reset();
        if(meta->dram_sharded != nullptr || meta->split_k != nullptr || meta->sibling_merged != nullptr ||
           meta->stream_block != nullptr) {
            meta->dram_sharded.reset();
            meta->split_k.reset();
            meta->sibling_merged.reset();
            meta->stream_block.reset();
            meta->stream_block_fold.reset();
            meta->store_generation = ++g_metalium_store_generation;
        }
        meta->tensor = std::move(value);
    }
}

void ggml_metalium_store_handoff(const ggml_backend_metalium_context * ctx, const ggml_tensor * node, ttnn::Tensor value)
{
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
    const char * refusal = nullptr;
    if(!metalium_l1_handoff_of(ctx, node).has_value() || !value.is_sharded() ||
       value.memory_config().buffer_type() != tt::tt_metal::BufferType::L1 ||
       !ggml_metalium_l1_handoffs_admitted(g_l1_handoffs_switch, ctx->dev_ctx->admission, &refusal)) {
        ggml_metalium_store_tensor(meta, std::move(value));
        return;
    }
    if(meta->trace_anchor) {
        // an anchor keeps the address a captured trace reads: the result goes there in DRAM
        ggml_metalium_store_tensor(meta, ttnn::to_memory_config(value, ttnn::DRAM_MEMORY_CONFIG));
        return;
    }
    meta->row_folded.reset();
    meta->slot_rows.reset();
    meta->group_rows.reset();
    meta->readers_hold_rows = false;
    meta->expert_slab = false;
    meta->expert_stack.reset();
    meta->heads_major.reset();
    meta->streams_rows.reset();
    if(meta->dram_sharded != nullptr) {
        meta->dram_sharded.reset();
        meta->store_generation = ++g_metalium_store_generation;
    }
    meta->tensor = std::make_shared<ttnn::Tensor>(std::move(value));
    meta->l1_handoff = meta->tensor;
    meta->l1_handoff_copies.clear();
    g_l1_handoff_counts[0]++;
    // a handoff the plan holds because of norm_gguf_handoff (read in place by a GGUF op, or live across one) is in L1:
    // the path ran (marked here, in the producer's dispatch; the GGUF op's own read may see it given way to DRAM)
    if(ctx->l1_handoff.gguf_kept.count(node) != 0) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::norm_gguf_handoff);
    }
    if(ctx->l1_handoff.narrow_kept.count(node) != 0) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::norm_narrow_handoff);
    }
}

// The node's L1 handoff ends (its last reader ran, or the pass is over): the L1 shards are freed, and `tensor` keeps the
// DRAM copy a reader took, if any.
static void metalium_drop_l1_handoff(const ggml_tensor * node)
{
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
    if(meta == nullptr) {
        return;
    }
    if(meta->l1_handoff != nullptr && meta->tensor == meta->l1_handoff) {
        meta->tensor.reset();
    }
    meta->l1_handoff.reset();
    meta->l1_handoff_copies.clear();
}

// The live L1 handoffs make room for `program` until `fits`: their layout copies first (made last, they sit lowest in
// L1), then every handoff moves to DRAM interleaved, which its readers take instead.
void metalium_l1_handoffs_give_way(ggml_backend_metalium_context * ctx, const char * program,
                                          const std::function<bool()> & fits)
{
    for(const auto & item : ctx->l1_handoff.producers) {
        if(auto * meta = static_cast<ggml_tensor_extra_metalium *>(item.first->extra); meta != nullptr) {
            meta->l1_handoff_copies.clear();
        }
    }
    if(fits()) {
        metalium_log_once(fmt::format("L1 handoffs: layout copies dropped for {}", program));
        return;
    }
    for(const auto & item : ctx->l1_handoff.producers) {
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(item.first->extra);
        if(meta != nullptr && meta->l1_handoff != nullptr) {
            realize_ggml_view(item.first);
            metalium_drop_l1_handoff(item.first);
        }
    }
    metalium_log_once(fits() ? fmt::format("L1 handoffs: moved to DRAM for {}", program)
                             : fmt::format("L1 handoffs: moved to DRAM, and {} still runs its smaller program", program));
}

static void ggml_metalium_store_row_folded(
        ggml_tensor_extra_metalium* meta,
        std::shared_ptr<ttnn::Tensor> value)
{
    meta->tensor.reset();
    meta->row_folded = std::move(value);
}

// The tensor an in-place node writes whole through its view: the view's storage when the view is contiguous and covers
// it from offset 0; NULL otherwise.
static ggml_tensor* metalium_inplace_view_root(const ggml_tensor* node)
{
    ggml_tensor* root = node->view_src;
    if(root == NULL || root->extra == NULL) {
        return NULL;
    }
    if(!ggml_is_contiguous(node) || node->view_offs != 0 || ggml_nelements(node) != ggml_nelements(root)) {
        return NULL;
    }
    return root;
}

// A value stored whole into `tensor`, widened to FLOAT32 where `tensor` is a leaf the device holds FLOAT32, so the leaf
// keeps its precision for later writes.
ttnn::Tensor metalium_keep_leaf_float32(const ggml_tensor * tensor, ttnn::Tensor value)
{
    if(value.dtype() != tt::tt_metal::DataType::FLOAT32 && tensor->type == GGML_TYPE_F32 && tensor->op == GGML_OP_NONE &&
       ggml2tt_type_for_tensor(tensor, value.device()->arch()) == tt::tt_metal::DataType::FLOAT32) {
        return ttnn::typecast(value, tt::tt_metal::DataType::FLOAT32);
    }
    return value;
}

// In-place ops (e.g. the recurrent state cache update) write into a view of a pre-allocated tensor. The lazy backend
// only stores whole-tensor handles, so the result is persisted into the underlying tensor when the view covers it
// entirely; partial writes are rejected at supports_op time. A leaf's write-back goes into its trace anchor under
// capture too, so every replay writes where the next pass reads. Returns whether the root was stored.
static bool metalium_persist_inplace_view(const ggml_tensor* node, const std::shared_ptr<ttnn::Tensor>& value)
{
    ggml_tensor* root = metalium_inplace_view_root(node);
    if(root == NULL) {
        return false;
    }
    ggml_tensor_extra_metalium* root_meta = (ggml_tensor_extra_metalium*)root->extra;
    ggml_metalium_store_tensor(root_meta, metalium_keep_leaf_float32(root, reshape_tt_tensor_into_ggml(*value, root)),
        /*in_place=*/ root->op == GGML_OP_NONE);
    return true;
}

bool ggml_metalium_can_narrow_dram_interleaved(
        const ttnn::Tensor& tensor,
        uint32_t dim,
        uint32_t start,
        uint32_t length) {
    if(tensor.storage_type() != ttnn::StorageType::DEVICE) {
        return false;
    }
    if(tensor.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM ||
            tensor.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        return false;
    }

    const auto& shape = tensor.padded_shape();
    if(dim >= shape.rank() || start >= shape[dim] || length == 0 || start + length > shape[dim]) {
        return false;
    }
    for(uint32_t i = 0; i < dim; ++i) {
        if(shape[i] != 1) {
            return false;
        }
    }

    const auto& storage = tensor.device_storage();
    if(storage.get_mesh_buffer().global_layout() != tt::tt_metal::distributed::MeshBufferLayout::REPLICATED) {
        return false;
    }

    tt::tt_metal::Buffer* buffer = storage.get_buffer();
    if(buffer == nullptr) {
        return false;
    }

    const bool narrow_width = dim == shape.rank() - 1;
    const bool narrow_height = dim == shape.rank() - 2;
    if(tensor.layout() == tt::tt_metal::Layout::TILE) {
        if(narrow_width && (start % tt::constants::TILE_WIDTH != 0 || length % tt::constants::TILE_WIDTH != 0)) {
            return false;
        }
        if(narrow_height && (start % tt::constants::TILE_HEIGHT != 0 || length % tt::constants::TILE_HEIGHT != 0)) {
            return false;
        }
    }
    if(tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR && narrow_width && start % buffer->alignment() != 0) {
        return false;
    }

    uint64_t elements_per_block = 1;
    for(uint32_t i = dim + 1; i < shape.rank(); ++i) {
        elements_per_block *= shape[i];
    }
    const uint64_t logical_page_size = tensor.layout() == tt::tt_metal::Layout::TILE
        ? tt::constants::TILE_HW * tensor.element_size()
        : buffer->page_size();
    if(logical_page_size == 0) {
        return false;
    }
    const uint64_t start_page_id = (uint64_t)start * tensor.element_size() * elements_per_block / logical_page_size;
    const uint32_t num_banks = buffer->allocator()->get_num_banks(buffer->buffer_type());
    return num_banks != 0 && start_page_id % num_banks == 0;
}

template<typename SliceVec>
ttnn::Tensor ggml_metalium_narrow_or_slice(
        const ttnn::Tensor& tensor,
        uint32_t dim,
        uint32_t start,
        uint32_t length,
        const SliceVec& slice_begins,
        const SliceVec& slice_ends,
        const SliceVec& slice_step) {
    if(ggml_metalium_can_narrow_dram_interleaved(tensor, dim, start, length)) {
        return ttnn::narrow(tensor, (int32_t)dim, (int32_t)start, length);
    }
    return ttnn::slice(tensor, slice_begins, slice_ends, slice_step);
}
template ttnn::Tensor ggml_metalium_narrow_or_slice<ttsl::SmallVector<uint32_t>>(const ttnn::Tensor &, uint32_t, uint32_t, uint32_t,
    const ttsl::SmallVector<uint32_t> &, const ttsl::SmallVector<uint32_t> &, const ttsl::SmallVector<uint32_t> &);

// A refused SET_ROWS or in-place RoPE on a pre-allocated root aborts the scheduler right after; a refused CONT/DUP/CPY of
// a cache view, or a matmul over one, falls back to the CPU, which reads the view back as token rows.
static bool metalium_kv_reject(const ggml_tensor * op, const char * reason) {
    GGML_LOG_DEBUG("Metalium KV cache: cannot run %s '%s' on the device-resident cache: %s\n",
            ggml_op_name(op->op), op->name, reason);
    return false;
}

// Why a type keeps an op on the CPU, logged once under GGML_METALIUM_PRINT_REJECTED_OPS.
static void metalium_type_refusal(ggml_type type, ggml_op op, const char * reason) {
    if(g_debug_flags.print_rejected_ops) {
        metalium_log_once(fmt::format("type {} keeps {} on the CPU: {}", ggml_type_name(type), ggml_op_name(op), reason));
    }
}

// A per-op predicate refusal, printed with its reason under GGML_METALIUM_PRINT_REJECTED_OPS=1.
static bool metalium_admits(const ggml_tensor * op, const char * refusal) {
    if(refusal != nullptr && g_debug_flags.print_rejected_ops) {
        METALIUM_DIAG("Metalium: %s '%s' stays on the CPU: %s\n", ggml_op_name(op->op), op->name, refusal);
    }
    return refusal == nullptr;
}


// A refused row gather, logged once per reason under GGML_METALIUM_PRINT_REJECTED_OPS; the refusal keeps the node on the
// CPU.
static bool metalium_gather_reject(const ggml_tensor * op, const char * reason) {
    if(g_debug_flags.print_rejected_ops) {
        metalium_log_once(fmt::format("GET_ROWS over '{}' is not run on the device: {}", op->src[0]->name, reason));
    }
    return false;
}

// The persistent leaf a tensor is or lies over: an OP_NONE leaf in a buffer of this backend's type that is neither a
// compute nor a weight buffer (a KV cache, a recurrent store), else nullptr. ggml's scheduler gives every node over it
// to the backend of the buffer alone and aborts where that backend refuses one.
const ggml_tensor * metalium_persistent_leaf(const ggml_tensor * tensor)
{
    const ggml_tensor * leaf = ggml_metalium_storage_leaf(tensor);
    if(leaf == nullptr || leaf->buffer == nullptr || leaf->buffer->buft->iface.get_name != ggml_backend_metalium_buffer_type_name) {
        return nullptr;
    }
    const ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(leaf->buffer);
    return usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ? leaf : nullptr;
}

// What `device` holds a leaf of `form` as: a KV root the K/V writer takes, a store as its row fold where its rows take it,
// else plain.
static ggml_metalium_leaf_form metalium_leaf_admit(const ggml_tensor * leaf, const ggml_metalium_leaf_form & form, ggml_backend_dev_t device)
{
    const auto * ctx = static_cast<const ggml_backend_metalium_device_context *>(device->context);
    const bool held = form.kind == ggml_metalium_leaf_kind::kv
        ? metalium_kv_root_refusal(form.kv, leaf->type, metalium_kv_writer_limits_for(*ctx->device)) == nullptr
        : form.kind == ggml_metalium_leaf_kind::store && ggml_metalium_rs_store_refusal(leaf->type,
              static_cast<uint32_t>(leaf->ne[0]), static_cast<uint32_t>(leaf->ne[1])) == nullptr;
    return held ? form : ggml_metalium_leaf_form{};
}

// The form the persistent leaf behind `tensor` takes for `node` on `device`: the form it is held in once a graph adopted
// it, else the form the node's own uses show. Plain for any other tensor.
ggml_metalium_leaf_form metalium_leaf_seen(const ggml_tensor * tensor, const ggml_tensor * node, ggml_backend_dev_t device)
{
    const ggml_tensor * leaf = metalium_persistent_leaf(tensor);
    if(leaf == nullptr || !ggml_backend_metalium_device_supports_buft(device, leaf->buffer->buft)) {
        return {};
    }
    if(const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_state(leaf)) {
        return {ggml_metalium_leaf_kind::kv, metalium_kv_leaf_geometry(*state, leaf)};
    }
    if(metalium_leaf_kind(leaf) == ggml_metalium_leaf_kind::store) {
        return {ggml_metalium_leaf_kind::store, {}};
    }
    return metalium_leaf_admit(leaf, ggml_metalium_leaf_form_of(leaf, &node, 1), device);
}

// Why a read of `reader` (an operand of `node`) has no device plan over the KV root it shows, nullptr when it has one or
// reads no root.
static const char * metalium_kv_reader_refusal(const ggml_tensor * reader, const ggml_tensor * node, ggml_backend_dev_t device)
{
    const ggml_metalium_leaf_form form = metalium_leaf_seen(reader, node, device);
    return form.kind == ggml_metalium_leaf_kind::kv ? ggml_metalium_kv_reader_refusal(reader, form.kv) : nullptr;
}

// A refused row op over a recurrent store, logged once per op and reason.
static bool metalium_rs_reject(const ggml_tensor * op, const char * reason) {
    metalium_log_once(fmt::format("recurrent store: {} is not run on the device: {}", ggml_op_name(op->op), reason));
    return false;
}

// Whether a recurrent store's row lowering takes the in-place write of `node` (the CPY write-back, the SCALE clear)
// through `view` into the store's row fold: the rows its row plan names, for the clear one range of whole rows. The row
// scatter writes any other view.
static bool metalium_rs_rows_take(const ggml_tensor * node, const ggml_tensor * view)
{
    const ggml_tensor * store = ggml_metalium_storage_leaf(view);
    const ggml_metalium_rs_row_plan plan = ggml_metalium_rs_plan_rows(view, store);
    return plan.ok && (node->op == GGML_OP_CPY || (plan.groups == 1 && plan.width == store->ne[0]));
}

// Admission of a row op over a recurrent store: `view` is the store alias the op writes in place (SCALE, the CPY
// destination) or reads (GET_ROWS). A store this device holds runs its write-back and clear on the store's row lowering,
// or through the row scatter where the row plan does not take the view; its gather takes whole rows. nullopt: no store,
// the op's own rules apply.
static std::optional<bool> metalium_rs_store_admission(const ggml_tensor * op, const ggml_tensor * view, ggml_backend_dev_t device)
{
    if(metalium_leaf_seen(view, op, device).kind != ggml_metalium_leaf_kind::store) {
        return std::nullopt;
    }
    if(op->op != GGML_OP_GET_ROWS) {
        return metalium_rs_rows_take(op, view) || metalium_admits(op, ggml_metalium_view_write_of(op).refusal);
    }
    const ggml_tensor * store = ggml_metalium_storage_leaf(view);
    const ggml_metalium_rs_row_plan plan = ggml_metalium_rs_plan_rows(view, store);
    if(!plan.ok) {
        return metalium_rs_reject(op, plan.reason);
    }
    return plan.width == store->ne[0] || metalium_rs_reject(op, "only the write-back addresses a segment of a row");
}

// A recurrent store in a buffer of another device: the 2-D leaf under `view` lives where this device does not, so a
// recurrence over it here would read the scheduler's copy of the state and write the next one back every layer and
// token. A leaf in this device's buffers, held as its row fold or plain, and a leaf no buffer holds yet are read on the
// device.
static bool metalium_rs_store_on_host(const ggml_tensor * view, ggml_backend_dev_t device)
{
    const ggml_tensor * leaf = ggml_metalium_storage_leaf(view);
    if(leaf == nullptr || leaf == view || leaf->ne[2] != 1 || leaf->ne[3] != 1) {
        return false;
    }
    return leaf->buffer != nullptr && !ggml_backend_metalium_device_supports_buft(device, leaf->buffer->buft);
}

static bool ggml_backend_metalium_can_mul_mat(
    const struct ggml_tensor * dst,
    ggml_backend_dev_t device,
    tt::ARCH arch,
    const ggml_metalium_admission & admission)
{
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // kq/kqv read a cache view in place through its device plan; a view with no plan is refused here, not at realize time.
    for(const ggml_tensor * src : {src0, src1}) {
        if(const char * refusal = metalium_kv_reader_refusal(src, dst, device)) {
            return metalium_kv_reject(dst, refusal);
        }
    }

    if(!ggml_metalium_admits_matmul_prec(ggml_metalium_matmul_requested_prec(dst))) {
        return false;
    }
    // Batched-head is calibrated single-stream (a one-stream src0) on both architectures; the 4D GQA+multi-stream form
    // runs on the kv_general path.
    bool batched_head = src0->ne[2] > 1 || src1->ne[2] > 1;
    const bool single_stream = src0->ne[3] == 1;
    const bool contract_weight = ggml_metalium_matmul_weight_fp32_accumulated(
        admission,
        metalium_block_float_dtype(ggml2tt_type(src0->type, arch)), src0);
    if(contract_weight &&
       !ggml_metalium_admits_bf8_matmul(ggml_metalium_bf8_matmul_accumulation_policy())) {
        return false;
    }
    return ggml_metalium_admits_matmul_batches(src0, src1) &&
        ggml_metalium_enable_batched_head_matmul(batched_head, single_stream, metalium_kv_general_on(admission));
}

// Test hook, declared locally by test-metalium: the MUL_MAT nodes the batch fold lowered.
static std::atomic<size_t> g_metalium_mul_mat_batch_folds{0};
extern "C" size_t ggml_backend_metalium_test_mul_mat_batch_folds(void);
extern "C" size_t ggml_backend_metalium_test_mul_mat_batch_folds(void) {
    return g_metalium_mul_mat_batch_folds.load();
}

// The GGUF op over x's `rows` rows. Its circular buffers take the L1 below the live L1 buffers: live L1 handoffs give way
// to them, and a block of 17 to 32 rows that still does not fit runs as two of at most 16.
static ttnn::Tensor metalium_gguf_linear(ggml_backend_metalium_context * ctx, const ttnn::Tensor & x,
                                         const ttggml::gguf_linear_weight & w, uint32_t rows)
{
    const auto fits = [&](uint32_t r) {
        return ttggml::gguf_linear_call_l1_bytes(w, r) <=
            ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device), metalium_l1_live_reserve(ctx->device));
    };
    if(!fits(rows)) {
        metalium_l1_handoffs_give_way(ctx, "the GGUF op", [&] { return fits(rows); });
    }
    if(w.experts == 1 && ttggml::gguf_linear_l1_bytes(w.plan->type, w.plan->k) > metalium_l1_budget_bytes(*ctx->device)) {
        // held by gguf_rows16 (metalium_gguf_store): its activation runs in blocks of at most 16 rows
        metalium_device_admission(ctx->device).mark_taken(ggml_metalium_arch_path::gguf_rows16);
    }
    if(rows > 32) {
        // the gguf_rows_kpair path: the K-blocked form over K halves on the grid's halves, a sender a block
        static const ggml_metalium_arch_switch kpair_switch = ggml_metalium_env_switch("GGML_METALIUM_GGUF_ROWS_KPAIR");
        // the shape first: an admission asked inside the node's dispatch marks the path taken
        std::string why;
        uint32_t senders = ttggml::gguf_linear_rows_senders(x, w, 1, std::nullopt, &why);
        if(senders != 0 && ggml_metalium_gguf_rows_kpair_refusal(kpair_switch, ctx->dev_ctx->admission) != nullptr) {
            senders = 0;
        }
        if(senders == 0 && !why.empty() && kpair_switch != ggml_metalium_arch_switch::off &&
           (kpair_switch == ggml_metalium_arch_switch::on || ctx->dev_ctx->admission.admits(ggml_metalium_arch_path::gguf_rows_kpair))) {
            metalium_log_once(fmt::format("gguf_rows_kpair: [{}, {}] at {} rows not K-paired: kpair plan doesn't fit: {}",
                                          w.plan->n, w.plan->k, rows, why));
        }
        return ttggml::gguf_linear_rows(x, w, std::nullopt, senders);
    }
    if(w.plan->collector_light) {
        // placed with the collector share (metalium_gguf_collector_share at upload): the decode op runs that split
        metalium_device_admission(ctx->device).mark_taken(ggml_metalium_arch_path::gguf_collector_share);
    }
    if(w.plan->prep_split) {
        // placed with the split scale preparation (metalium_gguf_prep_split at upload): the decode op's reader takes half
        metalium_device_admission(ctx->device).mark_taken(ggml_metalium_arch_path::gguf_prep_split);
    }
    if(rows <= 16 || fits(rows)) {
        return ttggml::gguf_linear(x, w);
    }
    const uint32_t k = x.padded_shape()[-1];
    const std::array<uint32_t, 4> origin = {0, 0, 0, 0}, half = {1, 1, 16, k}, middle = {0, 0, 16, 0}, end = {1, 1, rows, k},
                                  step = {1, 1, 1, 1};
    return ttnn::concat(std::vector<ttnn::Tensor>{ttggml::gguf_linear(ttnn::slice(x, origin, half, step), w),
                                                  ttggml::gguf_linear(ttnn::slice(x, middle, end, step), w)}, 2);
}

// A one-row MUL_MAT over a weight held as GGUF records with the ADD of a row of its shape (the residual at one token, a
// decoder's attention output and FFN down projections): the native op adds the row to its fp32 result before rounding
// it (gguf_linear's addend), instead of a separate add of the rounded product. False where the operands do not fit it.
bool ggml_metalium_gguf_linear_residual(ggml_backend_metalium_context * ctx, ggml_tensor * root, const ggml_tensor * weight,
                                        const ggml_tensor * input, const ggml_tensor * residual)
{
    const ttggml::gguf_linear_weight * w = metalium_gguf_weight(weight);
    if(w == nullptr || input->ne[1] * input->ne[2] * input->ne[3] != 1 || residual->ne[0] != w->plan->n ||
       root->ne[0] != w->plan->n) {
        return false;
    }
    const uint32_t k = (uint32_t) input->ne[0], n = (uint32_t) residual->ne[0];
    const auto as_row = [](ttnn::Tensor t, uint32_t width) {
        t = ttnn::reshape(t, ttnn::Shape({1, 1, 1, width}));
        if(t.layout() != tt::tt_metal::Layout::TILE) {
            t = ttnn::to_layout(t, tt::tt_metal::Layout::TILE);
        }
        if(t.dtype() != tt::tt_metal::DataType::BFLOAT16) {
            t = ttnn::typecast(t, tt::tt_metal::DataType::BFLOAT16);
        }
        if(t.memory_config() != ttnn::DRAM_MEMORY_CONFIG) {
            t = ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG);
        }
        return t;
    };
    const ttnn::Tensor x = as_row(*realize_ggml_view(input), k);
    const ttnn::Tensor addend = as_row(*realize_ggml_view(residual), n);
    const auto fits = [&] {
        return ttggml::gguf_linear_call_l1_bytes(*w, 1) + 2048 <=
            ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device), metalium_l1_live_reserve(ctx->device));
    };
    if(!fits()) {
        metalium_l1_handoffs_give_way(ctx, "the GGUF op", fits);
    }
    const ttnn::Tensor out = ttggml::gguf_linear(metalium_gguf_pad_k(x, *w), *w, addend);
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::gguf_residual);
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) root->extra, reshape_tt_tensor_into_ggml(out, root));
    return true;
}

// src1 [K, T, H, S] as [1, H, S T, K], row s T + t of head h. A head permute (0, 2, 1, 3) of x [K, H, T, S] (the flash
// attention output) reads x [S, T, H, K] as [1, S T, H, K] and swaps the middle dims; any other src1 is realized
// [S, H, T, K] and its stream and head dims swapped.
static ttnn::Tensor metalium_matmul_streams_as_rows(const ggml_tensor * src1)
{
    const uint32_t K = (uint32_t) src1->ne[0], T = (uint32_t) src1->ne[1], H = (uint32_t) src1->ne[2], S = (uint32_t) src1->ne[3];
    const ggml_tensor * x = src1->src[0];
    if(src1->op == GGML_OP_PERMUTE && x != nullptr && src1->op_params[0] == 0 && src1->op_params[1] == 2 &&
       src1->op_params[2] == 1 && src1->op_params[3] == 3) {
        const ttnn::Tensor rows = ttnn::reshape(*realize_ggml_view(x), ttnn::Shape({1, S * T, H, K}));
        return ttnn::permute(metalium_tile_movable(rows), ttsl::SmallVector<int64_t>{0, 2, 1, 3});
    }
    const ttnn::Tensor heads = ttnn::permute(metalium_tile_movable(*realize_ggml_view(src1)), ttsl::SmallVector<int64_t>{1, 0, 2, 3});
    return ttnn::reshape(heads, ttnn::Shape({1, H, S * T, K}));
}

static void ggml_backend_metalium_mul_mat(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst) {
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    // A weight held as its GGUF records: the native op over src1's rows folded to [1, 1, R, K], the decode form up to 32
    // rows.
    if(const ttggml::gguf_linear_weight * w = metalium_gguf_weight(src0)) {
        const uint32_t rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
        // an L1 handoff (norm_gguf_handoff) is read in place: no reshape where it already has the shape
        ttnn::Tensor x = *realize_ggml_view(src1);
        const ttnn::Shape rows_shape({1, 1, rows, (uint32_t) src1->ne[0]});
        if(!(x.is_sharded() && x.logical_shape() == rows_shape)) {
            x = ttnn::reshape(x, rows_shape);
        }
        if(x.layout() != tt::tt_metal::Layout::TILE) {
            x = ttnn::to_layout(x, tt::tt_metal::Layout::TILE);
        }
        if(x.dtype() != tt::tt_metal::DataType::BFLOAT16) {
            x = ttnn::typecast(x, tt::tt_metal::DataType::BFLOAT16);
        }
        ttnn::Tensor out = metalium_gguf_linear(ctx, metalium_gguf_pad_k(x, *w), *w, rows);
        if(ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, dst, src1) ==
           ggml_metalium_swiglu_matmul_boundary::producer_f32) {
            out = ttnn::typecast(out, tt::tt_metal::DataType::FLOAT32);
        }
        ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(out, dst));
        return;
    }
    // Batched-head attention (kq/kqv): src0/src1 carry heads on ne[2]; src1 heads are a multiple of src0 heads (GQA).
    bool batched_head = src0->ne[2] > 1 || src1->ne[2] > 1;
    const bool single_stream = src0->ne[3] == 1;
    bool can_be_processed_by_ttnn = ggml_metalium_admits_matmul_batches(src0, src1) &&
        ggml_metalium_enable_batched_head_matmul(batched_head, single_stream, metalium_kv_general_on(ctx->dev_ctx->admission));

    if(can_be_processed_by_ttnn) {
        GGML_TENSOR_BINARY_OP_LOCALS

        const enum ggml_type type = src0->type;

        GGML_ASSERT(ne0 == ne01);
        GGML_ASSERT(ne1 == ne11);
        GGML_ASSERT(ne2 == ne12);
        GGML_ASSERT(ne3 == ne13);

        // permuted src0 or src1 are not supported
        GGML_ASSERT(nb00 == ggml_type_size(type));
        GGML_ASSERT(nb10 == ggml_type_size(src1->type));

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        const bool streams_into_rows = ggml_metalium_matmul_streams_into_rows(src0, src1);
        // A one-matrix weight over src1's rows: [ne13, ne12, ne11, K] -> [1, 1, R, K], dst reshaped back below.
        const char * fold_refusal = nullptr;
        const bool batch_fold = ggml_metalium_admits_mul_mat_batch_fold(
            g_mul_mat_batch_fold_switch, ctx->dev_ctx->admission, src0, src1, &fold_refusal);
        if(fold_refusal != nullptr) {
            metalium_log_once(fmt::format("a MUL_MAT over a one-matrix weight keeps src1's batch dims: {}", fold_refusal));
        }
        auto bp = streams_into_rows ? std::make_shared<ttnn::Tensor>(metalium_matmul_streams_as_rows(src1))
            : batched_head || batch_fold ? realize_ggml_view(src1) : realize_ggml_handoff(src1);
        if(batch_fold) {
            bp = std::make_shared<ttnn::Tensor>(ttnn::reshape(*bp, ttnn::Shape({1, 1, (uint32_t)(ne11 * ne12 * ne13), (uint32_t)ne10})));
            batched_head = false;
            g_metalium_mul_mat_batch_folds++;
        }
        const auto matmul_boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, dst, src1);
        // a tensor-parallel partial sum under a FLOAT32 partial-sum dtype is a FLOAT32 producer
        const bool f32_producer = matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32 ||
            (ctx->tp_f32_results != nullptr && ctx->tp_f32_results->count(dst) != 0);
        const auto output_dtype = f32_producer
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
            : matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16
                ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::BFLOAT16)
                : std::optional<const tt::tt_metal::DataType>{};
        std::optional<ttnn::Tensor> sharded = batched_head ? std::nullopt : metalium_dram_sharded_matmul(
            src0, src1, *bp, output_dtype, f32_producer,
            ggml_metalium_matmul_requested_prec(dst), dst_meta->memory_config, std::nullopt,
            batch_fold ? std::nullopt : metalium_l1_handoff_of(ctx, dst));
        if (!sharded.has_value() && bp->is_sharded()) {
            bp = realize_ggml_view(src1);   // the programs below take the activation from DRAM
        }
        if (!sharded.has_value() && !batched_head) {
            sharded = metalium_split_k_matmul(src0, *bp, output_dtype,
                matmul_boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32,
                ggml_metalium_matmul_requested_prec(dst), dst_meta->memory_config);
        }
        if (sharded.has_value()) {
            GGML_ASSERT(!output_dtype.has_value() || sharded->dtype() == *output_dtype);
            if (batch_fold) {
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(*sharded, dst));
            } else {
                ggml_metalium_store_handoff(ctx, dst, std::move(*sharded));
            }
            return;
        }
        auto &b = *bp;
        // A weight held as its expert stack at ggml's extent ([.., E, K, N], unfolded) is the transpose of the ggml order
        // this product reads, so it is read as it is; any other src0 is realized in ggml's order.
        const auto * src0_meta = metalium_resident_leaf(src0) ? static_cast<const ggml_tensor_extra_metalium *>(src0->extra) : nullptr;
        const bool stacked = src0_meta != nullptr && src0_meta->is_expert_stack() &&
            (int64_t) src0_meta->expert_stack->logical_shape()[-2] == src0->ne[0] &&
            (int64_t) src0_meta->expert_stack->logical_shape()[-1] == src0->ne[1];
        if(stacked) {
            metalium_scaled_stack_guard(src0, "a matrix product reads it");
        }
        auto ap = stacked ? src0_meta->expert_stack : realize_ggml_view(src0);
        auto &a = *ap;

        // GQA: broadcast src0 (K/V) heads to match src1 (Q/probs) for batched-head attention. REPEAT_INTERLEAVE is
        // group-contiguous [h0,h0,h1,h1,...], not [h0,h1,h0,h1]; the head axis is ttnn dim 1 in the realized rank-4
        // [ne3,ne2,ne1,ne0].
        ttnn::Tensor a_in = a;
        if(batched_head && src0->ne[2] * src0->ne[3] > 1) {
            int64_t gqa = src1->ne[2] / src0->ne[2];
            if(gqa > 1) {
                a_in = ttnn::repeat_interleave(a, (uint32_t)gqa, 1);
            }
        }
        const auto compute_config = make_matmul_compute_kernel_config(
            a.device(), a.dtype(), src0, f32_producer, ggml_metalium_matmul_requested_prec(dst));
        // a weight matmul of two or more tile rows reads a BFLOAT16 activation as BFLOAT8_B where prefill_act_bf8 runs, into the
        // result dtype the BFLOAT16 activation gives
        const std::optional<ttnn::Tensor> b_bf8 = batched_head || stacked || ggml_metalium_matmul_weight_leaf(src0) == nullptr
            ? std::nullopt : ggml_metalium_prefill_act_bf8(b);
        const ttnn::Tensor & b_in = b_bf8.has_value() ? *b_bf8 : b;
        const std::optional<const tt::tt_metal::DataType> mm_dtype = b_bf8.has_value() && !output_dtype.has_value()
            ? std::optional<const tt::tt_metal::DataType>(b.dtype()) : output_dtype;
        auto out = ttnn::operations::matmul::matmul(
            b_in, a_in,
            /* transpose_a            = */ false,
            /* transpose_b            = */ !stacked,
            /* memory_config          = */ dst_meta->memory_config,
            /* dtype                  = */ mm_dtype,
            /* program_config         = */ stacked ? std::nullopt
                : b_in.padded_shape()[-2] == tt::constants::TILE_HEIGHT
                ? make_decode_matmul_program_config(b_in, a_in, mm_dtype, std::nullopt, compute_config, dst_meta->memory_config)
                : make_prefill_matmul_program_config(b_in, a_in, mm_dtype, compute_config, dst_meta->memory_config),
            /* activation             = */ std::nullopt,
            /* compute_kernel_config  = */ compute_config);
        if (f32_producer) {
            GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
        } else if (matmul_boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16) {
            GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::BFLOAT16);
        }
        if(streams_into_rows) {
            // [1, H, S T, N] -> [S, H, T, N]
            out = ttnn::reshape(out, ttnn::Shape({(uint32_t) ne12, (uint32_t) ne13, (uint32_t) ne11, (uint32_t) ne0}));
            out = ttnn::permute(metalium_tile_movable(out), ttsl::SmallVector<int64_t>{1, 0, 2, 3});
        }
        ggml_metalium_store_tensor(dst_meta, batch_fold ? reshape_tt_tensor_into_ggml(out, dst) : std::move(out));
    }
    else {
        GGML_ABORT("unsupported Metalium MUL_MAT shape");
    }
    GGML_ASSERT(dst_meta->tensor->storage_type() == ttnn::StorageType::DEVICE);
}

void ggml_metalium_run_mul_mat(ggml_backend_metalium_context * ctx, ggml_tensor * node) {
    ggml_backend_metalium_mul_mat(ctx, node);
}

uint64_t ggml_metalium_next_store_generation() {
    return ++g_metalium_store_generation;
}

uint64_t ggml_metalium_store_generation_now() {
    return g_metalium_store_generation.load();
}

std::vector<const ggml_backend_metalium_buffer_context *> g_metalium_moved_weight_buffers;

// Walks view_src to the storage leaf; returns its extra iff that leaf is row-folded, else nullptr. The recurrent cache is
// always reached through a reshape/view, so callers pass the op's src.
ggml_tensor_extra_metalium* ggml_metalium_resolve_folded(const ggml_tensor* t) {
    const ggml_tensor* root = t;
    while(root->view_src != nullptr) {
        root = root->view_src;
    }
    if(root->extra == nullptr) {
        return nullptr;
    }
    auto* meta = (ggml_tensor_extra_metalium*)root->extra;
    return meta->is_row_folded() ? meta : nullptr;
}

// Writes `rows` (a [1, groups x count, dim/32, 32] TILE tensor in the store's dtype) into the folded store's rows
// [first + g x group_stride, + count) of every group g of the plan, rows [g x count, + count) of `rows` each. A store's
// device buffer must never move: every trace that read or wrote the store baked its address. The whole store is an
// in-place ttnn::copy; a row range is a tile-page copy into the existing buffer (a folded row is its run of tile pages),
// since ttnn::experimental::slice_write reassigns a tiled output to a re-tilized copy.
void ggml_metalium_rs_write_rows(ggml_tensor_extra_metalium * store, const ggml_metalium_rs_row_plan & plan,
        const ttnn::Tensor & rows)
{
    ttnn::Tensor & folded = *store->row_folded;
    const auto shape = folded.logical_shape().to_array_4D();   // [1, R, dim/32, 32]
    GGML_ASSERT(plan.ok && rows.dtype() == folded.dtype() && rows.layout() == folded.layout());
    if(plan.count == 0) {
        return;
    }
    const auto written = rows.logical_shape().to_array_4D();
    GGML_ASSERT(written[1] == plan.groups * plan.count && written[2] == shape[2] && written[3] == shape[3] &&
                "the rows written are not the plan's rows of the store");
    if(plan.first == 0 && plan.groups == 1 && plan.count == shape[1]) {
        ttnn::copy(rows, folded);
        return;
    }
    const uint32_t pages_per_row = folded.buffer()->num_pages() / shape[1];
    for(uint32_t g = 0; g < plan.groups; g++) {
        ttggml::copy_tile_pages(rows, g * plan.count * pages_per_row, folded,
            (plan.first + g * plan.group_stride) * pages_per_row, plan.count * pages_per_row);
    }
}

// Rows [first, first + count) of a folded store as their own [1, count, dim/32, 32] tensor (the store itself when that is
// all of it): a narrow where the range starts on a DRAM bank boundary, else a slice.
static ttnn::Tensor ggml_metalium_rs_read_rows(const ggml_tensor_extra_metalium * store, uint32_t first, uint32_t count)
{
    const ttnn::Tensor & folded = *store->row_folded;
    const auto shape = folded.logical_shape().to_array_4D();   // [1, R, dim/32, 32]
    if(first == 0 && count == shape[1]) {
        return folded;
    }
    ttsl::SmallVector<uint32_t> begins{0, first, 0, 0};
    ttsl::SmallVector<uint32_t> ends{1, first + count, shape[2], shape[3]};
    ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
    return ggml_metalium_narrow_or_slice(folded, 1, first, count, begins, ends, step);
}

// The rows of a folded store that build_rs's index operand names (`idxs`: the I32 s_copy input or a view of it, held
// UINT32 ROW_MAJOR on the device), as a fresh [1, picks, dim/32, 32] snapshot. The index is read on the device
// (gather_tile_rows), so a replayed trace gathers the cells its pass uploaded; a view of the index reads its storage from
// the view's element offset, and an index a device op produced is laid out row-major first.
static ttnn::Tensor metalium_rs_gather_rows(const ggml_tensor_extra_metalium * store, const ggml_tensor * idxs, uint32_t picks)
{
    const ggml_tensor * storage = idxs->view_src != nullptr ? idxs->view_src : idxs;
    ttnn::Tensor index = *realize_ggml_view(storage);
    if(index.layout() != tt::tt_metal::Layout::ROW_MAJOR) {
        index = ttnn::to_layout(index, tt::tt_metal::Layout::ROW_MAJOR);
    }
    const uint32_t first = idxs->view_src != nullptr ? (uint32_t) metalium_view_offset_elements(storage, idxs->view_offs) : 0;
    return ttggml::gather_tile_rows(*store->row_folded, index, first, picks);
}

// Unfolds [1, R, dim/32, 32] (TILE) -> canonical [1, 1, R, dim] (TILE). ttnn::reshape handles the tile relayout
// internally (a manual untilize would inject hardware padding and corrupt the order).
ttnn::Tensor ggml_metalium_row_unfold(const ttnn::Tensor& folded) {
    const auto s = folded.logical_shape().to_array_4D();   // [1, R, dim/32, 32]
    const uint32_t R = s[1];
    const uint32_t dim = s[2] * s[3];
    return ttnn::reshape(folded, ttnn::Shape({1, 1, R, dim}));
}

// Folds canonical [1, 1, R, dim] (TILE) -> [1, R, dim/32, 32] (TILE).
static ttnn::Tensor ggml_metalium_row_fold(const ttnn::Tensor& canonical) {
    const auto s = canonical.logical_shape().to_array_4D();  // [1, 1, R, dim]
    const uint32_t R = s[2];
    const uint32_t dim = s[3];
    GGML_ASSERT(dim % 32 == 0 && "row-fold requires a tile-aligned inner dim");
    return ttnn::reshape(canonical, ttnn::Shape({1, R, dim / 32, 32}));
}

// Whether the row scatter carries the in-place write of `node` into the persistent leaf behind its view: a CPY, an
// in-place SCALE or an in-place ROPE over plain memory (the ROPE whole or in part, the CPY and SCALE short of the whole
// leaf; a whole write replaces the leaf's tensor), and a CPY or SCALE over a recurrent store's row fold that the store's
// row lowering does not take. supports_op admits these writes by the same rule.
static bool metalium_view_write_takes(const ggml_tensor * node)
{
    if((node->op != GGML_OP_CPY && node->op != GGML_OP_SCALE && node->op != GGML_OP_ROPE) || ggml_nelements(node) == 0) {
        return false;
    }
    const ggml_tensor * storage = metalium_persistent_leaf(node);
    if(storage == nullptr || metalium_kv_state(storage) != nullptr) {
        return false;
    }
    if(node->op == GGML_OP_ROPE) {
        return true;
    }
    const ggml_tensor * view = node->op == GGML_OP_CPY ? node->src[1] : node->src[0];
    if(metalium_rs_root(view) != nullptr) {
        return !metalium_rs_rows_take(node, view);
    }
    return metalium_inplace_view_root(node) == nullptr;
}

// SET_ROWS rows that are overlapping windows of one storage, which the view realizer has no frame for: the row scatter
// takes them realized here.
static std::optional<MetaliumWindowViewPlan> metalium_set_rows_window(const ggml_tensor * rows)
{
    if(rows == nullptr || rows->op != GGML_OP_VIEW || rows->view_src == nullptr ||
       ggml_metalium_admits_view_realization(metalium_plan_view_realization(rows))) {
        return std::nullopt;
    }
    return metalium_plan_window_view(rows->view_src, rows);
}

// The windows in ggml order: the window slices of the storage, joined along dimension 0. The row scatter reads its values
// in ggml order whatever their shape, so the result keeps the storage's outer dimensions.
static ttnn::Tensor metalium_realize_window_view(const ggml_tensor * rows, const MetaliumWindowViewPlan & plan)
{
    const ggml_tensor * storage = rows->view_src;
    const ttnn::Tensor parent = ttnn::reshape(*realize_ggml_view(storage), ttnn::Shape({(uint32_t) storage->ne[3],
        (uint32_t) storage->ne[2], (uint32_t) storage->ne[1], (uint32_t) storage->ne[0]}));
    std::array<uint32_t, GGML_MAX_DIMS> start{};
    std::array<uint32_t, GGML_MAX_DIMS> end{};
    std::array<uint32_t, GGML_MAX_DIMS> step{};
    std::reverse_copy(plan.window.start.begin(), plan.window.start.end(), start.begin());
    std::reverse_copy(plan.window.end.begin(), plan.window.end.end(), end.begin());
    std::reverse_copy(plan.window.step.begin(), plan.window.step.end(), step.begin());
    std::vector<ttnn::Tensor> windows;
    windows.reserve(plan.windows);
    for(uint32_t w = 0; w < plan.windows; ++w) {
        windows.push_back(ggml_metalium_narrow_single_dim_or_slice(parent, start, end, step));
        start[3]++;
        end[3]++;
    }
    return ttnn::concat(windows, 3);
}

// Writes `values` (`planes2` x `planes3` planes of the index's rows of `width` values, in ggml order) into `storage`
// through ttggml::scatter_tile_rows, at the rows `index` names under `view` (storage elements in ggml order). A recurrent
// store's row fold keeps ggml's order and is written in place: its buffer never moves (every trace that read the store
// baked its address). A leaf holding its own tensor in the form the scatter writes is written in place too. Any other
// storage is written into a copy in that form stored as its record's tensor, which every view of it reads: a computed
// storage's buffer may be its producer's source, and a storage held in another form (an expert stack, a DRAM-sharded
// store, the rows of a result) is realized in its own shape first.
static void metalium_scatter_into_storage(const ggml_tensor * storage, const ttnn::Tensor & values, const ttnn::Tensor & index,
        uint32_t width, uint32_t planes2, uint32_t planes3, const ttggml::tile_rows_scatter_view & view)
{
    auto * storage_meta = static_cast<ggml_tensor_extra_metalium *>(storage->extra);
    const auto rows_of = [&values](tt::tt_metal::DataType dtype) {
        ttnn::Tensor rows = ttnn::to_layout(values, tt::tt_metal::Layout::TILE);
        if(rows.dtype() != dtype) {
            rows = ttnn::typecast(rows, dtype);   // FLOAT32 to BFLOAT16 rounds to nearest even, as ggml_fp32_to_bf16
        }
        return ttggml::tile_rows_scatter_operand(rows);
    };
    if(storage_meta->is_row_folded()) {
        ttnn::Tensor & folded = *storage_meta->row_folded;
        GGML_ASSERT(ttggml::tile_rows_scatter_operand(folded).buffer() == folded.buffer() &&
                    "a recurrent store's row fold is written in place");
        ttggml::scatter_tile_rows(rows_of(folded.dtype()), index, folded, width, planes2, planes3, view);
        return;
    }
    const std::shared_ptr<ttnn::Tensor> held = realize_ggml_view(storage);
    ttnn::Tensor target = ttggml::tile_rows_scatter_operand(*held);
    const bool repacked = target.buffer() != held->buffer();
    const bool in_place = !repacked && storage->op == GGML_OP_NONE && held == storage_meta->tensor;
    if(!repacked && !in_place) {
        target = ttnn::clone(target, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt);
    }
    ttggml::scatter_tile_rows(rows_of(target.dtype()), index, target, width, planes2, planes3, view);
    storage_meta->staged_host_bytes.clear();   // a part write seeds from the device again
    if(!in_place) {
        storage_meta->row_held = false;   // the copy is the storage in its own shape
        storage_meta->held_rotation = 0;
        storage_meta->state_in_store = false;
        ggml_metalium_store_tensor(storage_meta, std::move(target));
    }
}

// The in-place write of `node` the row scatter carries: `values`, the node's result in its own shape, written into the
// storage elements its view names and kept as the node's result.
static void metalium_write_view(ggml_backend_metalium_context * ctx, ggml_tensor * node, std::shared_ptr<ttnn::Tensor> values)
{
    const ggml_metalium_view_write write = ggml_metalium_view_write_of(node);
    GGML_ASSERT(write.refusal == nullptr);
    metalium_scatter_into_storage(node->view_src, *values, metalium_view_write_ids(ctx, write.rows), write.width,
        write.planes2, write.planes3, {write.rows, write.offset, write.stride1, write.stride2, write.stride3});
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(node->extra), std::move(values));
}

static bool ggml_backend_metalium_can_cpy(const struct ggml_tensor * dst, ggml_backend_dev_t device)
{
    const ggml_tensor * src0 = dst->src[0];
    if(!ggml_metalium_admits_int_cast(src0->type, dst->type) && (is_integer_type(dst->type) || is_integer_type(src0->type))) {
        return false;
    }
    // The device holds a quantized type as a block float and re-quantizes it on readback: not a copy.
    if(ggml_blck_size(dst->type) != 1 || ggml_blck_size(src0->type) != 1) {
        return false;
    }
    // A copy of a cache view materializes that view on the device; a view the strides cannot map onto the canonical axes
    // is refused here, not at execute time.
    if(const char * refusal = metalium_kv_reader_refusal(src0, dst, device)) {
        return metalium_kv_reject(dst, refusal);
    }
    if(dst->op != GGML_OP_CPY) {
        return true;
    }
    ggml_tensor* src1 = dst->src[1];
    // A state write-back copies the cells of one ubatch into rows of a recurrent store.
    if(const std::optional<bool> store = metalium_rs_store_admission(dst, src1, device)) {
        return *store;
    }
    if(metalium_leaf_seen(src1, dst, device).kind == ggml_metalium_leaf_kind::kv) {
        return metalium_kv_reject(dst, "a KV cache root is written only by its SET_ROWS or the K-shift's in-place RoPE");
    }
    // A copy into part of a persistent leaf goes through the row scatter; a copy of the whole leaf replaces its tensor.
    if(metalium_persistent_leaf(dst) != nullptr && metalium_inplace_view_root(dst) == nullptr) {
        return metalium_admits(dst, ggml_metalium_view_write_of(dst).refusal);
    }
    if(ggml_is_permuted(src1)) {
        return false;
    }
    if(is_view(src1)) {
        // The only supported view destination covers an entire pre-allocated tensor (e.g. the recurrent state cache): the
        // lazy backend stores whole-tensor handles, so a partial write cannot be expressed.
        ggml_tensor* root = src1->view_src;
        return root != NULL && ggml_is_contiguous(src1) && src1->view_offs == 0 &&
               ggml_nelements(src1) == ggml_nelements(root);
    }
    return true;
}

// GGML_METALIUM_GDN_PREFILL_GLUE: unset follows the path verdict, 1 moves the conv window's history between the store's
// fold and tiles by one program each way, 0 keeps the relayouts.
static bool metalium_gdn_prefill_glue_on(const ttnn::IDevice * device)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_PREFILL_GLUE");
    const char * refusal = nullptr;
    return ggml_metalium_gdn_prefill_glue_admits(setting, metalium_device_admission(device), &refusal);
}

// GGML_METALIUM_GDN_PREFILL_IO: unset follows the path verdict, 1 runs the chunked GDN core's operand and state I/O in
// its neighbours' layouts, 0 keeps the slices, the key-head repeat and the state relayouts. Any other value aborts.
static bool metalium_gdn_prefill_io_on(const ttnn::IDevice * device)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_PREFILL_IO");
    const char * refusal = nullptr;
    return ggml_metalium_gdn_prefill_io_admits(setting, metalium_device_admission(device), &refusal);
}

// GGML_METALIUM_GDN_PREFILL_FUSED: unset follows the path verdict, 1 runs the gdn_prefill_io core as the fused chunk
// program where its geometry model takes the call, 0 keeps the prep and scan programs.
static ggml_metalium_arch_switch metalium_gdn_prefill_fused_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_PREFILL_FUSED");
    return setting;
}

// GGML_METALIUM_GDN_GATED_NORM: unset follows the path verdict, 1 runs the head-major GDN gated norm as one program, 0
// keeps its five.
static ggml_metalium_arch_switch metalium_gdn_gated_norm_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_GATED_NORM");
    return setting;
}

// GGML_METALIUM_GDN_WY_SOLVE: unset follows the path verdict, 1 computes the chunked GDN prefill's WY inverses by the
// forward-substitution solve, 0 by Horner's series.
static ggml_metalium_arch_switch metalium_gdn_wy_solve_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_WY_SOLVE");
    return setting;
}

static void ggml_backend_metalium_cpy(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst) {
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor* src0 = dst->src[0];

    // A copy into a view of a persistent leaf the row scatter carries: the source in the view's shape.
    if(metalium_view_write_takes(dst)) {
        std::shared_ptr<ttnn::Tensor> values = realize_ggml_view(src0);
        if(!ggml_tt_tensors_shape_equal(dst, *values)) {
            values = std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*values, dst));
        }
        metalium_write_view(ctx, dst, std::move(values));
        return;
    }

    if(dst->op == GGML_OP_CPY && dst->src[1] != nullptr && dst->src[1]->extra != nullptr) {
        if(ggml_tensor_extra_metalium* folded = ggml_metalium_resolve_folded(dst->src[1])) {
            ggml_tensor* dst_view = dst->src[1];
            const ggml_tensor * store = metalium_rs_root(dst_view);
            GGML_ASSERT(store != nullptr);
            const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(dst_view, store);
            GGML_ASSERT(rows.ok);
            if(rows.count == 0) {
                ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
                return;
            }
            const uint32_t dim = static_cast<uint32_t>(store->ne[0]);
            // The rows written: the ubatch's cells, once per rollback group.
            const uint32_t cells = rows.count * rows.groups;
            const tt::tt_metal::DataType ftype = folded->row_folded->dtype();

            // A segment of each row (one group of consecutive rows): the store's rows with the segment replaced, reassembled
            // in the canonical [1, 1, cells, dim] form and written over those rows in place.
            if(rows.width != dim) {
                auto source_tt = realize_ggml_view(src0);
                GGML_ASSERT(source_tt->logical_shape().volume() == (uint64_t) rows.width * cells &&
                            "the store write-back source does not hold one segment per cell");
                ttnn::Tensor segment = ttnn::reshape(*source_tt, ttnn::Shape({1, 1, cells, rows.width}));
                if(segment.layout() != tt::tt_metal::Layout::TILE) {
                    segment = ttnn::to_layout(segment, tt::tt_metal::Layout::TILE);
                }
                if(segment.dtype() != ftype) {
                    segment = ttnn::typecast(segment, ftype);
                }
                const ttnn::Tensor row = ggml_metalium_row_unfold(ggml_metalium_rs_read_rows(folded, rows.first, cells));
                const uint32_t end = rows.offset + rows.width;
                const std::array<uint32_t, GGML_MAX_DIMS> step{1, 1, 1, 1};
                std::vector<ttnn::Tensor> parts;
                if(rows.offset != 0) {
                    parts.push_back(ggml_metalium_narrow_single_dim_or_slice(row, std::array<uint32_t, GGML_MAX_DIMS>{0, 0, 0, 0},
                        std::array<uint32_t, GGML_MAX_DIMS>{1, 1, cells, rows.offset}, step));
                }
                parts.push_back(std::move(segment));
                if(end != dim) {
                    parts.push_back(ggml_metalium_narrow_single_dim_or_slice(row, std::array<uint32_t, GGML_MAX_DIMS>{0, 0, 0, end},
                        std::array<uint32_t, GGML_MAX_DIMS>{1, 1, cells, dim}, step));
                }
                ggml_metalium_rs_write_rows(folded, rows, ggml_metalium_row_fold(ttnn::concat(parts, 3)));
                ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
                return;
            }

            // FAST PATH: src0 is the WKV7 region-2 (= view_1d(wkv_output)). Scatter it straight into the folded cache via
            // a single sub-tile kernel, with no flatten or fold. Restricted to the S==H==64, G==1 verbatim-face-copy case;
            // anything else falls through to the generic fold below.
            if(ggml_tensor* parent = src0->view_src) {
                if(parent->extra != nullptr) {
                    const uint32_t C  = (uint32_t)parent->ne[0];           // n_embd = S*H
                    const uint32_t S  = (C != 0) ? dim / C : 0;            // n_embd_s / n_embd = head_size
                    const uint32_t Hd = (S != 0) ? C / S : 0;             // head_count
                    const uint32_t SG = (C != 0) ? (uint32_t)(ggml_nelements(src0) / C) : 0;
                    const uint32_t G  = (S != 0) ? SG / S : 0;
                    const uint32_t T  = (uint32_t)parent->ne[1] - SG;     // region-2 row offset
                    const uint32_t ng = (C != 0) ? C / 32 : 0;
                    // Tested before the realize, which would rebuild a result held as rows in its flat form only to drop it.
                    const bool region2 = store->ne[1] == 1 && S == 64 && Hd == 64 && G == 1 && C % 1024 == 0 &&
                        metalium_row_held_rows(parent) == nullptr;
                    const std::shared_ptr<ttnn::Tensor> src_tt =
                        region2 ? realize_ggml_view(parent) : nullptr;    // wkv_output (already materialized)
                    const bool eligible = region2 &&
                        src_tt->dtype() == tt::tt_metal::DataType::BFLOAT16 &&
                        folded->row_folded->dtype() == tt::tt_metal::DataType::BFLOAT16;
                    if(eligible) {
                        ttggml::slice_write_region2_folded(*src_tt, *folded->row_folded, T, Hd, ng);
                        // The CPY result is the updated folded cache: carry the folded handle (tensor null) so the
                        // canonical shape check is skipped and consumers unfold on demand.
                        ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
                        return;
                    }
                }
            }

            // If src0 is a pure flatten of a [inner, R] source (the token-shift concat [n_embd, 2] -> [n_embd*2]), fold the
            // source directly into the cache layout with a single reshape, skipping the intermediate [dim] flatten.
            ggml_tensor* flat_src = src0->view_src;
            const bool direct_fold =
                flat_src != nullptr && src0->view_offs == 0 && ggml_is_contiguous(src0) &&
                ggml_nelements(src0) == ggml_nelements(flat_src) &&
                (uint64_t)ggml_nelements(flat_src) == (uint64_t)dim * cells && (dim % 32) == 0;
            // A contiguous whole-row range of a storage held as rows that is one range of held rows: the rows fold with the
            // same reshape, without the flat form the view would realize as.
            const std::shared_ptr<ttnn::Tensor> held_rows = flat_src != nullptr ? metalium_row_held_rows(flat_src) : nullptr;
            uint32_t held_first = 0, held_count = 0;
            if(!direct_fold && held_rows != nullptr && ggml_is_contiguous(src0) && (dim % 32) == 0 &&
               (uint64_t)ggml_nelements(src0) == (uint64_t)dim * cells) {
                const uint32_t width = held_rows->logical_shape()[3];
                const ggml_metalium_held_rows held{width, held_rows->logical_shape()[2],
                    static_cast<const ggml_tensor_extra_metalium *>(flat_src->extra)->held_rotation};
                const uint64_t off_e = metalium_view_offset_elements(flat_src, src0->view_offs);
                if(off_e % width == 0 && ((uint64_t)dim * cells) % width == 0) {
                    if(const std::optional<int64_t> first = ggml_metalium_held_first_row(held, (int64_t)(off_e / width),
                           (int64_t)((uint64_t)dim * cells / width))) {
                        held_first = (uint32_t)*first;
                        held_count = (uint32_t)((uint64_t)dim * cells / width);
                    }
                }
            }

            // gdn_prefill_io: a GATED_DELTA_NET result's FLOAT32 state rows written into the fold in place by one program
            if(held_count != 0 && flat_src->op == GGML_OP_GATED_DELTA_NET && rows.groups == 1 && held_first % 32 == 0 &&
               held_count % 32 == 0 && dim % 1024 == 0 && held_rows->dtype() == tt::tt_metal::DataType::FLOAT32 &&
               held_rows->layout() == tt::tt_metal::Layout::TILE && !held_rows->is_sharded() && ftype == tt::tt_metal::DataType::FLOAT32 &&
               folded->row_folded->layout() == tt::tt_metal::Layout::TILE && !folded->row_folded->is_sharded() &&
               held_rows->logical_shape()[3] % 32 == 0 && metalium_gdn_prefill_io_on(held_rows->device())) {
                const uint32_t pages_per_row = folded->row_folded->buffer()->num_pages() / folded->row_folded->logical_shape()[1];
                ttggml::gdn_state_rows_to_fold(*held_rows, held_first, held_count, *folded->row_folded, rows.first * pages_per_row);
                ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
                return;
            }

            // The gathered extra states (build_rs: rows past the ubatch's cells) arrive as a row-folded snapshot of exactly
            // the rows written: taken as they are, not unfolded.
            const ggml_tensor_extra_metalium * folded_source = src0->view_src == nullptr ? ggml_metalium_resolve_folded(src0) : nullptr;
            ttnn::Tensor folded_new;
            if(folded_source != nullptr && folded_source != folded) {
                folded_new = *folded_source->row_folded;
            } else if(direct_fold) {
                auto base_tt = realize_ggml_view(flat_src);          // [1,1,R,inner], no flatten
                folded_new = ttnn::reshape(*base_tt, ttnn::Shape({1, cells, dim / 32, 32}));  // -> dense fold
            } else if(held_count != 0) {
                const uint32_t width = held_rows->logical_shape()[3];
                const std::array<uint32_t, GGML_MAX_DIMS> rstart{0, 0, held_first, 0};
                const std::array<uint32_t, GGML_MAX_DIMS> rend{1, 1, held_first + held_count, width};
                const std::array<uint32_t, GGML_MAX_DIMS> rstep{1, 1, 1, 1};
                folded_new = ttnn::reshape(ggml_metalium_narrow_single_dim_or_slice(*held_rows, rstart, rend, rstep),
                    ttnn::Shape({1, cells, dim / 32, 32}));
            } else {
                // Any shape in GGML's flat order: the reshape keeps row-major order, so it is the CPU copy's flatten then
                // fold in one relayout, and a store allocated on the device takes any source layout the planner serves.
                auto source_tt = realize_ggml_view(src0);
                GGML_ASSERT(source_tt->logical_shape().volume() == (uint64_t) dim * cells &&
                            "the store write-back source does not hold one row per cell");
                folded_new = ttnn::reshape(*source_tt, ttnn::Shape({1, cells, dim / 32, 32}));
            }
            if(folded_new.dtype() != ftype) {
                folded_new = ttnn::typecast(folded_new, ftype);
            }
            // The planned rows, written in place (the store's buffer stays put).
            ggml_metalium_rs_write_rows(folded, rows, folded_new);

            // The CPY result is the updated folded store: the node takes the destination view's shape while the realized
            // source keeps its own, so a result carrying the source fails the post-op shape check; a row-folded result
            // skips it and a consumer unfolds on demand.
            ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
            return;
        }
    }

    // TODO: Check we are not writing into a view
    std::shared_ptr<ttnn::Tensor> res;
    if(std::optional<ttnn::Tensor> rows = metalium_head_view_rows(dst)) {
        res = std::make_shared<ttnn::Tensor>(std::move(*rows));
    } else {
        res = realize_ggml_view(src0);
    }
    if(!ggml_tt_tensors_shape_equal(dst, *res)) {
        res = std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(*res, dst));
    }
    if(ggml_metalium_admits_int_cast(src0->type, dst->type)) {
        // I32 is held UINT32: the cast reads and writes it as INT32 through ttnn::bitcast (the same bits). FLOAT32 ->
        // INT32 truncates toward zero (INT_MIN past the int32 range and for NaN, as x86 ggml-cpu does); INT32 -> FLOAT32
        // rounds to nearest even, exact below 2^24, tiled as every float result is.
        if(dst->type == GGML_TYPE_I32) {
            res = std::make_shared<ttnn::Tensor>(ttnn::bitcast(
                ttnn::typecast(*res, tt::tt_metal::DataType::INT32), tt::tt_metal::DataType::UINT32));
        } else {
            const ttnn::Tensor as_int32 = res->dtype() == tt::tt_metal::DataType::UINT32
                ? ttnn::bitcast(*res, tt::tt_metal::DataType::INT32) : *res;
            ttnn::Tensor cast = ttnn::typecast(as_int32, tt::tt_metal::DataType::FLOAT32);
            res = std::make_shared<ttnn::Tensor>(
                cast.layout() == tt::tt_metal::Layout::TILE ? std::move(cast) : ttnn::tilize_with_zero_padding(cast));
        }
    } else {
        // A copy into a persistent leaf lands in the leaf's dtype (FLOAT32 for an F32 state held plain), any other in its type's
        // (in the precise mode the tensor's own, FLOAT32 for F32 and F16).
        const ggml_tensor * leaf = metalium_persistent_leaf(dst);
        const tt::tt_metal::DataType result_type = leaf != nullptr && leaf->type == dst->type
            ? ggml2tt_type_for_tensor(leaf, res->device()->arch())
            : ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(dst, res->device()->arch())
                                           : ggml2tt_type(dst->type, res->device()->arch());
        if(res->dtype() != result_type) {
            res = std::make_shared<ttnn::Tensor>(ttnn::typecast(*res, result_type));
        }
    }
    if(dst->op == GGML_OP_CPY) {
        auto* src1 = dst->src[1];
        GGML_ASSERT(src1 != NULL);
        GGML_ASSERT(src1->extra != NULL);
        ggml_tensor_extra_metalium* src1_meta = (ggml_tensor_extra_metalium*)src1->extra;
        // A CPY straight into the root it persisted is stored once: a second store would adopt `res` under capture over
        // the anchor the persist just wrote.
        if(!metalium_persist_inplace_view(dst, res) || src1 != dst->view_src) {
            ggml_metalium_store_tensor(src1_meta, res);
        }
    }

    // TODO: Type cast to the appropriate type
    ggml_metalium_store_tensor(dst_meta, res);
}

std::optional<ttnn::operations::unary::EltwiseUnaryWithParam> ggml_unary_to_tt_activation(const ggml_tensor * u) {
    if (u == nullptr) {
        return std::nullopt;
    }
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    using ttnn::operations::unary::VecMode;
    if (u->op == GGML_OP_SQR) {
        return EltwiseUnaryWithParam(UnaryOpType::SQUARE);
    }
    if (u->op != GGML_OP_UNARY) {
        return std::nullopt;
    }
    switch (ggml_get_unary_op(u)) {
        case GGML_UNARY_OP_ABS:         return EltwiseUnaryWithParam(UnaryOpType::ABS);
        case GGML_UNARY_OP_SGN:         return EltwiseUnaryWithParam(UnaryOpType::SIGN);
        case GGML_UNARY_OP_NEG:         return EltwiseUnaryWithParam(UnaryOpType::NEG);
        case GGML_UNARY_OP_TANH:        return EltwiseUnaryWithParam(UnaryOpType::TANH, static_cast<float>(false));
        case GGML_UNARY_OP_ELU:         return EltwiseUnaryWithParam(UnaryOpType::ELU, 1.0f);
        case GGML_UNARY_OP_RELU:        return EltwiseUnaryWithParam(UnaryOpType::RELU);
        case GGML_UNARY_OP_SIGMOID:     return EltwiseUnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(VecMode::RC), static_cast<float>(false)});
        case GGML_UNARY_OP_SILU:        return EltwiseUnaryWithParam(UnaryOpType::SILU);
        case GGML_UNARY_OP_HARDSWISH:   return EltwiseUnaryWithParam(UnaryOpType::HARDSWISH);
        case GGML_UNARY_OP_HARDSIGMOID: return EltwiseUnaryWithParam(UnaryOpType::HARDSIGMOID);
        case GGML_UNARY_OP_EXP:         return EltwiseUnaryWithParam(UnaryOpType::EXP, static_cast<float>(false));
        case GGML_UNARY_OP_GELU_ERF:    return EltwiseUnaryWithParam(UnaryOpType::GELU, 0.0f);
        default:                        return std::nullopt;
    }
}

static bool ggml_backend_metalium_activations(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst, ggml_unary_op op) {
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto src_tensor = realize_ggml_view(src0);

    // The op a fusion would run for this node.
    if (const auto act = ggml_unary_to_tt_activation(dst)) {
        ggml_metalium_store_tensor(dst_meta, ttnn::unary_chain(*src_tensor, {*act}));
        return true;
    }

    ttnn::Tensor ret;
    switch (op) {
        case GGML_UNARY_OP_GELU:
            // ggml's GELU is the tanh form
            ret = ttnn::gelu(*src_tensor, ttnn::operations::unary::GeluVariant::TANH);
            break;
        case GGML_UNARY_OP_GELU_QUICK: {
            // ggml's GELU_QUICK is x*sigmoid(1.702x); the product keeps x exact where the sigmoid saturates
            using ttnn::operations::unary::EltwiseUnaryWithParam;
            using ttnn::operations::unary::UnaryOpType;
            using ttnn::operations::unary::VecMode;
            const ttnn::Tensor gate = ttnn::unary_chain(*src_tensor,
                {EltwiseUnaryWithParam(UnaryOpType::MUL_UNARY_SFPU, 1.702f),
                 EltwiseUnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(VecMode::RC), static_cast<float>(false)})});
            ret = ttnn::multiply(*src_tensor, gate);
            break;
        }
        case GGML_UNARY_OP_STEP:
            // TODO: Make sure the resulting data type matches the input
            ret = ttnn::typecast(ttnn::gtz(*src_tensor), ggml2tt_type(dst->type, src_tensor->device()->arch()));
            break;
        case GGML_UNARY_OP_ROUND: {
            // ggml rounds half away from zero; ttnn::round rounds half to even. trunc(x) + sign(x) where |frac(x)| >= 0.5,
            // else trunc(x): every step exact, and the comparison is false for NaN and infinities, which keep trunc(x).
            const ttnn::Tensor whole = ttnn::trunc(*src_tensor);
            ret = ttnn::where(ttnn::ge(ttnn::abs(ttnn::frac(*src_tensor)), 0.5f),
                              ttnn::add(whole, ttnn::sign(*src_tensor)), whole);
            break;
        }
        case GGML_UNARY_OP_SOFTPLUS: {
            // ggml: x > 20 ? x : log(1 + exp(x)); ttnn's (beta, threshold) form with beta 1 is the same cut. The SFPU
            // kernel built for a non-FLOAT32 operand drops the residual for |x| > 5, so softplus(x) = 0 for every x < -5
            // where the true value is (0, 0.0067]; a narrower operand is widened to FLOAT32 and cast back.
            const tt::tt_metal::DataType operand_type = src_tensor->dtype();
            const bool widen = operand_type != tt::tt_metal::DataType::FLOAT32;
            ret = ttnn::softplus(widen ? ttnn::typecast(*src_tensor, tt::tt_metal::DataType::FLOAT32) : *src_tensor,
                                 1.0f, 20.0f);
            if (widen) {
                ret = ttnn::typecast(ret, operand_type);
            }
            break;
        }
        default:
            return false;
    }
    ggml_metalium_store_tensor(dst_meta, std::move(ret));
    return true;
}
static void ggml_backend_metalium_leaky_relu(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst) {
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    auto src_tensor = realize_ggml_view(src0);

    float negative_slope;
    GGML_ASSERT(dst->op_params != NULL);
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    ggml_metalium_store_tensor(dst_meta, ttnn::leaky_relu(*src_tensor, negative_slope));
}
// A mixed FLOAT32 / BFLOAT16 pair is widened to FLOAT32: binary_ng reads the FLOAT32 operand as TF32 on the FPU,
// ttnn::concat refuses mixed dtypes, and on Wormhole a fused activation over a mixed multiply returns inf. Widening
// changes no BFLOAT16 value.
static void metalium_widen_mixed_float_pair(ttnn::Tensor & a, ttnn::Tensor & b)
{
    if((a.dtype() == tt::tt_metal::DataType::FLOAT32) == (b.dtype() == tt::tt_metal::DataType::FLOAT32)) {
        return;
    }
    for(ttnn::Tensor * t : {&a, &b}) {
        if(t->dtype() == tt::tt_metal::DataType::BFLOAT16) {
            *t = ttnn::typecast(*t, tt::tt_metal::DataType::FLOAT32);
        }
    }
}

void metalium_widen_mixed_float_pair(std::shared_ptr<ttnn::Tensor> & a, std::shared_ptr<ttnn::Tensor> & b)
{
    if((a->dtype() == tt::tt_metal::DataType::FLOAT32) == (b->dtype() == tt::tt_metal::DataType::FLOAT32)) {
        return;
    }
    ttnn::Tensor wa = *a, wb = *b;
    metalium_widen_mixed_float_pair(wa, wb);
    a = std::make_shared<ttnn::Tensor>(std::move(wa));
    b = std::make_shared<ttnn::Tensor>(std::move(wb));
}

// A marked SWIGLU consumer takes its operand as FLOAT32. The count of widening typecasts is the device tests' check
// that a graph takes exactly the expected ones.
static std::atomic<size_t> g_swiglu_f32_widen_count{0};

extern "C" size_t ggml_backend_metalium_swiglu_f32_widen_count(void);
extern "C" size_t ggml_backend_metalium_swiglu_f32_widen_count(void) {
    return g_swiglu_f32_widen_count.load();
}

ttnn::Tensor metalium_in_handoff_layout(const ttnn::Tensor & operand, const tt::tt_metal::MemoryConfig & layout)
{
    if(operand.memory_config() == layout) {
        g_l1_handoff_counts[1]++;
        return operand;
    }
    return ttnn::to_memory_config(operand, layout);
}

// The operands of an elementwise L1 handoff producer (an ADD, a split GLU): an operand that is an L1 handoff is read in
// place and the other is brought into its shards, so the program runs on one layout and leaves its result there; with
// neither a handoff both come from DRAM as usual.
static void metalium_l1_handoff_operands(const ggml_tensor * src_a, const ggml_tensor * src_b, ttnn::Tensor & a, ttnn::Tensor & b)
{
    a = *realize_ggml_handoff(src_a);
    b = *realize_ggml_handoff(src_b);
    const auto in_l1 = [](const ttnn::Tensor & t) {
        return t.is_sharded() && t.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    };
    if(!in_l1(a) && !in_l1(b)) {
        return;
    }
    const tt::tt_metal::MemoryConfig layout = in_l1(a) ? a.memory_config() : b.memory_config();
    a = metalium_in_handoff_layout(a, layout);
    b = metalium_in_handoff_layout(b, layout);
}

static ttnn::Tensor metalium_swiglu_f32_operand(const ggml_tensor * source, const ttnn::Tensor & realized) {
    if(realized.dtype() == tt::tt_metal::DataType::FLOAT32) {
        return realized;
    }
    if(ggml_metalium_swiglu_f32_producer_stores_f32(source)) {
        metalium_log_once(fmt::format(
            "SWIGLU F32 operand {} '{}' arrived narrower than FLOAT32 from a lowering that stores FLOAT32 under the mark; widened",
            ggml_op_name(source->op), source->name));
    }
    g_swiglu_f32_widen_count.fetch_add(1);
    return ttnn::typecast(realized, tt::tt_metal::DataType::FLOAT32);
}

// A weight vector's FLOAT32 copy from its last whole upload, in the shape and layout of `stored`: written into the
// existing copy when there is one, since a captured trace holds its address; never under capture.
void metalium_f32_vector_exact_fill(ggml_tensor_extra_metalium * meta, const ttnn::Tensor & stored)
{
    GGML_ASSERT(!g_metalium_trace_capturing && "an F32 vector copy is written outside trace capture");
    const tt::tt_metal::TensorSpec spec(stored.logical_shape(), tt::tt_metal::TensorLayout(
        tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(stored.layout()), ttnn::DRAM_MEMORY_CONFIG));
    ttnn::Tensor fresh = ttnn::Tensor::from_vector(std::vector<float>(meta->f32_vector_shadow), spec, stored.device());
    if(meta->f32_vector_exact == nullptr) {
        meta->f32_vector_exact = std::make_shared<ttnn::Tensor>(std::move(fresh));
        return;
    }
    ttnn::copy(fresh, *meta->f32_vector_exact);
}

// An operand of an index operand as FLOAT32: a weight vector at its uploaded values (its FLOAT32 copy, made on a graph's
// first pass, which runs eagerly), any other operand widened. A vector without its upload's values widens its device copy.
static std::shared_ptr<ttnn::Tensor> metalium_index_f32_operand(const ggml_tensor * source, std::shared_ptr<ttnn::Tensor> realized)
{
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(source->extra);
    const bool weight_vector = source->op == GGML_OP_NONE && source->view_src == nullptr && source->type == GGML_TYPE_F32 &&
        ggml_is_vector(source) && source->buffer != nullptr &&
        ggml_backend_buffer_get_usage(source->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    // a vector split at upload widens its own shard (its FLOAT32 copy would be the whole vector on every chip)
    if(weight_vector && !meta->is_tp_split() && realized->dtype() != tt::tt_metal::DataType::FLOAT32 && !meta->f32_vector_shadow.empty()) {
        if(meta->f32_vector_exact == nullptr && !g_metalium_trace_capturing) {
            metalium_f32_vector_exact_fill(meta, *realized);
        }
        if(meta->f32_vector_exact != nullptr) {
            return meta->f32_vector_exact;
        }
    }
    if(realized->dtype() == tt::tt_metal::DataType::FLOAT32) {
        return realized;
    }
    return std::make_shared<ttnn::Tensor>(ttnn::typecast(*realized, tt::tt_metal::DataType::FLOAT32));
}

std::shared_ptr<ttnn::Tensor> ggml_metalium_index_f32_operand(const ggml_tensor * source, std::shared_ptr<ttnn::Tensor> realized)
{
    return metalium_index_f32_operand(source, std::move(realized));
}

// Whether an ADD's result is the input of an RMS_NORM of the same split (the residual sum a pre-norm reads): its
// statistics program can then add it and leave the norm its row statistics.
static bool metalium_add_feeds_rms_norm(ggml_backend_metalium_context * ctx, const ggml_tensor * add)
{
    const std::vector<ggml_tensor *> * readers = ctx->compiler != nullptr ? ctx->compiler->readersOf(add) : nullptr;
    if(readers == nullptr) {
        return false;
    }
    for(const ggml_tensor * reader : *readers) {
        if(reader->op == GGML_OP_RMS_NORM && reader->src[0] == add && ggml_are_same_shape(reader, add)) {
            return true;
        }
    }
    return false;
}

// The norm a residual ADD's sum feeds, for the one-pass wide norm: the RMS_NORM reader's eps and, where that norm's only
// reader is a MUL by a [n] weight, the weight node. False where no RMS_NORM of the sum's shape reads it.
static bool metalium_add_norm_site(ggml_backend_metalium_context * ctx, const ggml_tensor * add, float * eps,
                                   const ggml_tensor ** weight)
{
    const std::vector<ggml_tensor *> * readers = ctx->compiler != nullptr ? ctx->compiler->readersOf(add) : nullptr;
    if(readers == nullptr) {
        return false;
    }
    for(const ggml_tensor * norm : *readers) {
        if(norm->op != GGML_OP_RMS_NORM || norm->src[0] != add || !ggml_are_same_shape(norm, add)) {
            continue;
        }
        std::memcpy(eps, norm->op_params, sizeof(float));
        *weight = nullptr;
        const std::vector<ggml_tensor *> * norm_readers = ctx->compiler->readersOf(norm);
        if(norm_readers != nullptr && norm_readers->size() == 1) {
            const ggml_tensor * mul = norm_readers->front();
            const ggml_tensor * w = mul->op != GGML_OP_MUL ? nullptr : mul->src[0] == norm ? mul->src[1] : mul->src[0];
            if(w != nullptr && w->ne[0] == norm->ne[0] && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) {
                *weight = w;
            }
        }
        return true;
    }
    return false;
}

static void ggml_backend_metalium_bin_op(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst, ggml_op op) {
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    if(op == GGML_OP_MUL && ggml_metalium_hc_streams_mul(ctx, dst)) {
        return;
    }

    std::shared_ptr<ttnn::Tensor> src_tensor0;
    std::shared_ptr<ttnn::Tensor> src_tensor1;
    if(op == GGML_OP_ADD && metalium_l1_handoff_of(ctx, dst).has_value()) {
        ttnn::Tensor a;
        ttnn::Tensor b;
        metalium_l1_handoff_operands(src0, src1, a, b);
        src_tensor0 = std::make_shared<ttnn::Tensor>(std::move(a));
        src_tensor1 = std::make_shared<ttnn::Tensor>(std::move(b));
    } else {
        src_tensor0 = realize_ggml_view(src0);
        src_tensor1 = realize_ggml_view(src1);
    }

    const bool preserve_swiglu_f32 =
        dst_meta->swiglu_f32 && ggml_metalium_swiglu_f32_affine_op(op);
    const bool index_f32 = ctx->index_f32_operands.count(dst) != 0;
    const auto output_dtype = preserve_swiglu_f32 || index_f32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
        : std::optional<const tt::tt_metal::DataType>{};
    if (preserve_swiglu_f32) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::swiglu_f32);
        src_tensor0 = std::make_shared<ttnn::Tensor>(metalium_swiglu_f32_operand(src0, *src_tensor0));
        src_tensor1 = std::make_shared<ttnn::Tensor>(metalium_swiglu_f32_operand(src1, *src_tensor1));
    } else if (index_f32) {
        src_tensor0 = metalium_index_f32_operand(src0, src_tensor0);
        src_tensor1 = metalium_index_f32_operand(src1, src_tensor1);
    }
    if(op == GGML_OP_ADD || op == GGML_OP_SUB || op == GGML_OP_MUL || op == GGML_OP_DIV) {
        metalium_widen_mixed_float_pair(src_tensor0, src_tensor1);
    }
    // The precise mode adds and subtracts BFLOAT16 operands in FLOAT32 and rounds the result once, as ggml does: the BF16
    // FPU sum rounds differently.
    if(ggml_metalium_precise_mode() && (op == GGML_OP_ADD || op == GGML_OP_SUB) && !output_dtype.has_value() &&
       !metalium_l1_handoff_of(ctx, dst).has_value() && src_tensor0->dtype() == tt::tt_metal::DataType::BFLOAT16 &&
       src_tensor1->dtype() == tt::tt_metal::DataType::BFLOAT16) {
        const ttnn::Tensor a = ttnn::typecast(*src_tensor0, tt::tt_metal::DataType::FLOAT32);
        const ttnn::Tensor b = ttnn::typecast(*src_tensor1, tt::tt_metal::DataType::FLOAT32);
        ggml_metalium_store_handoff(ctx, dst, ttnn::typecast(op == GGML_OP_ADD ? ttnn::add(a, b) : ttnn::subtract(a, b),
                                                             tt::tt_metal::DataType::BFLOAT16));
        return;
    }
    // A FLOAT32 multiply names its FLOAT32 result like the other FLOAT32 paths.
    const std::optional<const tt::tt_metal::DataType> multiply_dtype = output_dtype.has_value() ? output_dtype
        : src_tensor0->dtype() == tt::tt_metal::DataType::FLOAT32
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
            : std::optional<const tt::tt_metal::DataType>{};

    std::shared_ptr<ttnn::Tensor> ret;
    switch(op) {
        case GGML_OP_ADD:
            if(!output_dtype.has_value() && !metalium_l1_handoff_of(ctx, dst).has_value() && metalium_add_feeds_rms_norm(ctx, dst)) {
                float norm_eps = 0.0f;
                const ggml_tensor * weight_node = nullptr;
                if(metalium_add_norm_site(ctx, dst, &norm_eps, &weight_node)) {
                    std::optional<const ttnn::Tensor> weight;
                    if(weight_node != nullptr) {
                        const std::shared_ptr<ttnn::Tensor> w = realize_ggml_view(weight_node);
                        if(w != nullptr && w->dtype() == src_tensor0->dtype()) {
                            weight.emplace(*w);
                        }
                    }
                    if(weight_node == nullptr || weight.has_value()) {
                        if(std::optional<ttnn::Tensor> sum = ggml_metalium_rms_norm_wide_add_norm(ctx->device, *src_tensor0,
                                                                                                  *src_tensor1, norm_eps, weight)) {
                            ret = std::make_shared<ttnn::Tensor>(std::move(*sum));
                            break;
                        }
                    }
                }
                if(std::optional<ttnn::Tensor> sum = ggml_metalium_rms_norm_wide_add(ctx->device, *src_tensor0, *src_tensor1)) {
                    ret = std::make_shared<ttnn::Tensor>(std::move(*sum));
                    break;
                }
            }
            ret = std::make_shared<ttnn::Tensor>(ttnn::add(*src_tensor0, *src_tensor1, output_dtype));
            break;
        case GGML_OP_MUL:
            ret = std::make_shared<ttnn::Tensor>(ttnn::multiply(*src_tensor0, *src_tensor1, multiply_dtype));
            break;
        case GGML_OP_SUB:
            ret = std::make_shared<ttnn::Tensor>(ttnn::subtract(*src_tensor0, *src_tensor1));
            break;
        case GGML_OP_DIV:
            ret = std::make_shared<ttnn::Tensor>(ttnn::divide(*src_tensor0, *src_tensor1));
            break;
        default:
            GGML_ASSERT(false && "Unsupported binary operation");
    }
    if (preserve_swiglu_f32 || index_f32) {
        GGML_ASSERT(ret->dtype() == tt::tt_metal::DataType::FLOAT32);
    }
    ggml_metalium_store_handoff(ctx, dst, std::move(*ret));
}

void ggml_metalium_run_binary(ggml_backend_metalium_context * ctx, struct ggml_tensor * node)
{
    ggml_backend_metalium_bin_op(ctx, node, node->op);
}

bool ggml_metalium_trace_capturing() {
    return g_metalium_trace_capturing;
}

// A slot vector [1, k, T] as [1, 1, T, k]: the 2-D [k, T] tensor a RESHAPE of it reads where it is one, else its realized
// [1, T, k, 1] reshaped.
static ttnn::Tensor metalium_slot_values(const ggml_tensor * v)
{
    const ttnn::Shape shape({1, 1, static_cast<uint32_t>(v->ne[2]), static_cast<uint32_t>(v->ne[1])});
    const ggml_tensor * source = v->op == GGML_OP_RESHAPE ? v->src[0] : nullptr;
    if(source != nullptr && source->ne[0] == v->ne[1] && source->ne[1] == v->ne[2] && source->ne[2] == 1 && source->ne[3] == 1 &&
       ggml_is_contiguous(source)) {
        const std::shared_ptr<ttnn::Tensor> plain = realize_ggml_view(source);
        if(plain->logical_shape() == shape && plain->layout() == tt::tt_metal::Layout::TILE) {
            return *plain;
        }
    }
    return ttnn::reshape(*realize_ggml_view(v), shape);
}

ttnn::Tensor ggml_metalium_moe_slot_coefficients(const ggml_tensor * weights, const ggml_tensor * factor)
{
    using tt::tt_metal::DataType;
    const ttnn::Tensor w = metalium_slot_values(weights);
    if(factor != nullptr) {
        return ttnn::multiply(w, metalium_slot_values(factor), std::optional<const DataType>(DataType::FLOAT32));
    }
    return w.dtype() == DataType::FLOAT32 ? w : ttnn::typecast(w, DataType::FLOAT32);
}

// out[t] = sum_q c[t, q] D[t k + q] as one batched matmul over tile rows of 32 tokens: [Tpad / 32, 32, 32 k] by the rows
// [Tpad / 32, 32 k, N] (row i of tile row b is token 32 b + i, its slots the rows 32 k b + i k + q). The left operand is
// (c @ expand) * mask: expand [k, 32 k] copies coefficient q to the columns j with j mod k = q, mask [32, 32 k] keeps of
// row i the columns j with j / k = i. HiFi4 into an FP32 destination: each product exact, the k sums in FP32, one
// rounding to `dtype`. The coefficients' tile padding is zeroed first and the rows past T k are zero, so no padding lane
// reaches a token's sum.
ttnn::Tensor ggml_metalium_moe_combine_slot_rows(const ggml_metalium_slot_rows & slot_rows, const ttnn::Tensor & coefficients,
                                                 tt::tt_metal::DataType dtype, const std::optional<ttnn::Tensor> & bias)
{
    using tt::tt_metal::DataType;
    const uint32_t side = static_cast<uint32_t>(ggml_metalium_tile_side);
    const uint32_t tokens = slot_rows.tokens, k = slot_rows.k;
    const uint32_t padded = (tokens + side - 1) / side * side, blocks = padded / side;
    const uint32_t k_padded = (k + side - 1) / side * side;
    const uint32_t width = slot_rows.rows->logical_shape()[3];
    GGML_ASSERT(coefficients.logical_shape() == ttnn::Shape({1, 1, tokens, k}) &&
                slot_rows.rows->logical_shape() == ttnn::Shape({1, 1, padded * k, width}) &&
                "metalium: the weighted slot sum's coefficients or rows are not the node's");
    const ttnn::WormholeComputeKernelConfig config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    const ttnn::Tensor c = ttnn::fill_implicit_tile_padding(coefficients, ggml_metalium_pad_value{0.0f})
        .reshape(ttnn::Shape({1, 1, padded, k_padded}), ttnn::Shape({1, 1, padded, k_padded}));
    const ttnn::Tensor spread = ttnn::operations::matmul::matmul(c, *slot_rows.expand, false, false, std::nullopt, DataType::FLOAT32,
                                                                 std::nullopt, std::nullopt, config);
    const ttnn::Tensor select = ttnn::multiply(spread.reshape(ttnn::Shape({1, blocks, side, side * k})), *slot_rows.mask,
                                               std::optional<const DataType>(DataType::FLOAT32));
    const ttnn::Tensor rows = slot_rows.rows->reshape(ttnn::Shape({1, blocks, side * k, width}));
    // a bias row reaches every row of the tile row: only token 0 is real at one token, the padding rows are cut below
    GGML_ASSERT((!bias.has_value() || tokens == 1) && "metalium: a slot sum's bias row needs one token");
    const ttnn::Tensor sums = bias.has_value()
        ? ttnn::operations::matmul::linear(select, rows, *bias, false, false, std::nullopt, dtype, std::nullopt, std::nullopt, config)
        : ttnn::operations::matmul::matmul(select, rows, false, false, std::nullopt, dtype, std::nullopt, std::nullopt, config);
    return sums.reshape(ttnn::Shape({1, 1, tokens, width}), ttnn::Shape({1, 1, padded, width}));
}

// The tiles the SET predicate prices ttnn::update_cache's circular buffers at: the operands' device storage types (an F32
// leaf under the residency contract stays FLOAT32), and no compute config. Admission and dispatch read the same value.
static ggml_metalium_update_cache_tiles metalium_update_cache_tiles(const ggml_tensor * set, tt::ARCH arch)
{
    return {static_cast<uint32_t>(tt::tt_metal::tile_size(ggml2tt_type_for_tensor(set->src[0], arch))),
            static_cast<uint32_t>(tt::tt_metal::tile_size(ggml2tt_type_for_tensor(set->src[1], arch))),
            /*fp32_dest_acc=*/false};
}

static void ggml_backend_metalium_set(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor_extra_metalium* src0_meta = (ggml_tensor_extra_metalium*)dst->src[0]->extra;

    int32_t params[5];
    memcpy(params, dst->op_params, sizeof(params));
    const bool inplace = params[4] != 0;
    const uint64_t l1_budget = metalium_l1_budget_bytes(*ctx->device);
    if(ggml_metalium_set_refusal(dst, l1_budget, metalium_update_cache_tiles(dst, ctx->device->arch())) != nullptr) {
        std::shared_ptr<ttnn::Tensor> target = realize_ggml_view(dst->src[0]);
        std::shared_ptr<ttnn::Tensor> source = realize_ggml_view(dst->src[1]);
        metalium_widen_mixed_float_pair(target, source);
        GGML_ASSERT(target->dtype() == source->dtype() &&
                    (source->dtype() == tt::tt_metal::DataType::BFLOAT16 || source->dtype() == tt::tt_metal::DataType::FLOAT32) &&
                    "the box write moves rows of one float dtype");
        // supports_op admitted the box write at both float element sizes, whose row rules are those of DRAM-interleaved
        // operands
        ggml_metalium_set_box box;
        GGML_ASSERT(ggml_metalium_set_box_refusal(dst, l1_budget, tt::tt_metal::hal::get_dram_alignment(),
                                                  source->element_size(), &box) == nullptr);
        for(std::shared_ptr<ttnn::Tensor> * operand : {&target, &source}) {
            const tt::tt_metal::MemoryConfig & memory = (*operand)->memory_config();
            if(memory.buffer_type() != tt::tt_metal::BufferType::DRAM ||
               memory.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
                *operand = std::make_shared<ttnn::Tensor>(ttnn::to_memory_config(**operand, ttnn::DRAM_MEMORY_CONFIG));
            }
        }
        ttsl::SmallVector<uint32_t> begins(GGML_MAX_DIMS), ends(GGML_MAX_DIMS), step(GGML_MAX_DIMS, 1);
        for(int dim = 0; dim < GGML_MAX_DIMS; dim++) {
            begins[GGML_MAX_DIMS - 1 - dim] = (uint32_t) box.begin[dim];
            ends[GGML_MAX_DIMS - 1 - dim] = (uint32_t) (box.begin[dim] + dst->src[1]->ne[dim]);
        }
        // slice_write untilizes a TILE output into a ROW_MAJOR copy, writes the copy and hands it back re-tilized in
        // `result`, but writes a ROW_MAJOR output in place: a ROW_MAJOR destination is tilized first, so src0's buffer is
        // not written. The in-place form copies the result into src0's buffer, whose address a trace may hold.
        ttnn::Tensor result = target->layout() == tt::tt_metal::Layout::TILE
            ? *target
            : ttnn::to_layout(*target, tt::tt_metal::Layout::TILE);
        ttnn::experimental::slice_write(*source, result, begins, ends, step);
        if(inplace) {
            GGML_ASSERT(src0_meta->tensor != nullptr && "the in-place box write needs the destination's device tensor");
            if(result.dtype() != src0_meta->tensor->dtype()) {
                result = ttnn::typecast(result, src0_meta->tensor->dtype());
            }
            ttnn::copy(result, *src0_meta->tensor);
            ggml_metalium_store_tensor(dst_meta, src0_meta->tensor);
        } else {
            ggml_metalium_store_tensor(dst_meta, std::move(result));
        }
        return;
    }

    // a vector written whole into one row of a stored matrix whose width keeps the update_cache program inside L1
    const uint32_t row = params[3] / dst->src[0]->nb[1];
    // update_cache writes into the cache it is given and returns it: the in-place form writes src0's tensor, the other a
    // copy of it. A matrix cache has one batch.
    ttnn::Tensor cache = inplace ? *src0_meta->tensor
                                 : ttnn::clone(*src0_meta->tensor, std::nullopt, std::nullopt, std::nullopt);
    std::shared_ptr<ttnn::Tensor> result = std::make_shared<ttnn::Tensor>(
        ttnn::update_cache(cache, *realize_ggml_view(dst->src[1]), row, 0));
    ggml_metalium_store_tensor(dst_meta, result);
    if(inplace) {
        ggml_metalium_store_tensor(src0_meta, result);
    }
}
static void ggml_backend_metalium_clamp(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    float data[2];
    memcpy(data, dst->op_params, sizeof(data));
    auto [min, max] = std::to_array(data);

    auto t = realize_ggml_view(dst->src[0]);
    ggml_metalium_store_tensor(dst_meta, ttnn::clamp(*t, min, max));
}

static void ggml_backend_metalium_scale(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    std::array<float, 2> params;
    memcpy(params.data(), dst->op_params, sizeof(params));
    auto [scale, bias] = params;

    // Row-folded recurrent store in-place scale (the build_rs state clear: scale the row of the cell that starts a
    // sequence by 0). Scaling is element-wise so it commutes with the fold: the planned rows are scaled in the folded
    // layout and written back in place (the whole one-row store, or the row range of a store of several rows, never the
    // whole of one, whose other cells hold live states). A view of a persistent leaf the store's rows do not take goes
    // through the row scatter.
    const bool view_write = metalium_view_write_takes(dst);
    if(ggml_tensor_extra_metalium* folded = view_write ? nullptr : ggml_metalium_resolve_folded(dst->src[0])) {
        const ggml_tensor * store = metalium_rs_root(dst->src[0]);
        GGML_ASSERT(store != nullptr);
        const ggml_metalium_rs_row_plan rows = ggml_metalium_rs_plan_rows(dst->src[0], store);
        // One range of whole rows (a grouped or segment clear is refused by supports_op).
        GGML_ASSERT(rows.ok && rows.groups == 1 && rows.width == store->ne[0]);
        if(rows.count != 0) {
            const ttnn::Tensor range = ggml_metalium_rs_read_rows(folded, rows.first, rows.count);
            ttnn::Tensor scaled = (bias == 0.f)
                ? ttnn::multiply(range, scale)
                : ttnn::add(ttnn::multiply(range, scale, std::nullopt, ttnn::L1_MEMORY_CONFIG), bias,
                      std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            const tt::tt_metal::DataType ftype = folded->row_folded->dtype();
            if(scaled.dtype() != ftype) { scaled = ttnn::typecast(scaled, ftype); }
            ggml_metalium_rs_write_rows(folded, rows, scaled);
        }
        // The clear's result is the cleared folded store, as the write-back's is: a row-folded result skips the post-op
        // shape check and a consumer unfolds on demand. Building the canonical unfold here would pad the store's one row
        // to 32.
        ggml_metalium_store_row_folded(dst_meta, folded->row_folded);
        return;
    }

    auto t = realize_ggml_view(dst->src[0]);
    ttnn::Tensor res;
    if(bias == 0.f) {
        res = ttnn::multiply(*t, scale);
    }
    else {
        res = ttnn::add(ttnn::multiply(*t, scale, std::nullopt, ttnn::L1_MEMORY_CONFIG), bias,
            std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
    }
    if(view_write) {
        metalium_write_view(ctx, dst, std::make_shared<ttnn::Tensor>(std::move(res)));
        return;
    }
    ggml_metalium_store_tensor(dst_meta, std::move(res));
    metalium_persist_inplace_view(dst, dst_meta->tensor);
}

static bool ggml_backend_metalium_can_get_rows(const struct ggml_tensor * dst, ggml_backend_dev_t device, tt::ARCH arch, const ggml_metalium_admission & admission)
{
    const ggml_tensor *idxs = dst->src[1];
    // A gather of whole rows of a recurrent store by cell index: the whole store, an I32 index vector.
    if(const std::optional<bool> held = metalium_rs_store_admission(dst, dst->src[0], device)) {
        if(!*held) {
            return false;
        }
        const ggml_tensor * src = dst->src[0];
        const ggml_tensor * store = ggml_metalium_storage_leaf(src);
        const bool whole_store = src->ne[0] == store->ne[0] && src->ne[1] == store->ne[1] && src->ne[2] == 1 && src->ne[3] == 1;
        return (whole_store && idxs->type == GGML_TYPE_I32 && ggml_n_dims(idxs) == 1) ||
            metalium_rs_reject(dst, "the gather takes the whole store by an I32 index vector");
    }
    // effectively a no-op
    if(idxs->ne[0] == 1 && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 && ggml_n_dims(dst->src[0]) == 1) {
        return true;
    }

    // An I32 table (held UINT32) is gathered exactly in the one-column form alone: ttnn::gather copies the elements it
    // picks. Any other integer form keeps the CPU.
    const ggml_tensor* src = dst->src[0];
    if(is_integer_type(src->type)) {
        const ggml_metalium_router_policy policy =
            metalium_router_policy(*((ggml_backend_metalium_device_context *) device->context)->device);
        if(src->type == GGML_TYPE_I32 && ggml_metalium_batched_gather_refusal(policy, src, idxs) == nullptr) {
            return true;
        }
        return metalium_gather_reject(dst, "an integer table has no device gather outside the one-column form");
    }

    // A block-float table the row gather did not take stays on the CPU for the reason it gave: ttnn::tosa::gather
    // tile-pads its source through fill_pad, which has no block-float form. A resident leaf held in a store that is not its
    // type's exact dequantization is refused, and the CPU gather that then reads it reads the re-quantized readback of that
    // store, so the defect is reported once per table.
    if(ggml_metalium_block_float_type(src->type)) {
        const ggml_metalium_store store = ggml_metalium_tensor_store(src);
        const char * reason = ggml_metalium_row_gather_refusal(dst, store);
        if(reason != nullptr && metalium_resident_leaf(src) && !ggml_metalium_store_exact(src->type, store)) {
            metalium_log_once(fmt::format("GET_ROWS over '{}' is gathered by the CPU from a re-quantized readback of its {} store "
                "(inexact): keep the table on the host (-ot) for its exact rows", src->name, ggml_metalium_store_name(store)));
        }
        return metalium_gather_reject(dst, reason != nullptr ? reason : "the row gather refused the table on this architecture");
    }

    // One index row per (ne2, ne3) plane: the MoE router's expert-weight gather (one column, ttnn::gather) or the grouped
    // router's kept-group gather (many columns, ttnn::tosa::gather). A batched source, or a multi-column one read by a view
    // index, prints why neither form took it; a single-plane source read by a stored index falls through to the generic path.
    {
        const ggml_metalium_router_policy policy =
            metalium_router_policy(*((ggml_backend_metalium_device_context *) device->context)->device);
        const char * refusal = src->ne[0] == 1 ? ggml_metalium_batched_gather_refusal(policy, src, idxs)
                                               : ggml_metalium_grouped_gather_refusal(policy, src, idxs);
        if(refusal == nullptr) {
            return true;
        }
        // past the grouped gather's single-core bound (or the generic gather's single-pass bound): the multi-core wide gather
        if(src->ne[0] > 1 && (src->ne[2] != 1 || src->ne[3] != 1 || is_view(idxs) ||
                              !ggml_metalium_admits_gather_rows(src->ne[1], idxs->ne[0])) &&
           ggml_metalium_wide_gather_refusal(policy, src, idxs) == nullptr) {
            return true;
        }
        if(src->ne[2] != 1 || src->ne[3] != 1 || (src->ne[0] > 1 && is_view(idxs))) {
            return metalium_router_reject(dst, refusal);
        }
    }

    // Source rows and index count inside the single-pass bound of ttnn::tosa::gather; a weight table past it is the row
    // gather's, so what reaches this refusal is an activation or an index view.
    if(!ggml_metalium_admits_gather_rows(src->ne[1], idxs->ne[0])) {
        return metalium_gather_reject(dst, "rows or indices past the gather program's single-pass bound (an activation or an index view; a weight table takes the row gather)");
    }

    if(src->ne[2] != 1 || src->ne[3] != 1) {
        return metalium_gather_reject(dst, "a batched source is gathered only in the router's one-column form");
    }

    if(idxs->ne[2] == 1 && src->ne[3] == 1 && !is_view(idxs)) {
        return true;
    }

    return metalium_gather_reject(dst, "the index is a view or not one contiguous vector");
}

static void ggml_backend_metalium_get_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    // Row-folded recurrent store read: a folded snapshot of the rows the index names (aliasing the live buffer would let a
    // lazy consumer read a generation that a later in-place write has already clobbered). The one-row store's gather is
    // the identity; the rows of a larger store are picked on the device by the index, so a replay reads the cells its pass
    // names. WKV7 consumes the snapshot folded, the RESHAPE consumers reshape it from the fold, any other consumer unfolds
    // it on demand in realize_ggml_view.
    if(ggml_tensor_extra_metalium* folded = ggml_metalium_resolve_folded(dst->src[0])) {
        const ggml_tensor * store = metalium_rs_root(dst->src[0]);
        GGML_ASSERT(store != nullptr);
        ggml_metalium_store_row_folded(dst_meta, std::make_shared<ttnn::Tensor>(store->ne[1] == 1
            ? ttnn::clone(*folded->row_folded, std::nullopt, std::nullopt, std::nullopt)
            : metalium_rs_gather_rows(folded, dst->src[1], (uint32_t) dst->ne[1])));
        return;
    }

    // One id into a one-row table: the row is the table, cloned in the layout it is held in (an integer table uploaded
    // from the host is held ROW_MAJOR).
    const ggml_tensor *idxs = dst->src[1];
    if(idxs->ne[0] == 1 && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 && ggml_n_dims(dst->src[0]) == 1) {
        ggml_metalium_store_tensor(dst_meta, ttnn::clone(*realize_ggml_view(dst->src[0]), std::nullopt, std::nullopt, std::nullopt));
        return;
    }

    // The two router forms below take a table in either layout (the row-major one is tilized where they differ); the
    // one-column form gathers an uploaded I32 table and ids, both ROW_MAJOR, as they are. The generic gather reads a
    // tiled table.
    const ggml_metalium_router_policy policy = metalium_router_policy(*ctx->device);
    if(ggml_metalium_grouped_gather_refusal(policy, dst->src[0], idxs) == nullptr) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::router_family);
        // dst[:, j, p] = src[:, idx[j, p], p] over the planes p = (ne2, ne3): ttnn::tosa::gather over the [planes, rows,
        // width] table with the [planes, picks] ids, expanded over the width on the device.
        const ggml_tensor * source = dst->src[0];
        const uint32_t planes = (uint32_t) (source->ne[2] * source->ne[3]);
        ttnn::Tensor table = ttnn::reshape(*realize_ggml_view(source), ttnn::Shape({planes, (uint32_t) source->ne[1], (uint32_t) source->ne[0]}));
        ttnn::Tensor index = ttnn::reshape(*realize_ggml_view(idxs), ttnn::Shape({planes, (uint32_t) idxs->ne[0]}));
        if(index.layout() != table.layout()) {
            ttnn::Tensor & row_major = index.layout() == tt::tt_metal::Layout::ROW_MAJOR ? index : table;
            row_major = ttnn::tilize_with_zero_padding(row_major);
        }
        ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(ttnn::tosa::gather(table, index, std::nullopt), dst));
        return;
    }
    if(dst->src[0]->ne[0] > 1 && ggml_metalium_wide_gather_refusal(policy, dst->src[0], idxs) == nullptr &&
       (dst->src[0]->ne[2] != 1 || dst->src[0]->ne[3] != 1 || is_view(idxs) ||
        !ggml_metalium_admits_gather_rows(dst->src[0]->ne[1], idxs->ne[0]))) {
        // dst[w, j, p] = src[w, idx[j, p], p]: ttnn::gather along the last axis of the [1, planes, W, R] transpose with the
        // ids [1, planes, 1, n] repeated over W, the [1, planes, W, n] result transposed back to [1, planes, n, W].
        const ggml_tensor * source = dst->src[0];
        const uint32_t planes = (uint32_t) (source->ne[2] * source->ne[3]);
        const uint32_t width = (uint32_t) source->ne[0];
        const uint32_t picks = (uint32_t) idxs->ne[0];
        ttnn::Tensor table = ttnn::reshape(*realize_ggml_view(source), ttnn::Shape({1, planes, (uint32_t) source->ne[1], width}));
        if(table.layout() != tt::tt_metal::Layout::TILE) {
            table = ttnn::tilize_with_zero_padding(table);
        }
        table = ttnn::transpose(table, -2, -1);
        ttnn::Tensor index = ttnn::reshape(*realize_ggml_view(idxs), ttnn::Shape({1, planes, 1, picks}));
        if(index.layout() != tt::tt_metal::Layout::TILE) {
            index = ttnn::tilize_with_zero_padding(index);
        }
        // the ids repeated over W a slice of planes at a time, within the repeated-id bound (one call where all planes fit)
        const auto gather_planes = [width](const ttnn::Tensor & t, const ttnn::Tensor & ids) {
            return ttnn::gather(t, -1, ttnn::repeat(ids, ttnn::Shape({1, 1, width, 1})), /*sparse_grad*/ false, std::nullopt);
        };
        const uint32_t rows = (uint32_t) source->ne[1];
        const uint32_t slice = (uint32_t) ggml_metalium_wide_gather_planes_per_slice(width, picks, planes);
        ttnn::Tensor gathered;
        if(slice == planes) {
            gathered = gather_planes(table, index);
        } else {
            std::vector<ttnn::Tensor> parts;
            const std::array<uint32_t, 4> step = {1, 1, 1, 1};
            for(uint32_t first = 0; first < planes; first += slice) {
                const uint32_t last = std::min(planes, first + slice);
                const std::array<uint32_t, 4> begin = {0, first, 0, 0}, table_end = {1, last, width, rows}, index_end = {1, last, 1, picks};
                parts.push_back(gather_planes(ttnn::slice(table, begin, table_end, step), ttnn::slice(index, begin, index_end, step)));
            }
            gathered = ttnn::concat(parts, 1);
        }
        gathered = ttnn::transpose(gathered, -2, -1);
        ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(gathered, dst));
        return;
    }
    if(ggml_metalium_batched_gather_refusal(policy, dst->src[0], idxs) == nullptr) {
        // One token's picks of a small table (the per-expert factor of a decode MoE layer): one single-core program
        // reading the table and the ids as they are held, the values copied (ttggml::gather_slots).
        static const bool slot_gather = ggml_metalium_env_flag("GGML_METALIUM_SLOT_GATHER", true);
        if(slot_gather && dst->src[0]->ne[2] == 1 && dst->src[0]->ne[3] == 1 && idxs->ne[1] == 1 &&
           idxs->ne[0] <= (int64_t) ttggml::slot_gather_max_picks) {
            const std::shared_ptr<ttnn::Tensor> table = realize_ggml_view(dst->src[0]);
            const std::shared_ptr<ttnn::Tensor> index = realize_ggml_view(idxs);
            const uint32_t k = (uint32_t) idxs->ne[0];
            if(ttggml::slot_gather_refusal(*table, *index, k) == nullptr) {
                ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(ttggml::gather_slots(*table, *index, k), dst));
                return;
            }
        }
        // dst[0, j, r] = src[0, idx[j, r], r]: ttnn::gather along the row axis of every (r2, r3) row group. The
        // [1, width, rows] source is a RESHAPE of a [width, rows] producer: the nearest one is realized directly instead of
        // the [rows, width, 1] relayout the reshape view would build.
        const ggml_tensor * source = dst->src[0];
        const uint32_t width = (uint32_t) source->ne[1];
        const uint32_t groups = (uint32_t) (source->ne[2] * source->ne[3]);
        auto flat = [source](const ggml_tensor * t) {
            return t->ne[0] == source->ne[1] && t->ne[1] == source->ne[2] && t->ne[2] == source->ne[3] && t->ne[3] == 1;
        };
        const ggml_tensor * producer = source;
        while(!flat(producer) && producer->op == GGML_OP_RESHAPE && producer->src[0] != nullptr) {
            producer = producer->src[0];
        }
        ttnn::Tensor table = ttnn::reshape(*realize_ggml_view(flat(producer) ? producer : source), ttnn::Shape({1, 1, groups, width}));
        ttnn::Tensor index = ttnn::reshape(*realize_ggml_view(idxs), ttnn::Shape({1, 1, groups, (uint32_t) idxs->ne[0]}));
        if(index.layout() != table.layout()) {
            // the gather co-iterates both operands in one layout
            ttnn::Tensor & row_major = index.layout() == tt::tt_metal::Layout::ROW_MAJOR ? index : table;
            row_major = ttnn::tilize_with_zero_padding(row_major);
        }
        ttnn::Tensor gathered = ttnn::gather(table, -1, index, /*sparse_grad*/ false, std::nullopt);
        ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(gathered, dst));
        return;
    }

    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    auto t = realize_ggml_view(dst->src[0]);
    ggml_tensor_extra_metalium* idx_meta = (ggml_tensor_extra_metalium*)idxs->extra;
    GGML_ASSERT(idx_meta != nullptr);
    // The operation wants a 3D tensor and a 2D index
    auto src3d = t->reshape(t->logical_shape().to_rank(3));
    auto idx2d = idx_meta->tensor->reshape(idx_meta->tensor->logical_shape().to_rank(2));
    ttnn::Tensor gathered = ttnn::tosa::gather(src3d, ttnn::tilize_with_zero_padding(idx2d), std::nullopt);
    gathered = gathered.reshape(gathered.logical_shape().to_rank(4));
    ggml_metalium_store_tensor(dst_meta, std::move(gathered));
}

void ggml_metalium_run_get_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * node)
{
    ggml_backend_metalium_get_rows(ctx, node);
}

static void ggml_backend_metalium_set_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    if(metalium_execute_kv_update(ctx, dst)) {
        return;
    }
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, 2);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor_extra_metalium* real_dst_meta = (ggml_tensor_extra_metalium*)dst->src[2]->extra;
    if(ggml_metalium_group_mask_refusal(metalium_router_policy(*ctx->device), dst) == nullptr) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::router_family);
        // The grouped router's group mask: rows [W, g, planes] written into the table [W, R, planes] at ids [g, planes],
        // by ttnn::scatter along the row axis with the ids expanded over the W columns on the device. scatter refuses
        // FLOAT32 TILE operands, so an F32-resident table or rows go BFLOAT16. The result is stored on the SET_ROWS node and
        // on the table, so every view of the table reads the scattered copy as ggml's in-place write intends.
        const ggml_tensor * table = dst->src[2];
        const ggml_tensor * ids = dst->src[1];
        const uint32_t width = (uint32_t) table->ne[0];
        const uint32_t planes = (uint32_t) (table->ne[2] * table->ne[3]);
        const uint32_t written = (uint32_t) ids->ne[0];
        ttnn::Tensor input = ttnn::reshape(*realize_ggml_view(table), ttnn::Shape({planes, (uint32_t) table->ne[1], width}));
        ttnn::Tensor source = ttnn::reshape(*realize_ggml_view(dst->src[0]), ttnn::Shape({planes, written, width}));
        for(ttnn::Tensor * operand : {&input, &source}) {
            if(operand->dtype() == tt::tt_metal::DataType::FLOAT32) {
                *operand = ttnn::typecast(*operand, tt::tt_metal::DataType::BFLOAT16);
            }
        }
        ttnn::Tensor index = ttnn::unsqueeze(ttnn::reshape(*realize_ggml_view(ids), ttnn::Shape({planes, written})), -1);
        index = ttnn::expand(index, ttsl::SmallVector<int32_t>{(int32_t) planes, (int32_t) written, (int32_t) width}, index.memory_config());
        ttnn::Tensor masked = reshape_tt_tensor_into_ggml(ttnn::scatter(input, 1, index, source), dst);
        ggml_metalium_store_tensor(dst_meta, masked);
        ggml_metalium_store_tensor(real_dst_meta, std::move(masked));
        return;
    }
    // A SET_ROWS supports_op refused still lands here when its table is a tensor this device computed and no expansion
    // pass placed the node: the scheduler gives an in-place op to its view_src's backend without asking. It stops by name.
    if(const char * refusal = ggml_metalium_row_scatter_refusal(dst)) {
        GGML_ABORT("metalium: SET_ROWS '%s' (rows '%s', ids '%s', table '%s') was refused by supports_op and placed on the device "
                   "anyway: its result is a view of a tensor this device computed, and ggml's scheduler hands an in-place write to "
                   "that tensor's backend; no device lowering serves it (%s)",
                   dst->name, dst->src[0]->name, dst->src[1]->name, dst->src[2]->name, refusal);
    }
    // The row scatter writes the destination's storage, plain memory or a recurrent store's row fold. The node holds no
    // tensor; a reader realizes its destination.
    const ggml_tensor * rows = dst->src[0];
    const ggml_tensor * destination = dst->src[2];
    dst_meta->tensor.reset();
    if(ggml_nelements(rows) == 0) {
        return;
    }
    // The rows in ggml order: the innermost tensor a chain of reshapes keeps the order of (the transposed V cache's
    // one-value rows are a [1, n] reshape of [width, tokens] values).
    const ggml_tensor * ordered = rows;
    while(ordered->op == GGML_OP_RESHAPE && ordered->src[0] != nullptr) {
        ordered = ordered->src[0];
    }
    const std::optional<MetaliumWindowViewPlan> window = metalium_set_rows_window(ordered);
    const ttnn::Tensor values = window.has_value() ? metalium_realize_window_view(ordered, *window) : *realize_ggml_view(ordered);
    ttnn::Tensor index = *realize_ggml_view(dst->src[1]);
    if(index.dtype() != tt::tt_metal::DataType::UINT32 && index.dtype() != tt::tt_metal::DataType::INT32) {
        index = ttnn::typecast(index, tt::tt_metal::DataType::UINT32);
    }
    index = ttnn::to_layout(index, tt::tt_metal::Layout::ROW_MAJOR);
    if(index.memory_config() != ttnn::DRAM_MEMORY_CONFIG) {
        index = ttnn::to_memory_config(index, ttnn::DRAM_MEMORY_CONFIG);   // the scatter reads DRAM-interleaved operands
    }
    // The destination in elements of its storage, ggml order: a tensor that is not a view is its own contiguous storage.
    const size_t element = ggml_type_size(destination->type);
    const ttggml::tile_rows_scatter_view view{(uint32_t) destination->ne[1],
        (uint32_t) (destination->view_src != nullptr ? destination->view_offs / element : 0),
        (uint32_t) (destination->nb[1] / element), (uint32_t) (destination->nb[2] / element),
        (uint32_t) (destination->nb[3] / element)};
    metalium_scatter_into_storage(destination->view_src != nullptr ? destination->view_src : destination,
        values, index, (uint32_t) rows->ne[0], (uint32_t) rows->ne[2], (uint32_t) rows->ne[3], view);
}

static bool ggml_backend_metalium_can_norm(
    const struct ggml_tensor * dst,
    const ggml_metalium_admission & admission)
{
#ifdef GGML_METALIUM_HAVE_TTPRM
    const bool have_ttprm = true;
#else
    const bool have_ttprm = false;
#endif
    if(dst->op == GGML_OP_L2_NORM && !ggml_metalium_admits_l2_norm(g_gdn_switch, admission)) {
        return false;
    }
    return ggml_metalium_admits_norm_op(dst->op, dst->ne[0], admission, have_ttprm);
}

static void ggml_backend_metalium_norm(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst, bool rms)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    float esp = 0;
    memcpy(&esp, dst->op_params, sizeof(esp));
    if(rms && ggml_metalium_hc_streams_norm(ctx, dst)) {
        return;
    }
    // a weightless per-head norm of a one-token projection row: the heads read in place, no head split
    if(rms) {
        if(const std::optional<metalium_norm_row0_heads> heads = metalium_norm_row0_heads_of(dst->src[0])) {
            const ttggml::norm_row0_args args{.heads = static_cast<uint32_t>(dst->ne[1]), .head_dim = static_cast<uint32_t>(dst->ne[0]),
                                              .head_offset = heads->offset, .head_stride = heads->stride, .eps = esp};
            if(std::optional<ttnn::Tensor> y = metalium_norm_row0(ctx->device, *realize_ggml_view(heads->row), nullptr, args,
                                                                  ttnn::DRAM_MEMORY_CONFIG)) {
                ggml_metalium_store_tensor(dst_meta, std::move(*y));
                return;
            }
        }
    }

    // HACK: the norm implementations in TTNN do not like size 1 tensors; the RMS result there is sign(x). The layer norm
    // over one element is 0, not sign(x): supports_op refuses it at width 1, so only the RMS form reaches this shortcut.
    auto t = rms ? realize_ggml_handoff(dst->src[0]) : realize_ggml_view(dst->src[0]);
    if(t->logical_shape()[-1] == 1) {
        GGML_ASSERT(rms);
        ggml_metalium_store_tensor(dst_meta, ttnn::typecast(ttnn::sign(*t), t->dtype()));
        return;
    }

    ttnn::Tensor res;
    if(ggml_metalium_precise_mode() && t->dtype() == tt::tt_metal::DataType::FLOAT32 && !metalium_l1_handoff_of(ctx, dst).has_value()) {
        // The precise mode's FLOAT32 norm from SFPU products and quotients: the norm programs scale x on the FPU, which reads
        // FLOAT32 operands as TF32. The row sums stay FPU reductions (FP32 destination).
        const ttnn::WormholeComputeKernelConfig cfg{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = true,
            .packer_l1_acc = false
        };
        const ttnn::Tensor centered = rms ? *t : ttnn::subtract(*t, ttnn::mean(*t, -1, /*keepdim=*/true, std::nullopt, cfg));
        const ttnn::Tensor variance = ttnn::mean(ttnn::square(centered), -1, /*keepdim=*/true, std::nullopt, cfg);
        res = ttnn::divide(centered, ttnn::sqrt(ttnn::add(variance, esp)));
    }
    else if(rms) {
        res = metalium_rms_norm(ctx->device, *t, esp, std::nullopt, std::nullopt, metalium_l1_handoff_of(ctx, dst).has_value());
    }
    else {
        #ifdef GGML_METALIUM_HAVE_TTPRM
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::layer_norm_ttprm);
        res = ttprm::layer_norm(*t, nullptr, nullptr, esp).value();
        #else
        res = ttnn::layer_norm(*t, esp);
        #endif
    }
    ggml_metalium_store_handoff(ctx, dst, std::move(res));
}

void ggml_metalium_run_norm(ggml_backend_metalium_context * ctx, ggml_tensor * node)
{
    ggml_backend_metalium_norm(ctx, node, node->op == GGML_OP_RMS_NORM);
}

static void ggml_backend_metalium_l2_norm(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    if(ggml_metalium_gdn_refusal(g_gdn_switch) != nullptr) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::l2_norm_without_gdn);
    }

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    float eps = 0;
    memcpy(&eps, dst->op_params, sizeof(eps));

    auto t = realize_ggml_view(dst->src[0]);

    // L2 norm: y = x / max(sqrt(sum(x^2)), eps), reduction along the last (ne[0]) dimension
    ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = true
    };
    auto sumsq = ttnn::sum(ttnn::square(*t), 3, /*keepdim=*/true, std::nullopt, cfg);
    auto denom = ttnn::clamp(ttnn::sqrt(sumsq), eps, std::numeric_limits<float>::max());
    ggml_metalium_store_tensor(dst_meta, ttnn::divide(*t, denom));
}

static void ggml_backend_metalium_add1(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto t = realize_ggml_view(dst->src[0]);
    auto q = realize_ggml_view(dst->src[1]);
    ggml_metalium_store_tensor(dst_meta, ttnn::add(*t, *q));
}

static void ggml_backend_metalium_sqrt(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    float esp = 0;
    memcpy(&esp, dst->op_params, sizeof(esp));

    auto t = realize_ggml_view(dst->src[0]);
    ggml_metalium_store_tensor(dst_meta, ttnn::sqrt(*t));
}

static void ggml_backend_metalium_sqr(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    float esp = 0;
    memcpy(&esp, dst->op_params, sizeof(esp));

    auto t = realize_ggml_view(dst->src[0]);
    ggml_metalium_store_tensor(dst_meta, ttnn::square(*t));
}

// Float destinations only: I32 passes the type gate but concat has no integer calibration.
static bool ggml_backend_metalium_can_concat(const struct ggml_tensor * dst, const ggml_metalium_admission & admission)
{
    if(!ggml_metalium_admits_concat(admission, ggml_metalium_ssm_conv_on_device(g_ssm_conv_switch), dst)) {
        return false;
    }
    if(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_F16) {
        return true;
    }
    return false;
}

// A concat along the row axis of one-row operands at one token ([1, 1, 1, W] each, W a tile multiple, fewer operands than
// a tile's rows: a depth mix's states) as a concat of whole tiles along dimension 1 and one row-moving join into
// [1, 1, k, W]. ttnn::concat along the rows untilizes every operand, concatenates and tilizes. Any other concat is
// ttnn::concat. GGML_METALIUM_CONCAT_UNIT_ROWS=0 keeps ttnn::concat.
ttnn::Tensor metalium_concat(const std::vector<ttnn::Tensor> & parts, int32_t axis)
{
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_CONCAT_UNIT_ROWS", true);
    // Inkling 2's shapes, the ones its runs cover: at most 5 operands of 2304
    bool unit_rows = on && axis == 2 && parts.size() >= 2 && parts.size() <= 5;
    for(size_t i = 0; unit_rows && i < parts.size(); ++i) {
        const ttnn::Tensor & p = parts[i];
        unit_rows = p.logical_shape().rank() == 4 && p.logical_shape()[0] == 1 && p.logical_shape()[1] == 1 &&
            p.logical_shape()[2] == 1 && p.logical_shape()[3] == 2304 &&
            p.logical_shape()[3] == parts[0].logical_shape()[3] && p.dtype() == parts[0].dtype() &&
            metalium_head_rows_taken(p);
    }
    if(!unit_rows) {
        return ttnn::concat(parts, axis);
    }
    metalium_log_once(fmt::format("concat_unit_rows: {} one-row operands of {} by a tile concat and one row join",
        parts.size(), parts[0].logical_shape()[3]));
    const ttnn::Tensor stacked = ttnn::concat(parts, 1);   // [1, k, 1, W]
    return metalium_head_rows_taken(stacked) ? ttggml::join_head_rows(stacked) : ttnn::concat(parts, axis);
}

static void ggml_backend_metalium_concat(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    // One operand can be empty along the concat axis (e.g. the RWKV token-shift concat at one token). The result is then
    // the other operand: ttnn::concat cannot ingest a zero-sized tensor, so this is handled before realizing anything.
    std::shared_ptr<ttnn::Tensor> res;
    if(ggml_nelements(src1) == 0) {
        res = realize_ggml_view(src0);
    } else if(ggml_nelements(src0) == 0) {
        res = realize_ggml_view(src1);
    } else {
        auto src_tensor0 = realize_ggml_view(src0);
        auto src_tensor1 = realize_ggml_view(src1);
        metalium_widen_mixed_float_pair(src_tensor0, src_tensor1);

        int32_t axis = 0;
        memcpy(&axis, dst->op_params, sizeof(axis));
        axis = GGML_MAX_DIMS - axis - 1;

        std::vector<ttnn::Tensor> targets = {*src_tensor0, *src_tensor1};
        res = std::make_shared<ttnn::Tensor>(metalium_concat(targets, axis));
        if(!ggml_metalium_admits_tiled_concat(false, dst) && !ggml_metalium_ssm_conv_on_device(g_ssm_conv_switch)) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::concat_untilize_fallback);
        }
    }
    // A marked SWIGLU operand: the marker stops at a CONCAT as it does at MUL_MAT, so the operands stay BF16 and the
    // result is widened here (concat moves values, so this equals a FLOAT32 upload).
    if(dst_meta->swiglu_f32 && res->dtype() != tt::tt_metal::DataType::FLOAT32) {
        res = std::make_shared<ttnn::Tensor>(ttnn::typecast(*res, tt::tt_metal::DataType::FLOAT32));
    }
    // An unmarked CONCAT's result takes the node's device mapping (in the precise mode the tensor's own): a FLOAT32 recurrent store snapshot concatenated with a
    // BF16 activation is widened by the pair rule above, and the store's rows are copies of BF16-valued activations, so
    // narrowing again loses nothing.
    else if(!dst_meta->swiglu_f32) {
        const tt::tt_metal::DataType mapping = ggml_metalium_precise_mode() ? ggml2tt_type_for_tensor(dst, ctx->device->arch())
                                                                            : ggml2tt_type(dst->type, ctx->device->arch());
        if(res->dtype() != mapping) {
            res = std::make_shared<ttnn::Tensor>(ttnn::typecast(*res, mapping));
        }
    }
    ggml_metalium_store_tensor(dst_meta, std::move(res));
}

static void ggml_backend_metalium_pad(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto src_tensor = realize_ggml_view(src0);
    // admits_pad admitted end padding only; GGML dim i is TTNN dim GGML_MAX_DIMS - 1 - i
    ttsl::SmallVector<ttnn::operations::data_movement::PadSpecDim> padding(GGML_MAX_DIMS);
    int64_t kind = 1000;   // the kept-tiles key of a padded weight: the pad amounts (each under 4096)
    bool keyed = true;
    for(int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        const int64_t amount = dst->ne[dim] - src0->ne[dim];
        padding[GGML_MAX_DIMS - 1 - dim] = {0, (uint32_t)amount};
        keyed = keyed && amount < 4096;
        kind += amount << (12 * dim);
    }
    const auto pad = [&] { return ttnn::pad(*src_tensor, padding, 0.0f); };
    // a weight's padding (Inkling 2's relative-bias table) is the same every pass: kept with the weight, made once
    static const bool keep = ggml_metalium_env_flag("GGML_METALIUM_PAD_WEIGHT_KEPT", true);
    ggml_metalium_store_tensor(dst_meta, keep && keyed && src0->ne[2] == 1 && src0->ne[3] == 1
        ? metalium_kept_weight_tiles(src0, kind, *ctx->device->get_mesh_device(), pad) : pad());
}


// Whether a SOFT_MAX node computes in FP32: its FLOAT32 temporaries inside one node's share of the device's allocatable
// DRAM, then the soft_max_fp32 path under its switch; otherwise ttnn::softmax.
bool metalium_soft_max_fp32(const ggml_tensor * node, ttnn::IDevice & device)
{
    if(!ggml_metalium_soft_max_fp32_fits(node, metalium_dram_bytes(device))) {
        return false;
    }
    // distribution rows take it unless the switch is 0
    if(ggml_metalium_soft_max_distribution_rows(node) && g_soft_max_fp32_switch != ggml_metalium_arch_switch::off) {
        return true;
    }
    return ggml_metalium_soft_max_fp32_refusal(g_soft_max_fp32_switch, metalium_device_admission(&device)) == nullptr;
}

static void ggml_backend_metalium_softmax(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    std::array<float, 2> params;
    memcpy(&params, dst->op_params, sizeof(params));
    auto [scale, max_bias] = params;
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    // SOFT_MAX in FP32: ggml-cpu's arithmetic, every step a FLOAT32 program on its accurate SFPU path over operands widened
    // exactly. ttnn::softmax scales by the row's reciprocal on the FPU, whose TF32 operands leave the row's sum off 1.
    const bool fp32 = metalium_soft_max_fp32(dst, *ctx->device);
    const auto widened = [fp32](const ttnn::Tensor & tensor) {
        return !fp32 || tensor.dtype() == tt::tt_metal::DataType::FLOAT32 ? tensor : ttnn::typecast(tensor, tt::tt_metal::DataType::FLOAT32);
    };

    auto t = realize_ggml_view(src0);
    ttnn::Tensor x = widened(*t);
    // ttnn's scale_mask_softmax does not broadcast the mask as ggml does.
    if(scale != 1.f) {
        x = ttnn::multiply(x, scale);
    }

    if(src1 != nullptr) {
        auto mask = widened(*realize_ggml_view(src1));
        if(max_bias == 0.f) {
            x = ttnn::add(x, mask);
        }
        else {
            // TODO: Replace this with a single operator that works on the mask
            // Also TODO: Make a new softmax that just does everything GGML wants
            const int n_head      = src0->ne[2];
            const int n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

            const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
            const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
            auto slopes = ttnn::arange(0, n_head, 1, tt::tt_metal::DataType::FLOAT32, *x.device(), ttnn::DRAM_MEMORY_CONFIG, ttnn::TILE_LAYOUT);
            auto exp = ttnn::where(ttnn::lt(slopes, n_head_log2), ttnn::add(slopes, 1), ttnn::add(ttnn::multiply(ttnn::subtract(slopes, n_head_log2), 2.f), 1));
            if(fp32) {
                // base^exp as exp(exp ln base), ln base rounded once on the host: ttnn::pow's log series is not FP32-accurate
                const float ln_m0 = (float) std::log((double) m0);
                const float ln_m1 = (float) std::log((double) m1);
                slopes = ttnn::exp(ttnn::multiply(exp, ttnn::where(ttnn::lt(slopes, n_head_log2), ln_m0, ln_m1)));
            } else {
                slopes = ttnn::pow(ttnn::where(ttnn::lt(slopes, n_head_log2), m0, m1), exp, tt::tt_metal::DataType::BFLOAT16);
            }
            slopes = ttnn::transpose(slopes.reshape(slopes.logical_shape().to_rank(4)), 1, 3);
            mask = ttnn::multiply(mask, slopes);
            x = ttnn::add(x, mask);
        }
    }
    if(fp32) {
        // m = max(max z, sink), p = exp(z - m) / (sum exp(z - m) + exp(sink - m)); the sinks are their weight vector's
        // uploaded F32 values as [1, NH, 1, 1]
        ttnn::Tensor row_max = ttnn::max(x, 3, /*keepdim=*/true);
        std::optional<ttnn::Tensor> sink;
        if(dst->src[2] != nullptr) {
            const std::shared_ptr<ttnn::Tensor> heads = metalium_index_f32_operand(dst->src[2], realize_ggml_view(dst->src[2]));
            sink = ttnn::transpose(heads->reshape(heads->logical_shape().to_rank(4)), 1, 3);
            row_max = ttnn::maximum(row_max, *sink);
        }
        const ttnn::Tensor e = ttnn::exp(ttnn::subtract(x, row_max));
        ttnn::Tensor sum = ttnn::sum(e, 3, /*keepdim=*/true);
        if(sink.has_value()) {
            sum = ttnn::add(sum, ttnn::exp(ttnn::subtract(*sink, row_max)));
        }
        ggml_metalium_store_tensor(dst_meta, ttnn::divide(e, sum));
        return;
    }
    ttnn::Tensor probs = ttnn::softmax(x, 3);
    if(dst->src[2] != nullptr) {
        // softmax(z) * S / (S + 1), S = sum exp(z - sink): the CPU's exp(sink - max) denominator term
        const ttnn::Tensor & sink = metalium_attention_sink(dst->src[2], 1.0f, false);
        ttnn::WormholeComputeKernelConfig cfg{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = true,
            .packer_l1_acc = true
        };
        ttnn::Tensor mass = ttnn::sum(ttnn::exp(ttnn::clamp(ttnn::subtract(x, sink),
            -ggml_metalium_soft_max_sink_logit_bound, ggml_metalium_soft_max_sink_logit_bound)),
            3, /*keepdim=*/true, std::nullopt, cfg);
        probs = ttnn::multiply(probs, ttnn::sigmoid(ttnn::log(mass)));
    }
    ggml_metalium_store_tensor(dst_meta, std::move(probs));
}

static void ggml_backend_metalium_cos(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto src = realize_ggml_view(src0);
    ggml_metalium_store_tensor(dst_meta, ttnn::cos(*src));
}

static void ggml_backend_metalium_sin(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto src = realize_ggml_view(src0);
    ggml_metalium_store_tensor(dst_meta, ttnn::sin(*src));
}

static void ggml_backend_metalium_log(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    const struct ggml_tensor * src0 = dst->src[0];
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto src = realize_ggml_view(src0);
    ggml_metalium_store_tensor(dst_meta, ttnn::log(*src));
}

static void ggml_backend_metalium_group_norm(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    int n_groups;
    float eps;
    memcpy(&n_groups, dst->op_params, sizeof(n_groups));
    memcpy(&eps, dst->op_params + 1, sizeof(eps));

    // XXX: Moreh's operators needs some cleanup
    auto tensor = realize_ggml_view(dst->src[0]);
    auto res = ttnn::moreh_group_norm(
        *tensor,
        n_groups,
        eps,
        std::nullopt,
        std::nullopt,
        std::vector<bool>{true, false, false},
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt);
    GGML_ASSERT(res[0].has_value());
    ggml_metalium_store_tensor(dst_meta, *res[0]);
}

static bool ggml_backend_metalium_can_repeat(const struct ggml_tensor * dst)
{
    // TODO: report that repeat should support UINT32
    if(dst->type == GGML_TYPE_I32) {
        return false;
    }
    ggml_tensor *src0 = dst->src[0];
    for(int i = 0; i < GGML_MAX_DIMS; i++) {
        if(dst->ne[i] % src0->ne[i] != 0) {
            return false;
        }
    }
    return true;
}

static void ggml_backend_metalium_repeat(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor* src0 = dst->src[0];

    auto tensor = realize_ggml_view(dst->src[0]);
    ttsl::SmallVector<uint32_t> repeats;
    repeats.resize(GGML_MAX_DIMS);
    int ndiff = 0;
    for(int i = 0; i < GGML_MAX_DIMS; i++) {
        auto repeat = dst->ne[i] / src0->ne[i];
        repeats[GGML_MAX_DIMS - i - 1] = repeat;
        ndiff += (repeat != 1);
    }
    if(ndiff == 0) {
        ggml_metalium_store_tensor(dst_meta, *tensor);
        return;
    }

    auto res = ttnn::repeat(*tensor, ttnn::Shape(repeats));
    ggml_metalium_store_tensor(dst_meta, res);
}

// OUT_PROD is the per-batch product of src1^T [N, K] and src0 [K, M]. The predicate is the op's contract plus the two
// layouts the matmul cannot serve; the BFLOAT8_B operand runs under MUL_MAT's FP32 accumulation contract.
static bool ggml_backend_metalium_can_outer_product(const struct ggml_tensor * dst, tt::ARCH arch, const ggml_metalium_admission & admission)
{
    const ggml_tensor * src0 = dst->src[0];
    const bool contract_weight = ggml_metalium_matmul_weight_fp32_accumulated(
        admission,
        metalium_block_float_dtype(ggml2tt_type_internal(src0->type, arch)), src0);
    const char * reason = nullptr;
    if(!ggml_metalium_admits_out_prod(contract_weight, ggml_metalium_bf8_matmul_accumulation_policy(), dst, &reason)) {
        if(g_debug_flags.print_rejected_ops) {
            METALIUM_DIAG("Metalium OUT_PROD: '%s' stays on the CPU: %s\n", dst->name, reason);
        }
        return false;
    }
    return true;
}

static void ggml_backend_metalium_outer_product(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    // In ttnn order src0 is [ne03, ne02, K, M], src1 [ne13, ne12, K, N] and dst [ne13, ne12, N, M]: the product of src1^T
    // and src0 per batch. src0's batch is repeated group-contiguously to src1's where it is smaller (repeat_interleave);
    // a src0 with no batch is broadcast by the matmul itself.
    auto a = realize_ggml_view(src0);
    auto b = realize_ggml_view(src1);
    ttnn::Tensor lhs = ttnn::transpose(*b, -2, -1);
    ttnn::Tensor rhs = *a;
    if(src0->ne[2] > 1 || src0->ne[3] > 1) {
        for(int dim : {2, 3}) {
            const int64_t dps = src1->ne[dim] / src0->ne[dim];
            if(dps > 1) {
                rhs = ttnn::repeat_interleave(rhs, (uint32_t)dps, GGML_MAX_DIMS - 1 - dim);
            }
        }
    }
    // The weight dtype is the realized src0's: repeat_interleave typecasts a BFLOAT8_B / BFLOAT4_B input to BFLOAT16, which
    // would drop the FP32 accumulation contract.
    const auto compute_config = make_matmul_compute_kernel_config(
        rhs.device(), a->dtype(), src0, /* swiglu_f32_producer = */ false, GGML_PREC_DEFAULT);
    auto out = ttnn::operations::matmul::matmul(
        lhs, rhs,
        /* transpose_a            = */ false,
        /* transpose_b            = */ false,
        /* memory_config          = */ dst_meta->memory_config,
        /* dtype                  = */ std::nullopt,
        /* program_config         = */ std::nullopt,
        /* activation             = */ std::nullopt,
        /* compute_kernel_config  = */ compute_config);
    ggml_metalium_store_tensor(dst_meta, std::move(out));
}

// A contiguous tensor's values as the row set [1, 1, rows, width], taken from the first source of its RESHAPE chain that
// is not a RESHAPE: the stored tensor, relaid out once at most.
static ttnn::Tensor metalium_rows_of(const ggml_tensor * tensor, uint32_t rows, uint32_t width)
{
    GGML_ASSERT((int64_t) rows * width == ggml_nelements(tensor));
    const ggml_tensor * source = tensor;
    while(source->op == GGML_OP_RESHAPE && source->src[0] != nullptr) {
        source = source->src[0];
    }
    if(std::optional<ttnn::Tensor> streams = ggml_metalium_hc_streams_rows(source, rows, width)) {
        return *streams;
    }
    const std::shared_ptr<ttnn::Tensor> held = realize_ggml_view(source);
    const ttnn::Shape shape({1, 1, rows, width});
    return held->logical_shape() == shape ? *held : ttnn::reshape(*held, shape);
}

ttnn::Tensor ggml_metalium_token_rows_of(const ggml_tensor * tensor, uint32_t rows, uint32_t width)
{
    return metalium_rows_of(tensor, rows, width);
}

// Columns [first, first + count) of a [1, 1, rows, width] row set.
static ttnn::Tensor metalium_row_columns(const ttnn::Tensor & rows, uint32_t first, uint32_t count)
{
    const uint32_t n = rows.logical_shape()[-2];
    return ttnn::slice(rows, ttsl::SmallVector<uint32_t>{0, 0, 0, first}, ttsl::SmallVector<uint32_t>{1, 1, n, first + count},
                       ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
}

// DSV4_HC_PRE over the token rows: x and a gate as [1, 1, n_tokens, hc x n_embd], or the stream weights as
// [1, 1, n_tokens, hc]; stream s is columns [s x n_embd, (s + 1) x n_embd). The products and their sum over the streams are
// FLOAT32; the mix takes the dtype the stream form's reduction writes.
static ttnn::Tensor metalium_dsv4_hc_pre_rows(ggml_backend_metalium_context * ctx, const ggml_tensor * dst, float scale, bool gated,
                                              uint32_t hc, uint32_t n_tokens)
{
    const uint32_t n_embd = static_cast<uint32_t>(dst->ne[0]);
    ttnn::Tensor x = metalium_rows_of(dst->src[0], n_tokens, hc * n_embd);
    ttnn::Tensor w = metalium_rows_of(dst->src[1], n_tokens, gated ? hc * n_embd : hc);
    metalium_widen_mixed_float_pair(x, w);
    const tt::tt_metal::DataType mix_dtype = x.dtype();
    if(gated) {
        if(std::optional<ttnn::Tensor> mixed = ggml_metalium_hc_stream_mix(ctx, x, w, hc, scale, mix_dtype)) {
            return *mixed;
        }
    }
    const std::optional<const tt::tt_metal::DataType> f32 = tt::tt_metal::DataType::FLOAT32;
    std::optional<ttnn::Tensor> weighted;
    if(gated) {
        const ttnn::operations::unary::EltwiseUnaryWithParam sigmoid{ttnn::operations::unary::UnaryOpType::SIGMOID};
        weighted = ttnn::multiply(x, w, f32, std::nullopt, std::nullopt,
            /* post_activations = */ {}, /* lhs_activations = */ {},
            ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>(&sigmoid, 1));
    }
    std::optional<ttnn::Tensor> sum;
    for(uint32_t s = 0; s < hc; ++s) {
        ttnn::Tensor part = gated ? metalium_row_columns(*weighted, s * n_embd, n_embd)
                                  : ttnn::multiply(metalium_row_columns(x, s * n_embd, n_embd), metalium_row_columns(w, s, 1), f32);
        sum = sum.has_value() ? ttnn::add(*sum, part, f32) : std::move(part);
    }
    ttnn::Tensor mixed = ttnn::multiply(*sum, scale);
    return mixed.dtype() == mix_dtype ? mixed : ttnn::typecast(mixed, mix_dtype);
}

// In ttnn order x is [1, n_tokens, hc, n_embd]. The stream weights become [1, n_tokens, hc, 1] (a column per token) and the
// gate multiplies element-wise through the multiply's sigmoid; the reduction over the hc rows takes the scale. A prefill
// works on the token rows.
static void ggml_backend_metalium_dsv4_hc_pre(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    const uint32_t hc = static_cast<uint32_t>(dst->src[0]->ne[1]);
    const uint32_t n_tokens = static_cast<uint32_t>(dst->src[0]->ne[2]);
    if(ggml_metalium_hc_streams_pre(ctx, dst)) {
        return;
    }
    if(ggml_metalium_dsv4_hc_token_rows(n_tokens, hc, dst->ne[0])) {
        ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(
            metalium_dsv4_hc_pre_rows(ctx, dst, scale, gated, hc, n_tokens), dst));
        return;
    }

    auto x = realize_ggml_view(dst->src[0]);
    auto w = realize_ggml_view(dst->src[1]);
    if(!gated) {
        ttnn::Tensor rows = n_tokens > 1 ? ttnn::reshape(*w, ttnn::Shape({1, n_tokens, 1, hc})) : *w;
        w = std::make_shared<ttnn::Tensor>(ttnn::transpose(rows, -2, -1));
    }
    metalium_widen_mixed_float_pair(x, w);
    const std::optional<const tt::tt_metal::DataType> f32_out = x->dtype() == tt::tt_metal::DataType::FLOAT32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{};
    const ttnn::operations::unary::EltwiseUnaryWithParam sigmoid{ttnn::operations::unary::UnaryOpType::SIGMOID};
    const ttnn::Tensor weighted = ttnn::multiply(*x, *w, f32_out, std::nullopt, std::nullopt,
        /* post_activations = */ {}, /* lhs_activations = */ {},
        gated ? ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>(&sigmoid, 1)
              : ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>{});
    ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = true
    };
    const ttnn::Tensor mixed = ttnn::sum(weighted, 2, /*keepdim=*/true, dst_meta->memory_config, cfg, scale);
    ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(mixed, dst));
}

void ggml_metalium_run_dsv4_hc_pre(ggml_backend_metalium_context * ctx, ggml_tensor * node)
{
    ggml_backend_metalium_dsv4_hc_pre(ctx, node);
}

// DSV4_HC_POST with the identity comb over the token rows: the block output [1, 1, n_tokens, n_embd] times each stream's
// weight column, joined as [1, 1, n_tokens, hc x n_embd], plus the residual's rows; the sum goes back to the stream form
// [1, n_tokens, hc, n_embd] once.
static ttnn::Tensor metalium_dsv4_hc_post_rows(const ggml_tensor * dst, uint32_t n_embd, uint32_t hc, uint32_t n_tokens)
{
    ttnn::Tensor x = metalium_rows_of(dst->src[0], n_tokens, n_embd);
    ttnn::Tensor post = metalium_rows_of(dst->src[2], n_tokens, hc);
    metalium_widen_mixed_float_pair(x, post);
    const std::optional<const tt::tt_metal::DataType> f32_out = x.dtype() == tt::tt_metal::DataType::FLOAT32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{};
    std::vector<ttnn::Tensor> parts;
    parts.reserve(hc);
    for(uint32_t s = 0; s < hc; ++s) {
        parts.push_back(ttnn::multiply(x, metalium_row_columns(post, s, 1), f32_out));
    }
    ttnn::Tensor scattered = ttnn::concat(parts, 3);
    parts.clear();
    ttnn::Tensor residual = metalium_rows_of(dst->src[1], n_tokens, hc * n_embd);
    metalium_widen_mixed_float_pair(scattered, residual);
    const ttnn::Tensor out = ttnn::add(residual, scattered,
        scattered.dtype() == tt::tt_metal::DataType::FLOAT32 ? f32_out : std::optional<const tt::tt_metal::DataType>{});
    return ttnn::reshape(out, ttnn::Shape({1, n_tokens, hc, n_embd}));
}

// In ttnn order the block output is [1, n_tokens, 1, n_embd] (a row per token), the stream weights [1, n_tokens, hc, 1] (a
// column per token) and the residual [1, n_tokens, hc, n_embd]; the identity comb adds the outer product to the residual.
// A prefill works on the token rows.
static void ggml_backend_metalium_dsv4_hc_post(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, 2);
    GGML_ASSERT(dst->src[3] == nullptr);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const uint32_t n_embd = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t hc = static_cast<uint32_t>(dst->ne[1]);
    const uint32_t n_tokens = static_cast<uint32_t>(dst->ne[2]);
    if(ggml_metalium_hc_streams_post(ctx, dst)) {
        return;
    }
    if(ggml_metalium_dsv4_hc_token_rows(n_tokens, hc, n_embd)) {
        ggml_metalium_store_tensor(dst_meta, metalium_dsv4_hc_post_rows(dst, n_embd, hc, n_tokens));
        return;
    }

    auto x = realize_ggml_view(dst->src[0]);
    auto residual = realize_ggml_view(dst->src[1]);
    auto post = realize_ggml_view(dst->src[2]);
    if(n_tokens > 1) {
        x = std::make_shared<ttnn::Tensor>(ttnn::reshape(*x, ttnn::Shape({1, n_tokens, 1, n_embd})));
        post = std::make_shared<ttnn::Tensor>(ttnn::reshape(*post, ttnn::Shape({1, n_tokens, 1, hc})));
    }
    post = std::make_shared<ttnn::Tensor>(ttnn::transpose(*post, -2, -1));
    metalium_widen_mixed_float_pair(x, post);
    const std::optional<const tt::tt_metal::DataType> f32_out = x->dtype() == tt::tt_metal::DataType::FLOAT32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{};
    auto scattered = std::make_shared<ttnn::Tensor>(ttnn::multiply(*x, *post, f32_out));
    metalium_widen_mixed_float_pair(scattered, residual);
    ggml_metalium_store_tensor(dst_meta, ttnn::add(*residual, *scattered,
        scattered->dtype() == tt::tt_metal::DataType::FLOAT32 ? f32_out : std::optional<const tt::tt_metal::DataType>{},
        dst_meta->memory_config));
}

// DSV4_HC_POST with the identity comb in the stream form whose stream weights are outer x sigmoid(inner x the columns
// [first, first + hc) of `rows`): the scales and the sigmoid run as the broadcast multiply's rhs and post activations.
void ggml_metalium_dsv4_hc_post_gated(ggml_tensor * dst, const ggml_tensor * rows, uint32_t first, float inner, float outer)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const uint32_t n_embd = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t hc = static_cast<uint32_t>(dst->ne[1]);
    const uint32_t n_tokens = static_cast<uint32_t>(dst->ne[2]);
    auto x = realize_ggml_view(dst->src[0]);
    auto residual = realize_ggml_view(dst->src[1]);
    const auto held = realize_ggml_view(rows);
    ttnn::Tensor post = first == 0 && held->logical_shape()[-1] == hc ? *held : metalium_row_columns(*held, first, hc);
    if(n_tokens > 1) {
        x = std::make_shared<ttnn::Tensor>(ttnn::reshape(*x, ttnn::Shape({1, n_tokens, 1, n_embd})));
        post = ttnn::reshape(post, ttnn::Shape({1, n_tokens, 1, hc}));
    }
    auto weights = std::make_shared<ttnn::Tensor>(ttnn::transpose(post, -2, -1));
    metalium_widen_mixed_float_pair(x, weights);
    const std::optional<const tt::tt_metal::DataType> f32_out = x->dtype() == tt::tt_metal::DataType::FLOAT32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32) : std::optional<const tt::tt_metal::DataType>{};
    const std::array<EltwiseUnaryWithParam, 2> weight_acts{
        EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, inner}, EltwiseUnaryWithParam{UnaryOpType::SIGMOID}};
    const std::array<EltwiseUnaryWithParam, 1> post_acts{EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, outer}};
    auto scattered = std::make_shared<ttnn::Tensor>(ttnn::multiply(*x, *weights, f32_out, std::nullopt, std::nullopt,
        ttsl::Span<const EltwiseUnaryWithParam>(post_acts), /* lhs_activations = */ {},
        ttsl::Span<const EltwiseUnaryWithParam>(weight_acts)));
    metalium_widen_mixed_float_pair(scattered, residual);
    ggml_metalium_store_tensor(dst_meta, ttnn::add(*residual, *scattered,
        scattered->dtype() == tt::tt_metal::DataType::FLOAT32 ? f32_out : std::optional<const tt::tt_metal::DataType>{},
        dst_meta->memory_config));
}

static void ggml_backend_metalium_sum(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto t = realize_ggml_view(dst->src[0]);
    ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = true
    };
    ggml_metalium_store_tensor(dst_meta, ttnn::sum(*t, std::nullopt, false, std::nullopt, cfg));
}

static bool ggml_backend_metalium_can_sum_rows(const struct ggml_tensor * dst)
{
    GGML_UNUSED(dst);
    return true;
}

static void ggml_backend_metalium_row_reduce(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    auto t = realize_ggml_view(dst->src[0]);
    ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = true
    };
    if (dst->op == GGML_OP_SUM_ROWS) {
        ggml_metalium_store_tensor(dst_meta, ttnn::sum(*t, 3, /*keepdim=*/true, std::nullopt, cfg));
        return;
    }
    // MEAN: FLOAT32 in and out; BF16 input or output misses the 1e-7 MEAN tolerance. Consumers take the FLOAT32 tensor like
    // a SWIGLU F32 producer's.
    ttnn::Tensor in = t->dtype() == tt::tt_metal::DataType::FLOAT32 ? *t : ttnn::typecast(*t, tt::tt_metal::DataType::FLOAT32);
    ggml_metalium_store_tensor(dst_meta, ttnn::mean(in, 3, /*keepdim=*/true, std::nullopt, cfg));
}

// ttnn::argmax splits a row over the core grid only for a ROW_MAJOR operand reduced over its last dim (a TILE operand runs
// on one core), so the operand is untilized to its logical shape first (the multicore kernel reads padded_shape). UINT32
// row indices, ties to the lower index; the rank-3 [1, 1, rows] result is viewed as the rank-4 [1, 1, 1, rows] behind the
// graph's I32 [rows] vector.
static void ggml_backend_metalium_argmax(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    std::shared_ptr<ttnn::Tensor> t = realize_ggml_view(dst->src[0]);
    ttnn::Tensor rows = *t;
    if(rows.layout() == tt::tt_metal::Layout::TILE) {
        ttsl::SmallVector<uint32_t> end;
        for(size_t dim = 0; dim < rows.logical_shape().rank(); ++dim) {
            end.push_back(rows.logical_shape()[dim] - 1);
        }
        rows = ttnn::untilize_with_unpadding(rows, ttnn::Shape(end));
    }
    GGML_ASSERT(rows.layout() == tt::tt_metal::Layout::ROW_MAJOR && rows.padded_shape() == rows.logical_shape());
    ttnn::Tensor picks = ttnn::argmax(rows, -1, /*keepdim=*/false);
    ggml_metalium_store_tensor(dst_meta, ttnn::reshape(picks, ttnn::Shape({1, 1, 1, (uint32_t) dst->ne[0]})));
}

// The row padded up to `padded_width` columns with `value` (a device program, so trace capture allows it).
static ttnn::Tensor metalium_pad_row(const ttnn::Tensor & row, int64_t padded_width, float value)
{
    ttsl::SmallVector<std::array<uint32_t, 2>> padding(row.logical_shape().rank(), {0, 0});
    padding.back() = {0, (uint32_t) (padded_width - row.logical_shape()[-1])};
    return ttnn::pad(row, padding, value);
}

// The row padded with the value that sorts last (-inf for the largest, +inf for the smallest) up to the plan's width, for
// the k ids alone. ttnn::sort and ttnn::topk are not stable, so a real infinity of the row would tie with the pad and let
// a pad column into the first k: the row is first clamped to the finite range of its dtype on the pad's side. A BF16 row
// is clamped one code inside the largest finite BF16, since on Blackhole ttnn::topk raises every -inf (the pad included)
// to the lowest finite BF16 on some paths, and a pad at that code would tie with the clamped row again.
static ttnn::Tensor metalium_pad_row_finite(const ttnn::Tensor & row, const ggml_metalium_selection_plan & plan, bool largest)
{
    if(plan.padded_width <= row.logical_shape()[-1]) {
        return row;
    }
    constexpr float infinity = std::numeric_limits<float>::infinity();
    constexpr float bf16_bound = std::bit_cast<float>(uint32_t{0x7F7E0000});
    const float finite = row.dtype() == tt::tt_metal::DataType::FLOAT32 ? std::numeric_limits<float>::max() : bf16_bound;
    const ttnn::Tensor finite_row = largest ? ttnn::clamp(row, -finite, infinity) : ttnn::clamp(row, -infinity, finite);
    return metalium_pad_row(finite_row, plan.padded_width, largest ? -infinity : infinity);
}

// A chunked TOP_K's label key: (chunk rows, chunk columns, chunks), the rows being every row of the operand in chunks.
static std::array<int64_t, 3> metalium_topk_chunk_key(int64_t rows, const ggml_metalium_selection_plan & plan)
{
    const int64_t chunks = plan.padded_width / plan.chunk;
    return {rows * chunks, plan.chunk, chunks};
}

// The [1, 1, rows x chunks, chunk] UINT32 tiles a chunked TOP_K labels its chunk columns with: row i, column c holds
// (i % chunks) * chunk + c, the column's id in its row.
static ttnn::Tensor metalium_topk_chunk_labels(ggml_backend_metalium_context * ctx, const std::array<int64_t, 3> & key)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    return metalium_trace_constant(state != nullptr ? &state->topk_chunk_labels : nullptr, ctx->runtime->topk_chunk_labels, key, [&] {
        const auto [chunk_rows, chunk, chunks] = key;
        std::vector<uint32_t> labels(static_cast<size_t>(chunk_rows * chunk));
        for(int64_t i = 0; i < chunk_rows; i++) {
            for(int64_t c = 0; c < chunk; c++) {
                labels[static_cast<size_t>(i * chunk + c)] = static_cast<uint32_t>((i % chunks) * chunk + c);
            }
        }
        const tt::tt_metal::TensorSpec spec(ttnn::Shape({1u, 1u, static_cast<uint32_t>(chunk_rows), static_cast<uint32_t>(chunk)}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::DRAM_MEMORY_CONFIG));
        return ttnn::Tensor::from_vector(std::move(labels), spec, ctx->device->get_mesh_device().get());
    });
}

// The ids of the k largest of every row under a topk_chunked plan, as UINT32, exact in the row's dtype: the row padded
// with its lowest value to whole chunks, every chunk its own row, ttnn::topk of each with its columns' row-wide ids as
// labels, then ttnn::topk over each row's chunk picks with their labels (padded to the op's 64-column floor).
static ttnn::Tensor metalium_select_top_k_chunked(ggml_backend_metalium_context * ctx, const ttnn::Tensor & row,
                                                  const ggml_metalium_selection_plan & plan, int64_t k)
{
    const std::array<uint32_t, 4> shape = row.logical_shape().to_array_4D();
    const uint32_t rows = shape[0] * shape[1] * shape[2];
    const std::array<int64_t, 3> key = metalium_topk_chunk_key(rows, plan);
    const uint32_t chunk_rows = static_cast<uint32_t>(key[0]), chunk = static_cast<uint32_t>(key[1]), chunks = static_cast<uint32_t>(key[2]);
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const ttnn::Tensor padded = metalium_pad_row_finite(row, plan, /*largest*/ true);
    const ttnn::Tensor by_chunk = ttnn::reshape(padded, ttnn::Shape({1u, 1u, chunk_rows, chunk}));
    std::vector<ttnn::Tensor> first = ttnn::topk(by_chunk, static_cast<uint32_t>(k), -1, /*largest*/ true, /*sorted*/ false,
        std::nullopt, std::nullopt, metalium_topk_chunk_labels(ctx, key));
    const uint32_t picks = chunks * static_cast<uint32_t>(k);
    const uint32_t width = std::max<uint32_t>(picks, static_cast<uint32_t>(ggml_metalium_topk_min_width));
    ttnn::Tensor values = ttnn::reshape(first[0], ttnn::Shape({1u, 1u, rows, picks}));
    ttnn::Tensor labels = ttnn::reshape(first[1].dtype() == tt::tt_metal::DataType::UINT32 ? first[1]
                                        : ttnn::typecast(first[1], tt::tt_metal::DataType::UINT32), ttnn::Shape({1u, 1u, rows, picks}));
    if(width != picks) {
        values = metalium_pad_row(values, width, -infinity);
        labels = metalium_pad_row(labels, width, 0.0f);
    }
    std::vector<ttnn::Tensor> second = ttnn::topk(values, static_cast<uint32_t>(k), -1, /*largest*/ true, /*sorted*/ true,
        std::nullopt, std::nullopt, labels);
    ttnn::Tensor ids = second[1].dtype() == tt::tt_metal::DataType::UINT32 ? second[1] : ttnn::typecast(second[1], tt::tt_metal::DataType::UINT32);
    return ttnn::reshape(ids, ttnn::Shape({shape[0], shape[1], shape[2], static_cast<uint32_t>(k)}));
}

// The ids of the k largest (DESC) or smallest (ASC) of every row through ttnn::topk, sorted, as UINT32. ttnn::topk takes
// BFLOAT16 (or BFLOAT8_B) rows: a computed FLOAT32 row is rounded to BF16 here, as the ordinary F32 upload does. The row
// is padded up to the plan's width next: the multi-core plan pads to the factory's threshold so one row splits over cores.
static ttnn::Tensor metalium_select_top_k(const ttnn::Tensor & row, const ggml_metalium_selection_plan & plan, int64_t k, bool largest)
{
    const ttnn::Tensor rounded = row.dtype() == tt::tt_metal::DataType::FLOAT32 ? ttnn::typecast(row, tt::tt_metal::DataType::BFLOAT16) : row;
    ttnn::Tensor ids = std::move(ttnn::topk(metalium_pad_row_finite(rounded, plan, largest), (uint32_t) k, -1, largest, /*sorted*/ true).at(1));
    return ids.dtype() == tt::tt_metal::DataType::UINT32 ? ids : ttnn::typecast(ids, tt::tt_metal::DataType::UINT32);
}

// Whether an index op's operand is FLOAT32 on the device: an F32 storage leaf, or an index operand of this pass.
static bool metalium_index_op_f32_operand(const ggml_backend_metalium_context * ctx, const ggml_tensor * node)
{
    return ggml_metalium_swiglu_f32_storage_leaf(node->src[0]) || ctx->index_f32_operands.count(node->src[0]) != 0;
}

// The first k columns of the full order of every row as UINT32 (ttnn::sort's ids are UINT32 for a FLOAT32 row, else
// UINT16); every distinct value keeps its place, equal values come in any order. A row narrower than the plan's width is
// padded to it with the value that sorts last so that ttnn::sort neither pads nor cuts it. A BFLOAT16 row is widened to
// FLOAT32, exactly, and infinities are clamped to the FLOAT32 extreme, so one sort of the widened row is exact. A FLOAT32
// row has no wider dtype, so its real infinities and the pad columns tie and come out mixed: a second sort keys every
// column by its id in the tail and by -1 ahead of it, so the head keeps the first order's ids and the tail takes the
// second's. For a row without NaN the first `width` columns are then a permutation of the row; a NaN (whose place
// ggml-cpu leaves unspecified too) can split the tail and let a pad id in. Ids stay exact in FLOAT32 (width below 2^24).
static ttnn::Tensor metalium_sorted_order(const ttnn::Tensor & row, const ggml_metalium_selection_plan & plan, int64_t k, bool descending)
{
    const auto as_uint32 = [](ttnn::Tensor ids) {
        return ids.dtype() == tt::tt_metal::DataType::UINT32 ? ids : ttnn::typecast(ids, tt::tt_metal::DataType::UINT32);
    };
    if(plan.padded_width <= row.logical_shape()[-1]) {
        return metalium_first_columns(as_uint32(std::move(ttnn::sort(row, -1, descending).at(1))), k);
    }
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const float pad = descending ? -infinity : infinity;
    if(row.dtype() != tt::tt_metal::DataType::FLOAT32) {
        constexpr float extreme = std::numeric_limits<float>::max();
        const ttnn::Tensor wide = ttnn::typecast(row, tt::tt_metal::DataType::FLOAT32);
        const ttnn::Tensor finite = descending ? ttnn::clamp(wide, -extreme, infinity) : ttnn::clamp(wide, -infinity, extreme);
        return metalium_first_columns(as_uint32(std::move(ttnn::sort(metalium_pad_row(finite, plan.padded_width, pad), -1, descending).at(1))), k);
    }
    std::vector<ttnn::Tensor> sorted = ttnn::sort(metalium_pad_row(row, plan.padded_width, pad), -1, descending);
    const ttnn::Tensor & values = sorted[0];
    const ttnn::Tensor ids = ttnn::typecast(as_uint32(std::move(sorted[1])), tt::tt_metal::DataType::FLOAT32);
    const ttnn::Tensor tail = descending ? ttnn::isneginf(values) : ttnn::isposinf(values);
    const ttnn::Tensor tail_ids = std::move(ttnn::sort(ttnn::where(tail, ids, -1.0f), -1, /*descending*/ false).at(0));
    const ttnn::Tensor order = ttnn::where(ttnn::ltz(tail_ids), ids, tail_ids);
    return metalium_first_columns(ttnn::typecast(order, tt::tt_metal::DataType::UINT32), k);
}

// ARGSORT: the order of every row. With GGML_METALIUM_TOPK_IDS on, an ARGSORT this pass reads only through k-column
// prefix views stores the k ids alone (realize_ggml_view serves the prefix views and refuses every other reader);
// otherwise, and for a FLOAT32 operand, the full order.
static void ggml_backend_metalium_argsort(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const bool descending = ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC;
    std::shared_ptr<ttnn::Tensor> row = realize_ggml_view(dst->src[0]);
    const auto claim = ctx->argsort_prefix.find(dst);
    const int64_t prefix = claim != ctx->argsort_prefix.end() ? claim->second : 0;
    const ggml_metalium_router_policy policy = metalium_router_policy(*ctx->device);
    const ggml_metalium_selection_plan plan = ggml_metalium_selection_plan_for(
        dst->ne[0], prefix, ggml_metalium_row_tiles(dst), metalium_index_op_f32_operand(ctx, dst), policy.topk_ids, policy.geometry);
    GGML_ASSERT(plan.kernel != ggml_metalium_selection_kernel::none && "metalium: supports_op admitted an ARGSORT the plan refuses");
    const bool k_ids = plan.kernel == ggml_metalium_selection_kernel::topk_single_core ||
                       plan.kernel == ggml_metalium_selection_kernel::topk_multi_core ||
                       plan.kernel == ggml_metalium_selection_kernel::topk_large_rows;
    dst_meta->topk_prefix = k_ids ? prefix : 0;
    ggml_metalium_store_tensor(dst_meta, k_ids ? metalium_select_top_k(*row, plan, prefix, descending)
                                               : metalium_sorted_order(*row, plan, dst->ne[0], descending));
}

// TOP_K: the ids of the k largest of every row, order unspecified (ggml-cpu makes no order promise): ttnn::topk under the
// plan, else the first k columns of ttnn::sort's descending order. The sort reads the row in its own dtype, padded to the
// plan's power-of-two width first: the composite sorts it as it stands and a 1-wide row never reaches its early exit. The
// plan is the one supports_op admitted, so it never refuses here.
static void ggml_backend_metalium_top_k(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    std::shared_ptr<ttnn::Tensor> row = realize_ggml_view(dst->src[0]);
    const ggml_metalium_router_policy policy = metalium_router_policy(*ctx->device);
    const ggml_metalium_selection_plan plan = ggml_metalium_selection_plan_for(
        dst->src[0]->ne[0], dst->ne[0], ggml_metalium_row_tiles(dst->src[0]), metalium_index_op_f32_operand(ctx, dst),
        policy.topk_ids, policy.geometry, /*chunked_ok*/ true);
    GGML_ASSERT(plan.kernel != ggml_metalium_selection_kernel::none && "metalium: supports_op admitted a TOP_K the plan refuses");
    if(plan.kernel == ggml_metalium_selection_kernel::topk_chunked) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::router_family);
        ggml_metalium_store_tensor(dst_meta, metalium_select_top_k_chunked(ctx, *row, plan, dst->ne[0]));
        return;
    }
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    admission.mark_taken(ggml_metalium_arch_path::router_family);
    if(plan.kernel == ggml_metalium_selection_kernel::sort_cross_core) {
        admission.mark_taken(ggml_metalium_arch_path::top_k_wide);
    }
    if(plan.kernel == ggml_metalium_selection_kernel::topk_single_core || plan.kernel == ggml_metalium_selection_kernel::topk_multi_core ||
       plan.kernel == ggml_metalium_selection_kernel::topk_large_rows) {
        ggml_metalium_store_tensor(dst_meta, metalium_select_top_k(*row, plan, dst->ne[0], /*largest*/ true));
        return;
    }
    ttnn::Tensor order = std::move(ttnn::sort(metalium_pad_row_finite(*row, plan, /*largest*/ true), -1, /*descending*/ true).at(1));
    if(order.dtype() != tt::tt_metal::DataType::UINT32) {
        order = ttnn::typecast(order, tt::tt_metal::DataType::UINT32);
    }
    ggml_metalium_store_tensor(dst_meta, metalium_first_columns(order, dst->ne[0]));
}

// FILL: the result's shape holding one constant, written by a device program (ttnn::moreh_full: BFLOAT16 or FLOAT32,
// every dim > 0). The operand carries the shape only and is never read; the constant rounds to the result's device dtype
// like any computed F32 value.
static void ggml_backend_metalium_fill(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    admission.mark_taken(ggml_metalium_arch_path::router_family);
    admission.mark_taken(ggml_metalium_arch_path::moe_groups);
    ggml_metalium_store_tensor(dst_meta, ttnn::moreh_full(
        {(uint32_t) dst->ne[3], (uint32_t) dst->ne[2], (uint32_t) dst->ne[1], (uint32_t) dst->ne[0]},
        ggml_get_op_params_f32(dst, 0), ctx->device->get_mesh_device().get(), ggml2tt_type_for_tensor(dst, ctx->device->arch()),
        tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG));
}

// TOP_K_MASK: a count of every row's kept cells, then the mask's constant where the count is positive and -inf elsewhere.
// Ids ride FLOAT32 tiles (exact below 2^24); an out-of-range id goes to a dump column past the row, sliced off. A scatter
// index is ROW_MAJOR UINT32 made from FLOAT32 (ttnn::scatter refuses a 32-bit TILE index longer than 256, and untilizing
// one that long corrupts it). Device programs only, so the pass may run under trace capture.
static void ggml_backend_metalium_top_k_mask(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);

    const ggml_tensor * score = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra = dst->src[4];
    const uint32_t n_kv = (uint32_t) dst->ne[0];
    const uint32_t rows = (uint32_t) ggml_nrows(dst);
    const uint32_t n_pick = (uint32_t) (blocks != nullptr ? blocks->ne[1] : score != nullptr ? score->ne[0] : n_kv);
    auto * mesh = ctx->device->get_mesh_device().get();

    auto constant = [mesh](uint32_t r, uint32_t w, float value) {
        return ttnn::moreh_full({1, 1, r, w}, value, mesh, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                ttnn::DRAM_MEMORY_CONFIG);
    };
    // an uploaded index is reshaped while ROW_MAJOR, a tiled one after its FLOAT32 cast: no 32-bit tile relayout
    auto ids = [](const ggml_tensor * t, uint32_t r, uint32_t w) {
        const ttnn::Tensor x = *realize_ggml_view(t);
        const ttnn::Shape shape({1, 1, r, w});
        if(x.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
            return ttnn::typecast(ttnn::tilize_with_zero_padding(ttnn::reshape(x, shape)), tt::tt_metal::DataType::FLOAT32);
        }
        return ttnn::reshape(ttnn::typecast(x, tt::tt_metal::DataType::FLOAT32), shape);
    };
    auto scatter_index = [](const ttnn::Tensor & x, uint32_t limit) {
        const ttnn::Tensor in_range = ttnn::logical_and(ttnn::ge(x, 0.0f), ttnn::lt(x, (float) limit));
        const ttnn::Tensor index = ttnn::to_layout(ttnn::where(in_range, x, (float) limit), tt::tt_metal::Layout::ROW_MAJOR);
        return ttnn::typecast(index, tt::tt_metal::DataType::UINT32);
    };
    auto first_columns = [](const ttnn::Tensor & x, uint32_t r, uint32_t w) {
        return ttnn::slice(x, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{1, 1, r, w},
                           ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };

    // the live picks: 1 at every in-range pick whose score is above -inf
    const uint32_t n_top = (uint32_t) dst->src[1]->ne[0];
    ttnn::Tensor picked = ttnn::scatter(constant(rows, n_pick + 1, 0.0f), -1, scatter_index(ids(dst->src[1], rows, n_top), n_pick),
                                        constant(rows, n_top, 1.0f));
    picked = first_columns(picked, rows, n_pick);
    if(score != nullptr) {
        const ttnn::Tensor scores = ttnn::reshape(*realize_ggml_view(score), ttnn::Shape({1, 1, rows, n_pick}));
        picked = ttnn::multiply(picked, ttnn::logical_not(ttnn::isneginf(scores)));
    }

    // the kept cells: a pick's block members (a scatter-add, blocks may share cells) or the pick itself
    ttnn::Tensor kept = picked;
    if(blocks != nullptr) {
        const uint32_t members = (uint32_t) (blocks->ne[0] * blocks->ne[1]);
        const ttnn::Tensor cells = ttnn::repeat(ids(blocks, 1, members), ttnn::Shape({1, 1, rows, 1}));
        kept = ttnn::scatter_add(constant(rows, n_kv + 1, 0.0f), -1, scatter_index(cells, n_kv),
                                 ttnn::repeat_interleave(picked, (uint32_t) blocks->ne[0], 3));
        kept = first_columns(kept, rows, n_kv);
    }
    if(extra != nullptr) {
        const uint32_t n_extra = (uint32_t) extra->ne[0];
        const ttnn::Tensor extras = ttnn::scatter(constant(rows, n_kv + 1, 0.0f), -1, scatter_index(ids(extra, rows, n_extra), n_kv),
                                                  constant(rows, n_extra, 1.0f));
        kept = ttnn::add(kept, first_columns(extras, rows, n_kv));
    }

    const float keep = ggml_get_op_params_f32(dst->src[0], 0);
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(
        ttnn::where(ttnn::gtz(kept), keep, -std::numeric_limits<float>::infinity()), dst));
}

// LIGHTNING_INDEXER, per stream: one matmul of the [heads, tokens, head size] queries against the keys (the key batch
// broadcast), FLOAT32 out with FP32 accumulation, the ReLU, the head weights as a column scale, the sum over heads and the
// stream's mask row added. Two BFLOAT16 operands multiply as they are; a FLOAT32 one takes the other to FLOAT32.
static void ggml_backend_metalium_lightning_indexer(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const uint32_t dim = (uint32_t) q->ne[0], heads = (uint32_t) q->ne[1];
    const uint32_t streams = (uint32_t) q->ne[3], n_kv = (uint32_t) k->ne[2], mask_streams = (uint32_t) dst->src[3]->ne[3];
    const ttnn::WormholeComputeKernelConfig config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };

    // the keys [D, 1, n_kv, S] are often a reshape of the gathered [D, n_kv, S] rows: the nearest contiguous producer is
    // realized instead of the one-row-per-tile layout of the reshape
    const ggml_tensor * key_rows = k;
    while(key_rows->op == GGML_OP_RESHAPE && key_rows->src[0] != nullptr && ggml_is_contiguous(key_rows->src[0])) {
        key_rows = key_rows->src[0];
    }
    ttnn::Tensor queries = *realize_ggml_view(q);                                                      // [S, T, H, D]
    ttnn::Tensor keys = ttnn::reshape(*realize_ggml_view(key_rows), ttnn::Shape({streams, 1, n_kv, dim}));
    const tt::tt_metal::DataType operands =
        queries.dtype() == tt::tt_metal::DataType::FLOAT32 || keys.dtype() == tt::tt_metal::DataType::FLOAT32
            ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16;
    auto as = [](const ttnn::Tensor & t, tt::tt_metal::DataType dtype) { return t.dtype() == dtype ? t : ttnn::typecast(t, dtype); };
    queries = as(ttnn::permute(queries, ttsl::SmallVector<int64_t>{0, 2, 1, 3}), operands);           // [S, H, T, D]
    keys = as(keys, operands);
    const ttnn::Tensor weights = as(ttnn::permute(*realize_ggml_view(dst->src[2]), ttsl::SmallVector<int64_t>{0, 3, 2, 1}),
                                    tt::tt_metal::DataType::FLOAT32);                                  // [S, H, T, 1]
    const ttnn::Tensor mask = as(*realize_ggml_view(dst->src[3]), tt::tt_metal::DataType::FLOAT32);   // [M, 1, T, n_kv]

    auto stream = [](const ttnn::Tensor & t, uint32_t s) {
        const ttnn::Shape & shape = t.logical_shape();
        return ttnn::slice(t, ttsl::SmallVector<uint32_t>{s, 0, 0, 0}, ttsl::SmallVector<uint32_t>{s + 1, shape[1], shape[2], shape[3]},
                           ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    };
    std::vector<ttnn::Tensor> scores;
    for(uint32_t s = 0; s < streams; ++s) {
        const ttnn::Tensor products = ttnn::operations::matmul::matmul(
            streams == 1 ? queries : stream(queries, s), streams == 1 ? keys : stream(keys, s), false, true, std::nullopt,
            tt::tt_metal::DataType::FLOAT32, std::nullopt, std::nullopt, config);                     // [1, H, T, n_kv]
        const ttnn::Tensor weighted = ttnn::multiply(ttnn::relu(products), streams == 1 ? weights : stream(weights, s));
        const ttnn::Tensor summed = heads == 1 ? weighted : ttnn::sum(weighted, 1, /*keepdim*/ true, std::nullopt, config);
        scores.push_back(ttnn::add(summed, mask_streams == 1 ? mask : stream(mask, s)));
    }
    const ttnn::Tensor result = scores.size() == 1 ? scores.front() : ttnn::concat(scores, 0);
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    ggml_metalium_store_tensor(dst_meta, reshape_tt_tensor_into_ggml(
        ttnn::typecast(result, ggml2tt_type_for_tensor(dst, ctx->device->arch())), dst));
}

// ADD_ID: the k * tokens ids flattened to one index row, the bias rows gathered from the [1, n_expert, width] table and
// added to the rows; a marked SWIGLU operand keeps the F32 contract the way the binary ops do. Past the gather's
// single-pass bound the ids go in tile-aligned chunks of whole tokens whose gathered rows are concatenated; the last chunk
// is zero-padded to full size (row 0 of the table) and the extra rows sliced off. Device programs only: the pass may run
// under trace capture, which refuses a host write.
static void ggml_backend_metalium_add_id(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    // moe_groups_bias: the MUL_MAT_ID added the bias to the rows it handed on
    if(auto * product = static_cast<ggml_tensor_extra_metalium *>(dst->src[0]->extra); product != nullptr && product->groups_bias_added) {
        GGML_ASSERT(ctx->compiler != nullptr && ctx->compiler->groupsBias(dst->src[0]) == dst &&
                    (product->slot_rows != nullptr || product->group_rows != nullptr) && "a bias added inside the groups' matmul");
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(dst->extra);
        meta->tensor.reset();
        meta->slot_rows = std::move(product->slot_rows);
        meta->group_rows = std::move(product->group_rows);
        product->groups_bias_added = false;
        return;
    }
    // moe_decode_bias: the one-token MUL_MAT_ID added the bias inside its sparse matmul; its product, in the dtype its SWIGLU
    // boundary asked for, is this node's
    if(auto * product = static_cast<ggml_tensor_extra_metalium *>(dst->src[0]->extra); product != nullptr && product->decode_bias_added) {
        GGML_ASSERT(ctx->compiler != nullptr && ctx->compiler->decodeBias(dst->src[0]) == dst && product->tensor != nullptr &&
                    "a bias added inside the one-token sparse matmul");
        auto * meta = static_cast<ggml_tensor_extra_metalium *>(dst->extra);
        GGML_ASSERT(!meta->swiglu_f32 || product->tensor->dtype() == tt::tt_metal::DataType::FLOAT32);
        ttnn::Tensor handed = *product->tensor;
        const bool slab = product->expert_slab;
        product->decode_bias_added = false;
        if(slab) {
            ggml_metalium_store_expert_slab(meta, std::move(handed));
        } else {
            ggml_metalium_store_tensor(meta, std::move(handed));
        }
        return;
    }
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::add_id);
    if(g_debug_flags.print_rejected_ops) {
        // a node kept over its DRAM share for the fold (add-id-fold.hpp) whose bias did not fold after all
        const uint64_t dram_bytes = metalium_dram_bytes(*ctx->device);
        if(!ggml_metalium_admits_add_id(dst, sizeof(float), (uint64_t) ((double) dram_bytes * g_add_id_max_dram_fraction))) {
            metalium_log_once(fmt::format("ADD_ID [{}, {}, {}] over its DRAM share runs per-op: its bias did not fold "
                "into the expert-groups matmul", dst->ne[0], dst->ne[1], dst->ne[2]));
        }
    }

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const ggml_tensor * ids = dst->src[2];
    const uint32_t width = (uint32_t) dst->ne[0];
    const uint32_t count = (uint32_t) (dst->ne[1] * dst->ne[2]);

    ttnn::Tensor index = *realize_ggml_view(ids);
    if(index.layout() == tt::tt_metal::Layout::TILE) {
        ttsl::SmallVector<uint32_t> end;
        for(size_t dim = 0; dim < index.logical_shape().rank(); ++dim) {
            end.push_back(index.logical_shape()[dim] - 1);
        }
        index = ttnn::untilize_with_unpadding(index, ttnn::Shape(end));
    }
    index = ttnn::reshape(index, ttnn::Shape({1, count}));
    // A skipped (-1) id picks a zero row appended to the table, so the gather stays inside it; ARGSORT / TOP_K picks are in
    // range. -1 arrives as UINT32 0xFFFFFFFF, out of range as a FLOAT32.
    const uint32_t n_bias = (uint32_t) dst->src[1]->ne[1];
    const ggml_tensor * picker = ggml_metalium_swiglu_f32_operand_storage(ids);
    const bool guard = picker == nullptr || (picker->op != GGML_OP_ARGSORT && picker->op != GGML_OP_TOP_K);
    if(guard) {
        const ttnn::Tensor x = ttnn::typecast(ttnn::tilize_with_zero_padding(index), tt::tt_metal::DataType::FLOAT32);
        const ttnn::Tensor in_range = ttnn::logical_and(ttnn::ge(x, 0.0f), ttnn::lt(x, (float) n_bias));
        index = ttnn::typecast(ttnn::to_layout(ttnn::where(in_range, x, (float) n_bias), tt::tt_metal::Layout::ROW_MAJOR),
                               tt::tt_metal::DataType::UINT32);
    }

    // moe_slab_decode: a one-token product held as [1, k, 1, N] takes its bias rows in that form
    const auto * rows_meta = static_cast<const ggml_tensor_extra_metalium *>(dst->src[0]->extra);
    const bool slab = rows_meta != nullptr && rows_meta->expert_slab && rows_meta->tensor != nullptr && dst->ne[2] == 1 &&
        ctx->compiler != nullptr && ctx->compiler->producesExpertSlab(dst);
    auto rows = slab ? rows_meta->tensor : realize_ggml_view(dst->src[0]);
    ttnn::Tensor table = ttnn::reshape(*realize_ggml_view(dst->src[1]), ttnn::Shape({1, n_bias, width}));
    if(guard) {
        table = ttnn::pad(table, ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {0, 1}, {0, 0}}, 0.0f);
    }
    ttnn::Tensor bias;
    if(count <= ggml_metalium_gather_single_pass_rows) {
        bias = ttnn::tosa::gather(table, ttnn::tilize_with_zero_padding(index), std::nullopt);
    } else {
        const uint32_t chunk = (uint32_t) ggml_metalium_add_id_chunk_picks(dst->ne[1]);
        const uint32_t padded = (count + chunk - 1) / chunk * chunk;
        if(padded != count) {
            index = ttnn::pad(index, ttsl::SmallVector<ttnn::operations::data_movement::PadSpecDim>{{0, 0}, {0, padded - count}}, 0.0f);
        }
        std::vector<ttnn::Tensor> pieces;
        for(uint32_t start = 0; start < padded; start += chunk) {
            ttnn::Tensor piece = ttnn::slice(index, ttsl::SmallVector<uint32_t>{0, start}, ttsl::SmallVector<uint32_t>{1, start + chunk}, ttsl::SmallVector<uint32_t>{1, 1});
            pieces.push_back(ttnn::tosa::gather(table, ttnn::tilize_with_zero_padding(piece), std::nullopt));
        }
        bias = ttnn::concat(pieces, 1);
        if(padded != count) {
            bias = ttnn::slice(bias, ttsl::SmallVector<uint32_t>{0, 0, 0}, ttsl::SmallVector<uint32_t>{1, count, width}, ttsl::SmallVector<uint32_t>{1, 1, 1});
        }
    }
    bias = ttnn::reshape(bias, slab ? ttnn::Shape({1, (uint32_t) dst->ne[1], 1, width})
                                    : ttnn::Shape({1, (uint32_t) dst->ne[2], (uint32_t) dst->ne[1], width}));

    const auto output_dtype = dst_meta->swiglu_f32
        ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
        : std::optional<const tt::tt_metal::DataType>{};
    if(dst_meta->swiglu_f32) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::swiglu_f32);
        rows = std::make_shared<ttnn::Tensor>(metalium_swiglu_f32_operand(dst->src[0], *rows));
        bias = metalium_swiglu_f32_operand(dst->src[1], bias);
    }
    ttnn::Tensor out = ttnn::add(*rows, bias, output_dtype);
    if(dst_meta->swiglu_f32) {
        GGML_ASSERT(out.dtype() == tt::tt_metal::DataType::FLOAT32);
    }
    if(slab) {
        ggml_metalium_store_expert_slab(dst_meta, std::move(out));
    } else {
        ggml_metalium_store_tensor(dst_meta, std::move(out));
    }
}

// A refused GLU is logged once per form and rule: supports_op asks for every GLU node of every graph.
static bool ggml_backend_metalium_can_glu(const struct ggml_tensor * dst, const ggml_metalium_admission & admission)
{
    const ggml_glu_op op = ggml_get_glu_op(dst);
    const char * reason = nullptr;
    if(ggml_metalium_admits_glu(op, admission, dst->type == GGML_TYPE_F32,
                                ggml_get_op_params_f32(dst, 2), ggml_get_op_params_f32(dst, 3), &reason)) {
        return true;
    }
    metalium_log_once(fmt::format("GLU: {} is not run on the device: {}", ggml_glu_op_name(op), reason));
    return false;
}

// The activations a GLU node runs inside its multiply: `gate` on the gated operand, `up` on the other.
static void metalium_glu_activations(const ggml_tensor * dst,
                                     std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> & gate_activation,
                                     std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> & up_activation)
{
    using ttnn::operations::unary::UnaryOpType;
    // The activations follow ggml-cpu: GEGLU is the tanh form, GEGLU_ERF the exact form, GEGLU_QUICK = silu(1.702x)/1.702,
    // SWIGLU_OAI = min(g, limit)*sigmoid(alpha*min(g, limit)) * (clamp(u, -limit, limit) + 1); alpha != 0 by can_glu.
    switch(ggml_get_glu_op(dst)) {
        case GGML_GLU_OP_REGLU:
            gate_activation.emplace_back(UnaryOpType::RELU);
            break;
        case GGML_GLU_OP_GEGLU:
            gate_activation.emplace_back(UnaryOpType::GELU_TANH);
            break;
        case GGML_GLU_OP_GEGLU_ERF:
            gate_activation.emplace_back(UnaryOpType::GELU, 0.0f);
            break;
        case GGML_GLU_OP_GEGLU_QUICK:
            gate_activation.emplace_back(UnaryOpType::MUL_UNARY_SFPU, 1.702f);
            gate_activation.emplace_back(UnaryOpType::SILU);
            gate_activation.emplace_back(UnaryOpType::MUL_UNARY_SFPU, 1.0f / 1.702f);
            break;
        case GGML_GLU_OP_SWIGLU:
            gate_activation.emplace_back(UnaryOpType::SILU);
            break;
        case GGML_GLU_OP_SWIGLU_OAI: {
            const float alpha = ggml_get_op_params_f32(dst, 2);
            const float limit = ggml_get_op_params_f32(dst, 3);
            up_activation.emplace_back(UnaryOpType::CLAMP_TSS, -limit, limit);
            up_activation.emplace_back(UnaryOpType::ADD_UNARY_SFPU, 1.0f);
            gate_activation.emplace_back(UnaryOpType::MINIMUM, limit);
            gate_activation.emplace_back(UnaryOpType::MUL_UNARY_SFPU, alpha);
            gate_activation.emplace_back(UnaryOpType::SILU);
            gate_activation.emplace_back(UnaryOpType::MUL_UNARY_SFPU, 1.0f / alpha);
            break;
        }
        case GGML_GLU_OP_SWIGLU_CLAMP: {
            // ggml-cpu/ops.cpp: silu(min(gate, limit)) * clamp(up, -limit, limit).
            const float limit = ggml_get_op_params_f32(dst, 3);
            gate_activation.emplace_back(UnaryOpType::MINIMUM, limit);
            gate_activation.emplace_back(UnaryOpType::SILU);
            up_activation.emplace_back(UnaryOpType::CLAMP_TSS, -limit, limit);
            break;
        }
        default:
            GGML_ASSERT(false && "Unsupported GLU operation");
    }
}

// One binary program over a (up) and b (gate), as prepared by the caller; the result is in `layout` (nullopt: the operands').
static ttnn::Tensor metalium_glu_multiply(const ggml_tensor * dst, ttnn::Tensor a, ttnn::Tensor b, bool preserve_swiglu_f32,
                                          const std::optional<tt::tt_metal::MemoryConfig> & layout = ttnn::DRAM_MEMORY_CONFIG)
{
    const int swap = ggml_get_op_params_i32(dst, 1);
    if(swap) {
        std::swap(a, b);
    }

    // A FLOAT32 operand meets a BF16 gate: the fused SILU-multiply over that pair returns inf on Wormhole, so widen the BF16 one first.
    metalium_widen_mixed_float_pair(a, b);

    // One binary program: the gate activation runs on the b operand inside the multiply, the up-side
    // clamp of SWIGLU_OAI and SWIGLU_CLAMP on the a operand.
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> gate_activation;
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> up_activation;
    metalium_glu_activations(dst, gate_activation, up_activation);
    // The precise mode runs a chain of BF16 gate activations in FLOAT32 and rounds the product once: in a BF16 program each
    // step of the chain rounds to BF16.
    if(ggml_metalium_precise_mode() && !preserve_swiglu_f32 && gate_activation.size() + up_activation.size() > 1 &&
       a.dtype() == tt::tt_metal::DataType::BFLOAT16 && b.dtype() == tt::tt_metal::DataType::BFLOAT16 && !a.is_sharded() &&
       !b.is_sharded()) {
        const ttnn::Tensor product = ttnn::multiply(
            ttnn::typecast(a, tt::tt_metal::DataType::FLOAT32), ttnn::typecast(b, tt::tt_metal::DataType::FLOAT32),
            std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32), layout, std::nullopt,
            /* post_activations = */ {}, up_activation, gate_activation);
        return ttnn::typecast(product, tt::tt_metal::DataType::BFLOAT16);
    }
    ttnn::Tensor res = ttnn::multiply(
        a, b,
        preserve_swiglu_f32
            ? std::optional<const tt::tt_metal::DataType>(tt::tt_metal::DataType::FLOAT32)
            : std::nullopt,
        layout,
        std::nullopt,
        /* post_activations = */ {},
        up_activation,
        gate_activation);
    if (preserve_swiglu_f32) {
        GGML_ASSERT(res.dtype() == tt::tt_metal::DataType::FLOAT32);
    }
    return res;
}

static void ggml_backend_metalium_glu(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    // a product held in the groups' order (moe_glu_groups) whose GLU runs per op after all: its ggml-shaped tensor first
    for(const ggml_tensor * src : {dst->src[0], dst->src[1]}) {
        const ggml_tensor * held = src != nullptr && src->view_src != nullptr ? src->view_src : src;
        auto * held_meta = held != nullptr ? (ggml_tensor_extra_metalium *) held->extra : nullptr;
        if(held_meta != nullptr && held_meta->group_rows != nullptr) {
            const std::shared_ptr<ggml_metalium_group_rows> rows = held_meta->group_rows;
            ggml_metalium_store_tensor(held_meta, ggml_metalium_group_rows_tensor(*rows));
        }
    }

    ttnn::Tensor a;
    ttnn::Tensor b;
    bool split = dst->src[1] != NULL;
    const bool preserve_swiglu_f32 = dst_meta->swiglu_f32 && metalium_is_swiglu_node(dst);
    const bool handoff = split && metalium_l1_handoff_of(ctx, dst).has_value();
    if(preserve_swiglu_f32) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::swiglu_f32);
    }
    if(!preserve_swiglu_f32 && ggml_metalium_prefill_glu_bf16_takes(ctx->dev_ctx->admission, dst)) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::prefill_glu_bf16);
    }
    // a decode SWIGLU the decode_swiglu_bf16 path left out of the FLOAT32 contract (metalium_mark_f32_operands)
    const char * swiglu_bf16_refusal = nullptr;
    if(!preserve_swiglu_f32 && ggml_metalium_decode_swiglu_bf16_form(dst) &&
       ggml_metalium_decode_swiglu_bf16_admits(metalium_decode_swiglu_bf16_switch(), ctx->dev_ctx->admission,
                                               &swiglu_bf16_refusal)) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::decode_swiglu_bf16);
    }

    if(handoff) {
        metalium_l1_handoff_operands(dst->src[1], dst->src[0], a, b);
        if(preserve_swiglu_f32) {
            a = metalium_swiglu_f32_operand(dst->src[1], a);
            b = metalium_swiglu_f32_operand(dst->src[0], b);
        }
    }
    else if(split) {
        a = *realize_ggml_view(dst->src[1]);
        b = *realize_ggml_view(dst->src[0]);
        if(preserve_swiglu_f32) {
            a = metalium_swiglu_f32_operand(dst->src[1], a);
            b = metalium_swiglu_f32_operand(dst->src[0], b);
        }
    }
    else {
        auto t = realize_ggml_view(dst->src[0]);
        if(preserve_swiglu_f32) {
            t = std::make_shared<ttnn::Tensor>(metalium_swiglu_f32_operand(dst->src[0], *t));
        }
        // split along the last dimension
        int64_t w = dst->ne[0];

        using Slice = std::array<uint32_t, GGML_MAX_DIMS>;
        Slice mid = {uint32_t(w), uint32_t(dst->ne[1]), uint32_t(dst->ne[2]), uint32_t(dst->ne[3])};
        std::reverse(mid.begin(), mid.end());
        Slice mid_start = {uint32_t(w), 0, 0, 0};
        std::reverse(mid_start.begin(), mid_start.end());
        Slice end = {uint32_t(w * 2), uint32_t(dst->ne[1]), uint32_t(dst->ne[2]), uint32_t(dst->ne[3])};
        std::reverse(end.begin(), end.end());
        Slice begin = {0, 0, 0, 0};
        Slice stride = {1, 1, 1, 1};

        a = ggml_metalium_narrow_single_dim_or_slice(*t, mid_start, end, stride);
        b = ggml_metalium_narrow_single_dim_or_slice(*t, begin, mid, stride);
    }

    // The stored result lives until the graph ends: keep it in DRAM; an L1 handoff for a matmul: metalium_matmul_handoff_layout.
    std::optional<tt::tt_metal::MemoryConfig> out_layout = ttnn::DRAM_MEMORY_CONFIG;
    if(a.is_sharded()) {
        out_layout = metalium_l1_handoff_of(ctx, dst) == ggml_metalium_handoff_reader::matmul
            ? metalium_matmul_handoff_layout(ctx->device, static_cast<uint32_t>(dst->ne[0]) / tt::constants::TILE_WIDTH, a, b)
            : std::nullopt;
    }
    // glu_row: a one-row decode SWIGLU over BFLOAT16 gate and up as one program that runs the SiLU over row 0
    if(split && !preserve_swiglu_f32 && ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(dst, 1) == 0 &&
       ttggml::glu_row_refusal(b, a) == nullptr &&
       ggml_metalium_glu_row_admits(g_glu_row_switch, ctx->dev_ctx->admission, nullptr)) {
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::glu_row);
        const tt::tt_metal::MemoryConfig out_config = out_layout.has_value() ? *out_layout : a.memory_config();
        ggml_metalium_store_handoff(ctx, dst, ttggml::glu_row_swiglu(b, a, out_config));
        return;
    }
    ggml_metalium_store_handoff(ctx, dst, metalium_glu_multiply(dst, std::move(a), std::move(b), preserve_swiglu_f32, out_layout));
}

ttnn::Tensor ggml_metalium_glu_of(const ggml_metalium_admission & admission, const struct ggml_tensor * glu, const ttnn::Tensor & gate,
                                  const ttnn::Tensor & up)
{
    const auto * meta = (const ggml_tensor_extra_metalium *) glu->extra;
    const bool preserve_swiglu_f32 = meta != nullptr && meta->swiglu_f32 && metalium_is_swiglu_node(glu);
    if(preserve_swiglu_f32) {
        admission.mark_taken(ggml_metalium_arch_path::swiglu_f32);
    }
    ttnn::Tensor a = preserve_swiglu_f32 ? metalium_swiglu_f32_operand(glu->src[1], up) : up;
    ttnn::Tensor b = preserve_swiglu_f32 ? metalium_swiglu_f32_operand(glu->src[0], gate) : gate;
    return metalium_glu_multiply(glu, std::move(a), std::move(b), preserve_swiglu_f32);
}

void ggml_metalium_run_glu(ggml_backend_metalium_context * ctx, struct ggml_tensor * node)
{
    ggml_backend_metalium_glu(ctx, node);
}

void ggml_metalium_gated_ffn(ggml_backend_metalium_context * ctx, ggml_tensor * down)
{
    using tt::tt_metal::DataType;
    GGML_METALIUM_OP_SANITY_CHECK(down);
    ggml_tensor * glu = down->src[1];
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up = glu->src[1];
    const ggml_tensor * x = gate->src[1];
    const auto meta = [](const ggml_tensor * node) { return static_cast<ggml_tensor_extra_metalium *>(node->extra); };
    // The dtype and program config ggml_backend_metalium_mul_mat gives the node, over its weight's DRAM-sharded store.
    const auto matmul = [&](ggml_tensor * node, const ggml_tensor * input_node, const ttnn::Tensor & input,
                            std::optional<ggml_metalium_handoff_reader> handoff, std::optional<ttnn::Tensor> * in0_read) {
        const auto boundary = ggml_metalium_swiglu_matmul_boundary_for(ctx->dev_ctx->admission, node, node->src[1]);
        const std::optional<DataType> dtype = boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32
            ? std::optional<DataType>(DataType::FLOAT32)
            : boundary == ggml_metalium_swiglu_matmul_boundary::consumer_bf16 ? std::optional<DataType>(DataType::BFLOAT16)
                                                                              : std::nullopt;
        return metalium_dram_sharded_matmul(node->src[0], input_node, input, dtype,
            boundary == ggml_metalium_swiglu_matmul_boundary::producer_f32, ggml_metalium_matmul_requested_prec(node),
            meta(node)->memory_config, std::nullopt, handoff, in0_read);
    };
    const auto spill = [&](ggml_tensor * node, const ttnn::Tensor & result) {
        ggml_metalium_store_tensor(meta(node), result.is_sharded() ? ttnn::to_memory_config(result, ttnn::DRAM_MEMORY_CONFIG) : result);
    };
    // The nodes from `from` on run unfused; the fused nodes' results are dropped once down has read them.
    const auto unfused = [&](ggml_tensor * from) {
        bool run = false;
        for (ggml_tensor * node : {gate, up, glu, down}) {
            run = run || node == from;
            if (!run) {
                continue;
            }
            if (node == glu) {
                ggml_backend_metalium_glu(ctx, node);
            } else {
                ggml_backend_metalium_mul_mat(ctx, node);
            }
        }
        for (ggml_tensor * node : {gate, up, glu}) {
            meta(node)->tensor.reset();
        }
    };

    // gate and up hand their results to the GLU multiply in L1; it writes down's activation as the GLU lowering does
    const auto x_in = realize_ggml_handoff(x);
    std::optional<ttnn::Tensor> in0;
    std::optional<ttnn::Tensor> gate_out = matmul(gate, x, *x_in, ggml_metalium_handoff_reader::matmul, &in0);
    if (!gate_out.has_value()) {
        unfused(gate);
        return;
    }
    std::optional<ttnn::Tensor> up_out = matmul(up, nullptr, *in0, ggml_metalium_handoff_reader::matmul, nullptr);
    in0.reset();
    if (!up_out.has_value()) {
        spill(gate, *gate_out);
        unfused(up);
        return;
    }
    const bool preserve_swiglu_f32 = meta(glu)->swiglu_f32 && metalium_is_swiglu_node(glu);
    if (gate_out->dtype() != up_out->dtype() || gate_out->memory_config() != up_out->memory_config() ||
        !gate_out->is_sharded() || (preserve_swiglu_f32 && gate_out->dtype() != DataType::FLOAT32)) {
        spill(gate, *gate_out);
        spill(up, *up_out);
        unfused(glu);
        return;
    }
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> gate_activation;
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> up_activation;
    metalium_glu_activations(glu, gate_activation, up_activation);
    // ggml_backend_metalium_glu's operands: a = src[1], b = src[0], swapped by op param 1; the gate activation on b
    const bool swap = ggml_get_op_params_i32(glu, 1) != 0;
    // the product where down reads its activation from, as the GLU lowering writes it for a matmul handoff
    const std::optional<tt::tt_metal::MemoryConfig> down_layout = metalium_matmul_handoff_layout(
        ctx->device, static_cast<uint32_t>(glu->ne[0]) / tt::constants::TILE_WIDTH, *gate_out, *up_out);
    std::optional<ttnn::Tensor> product = ttnn::multiply(
        swap ? *gate_out : *up_out, swap ? *up_out : *gate_out,
        preserve_swiglu_f32 ? std::optional<const DataType>(DataType::FLOAT32) : std::nullopt,
        down_layout.value_or(gate_out->memory_config()),
        std::nullopt, /* post_activations = */ {}, up_activation, gate_activation);
    gate_out.reset();
    up_out.reset();
    std::optional<ttnn::Tensor> out = matmul(down, nullptr, *product, metalium_l1_handoff_of(ctx, down), nullptr);
    if (!out.has_value()) {
        spill(glu, *product);
        unfused(down);
        return;
    }
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::decode_gated_ffn_l1);
    ggml_metalium_store_handoff(ctx, down, std::move(*out));
}

void ggml_metalium_prefill_glu(ggml_backend_metalium_context * ctx, ggml_tensor * glu)
{
    using tt::tt_metal::DataType;
    using ttnn::operations::unary::UnaryOpType;
    using ttnn::operations::unary::UnaryWithParam;
    GGML_METALIUM_OP_SANITY_CHECK(glu);
    const auto meta = [](const ggml_tensor * node) { return static_cast<ggml_tensor_extra_metalium *>(node->extra); };
    // the gated operand: src[0], src[1] where op param 1 swaps them (metalium_glu_multiply)
    const bool swap = ggml_get_op_params_i32(glu, 1) != 0;
    ggml_tensor * gate = swap ? glu->src[1] : glu->src[0];
    ggml_tensor * up = swap ? glu->src[0] : glu->src[1];
    std::optional<UnaryWithParam> activation;
    switch (ggml_metalium_glu_matmul_activation(ggml_get_glu_op(glu))) {
        case ggml_metalium_glu_gate_act::relu:      activation = UnaryWithParam(UnaryOpType::RELU); break;
        case ggml_metalium_glu_gate_act::gelu_tanh: activation = UnaryWithParam(UnaryOpType::GELU_TANH); break;
        case ggml_metalium_glu_gate_act::gelu_erf:  activation = UnaryWithParam(UnaryOpType::GELU, 0.0f); break;
        case ggml_metalium_glu_gate_act::silu:      activation = UnaryWithParam(UnaryOpType::SILU); break;
        case ggml_metalium_glu_gate_act::none:      break;
    }
    const auto unfused = [&](bool run_up) {
        if (run_up) {
            ggml_backend_metalium_mul_mat(ctx, up);
        }
        ggml_backend_metalium_mul_mat(ctx, gate);
        ggml_backend_metalium_glu(ctx, glu);
        meta(gate)->tensor.reset();
        meta(up)->tensor.reset();
    };
    if (!activation.has_value()) {
        unfused(true);
        return;
    }
    const auto x = realize_ggml_view(gate->src[1]);
    const std::optional<ttnn::Tensor> x_bf8 = ggml_metalium_prefill_act_bf8(*x);
    const ttnn::Tensor & in = x_bf8.has_value() ? *x_bf8 : *x;
    // node x weight^T into BFLOAT16 with `act` in the program: DRAM-sharded store, else the 2D program; nullopt where neither takes it
    const auto project = [&](ggml_tensor * node, const std::optional<UnaryWithParam> & act) -> std::optional<ttnn::Tensor> {
        const ggml_tensor * weight = node->src[0];
        // a weight held as its GGUF records: the native op over x's rows in BFLOAT16 (no activation in its program)
        if (const ttggml::gguf_linear_weight * w = metalium_gguf_weight(weight)) {
            GGML_ASSERT(!act.has_value());
            const ttnn::Shape & shape = x->logical_shape();
            const uint32_t k = shape[-1], rows = static_cast<uint32_t>(shape.volume() / k);
            ttnn::Tensor rows_x = ttnn::reshape(*x, ttnn::Shape({1, 1, rows, k}));
            if (rows_x.layout() != tt::tt_metal::Layout::TILE) {
                rows_x = ttnn::to_layout(rows_x, tt::tt_metal::Layout::TILE);
            }
            if (rows_x.dtype() != DataType::BFLOAT16) {
                rows_x = ttnn::typecast(rows_x, DataType::BFLOAT16);
            }
            ttsl::SmallVector<uint32_t> out_shape;
            for (size_t i = 0; i < shape.rank(); ++i) {
                out_shape.push_back(i + 1 == shape.rank() ? static_cast<uint32_t>(weight->ne[1]) : shape[i]);
            }
            return ttnn::reshape(metalium_gguf_linear(ctx, metalium_gguf_pad_k(rows_x, *w), *w, rows), ttnn::Shape(out_shape));
        }
        const ggml_prec prec = ggml_metalium_matmul_requested_prec(node);
        if (std::optional<ttnn::Tensor> out = metalium_dram_sharded_matmul(weight, nullptr, in, DataType::BFLOAT16,
                /* swiglu_f32_producer = */ false, prec, std::nullopt, act, std::nullopt)) {
            return out;
        }
        const auto w = realize_ggml_view(weight);
        const auto compute_config = make_matmul_compute_kernel_config(in.device(), w->dtype(), weight, false, prec);
        const auto config = make_prefill_matmul_program_config(in, *w, DataType::BFLOAT16, compute_config, std::nullopt, act);
        if (!config.has_value()) {
            return std::nullopt;
        }
        return ttnn::operations::matmul::matmul(in, *w, /* transpose_a = */ false, /* transpose_b = */ true,
            ttnn::DRAM_MEMORY_CONFIG, std::optional<const DataType>(DataType::BFLOAT16), config,
            /* activation = */ std::nullopt, compute_config);
    };
    std::optional<ttnn::Tensor> up_out = project(up, std::nullopt);
    if (!up_out.has_value()) {
        unfused(true);
        return;
    }
    const ggml_metalium_admission & admission = ctx->dev_ctx->admission;
    // a GGUF gate takes its activation in the multiply: the native op runs none
    const bool act_multiply = metalium_gguf_weight(gate->src[0]) != nullptr ||
        ggml_metalium_prefill_glu_act_site(ggml_get_glu_op(glu),
        ggml_metalium_prefill_glu_act_multiply_refusal(metalium_prefill_glu_act_multiply_switch(), admission) == nullptr) ==
        ggml_metalium_glu_act_site::multiply;
    std::optional<ttnn::Tensor> gate_out = project(gate, act_multiply ? std::nullopt : activation);
    if (!gate_out.has_value()) {
        ggml_metalium_store_tensor(meta(up), std::move(*up_out));
        unfused(false);
        return;
    }
    std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> gate_activation;
    if (act_multiply) {
        gate_activation.emplace_back(activation->op_type, activation->params);
        admission.mark_taken(ggml_metalium_arch_path::prefill_glu_act_multiply);
    }
    ttnn::Tensor product = ttnn::multiply(*up_out, *gate_out, std::optional<const DataType>(DataType::BFLOAT16),
                                          ttnn::DRAM_MEMORY_CONFIG, std::nullopt, /* post_activations = */ {},
                                          /* up = */ {}, gate_activation);
    up_out.reset();
    gate_out.reset();
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::prefill_glu_bf16);
    ggml_metalium_store_tensor(meta(glu), reshape_tt_tensor_into_ggml(product, glu));
}

// The RoPE a node runs, keyed by metalium_rope_table_key: the node's own parameters, or for a K-shift over a KV root
// the whole canonical head with the node's window at its offset.
ggml_metalium_rope_params metalium_rope_node_params(const ggml_tensor * node, const ggml_metalium_kv_root_geometry * root)
{
    ggml_metalium_rope_params params = ggml_metalium_rope_params_of(node);
    if(node->view_src != nullptr && root != nullptr) {
        const ggml_metalium_kv_view_plan plan = ggml_metalium_kv_plan_view(node->src[0], ggml_metalium_kv_shift_geometry(*root));
        params.n_offs += static_cast<int32_t>(plan.start[GGML_METALIUM_KV_AXIS_DIM]);
        params.head_dim = root->head_dim;
    }
    return params;
}

ggml_metalium_rope_params metalium_rope_node_params(const ggml_tensor * node)
{
    const std::shared_ptr<MetaliumKvCacheState> state = node->view_src != nullptr ? metalium_kv_state(node) : nullptr;
    return metalium_rope_node_params(node, state != nullptr ? &metalium_kv_leaf_geometry(*state, ggml_metalium_storage_leaf(node)) : nullptr);
}

// The K-shift over a KV root rotates the view's head_dim window of every head and token inside the whole canonical head
// and writes the head back in place. An in-place RoPE over any other persistent leaf rotates the realized view and
// scatters it back. Every mode, any even n_dims and window offset.
static bool ggml_backend_metalium_can_rope(const struct ggml_tensor * dst, ggml_backend_dev_t device)
{
    const ggml_metalium_leaf_form root = dst->view_src != nullptr ? metalium_leaf_seen(dst->src[0], dst, device) : ggml_metalium_leaf_form{};
    if(root.kind == ggml_metalium_leaf_kind::kv) {
        const char * refusal = ttggml::kv_quant_type(dst->src[0]->type) ? "a Q8_0 or Q4_0 K cache is not shifted on the device"
            : ggml_metalium_kv_shift_refusal(dst->src[0], root.kv);
        if(refusal == nullptr) {
            refusal = ggml_metalium_rope_refusal(dst);
        }
        if(refusal == nullptr) {
            refusal = ggml_metalium_rope_params_refusal(metalium_rope_node_params(dst, &root.kv));
        }
        return refusal == nullptr || metalium_kv_reject(dst, refusal);
    }
    if(dst->view_src != nullptr && metalium_persistent_leaf(dst) != nullptr) {
        if(!metalium_admits(dst, ggml_metalium_view_write_of(dst).refusal)) {
            return false;
        }
    } else if(dst->view_src != nullptr && !ggml_is_contiguous(dst->src[0])) {
        // An in-place RoPE over a non-contiguous view of a computed tensor keeps its result on the node, not in the
        // tensor it aliases. Decline it and let the CPU backend handle those cases.
        return false;
    }
    if(const char * refusal = ggml_metalium_rope_refusal(dst)) {
        if(g_debug_flags.print_rejected_ops) {
            METALIUM_DIAG("Metalium ROPE '%s' stays on the host: %s\n", dst->name, refusal);
        }
        return false;
    }
    return true;
}


// GGML_METALIUM_ROPE_STREAM: unset follows the rope_tile_stream verdict, 1 streams every ROPE program, 0 keeps the
// per-tile program. Read once; any other value aborts.
static ggml_metalium_arch_switch metalium_rope_stream_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_ROPE_STREAM");
    return setting;
}

static void ggml_backend_metalium_rope(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    const ggml_metalium_rope_params params = metalium_rope_node_params(dst);
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(params);
    const MetaliumRopeTables & tables = metalium_rope_tables(ctx, dst, params, lowering);

    // One token's projection row [H*D, 1] reshaped to heads [D, H, 1]: the kernel gathers the head rows from the row's
    // tiles itself. One token only: the gather reads a whole source tile per head row.
    const ggml_tensor * heads = dst->src[0];
    const ggml_tensor * row = heads->op == GGML_OP_RESHAPE && dst->view_src == nullptr ? heads->src[0] : nullptr;
    const bool one_token_heads = row != nullptr && heads->ne[2] == 1 && heads->ne[3] == 1 &&
        heads->ne[0] % 32 == 0 && ggml_is_contiguous(row) && row->ne[0] == heads->ne[0] * heads->ne[1] &&
        row->ne[1] == 1 && row->ne[2] == 1 && row->ne[3] == 1;
    std::shared_ptr<ttnn::Tensor> src = one_token_heads ? realize_ggml_view(row) : nullptr;
    uint32_t gather_heads = 0;
    // K-shift over an adopted root: the whole canonical [S, H, T, D] cache as [1, S x T, H, D] rows, the node's window at its
    // offset in the head; the columns around the window pass through.
    std::shared_ptr<MetaliumKvCacheState> kv_state = dst->view_src != nullptr ? metalium_kv_state(heads) : nullptr;
    std::array<uint32_t, 4> kv_shape{};
    if(kv_state != nullptr) {
        GGML_ASSERT(kv_state->cache != nullptr);
        kv_shape = kv_state->cache->logical_shape().to_array_4D();
        const ttnn::Tensor tokens = ttnn::transpose(*kv_state->cache, 1, 2);
        src = std::make_shared<ttnn::Tensor>(kv_shape[0] == 1 ? tokens
            : ttnn::reshape(tokens, ttnn::Shape({1, kv_shape[0] * kv_shape[2], kv_shape[1], kv_shape[3]})));
    } else if(src != nullptr && src->layout() == tt::tt_metal::Layout::TILE && src->logical_shape().rank() == 4 &&
       src->dtype() == tt::tt_metal::DataType::BFLOAT16) {
        gather_heads = static_cast<uint32_t>(heads->ne[1]);
    } else {
        src = realize_ggml_view(heads);
    }

    const std::optional<tt::tt_metal::MemoryConfig> placement =
        metalium_honors_memory_config(dst) ? dst_meta->memory_config : std::nullopt;
    const char * stream_refusal = nullptr;   // the per-tile program otherwise
    const bool stream = ggml_metalium_rope_stream_admits(metalium_rope_stream_switch(), ctx->dev_ctx->admission,
                                                         &stream_refusal);
    ttnn::Tensor res = ttggml::rope(*src, *realize_ggml_view(dst->src[1]), tables.coefficients, tables.plan, lowering,
        placement, gather_heads, stream);
    if(kv_state != nullptr) {
        // K-shift: [1, S x T, H, D] -> [S, T, H, D] -> canonical [S, H, T, D], and ttnn::copy keeps the cache address
        // every reader and captured trace bake in.
        const ttnn::Tensor rotated = ttnn::transpose(kv_shape[0] == 1 ? res
            : ttnn::reshape(res, ttnn::Shape({kv_shape[0], kv_shape[2], kv_shape[1], kv_shape[3]})), 1, 2);
        GGML_ASSERT(rotated.logical_shape() == kv_state->cache->logical_shape() &&
            rotated.dtype() == kv_state->cache->dtype() &&
            rotated.layout() == kv_state->cache->layout());
        ttnn::copy(rotated, *kv_state->cache);
        dst_meta->tensor.reset();
        return;
    }
    if(metalium_view_write_takes(dst)) {
        metalium_write_view(ctx, dst, std::make_shared<ttnn::Tensor>(std::move(res)));
        return;
    }
    ggml_metalium_store_tensor(dst_meta, std::move(res));
}

const ggml_tensor * ggml_metalium_rope_kv_source(const ggml_tensor * set_rows)
{
    if(set_rows == nullptr || set_rows->op != GGML_OP_SET_ROWS) {
        return nullptr;
    }
    const ggml_tensor * rope = ggml_metalium_kv_write_heads(set_rows);
    if(rope == nullptr || rope->op != GGML_OP_ROPE || rope->view_src != nullptr || (rope->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
       rope->ne[2] != 1 || rope->ne[3] != 1 || rope->ne[0] % 32 != 0) {
        return nullptr;
    }
    for(const ggml_tensor * alias = set_rows->src[0]; alias != rope; alias = alias->src[0]) {
        if(alias == nullptr || !metalium_is_lazy_alias(alias) || ggml_nelements(alias) != ggml_nelements(rope)) {
            return nullptr;
        }
    }
    return rope;
}

// Why the fused write cannot run for this pass: the cache, the writer or the source in another form.
static const char * metalium_rope_kv_refusal(const ggml_tensor * set_rows, const ggml_metalium_kv_update & update,
                                             const MetaliumKvCacheState * state, const MetaliumKvPositionInput * input)
{
    if(state == nullptr || state->cache == nullptr || input == nullptr || input->tensor == nullptr) {
        return "the write has no bound cache or position input";
    }
    const ggml_metalium_kv_writer_geometry geometry =
        ggml_metalium_kv_writer_geometry_for(update.root.head_dim, update.root.head_count, update.root.stream_count);
    if(update.tokens != 1 || input->stream_count != 1 || geometry.users != 1 || input->writer.steps != 1) {
        return "not one token of one user";
    }
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(set_rows->extra);
    if(meta != nullptr && meta->kv_fused != nullptr) {
        return "the write is paired with its V write";
    }
    const ttnn::Tensor & cache = *state->cache;
    const auto shape = cache.logical_shape();
    if(cache.dtype() != tt::tt_metal::DataType::BFLOAT16 || cache.layout() != tt::tt_metal::Layout::TILE || cache.is_sharded() ||
       !cache.memory_config().is_dram() || shape.rank() != 4 || shape[0] != 1 || shape[1] != update.root.head_count ||
       shape[3] != update.root.head_dim) {
        return "the cache is not one BFLOAT16 TILE DRAM-interleaved [1, heads, capacity, head_dim]";
    }
    if(input->tensor->logical_volume() != 1) {
        return "the position input is not one entry";
    }
    return nullptr;
}

// Path counter for tests (ggml_backend_metalium_rope_kv_writes): the fused programs issued so far.
static std::atomic<size_t> g_rope_kv_writes{0};

extern "C" size_t ggml_backend_metalium_rope_kv_writes(void);
extern "C" size_t ggml_backend_metalium_rope_kv_writes(void) {
    return g_rope_kv_writes.load();
}

bool ggml_metalium_rope_norm_source(const ggml_tensor * rope, const ggml_tensor ** norm, const ggml_tensor ** weight)
{
    if(rope == nullptr || rope->op != GGML_OP_ROPE || rope->view_src != nullptr || rope->ne[2] != 1 || rope->ne[3] != 1 ||
       rope->ne[0] % 32 != 0 || (rope->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * mul = rope->src[0];
    if(mul->op != GGML_OP_MUL || !ggml_are_same_shape(mul, rope)) {
        return false;
    }
    const bool first = mul->src[0]->op == GGML_OP_RMS_NORM;
    const ggml_tensor * n = first ? mul->src[0] : mul->src[1];
    const ggml_tensor * w = first ? mul->src[1] : mul->src[0];
    if(n->op != GGML_OP_RMS_NORM || !ggml_are_same_shape(n, mul) || w->ne[0] != mul->ne[0] || ggml_nelements(w) != w->ne[0] ||
       !ggml_is_contiguous(w) || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16)) {
        return false;
    }
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(metalium_rope_node_params(rope));
    if(lowering.first_active_tile != 0 || lowering.active_tiles * 32 != lowering.head_cols ||
       lowering.head_cols != static_cast<uint32_t>(rope->ne[0])) {
        return false;
    }
    *norm = n;
    *weight = w;
    return true;
}

// The norm's input as the RoPE program reads it (the one-token row with its head gather where it can) and the weight as one
// TILE row of BFLOAT16 or FLOAT32.
struct metalium_rope_norm_inputs {
    std::shared_ptr<ttnn::Tensor> src;
    uint32_t gather_heads = 0;
    ttnn::Tensor weight;
    float eps = 0.0f;
};

static ttnn::Tensor metalium_rope_norm_weight(const ggml_tensor * weight);

static metalium_rope_norm_inputs metalium_rope_norm_inputs_of(const ggml_tensor * norm, const ggml_tensor * weight)
{
    metalium_rope_norm_inputs in;
    const ggml_tensor * heads = norm->src[0];
    const ggml_tensor * row = heads->op == GGML_OP_RESHAPE ? heads->src[0] : nullptr;
    const bool one_token_heads = row != nullptr && heads->ne[2] == 1 && heads->ne[3] == 1 && ggml_is_contiguous(row) &&
        row->ne[0] == heads->ne[0] * heads->ne[1] && row->ne[1] == 1 && row->ne[2] == 1 && row->ne[3] == 1;
    in.src = one_token_heads ? realize_ggml_view(row) : nullptr;
    if(in.src != nullptr && in.src->layout() == tt::tt_metal::Layout::TILE && in.src->logical_shape().rank() == 4 &&
       in.src->dtype() == tt::tt_metal::DataType::BFLOAT16) {
        in.gather_heads = static_cast<uint32_t>(heads->ne[1]);
    } else {
        in.src = realize_ggml_view(heads);
    }
    if(in.src->layout() != tt::tt_metal::Layout::TILE) {
        in.src = std::make_shared<ttnn::Tensor>(ttnn::to_layout(*in.src, tt::tt_metal::Layout::TILE));
    }
    in.weight = metalium_rope_norm_weight(weight);
    memcpy(&in.eps, norm->op_params, sizeof(in.eps));
    return in;
}

// The norm's weight [D] as the RoPE program reads it: one interleaved TILE row of BFLOAT16 or FLOAT32.
static ttnn::Tensor metalium_rope_norm_weight(const ggml_tensor * weight)
{
    ttnn::Tensor w = *realize_ggml_view(weight);
    const uint32_t d = static_cast<uint32_t>(weight->ne[0]);
    if(w.logical_shape().rank() != 4 || w.logical_shape()[-1] != d || w.logical_volume() != d) {
        w = ttnn::reshape(w, ttnn::Shape({1, 1, 1, d}));
    }
    if(w.layout() != tt::tt_metal::Layout::TILE) {
        w = ttnn::to_layout(w, tt::tt_metal::Layout::TILE);
    }
    if(w.dtype() != tt::tt_metal::DataType::BFLOAT16 && w.dtype() != tt::tt_metal::DataType::FLOAT32) {
        w = ttnn::typecast(w, tt::tt_metal::DataType::FLOAT32);
    }
    if(w.is_sharded()) {
        w = ttnn::to_memory_config(w, ttnn::DRAM_MEMORY_CONFIG);
    }
    return w;
}

// GGML_METALIUM_ROPE_DECODE_NORM, tri-state: unset takes the device's verdict of the rope_decode_norm path, 1 runs a one-token
// q / K norm + RoPE whose source is a reshaped flat projection row as one rope_rows_norm program (the heads as the rows of one
// row block), 0 keeps the rope_norm program (where that path runs) or the head split, norm and RoPE.
bool ggml_metalium_rope_decode_norm_on(const ggml_metalium_admission & admission)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_ROPE_DECODE_NORM");
    const char * reason = nullptr;
    return ggml_metalium_rope_decode_norm_admits(setting, admission, &reason);
}

// Whether rope_rows_norm takes a one-token ROPE of this lowering: the whole head (at most 8 tiles) rotated, the partners whole tiles.
bool ggml_metalium_rope_decode_norm_fits(const ggml_tensor * rope)
{
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(metalium_rope_node_params(rope));
    return lowering.first_active_tile == 0 && lowering.active_tiles * 32 == lowering.head_cols &&
        lowering.head_cols == static_cast<uint32_t>(rope->ne[0]) && lowering.active_tiles <= 8 &&
        ttggml::rope_heads_norm_partners(lowering).has_value();
}

// Path counter for tests: the rope_rows_norm programs issued.
static std::atomic<size_t> g_rope_decode_norm_runs{0};
extern "C" size_t ggml_backend_metalium_rope_decode_norm_runs(void);
extern "C" size_t ggml_backend_metalium_rope_decode_norm_runs(void) {
    return g_rope_decode_norm_runs.load();
}

// A one-token ROPE(MUL(RMS_NORM(heads), w)) as one rope_rows_norm program where the path is on and heads is a RESHAPE of the
// projection row as a BFLOAT16 or FLOAT32 TILE interleaved [1, 1, 1, H x D]: the q [1, 1, H, D], or with cache and slots the K
// rows written into the cache (the cache returned). nullopt otherwise. The cos / sin tables of the positions are built once a
// graph pass (one table program, the token's values in every row) for every such RoPE with the same coefficients.
// GGML_METALIUM_ROPE_DECODE_NORM_HEADS / _TILES set the heads a core gathers and the head tiles it writes (tuning).
static std::optional<ttnn::Tensor> metalium_rope_decode_norm(ggml_backend_metalium_context * ctx, const ggml_tensor * rope,
        const ggml_tensor * norm, const ggml_tensor * weight, const ttnn::Tensor * cache, const ttnn::Tensor * slots)
{
    if(!ggml_metalium_rope_decode_norm_on(ctx->dev_ctx->admission) || !ggml_metalium_rope_decode_norm_fits(rope)) {
        return std::nullopt;
    }
    const ggml_tensor * heads = norm->src[0];
    const ggml_tensor * row = heads->op == GGML_OP_RESHAPE ? heads->src[0] : nullptr;
    if(row == nullptr || heads->ne[0] != rope->ne[0] || heads->ne[2] != 1 || heads->ne[3] != 1 || !ggml_is_contiguous(row) ||
       row->ne[0] != heads->ne[0] * heads->ne[1] || row->ne[1] != 1 || row->ne[2] != 1 || row->ne[3] != 1) {
        metalium_log_once("rope_decode_norm: the norm's source is not a reshaped one-token projection row; the rope_norm program runs");
        return std::nullopt;
    }
    using tt::tt_metal::DataType;
    const std::shared_ptr<ttnn::Tensor> src = realize_ggml_view(row);
    if(src->storage_type() != ttnn::StorageType::DEVICE || src->layout() != tt::tt_metal::Layout::TILE || src->is_sharded() ||
       (src->dtype() != DataType::BFLOAT16 && src->dtype() != DataType::FLOAT32) ||
       src->logical_shape() != ttnn::Shape({1, 1, 1, static_cast<uint32_t>(row->ne[0])})) {
        metalium_log_once(fmt::format("rope_decode_norm: the projection row is {} {} {}{}; the rope_norm program runs",
            src->dtype(), src->layout(), src->logical_shape(), src->is_sharded() ? " sharded" : ""));
        return std::nullopt;
    }
    const ggml_metalium_rope_params params = metalium_rope_node_params(rope);
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(params);
    const MetaliumRopeTables & tables = metalium_rope_tables(ctx, rope, params, lowering);
    const auto key = std::make_pair(static_cast<const ggml_tensor *>(rope->src[1]), metalium_rope_table_key(rope));
    auto & row_tables = ctx->runtime->rope_rows_tables;
    auto it = row_tables.find(key);
    if(it == row_tables.end()) {
        it = row_tables.emplace(key, ttggml::rope_tables(*realize_ggml_view(rope->src[1]), tables.coefficients, lowering, 1,
                                                         /*replicate=*/true)).first;
        // a capture bakes the table's address; the map drops it at the next pass, the state keeps it for the replays
        if(g_metalium_trace_capturing && ctx->runtime->trace_state != nullptr) {
            ctx->runtime->trace_state->held.push_back(std::make_shared<ttnn::Tensor>(it->second));
        }
    }
    const uint32_t H = static_cast<uint32_t>(heads->ne[1]);
    const uint32_t Dt = lowering.head_cols / 32;
    static const uint32_t heads_set = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_ROPE_DECODE_NORM_HEADS", 4, 1, 32));
    static const uint32_t tiles_set = static_cast<uint32_t>(ggml_metalium_env_int("GGML_METALIUM_ROPE_DECODE_NORM_TILES", 1, 1, 8));
    const uint32_t hpc = std::min({heads_set, ttggml::rope_rows_norm_max_heads_per_core(src->dtype()), H});
    const uint32_t tpc = std::min(tiles_set, Dt);
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(eps));
    std::optional<ttnn::Tensor> cache_arg;
    std::optional<ttnn::Tensor> slots_arg;
    if(cache != nullptr) {
        cache_arg = *cache;
        slots_arg = *slots;
    }
    ttnn::Tensor res = ttggml::rope_rows_norm(*src, H, it->second, tables.plan, lowering, metalium_rope_norm_weight(weight), eps,
                                              std::move(cache_arg), std::move(slots_arg), hpc, tpc);
    g_rope_decode_norm_runs.fetch_add(1);
    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::rope_decode_norm);
    metalium_log_once(fmt::format("rope_decode_norm: one-token q / K norm + RoPE as the rows of one row block, {} heads of {}, "
                                  "{} heads and {} tiles a core{}", H, lowering.head_cols, hpc, tpc, cache != nullptr ? ", into the cache" : ""));
    return res;
}

// Path counter for tests (ggml_backend_metalium_rope_norm_runs): the RoPE programs issued with the norm inside.
static std::atomic<size_t> g_rope_norm_runs{0};

extern "C" size_t ggml_backend_metalium_rope_norm_runs(void);
extern "C" size_t ggml_backend_metalium_rope_norm_runs(void) {
    return g_rope_norm_runs.load();
}

void ggml_metalium_rope_norm(ggml_backend_metalium_context * ctx, ggml_tensor * rope, const ggml_tensor * norm,
                             const ggml_tensor * weight)
{
    GGML_METALIUM_OP_SANITY_CHECK(rope);
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(rope->extra);
    const ggml_metalium_rope_params params = metalium_rope_node_params(rope);
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(params);
    const std::optional<tt::tt_metal::MemoryConfig> placement =
        metalium_honors_memory_config(rope) ? meta->memory_config : std::nullopt;
    if(!placement.has_value()) {
        if(std::optional<ttnn::Tensor> res = metalium_rope_decode_norm(ctx, rope, norm, weight, nullptr, nullptr)) {
            ggml_metalium_store_tensor(meta, std::move(*res));
            return;
        }
    }
    const MetaliumRopeTables & tables = metalium_rope_tables(ctx, rope, params, lowering);
    metalium_rope_norm_inputs in = metalium_rope_norm_inputs_of(norm, weight);
    const char * stream_refusal = nullptr;
    const bool stream = ggml_metalium_rope_stream_admits(metalium_rope_stream_switch(), ctx->dev_ctx->admission,
                                                         &stream_refusal);
    ttnn::Tensor res = ttggml::rope(*in.src, *realize_ggml_view(rope->src[1]), tables.coefficients, tables.plan, lowering,
        placement, in.gather_heads, stream, in.weight, in.eps);
    g_rope_norm_runs.fetch_add(1);
    ggml_metalium_store_tensor(meta, std::move(res));
}

void ggml_metalium_rope_kv_write(ggml_backend_metalium_context * ctx, ggml_tensor * set_rows, ggml_tensor * rope,
                                 const ggml_tensor * norm, const ggml_tensor * weight)
{
    ggml_metalium_kv_update update{};
    const std::shared_ptr<MetaliumKvCacheState> state = metalium_kv_update_of(set_rows, &update) ? metalium_kv_state(set_rows) : nullptr;
    const auto * index_meta = static_cast<const ggml_tensor_extra_metalium *>(set_rows->src[1]->extra);
    const MetaliumKvPositionInput * input = index_meta != nullptr ? index_meta->kv_position.get() : nullptr;
    const char * refusal = state == nullptr ? "the SET_ROWS writes no device KV cache" : metalium_rope_kv_refusal(set_rows, update, state.get(), input);

    const ggml_metalium_rope_params params = metalium_rope_node_params(rope);
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(params);
    if(refusal == nullptr && norm != nullptr) {
        GGML_ASSERT(state->owning_device == ctx->device && state->decode_position == index_meta->kv_position);
        const uint32_t address = state->cache->buffer()->address();
        const ttnn::Tensor slots = input->tensor->reshape(ttnn::Shape({1}));
        if(std::optional<ttnn::Tensor> written = metalium_rope_decode_norm(ctx, rope, norm, weight, &*state->cache, &slots)) {
            GGML_ASSERT(written->buffer()->address() == address);
            g_rope_kv_writes.fetch_add(1);
            static_cast<ggml_tensor_extra_metalium *>(set_rows->extra)->tensor.reset();
            if(metalium_kv_trace_enabled()) {
                metalium_log(GGML_LOG_LEVEL_INFO,
                    "METALIUM_KV update layout={} tokens=1 streams=1 users=1 position_source=device_int32 address={} host_kv_bytes=0 op=rope_into_cache source=rope_decode_norm",
                    static_cast<uint32_t>(update.root.layout), address);
            }
            return;
        }
    }
    std::shared_ptr<ttnn::Tensor> src;
    uint32_t gather_heads = 0;
    std::optional<ttnn::Tensor> norm_weight;
    float eps = 0.0f;
    if(refusal == nullptr && norm != nullptr) {
        metalium_rope_norm_inputs in = metalium_rope_norm_inputs_of(norm, weight);
        src = std::move(in.src);
        gather_heads = in.gather_heads;
        norm_weight = std::move(in.weight);
        eps = in.eps;
    } else if(refusal == nullptr) {
        const ggml_tensor * heads = rope->src[0];
        const ggml_tensor * row = heads->op == GGML_OP_RESHAPE ? heads->src[0] : nullptr;
        const bool one_token_heads = row != nullptr && ggml_is_contiguous(row) && row->ne[0] == heads->ne[0] * heads->ne[1] &&
            row->ne[1] == 1 && row->ne[2] == 1 && row->ne[3] == 1;
        src = one_token_heads ? realize_ggml_view(row) : nullptr;
        if(src != nullptr && src->layout() == tt::tt_metal::Layout::TILE && src->logical_shape().rank() == 4 &&
           src->dtype() == tt::tt_metal::DataType::BFLOAT16) {
            gather_heads = static_cast<uint32_t>(heads->ne[1]);
        } else {
            src = realize_ggml_view(heads);
        }
    }
    if(refusal == nullptr && (src == nullptr || src->dtype() != tt::tt_metal::DataType::BFLOAT16 ||
                              src->layout() != tt::tt_metal::Layout::TILE)) {
        refusal = "the RoPE source is not BFLOAT16 TILE";
    }
    if(refusal != nullptr) {
        metalium_log_once(fmt::format("rope_kv_write: the RoPE and the KV write run apart: {}", refusal));
        if(norm != nullptr) {
            ggml_metalium_rope_norm(ctx, rope, norm, weight);
        } else {
            ggml_backend_metalium_rope(ctx, rope);
        }
        ggml_backend_metalium_set_rows(ctx, set_rows);
        return;
    }
    GGML_ASSERT(state->owning_device == ctx->device && state->decode_position == index_meta->kv_position);
    const MetaliumRopeTables & tables = metalium_rope_tables(ctx, rope, params, lowering);
    const char * stream_refusal = nullptr;
    const bool stream = ggml_metalium_rope_stream_admits(metalium_rope_stream_switch(), ctx->dev_ctx->admission,
                                                         &stream_refusal);
    const uint32_t address = state->cache->buffer()->address();
    const ttnn::Tensor slots = input->tensor->reshape(ttnn::Shape({1}));
    ttnn::Tensor written = ttggml::rope_into_cache(*src, *realize_ggml_view(rope->src[1]), tables.coefficients, tables.plan,
        lowering, *state->cache, slots, gather_heads, stream, norm_weight, eps);
    GGML_ASSERT(written.buffer()->address() == address);
    g_rope_kv_writes.fetch_add(1);
    if(norm != nullptr) {
        g_rope_norm_runs.fetch_add(1);
    }
    static_cast<ggml_tensor_extra_metalium *>(set_rows->extra)->tensor.reset();
    if(metalium_kv_trace_enabled()) {
        metalium_log(GGML_LOG_LEVEL_INFO,
            "METALIUM_KV update layout={} tokens=1 streams=1 users=1 position_source=device_int32 address={} host_kv_bytes=0 op=rope_into_cache source={}",
            static_cast<uint32_t>(update.root.layout), address, norm != nullptr ? "rope_norm" : "rope");
    }
}

static void ggml_backend_metalium_rwkv_wkv7(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    for(int i = 0; i < 7; i++) {
        GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, i);
    }
    GGML_UNUSED(ctx);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;

    // State (src[6]) always reaches the reader row-folded [1,G,Es/32,32]: the state gather's folded handle is consumed
    // as is; otherwise (op test, canonical state) it is folded on entry.
    std::shared_ptr<ttnn::Tensor> state;
    if (ggml_tensor_extra_metalium* folded = ggml_metalium_resolve_folded(dst->src[6])) {
        state = folded->row_folded;
    } else {
        state = std::make_shared<ttnn::Tensor>(ggml_metalium_row_fold(*realize_ggml_view(dst->src[6])));
    }
    // The kernel reads BF16 tiles. A FLOAT32 store only ever holds this kernel's BF16 values, so it is narrowed without rounding.
    if (state->dtype() != tt::tt_metal::DataType::BFLOAT16) {
        state = std::make_shared<ttnn::Tensor>(ttnn::typecast(*state, tt::tt_metal::DataType::BFLOAT16));
    }

    // r/w/k/v (src 0..3) are [n_embd,T]->[S,H,T] head reshapes in the real model; feed the un-reshaped [n_embd,T] parent
    // and let the reader address each head's column-tiles itself. a/b (src 4,5) stay [S,H,T]. A non-reshape src
    // (test-backend-ops leaf inputs) stays on the reshaped path; invoke() detects it and never defines WKV7_INPUT_FLAT.
    auto realize_wkv7_input = [&](int i) -> std::shared_ptr<ttnn::Tensor> {
        const ggml_tensor* s = dst->src[i];
        if (i >= 0 && i <= 3
            && s->op == GGML_OP_RESHAPE && s->src[0] != nullptr) {
            const ggml_tensor* p = s->src[0];
            // parent must be a contiguous [n_embd=S*H, T] tensor (n_embd = s->ne[0]*s->ne[1]).
            if (ggml_is_contiguous(p) && p->ne[2] == 1 && p->ne[3] == 1
                && p->ne[0] == s->ne[0] * s->ne[1] && p->ne[1] == s->ne[2]) {
                return realize_ggml_view(p);
            }
        }
        return realize_ggml_view(s);
    };

    // ggml src order: r,w,k,v,a,b,state -> realize each to its ggml-native device tensor.
    auto res = ttggml::rwkv_wkv7(
        *realize_wkv7_input(0),            // r
        *realize_wkv7_input(1),            // w
        *realize_wkv7_input(2),            // k
        *realize_wkv7_input(3),            // v
        *realize_ggml_view(dst->src[4]),   // a
        *realize_ggml_view(dst->src[5]),   // b
        *state);                           // state

    ggml_metalium_store_tensor(dst_meta, std::move(res));
}


// backend interface

static const char * ggml_backend_metalium_name(ggml_backend_t backend) {
    return "Metalium";

    GGML_UNUSED(backend);
}

static void ggml_backend_metalium_free(ggml_backend_t backend) {
    // An interrupt during the frees below runs the application's handler after them.
    const ggml_metalium_signal_defer defer_signals;
    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    // The traces go here, with the program alive and the device open.
    if(ctx->device != nullptr && ctx->runtime != nullptr) {
        metalium_trace_release_all(ctx->device->get_mesh_device().get(), ctx->runtime);
    }
    metalium_backend_runtime_free(ctx->runtime);
    delete ctx;
    delete backend;
}



// The integer bounds of an admitted ARANGE node: the key of its row.
static std::array<int64_t, 3> metalium_arange_bounds(const ggml_tensor * node) {
    std::array<float, 3> params;
    std::memcpy(params.data(), node->op_params, sizeof(params));
    return {(int64_t)params[0], (int64_t)params[1], (int64_t)params[2]};
}

// No source tensor: the row comes from the op params, as FLOAT32 (BFLOAT16 holds whole numbers only to 256). ttnn::arange writes it
// from the host, which tt-metal refuses under trace capture: a traced graph's rows are written on an eager pass and reused.
static void ggml_backend_metalium_arange(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_ASSERT(ggml_metalium_arange_bounds_integral(dst));

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const std::array<int64_t, 3> bounds = metalium_arange_bounds(dst);
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    if(state != nullptr) {
        if(const auto it = state->arange_rows.find(bounds); it != state->arange_rows.end()) {
            ggml_metalium_store_tensor(dst_meta, it->second);
            return;
        }
    }
    GGML_ASSERT(!g_metalium_trace_capturing && "ARANGE rows are written outside trace capture");
    ttnn::Tensor tensor = ttnn::arange(bounds[0], bounds[1], bounds[2], tt::tt_metal::DataType::FLOAT32,
        *ctx->device->get_mesh_device(), ttnn::DRAM_MEMORY_CONFIG, ttnn::TILE_LAYOUT);
    std::shared_ptr<ttnn::Tensor> row = std::make_shared<ttnn::Tensor>(tensor.reshape(tensor.logical_shape().to_rank(4)));
    if(state != nullptr) {
        state->arange_rows.emplace(bounds, row);
    }
    ggml_metalium_store_tensor(dst_meta, std::move(row));
}

// The selector keys (rows, columns, shift) tap k of a call of n tokens of a multi-token SSM_CONV node reads: [n + d_conv - 1, n]
// copies the window columns [k, k + n), [d_conv, 1] picks tap k of the kernel. The one-token window reads no selector.
static std::pair<std::array<int64_t, 3>, std::array<int64_t, 3>> metalium_ssm_conv_selector_keys(
        const ggml_tensor * node, int64_t k, int64_t n)
{
    const int64_t d_conv = node->src[1]->ne[0];
    return {{n + d_conv - 1, n, k}, {d_conv, 1, k}};
}

// [rows, columns] with a 1 at (column + shift, column): a matmul against it copies columns [shift, shift + columns)
// of the left operand.
static ttnn::Tensor metalium_ssm_conv_selector(ggml_backend_metalium_context * ctx, std::array<int64_t, 3> key)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    return metalium_trace_constant(state != nullptr ? &state->ssm_conv_selectors : nullptr, ctx->runtime->ssm_conv_selectors,
        key, [&] {
            const auto [rows, columns, shift] = key;
            std::vector<bfloat16> values(rows * columns, bfloat16(0.0f));
            for(int64_t column = 0; column < columns; ++column) {
                values[(column + shift) * columns + column] = bfloat16(1.0f);
            }
            return metalium_constant_tiles(ctx, std::move(values), static_cast<uint32_t>(rows),
                static_cast<uint32_t>(columns), tt::tt_metal::DataType::BFLOAT16);
        });
}

// The coefficient tile row and the plan words of a RoPE node, written from the host under the SSM_CONV selectors' contract:
// never under trace capture, owned by every trace state whose graph reads them, kept in the runtime for reuse by passes
// without a state.
static const MetaliumRopeTables & metalium_rope_tables(ggml_backend_metalium_context * ctx, const ggml_tensor * node,
        const ggml_metalium_rope_params & params, const ggml_metalium_rope_lowering & lowering)
{
    const ggml_metalium_rope_table_key key = metalium_rope_table_key(node);
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    if(state != nullptr) {
        if(const auto it = state->rope_tables.find(key); it != state->rope_tables.end()) {
            return *it->second;
        }
    }
    MetaliumBackendRuntime & runtime = *ctx->runtime;
    std::shared_ptr<MetaliumRopeTables> tables;
    if(const auto it = runtime.rope_tables.find(key); it != runtime.rope_tables.end()) {
        tables = it->second;
    } else {
        GGML_ASSERT(!g_metalium_trace_capturing && "RoPE coefficient tables are written outside trace capture");
        const float * factors = node->src[2] != nullptr ? metalium_f32_vector_values(node->src[2]).data() : nullptr;
        const std::vector<float> rows = ggml_metalium_rope_coefficients(params, lowering, factors);
        std::vector<float> tile_row(static_cast<size_t>(GGML_METALIUM_ROPE_TILE) * lowering.head_cols, 0.0f);
        std::copy(rows.begin(), rows.end(), tile_row.begin());
        std::vector<uint32_t> plan = ggml_metalium_rope_plan(lowering);
        plan.resize((plan.size() + 7) / 8 * 8, 0u);
        tt::tt_metal::distributed::MeshDevice * device = ctx->device->get_mesh_device().get();
        const tt::tt_metal::TensorSpec coefficient_spec(
            ttnn::Shape({1u, 1u, GGML_METALIUM_ROPE_TILE, lowering.head_cols}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        const tt::tt_metal::TensorSpec plan_spec(
            ttnn::Shape({1u, 1u, 1u, static_cast<uint32_t>(plan.size())}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
        tables = std::make_shared<MetaliumRopeTables>(MetaliumRopeTables{
            ttnn::Tensor::from_vector(std::move(tile_row), coefficient_spec, device),
            ttnn::Tensor::from_vector(std::move(plan), plan_spec, device)});
        runtime.rope_tables.emplace(key, tables);
        runtime.rope_tables_order.push_back(key);
        while(runtime.rope_tables_order.size() > METALIUM_ROPE_TABLES_MAX) {
            runtime.rope_tables.erase(runtime.rope_tables_order.front());
            runtime.rope_tables_order.pop_front();
        }
    }
    if(state != nullptr) {
        state->rope_tables.emplace(key, tables);
    }
    return *tables;
}

// The [1, 1, 1, n] UINT32 ROW_MAJOR ids 0 .. n - 1 in DRAM that a view write names its rows by, under the SSM_CONV selectors' contract.
static ttnn::Tensor metalium_view_write_ids(ggml_backend_metalium_context * ctx, uint32_t n)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    return metalium_trace_constant(state != nullptr ? &state->view_write_ids : nullptr, ctx->runtime->view_write_ids,
        {static_cast<int64_t>(n), 0, 0}, [&] {
            std::vector<uint32_t> ids(n);
            std::iota(ids.begin(), ids.end(), 0u);
            const tt::tt_metal::TensorSpec spec(ttnn::Shape({1u, 1u, 1u, n}),
                tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
            return ttnn::Tensor::from_vector(std::move(ids), spec, ctx->device->get_mesh_device().get());
        });
}

constexpr int64_t METALIUM_SSM_SCAN_CONST_TRIL = 0;   // [n, n] ones on and below the diagonal
constexpr int64_t METALIUM_SSM_SCAN_CONST_IOTA = 1;   // [1, n] the values 0 .. n - 1

// The constant tiles the composed SSM_SCAN lowering reads: the tril of its chunk (more than one token) and the iota row of its
// state rows (a plain state table of several rows; a recurrent store's rows are gathered by index); the one-token node over
// the one-row store reads none. The fused program reads none.
static std::vector<std::array<int64_t, 3>> metalium_ssm_scan_constant_keys(const ggml_tensor * node)
{
    std::vector<std::array<int64_t, 3>> keys;
    const int64_t tokens = node->src[1]->ne[2], rows = node->src[0]->ne[3];
    if(tokens > 1) {
        keys.push_back({METALIUM_SSM_SCAN_CONST_TRIL, ggml_metalium_ssm_scan_chunk_tokens(tokens), 0});
    }
    if(rows > 1 && ggml_metalium_resolve_folded(node->src[0]) == nullptr) {
        keys.push_back({METALIUM_SSM_SCAN_CONST_IOTA, rows, 0});
    }
    return keys;
}

static ttnn::Tensor metalium_ssm_scan_constant(ggml_backend_metalium_context * ctx, std::array<int64_t, 3> key)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    return metalium_trace_constant(state != nullptr ? &state->ssm_scan_constants : nullptr, ctx->runtime->ssm_scan_constants,
        key, [&] {
            const bool tril = key[0] == METALIUM_SSM_SCAN_CONST_TRIL;
            const uint32_t columns = static_cast<uint32_t>(key[1]), rows = tril ? columns : 1u;
            std::vector<float> values(static_cast<size_t>(rows) * columns);
            for(uint32_t i = 0; i < rows; ++i) {
                for(uint32_t j = 0; j < columns; ++j) {
                    values[static_cast<size_t>(i) * columns + j] = tril ? (j <= i ? 1.0f : 0.0f) : static_cast<float>(j);
                }
            }
            return metalium_constant_tiles(ctx, std::move(values), rows, columns, tt::tt_metal::DataType::FLOAT32);
        });
}

// dst[c, t, s] = sum_k window[t + k, c, s] * kernel[k, c]; the window is [S, C, n_t + d_conv - 1], the kernel [C, d_conv].
// The path depends on n_t only, so a trace replays the same one.
// * n_t == 1: broadcast multiply by the kernel (FLOAT32), then ttnn::mean with scalar = d_conv. The FLOAT32 mean reduces
//   on the SFPU at full precision; ttnn::sum reduces on the FPU, which reads FLOAT32 as TF32.
// * n_t > 1: tap k scales the window columns [k, k + n_t), copied by a matmul against a 0/1 selector (exact).
// The result is FLOAT32 as for MEAN.
static void ggml_backend_metalium_ssm_conv(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC1_SANITY_CHECK(dst);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const int64_t d_conv = dst->src[1]->ne[0], n_t = dst->ne[1];
    const std::shared_ptr<ttnn::Tensor> window = realize_ggml_view(dst->src[0]);
    const std::shared_ptr<ttnn::Tensor> kernel = realize_ggml_view(dst->src[1]);
    const ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    const std::optional<const tt::tt_metal::DataType> f32 = tt::tt_metal::DataType::FLOAT32;
    if(n_t == 1) {
        // [1, S, C, d_conv] x [1, 1, C, d_conv] -> FLOAT32 products; the reduce zeroes the tile padding itself.
        const ttnn::Tensor products = ttnn::multiply(*window, *kernel, f32);
        const ttnn::Tensor sum = ttnn::mean(products, 3, /*keepdim=*/true, std::nullopt, cfg, static_cast<float>(d_conv));
        ggml_metalium_store_tensor(dst_meta, ttnn::transpose(sum, 2, 3));
        return;
    }
    // A matmul reads the padded K extent of both operands: zero the tile padding first (in place, so the kernel's padding is
    // rewritten each pass). A window longer than one call takes runs as calls over column ranges [first, first + n + d_conv - 1).
    const ttnn::Tensor window_z = ttnn::fill_implicit_tile_padding(*window, ggml_metalium_pad_value{0.0f});
    const ttnn::Tensor kernel_z = ttnn::fill_implicit_tile_padding(*kernel, ggml_metalium_pad_value{0.0f});
    const auto window_shape = window_z.logical_shape().to_array_4D();
    std::vector<ttnn::Tensor> calls;
    for(int64_t first = 0; first < n_t; first += GGML_METALIUM_SSM_CONV_TOKENS_MAX) {
        const int64_t n = ggml_metalium_ssm_conv_call_tokens(n_t, first);
        const ttnn::Tensor columns_z = n == n_t ? window_z : ttnn::fill_implicit_tile_padding(ttnn::slice(window_z,
            ttsl::SmallVector<uint32_t>{0, 0, 0, static_cast<uint32_t>(first)},
            ttsl::SmallVector<uint32_t>{window_shape[0], window_shape[1], window_shape[2], static_cast<uint32_t>(first + n + d_conv - 1)},
            ttsl::SmallVector<uint32_t>{1, 1, 1, 1}), ggml_metalium_pad_value{0.0f});
        // A selector matmul reads its FLOAT32 operand as TF32. The precise mode selects a BF16 high part and the FLOAT32
        // remainder separately and adds them, which keeps 19 significant bits.
        auto select = [&](const ttnn::Tensor & values, const ttnn::Tensor & selector) {
            auto pick = [&](const ttnn::Tensor & part) {
                return ttnn::operations::matmul::matmul(part, selector, false, false, std::nullopt, std::nullopt, std::nullopt,
                                                        std::nullopt, cfg);
            };
            if(!ggml_metalium_precise_mode() || values.dtype() != tt::tt_metal::DataType::FLOAT32) {
                return pick(values);
            }
            const ttnn::Tensor high = ttnn::typecast(ttnn::typecast(values, tt::tt_metal::DataType::BFLOAT16),
                                                     tt::tt_metal::DataType::FLOAT32);
            return ttnn::add(pick(high), pick(ttnn::subtract(values, high)));
        };
        ttnn::Tensor sum;
        for(int64_t k = 0; k < d_conv; ++k) {
            const auto [window_key, tap_key] = metalium_ssm_conv_selector_keys(dst, k, n);
            const ttnn::Tensor columns = select(columns_z, metalium_ssm_conv_selector(ctx, window_key));
            const ttnn::Tensor tap = select(kernel_z, metalium_ssm_conv_selector(ctx, tap_key));
            const ttnn::Tensor term = ttnn::multiply(columns, tap, f32);
            sum = k == 0 ? term : ttnn::add(sum, term);
        }
        calls.push_back(std::move(sum));
    }
    ggml_metalium_store_tensor(dst_meta, ttnn::transpose(calls.size() == 1 ? calls.front() : ttnn::concat(calls, 3), 2, 3));
}

// Constant tiles of the chunk kernel by (kind, chunk size, 0): eye, lower-triangular ones and all-ones [1, 1, C, C], and the
// three 32 x 32 WY-inverse quadrant masks [1, 1, 32, 96]; FLOAT32. Owned by the caller: tt-metal refuses host uploads under capture.
constexpr int64_t METALIUM_GDN_CONST_EYE = 0;
constexpr int64_t METALIUM_GDN_CONST_TRIL = 1;
constexpr int64_t METALIUM_GDN_CONST_ONES = 2;
constexpr int64_t METALIUM_GDN_CONST_MASKS = 3;

// The four constants a multi-token GATED_DELTA_NET node reads; the one-token step reads none.
static std::array<std::array<int64_t, 3>, 4> metalium_gdn_constant_keys()
{
    const int64_t chunk = ggml_metalium_gdn_chunk_size();
    return {{{METALIUM_GDN_CONST_EYE, chunk, 0}, {METALIUM_GDN_CONST_TRIL, chunk, 0},
             {METALIUM_GDN_CONST_ONES, chunk, 0}, {METALIUM_GDN_CONST_MASKS, 32, 0}}};
}

static ttnn::Tensor metalium_gdn_constant(ggml_backend_metalium_context * ctx, std::array<int64_t, 3> key)
{
    metalium_trace_exec_state * state = ctx->runtime->trace_state;
    return metalium_trace_constant(state != nullptr ? &state->gdn_constants : nullptr, ctx->runtime->gdn_constants, key, [&] {
        const int64_t kind = key[0];
        const uint32_t rows = kind == METALIUM_GDN_CONST_MASKS ? 32 : static_cast<uint32_t>(key[1]);
        const uint32_t columns = kind == METALIUM_GDN_CONST_MASKS ? 96 : rows;
        std::vector<float> values(static_cast<size_t>(rows) * columns);
        for(uint32_t i = 0; i < rows; ++i) {
            for(uint32_t j = 0; j < columns; ++j) {
                const bool low_i = i < 16, low_j = j % 32 < 16;
                const bool mask = j / 32 == 0 ? low_i && low_j : j / 32 == 1 ? !low_i && !low_j : !low_i && low_j;
                const bool one = kind == METALIUM_GDN_CONST_EYE ? i == j
                    : kind == METALIUM_GDN_CONST_TRIL ? j <= i
                    : kind == METALIUM_GDN_CONST_ONES ? true : mask;
                values[static_cast<size_t>(i) * columns + j] = one ? 1.0f : 0.0f;
            }
        }
        return metalium_constant_tiles(ctx, std::move(values), rows, columns, tt::tt_metal::DataType::FLOAT32);
    });
}

// The cores the chunked GATED_DELTA_NET schedule spreads over, one per (sequence, value head).
static int64_t metalium_gdn_head_cores(const ttnn::MeshDevice & mesh)
{
    const auto grid = mesh.compute_with_storage_grid_size();
    return static_cast<int64_t>(grid.x) * static_cast<int64_t>(grid.y);
}

// Test hook (declared again in tests/metalium/cpp/test-metalium-kv-cache.cpp): store GATED_DELTA_NET results in ggml's flat form,
// [1, 1, T * B + K * S * B, S * H_v].
static bool g_gdn_flat_result = false;
extern "C" void ggml_backend_metalium_test_gdn_flat_result(bool flat);
extern "C" void ggml_backend_metalium_test_gdn_flat_result(bool flat) {
    g_gdn_flat_result = flat;
}

// t zero-padded at the end of dim to size (ttnn::pad takes its zeros from the device, so a capture allows it).
static ttnn::Tensor metalium_widen_end(const ttnn::Tensor & t, size_t dim, uint32_t size)
{
    const uint32_t n = t.logical_shape()[dim];
    if(size == n) {
        return t;
    }
    ttsl::SmallVector<ttnn::operations::data_movement::PadSpecDim> padding(t.logical_shape().rank());
    for(auto & d : padding) {
        d = {0, 0};
    }
    padding[dim] = {0, size - n};
    return ttnn::pad(t, padding, 0.0f);
}

// A GATED_DELTA_NET result in its held rows: K snapshots [B, H_v, V, K] FLOAT32, most recent first, then the scaled output
// rows [1, 1, B * T * H_v, S]. A concat over a padded dimension goes through ROW_MAJOR, so rows off the tile are zero-padded and cut back.
static void metalium_gdn_store_held(ggml_tensor * dst, const ttnn::Tensor & output, const std::vector<ttnn::Tensor> & snapshot_states,
                                    uint32_t snapshots)
{
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    const uint32_t S = dst->src[2]->ne[0], H_v = dst->src[2]->ne[1], B = dst->src[2]->ne[3];
    const ggml_metalium_held_rows layout = ggml_metalium_gdn_held_layout(dst);
    const uint32_t state_rows = static_cast<uint32_t>(layout.rows - layout.rotation);
    const uint32_t output_rows = static_cast<uint32_t>(layout.rotation);
    std::vector<ttnn::Tensor> rows;
    for(const ttnn::Tensor & snapshot : snapshot_states) {
        rows.push_back(ttnn::reshape(snapshot, ttnn::Shape({1, 1, B * H_v * S, S})));
    }
    if(snapshot_states.size() < snapshots) {
        rows = {metalium_widen_end(rows.size() == 1 ? rows.front() : ttnn::concat(rows, 2), 2, state_rows)};
    }
    rows.push_back(state_rows % tt::constants::TILE_HEIGHT == 0
        ? metalium_widen_end(output, 2, (output_rows + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT * tt::constants::TILE_HEIGHT)
        : output);
    ttnn::Tensor held = ttnn::concat(rows, 2);
    if(held.logical_shape()[2] != layout.rows) {
        held = ttnn::experimental::view(held, ttnn::Shape({1, 1, static_cast<uint32_t>(layout.rows), S}), held.padded_shape());
    }
    ggml_metalium_store_tensor(dst_meta, std::move(held));
    dst_meta->row_held = true;
    dst_meta->held_rotation = layout.rotation;
    dst_meta->state_in_store = false;
}

// Held rows of a chunked GDN result whose gated-norm root reads the output head-major: the state rows [B H_v S, S] go to
// the front, the output rows stay unwritten.
static void metalium_gdn_store_held_state(ggml_tensor * dst, const ttnn::Tensor & state)
{
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    const uint32_t S = dst->src[2]->ne[0], H_v = dst->src[2]->ne[1], B = dst->src[2]->ne[3];
    const ggml_metalium_held_rows layout = ggml_metalium_gdn_held_layout(dst);
    const ttnn::Tensor rows = ttnn::reshape(state, ttnn::Shape({1, 1, B * H_v * S, S}));
    GGML_ASSERT(layout.rows - layout.rotation == (int64_t) B * H_v * S && layout.rows % tt::constants::TILE_HEIGHT == 0 &&
                "metalium: the head-major GDN output takes one state snapshot and whole tile rows");
    ttnn::Tensor held = ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({1, 1, (uint32_t) layout.rows, S}),
        tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                   ttnn::DRAM_MEMORY_CONFIG)), rows.device());
    ttggml::copy_tile_pages(rows, 0, held, 0, (uint32_t) rows.buffer()->num_pages());
    ggml_metalium_store_tensor(dst_meta, std::move(held));
    dst_meta->row_held = true;
    dst_meta->held_rotation = layout.rotation;
    dst_meta->state_in_store = false;
}

// Writes the scan's [B H_v, K, V] state into the held rows as [B H_v V, K] rows in one program, without transpose or page copy.
static void metalium_gdn_store_held_state_kv(ggml_tensor * dst, const ttnn::Tensor & state_kv)
{
    ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
    const uint32_t S = dst->src[2]->ne[0], H_v = dst->src[2]->ne[1], B = dst->src[2]->ne[3];
    const ggml_metalium_held_rows layout = ggml_metalium_gdn_held_layout(dst);
    GGML_ASSERT(layout.rows - layout.rotation == (int64_t) B * H_v * S && layout.rows % tt::constants::TILE_HEIGHT == 0 &&
                "metalium: the head-major GDN output takes one state snapshot and whole tile rows");
    ttnn::Tensor held = ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({1, 1, (uint32_t) layout.rows, S}),
        tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                   ttnn::DRAM_MEMORY_CONFIG)), state_kv.device());
    ttggml::gdn_state_kv_to_rows(state_kv, held, 0);
    ggml_metalium_store_tensor(dst_meta, std::move(held));
    dst_meta->row_held = true;
    dst_meta->held_rotation = layout.rotation;
    dst_meta->state_in_store = false;
}

// GATED_DELTA_NET: q, k [S, H_k, T, B], v [S, H_v, T, B], g [1 | S, H_v, T, B], beta [1, H_v, T, B], state [S, S, H_v, B]
// in the CPU kernel's order (M[v][k], k fastest). One F32 result [S * H_v, T * B + K * S * B]: the output rows, then K state
// snapshots, most recent first. On the device the result is FLOAT32 (its tail is the recurrent state; BF16 would compound)
// and held as rows of S: snapshots first, then output rows zero-padded to the tile.
// Two schedules, chosen by a graph property so a trace replays the same one:
// * recurrent: stock ops token by token on [B, H_v, V, K]: M *= exp(g); delta = (v - Mk) beta; M += delta k^T; o = sum_k M q,
//   scaled by S^-1/2 after the sum like the CPU kernel. The states after the last K tokens are the snapshots.
// * chunked: ttnn::transformer::chunk_gated_delta_rule, one core per (sequence, value head), over the tokens up to the
//   oldest snapshot; the recurrent step runs the last K - 1. Head and tokens are padded with ttnn::pad (the wrapper's own
//   padding uploads zeros, which a capture refuses).
// The q/k heads are tiled to the value heads (hv reads key head hv mod H_k) so the kernel's repeat_interleave never runs.
// Snapshot slots past the tokens (K > T) are zero.
static void ggml_backend_metalium_gated_delta_net(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    for(int i = 0; i < 6; i++) {
        GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, i);
    }
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    const uint32_t S = dst->src[2]->ne[0], H_v = dst->src[2]->ne[1], T = dst->src[2]->ne[2], B = dst->src[2]->ne[3];
    const uint32_t H_k = dst->src[0]->ne[1];
    const uint32_t snapshots = static_cast<uint32_t>(ggml_get_op_params_i32(dst, 0));
    const int64_t head_cores = metalium_gdn_head_cores(*ctx->device->get_mesh_device());
    // The tokens the chunk kernel takes (all, or the prefix up to the oldest of several snapshots); the rest step.
    const uint32_t P = static_cast<uint32_t>(ggml_metalium_gdn_chunk_tokens(dst, head_cores));
    const bool chunked = P > 0;
    const std::optional<const tt::tt_metal::DataType> f32 = tt::tt_metal::DataType::FLOAT32;
    auto as_f32 = [](const ttnn::Tensor & t) {
        return t.dtype() == tt::tt_metal::DataType::FLOAT32 ? t : ttnn::typecast(t, tt::tt_metal::DataType::FLOAT32);
    };
    // t narrowed to [begin, end) along dim.
    auto narrow = [](const ttnn::Tensor & t, size_t dim, uint32_t begin, uint32_t end) {
        const auto shape = t.logical_shape();
        if(begin == 0 && end == shape[dim]) {
            return t;
        }
        ttsl::SmallVector<int32_t> start(shape.rank(), 0), stop(shape.rank(), 0), step(shape.rank(), 1);
        for(size_t d = 0; d < shape.rank(); ++d) {
            stop[d] = (int32_t) shape[d];
        }
        start[dim] = (int32_t) begin;
        stop[dim] = (int32_t) end;
        return ttnn::slice(t, start, stop, step);
    };
    // t zero-padded at the end of dim to size.
    auto widen = [](const ttnn::Tensor & t, size_t dim, uint32_t size) {
        const uint32_t n = t.logical_shape()[dim];
        if(size == n) {
            return t;
        }
        ttsl::SmallVector<ttnn::operations::data_movement::PadSpecDim> padding(t.logical_shape().rank());
        for(auto & d : padding) {
            d = {0, 0};
        }
        padding[dim] = {0, size - n};
        return ttnn::pad(t, padding, 0.0f);
    };
    // q, k, v: FLOAT32 for the recurrent step's stock ops; as realized for the chunk kernel, whose wrapper casts them to BF16.
    auto operand = [&](const ggml_tensor * src) {
        const ttnn::Tensor t = *realize_ggml_view(src);
        return chunked ? t : as_f32(t);
    };
    // [B, T, H_k, S] -> [B, T, H_v, S] by tiling the key heads.
    auto value_heads = [&](const ggml_tensor * heads) {
        const ttnn::Tensor t = operand(heads);
        return H_k == H_v ? t : ttnn::repeat(t, ttnn::Shape({1, 1, H_v / H_k, 1}));
    };
    const ttnn::Tensor q = value_heads(dst->src[0]);
    const ttnn::Tensor k = value_heads(dst->src[1]);
    const ttnn::Tensor v = operand(dst->src[2]);
    const ttnn::Tensor g = as_f32(*realize_ggml_view(dst->src[3]));      // [B, T, H_v, 1 | K]
    const ttnn::Tensor beta = as_f32(*realize_ggml_view(dst->src[4]));
    const ttnn::Tensor state = as_f32(*realize_ggml_view(dst->src[5]));  // [B, H_v, V, K]
    // The output rows: [1, 1, B * T * H_v, S] held, [1, 1, B * T, H_v * S] in ggml's flat form (the test hook's).
    const bool flat = g_gdn_flat_result;
    const uint32_t out_width = flat ? H_v * S : S;
    const ttnn::Shape out_shape({1, 1, B * T * H_v * S / out_width, out_width});
    ttnn::Tensor out_rows;                        // out_shape FLOAT32, unscaled
    std::vector<ttnn::Tensor> snapshot_states;    // [B, H_v, V, K] FLOAT32, the most recent first
    // The recurrent step over tokens [first, T) from state m, appending each token's [B, 1, H_v, V] output.
    auto recurrent = [&](ttnn::Tensor m, uint32_t first, std::vector<ttnn::Tensor> & o_tokens) {
        const ttnn::WormholeComputeKernelConfig cfg{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = true,
            .packer_l1_acc = false
        };
        const ttsl::SmallVector<int64_t> heads_first{0, 2, 1, 3};   // [B, 1, H_v, D] -> [B, H_v, 1, D]
        // Token i of a [B, T, H_v, D] operand as [B, H_v, 1, D]; q, k and v FLOAT32 over [first, T) only.
        auto token = [&](const ttnn::Tensor & t, uint32_t i) {
            return ttnn::permute(narrow(t, 1, i, i + 1), heads_first);
        };
        const ttnn::Tensor q_f = as_f32(narrow(q, 1, first, T)), k_f = as_f32(narrow(k, 1, first, T));
        const ttnn::Tensor v_f = as_f32(narrow(v, 1, first, T));
        for(uint32_t i = first; i < T; ++i) {
            const ttnn::Tensor q_row = token(q_f, i - first);
            const ttnn::Tensor k_row = token(k_f, i - first);
            const ttnn::Tensor v_col = ttnn::transpose(token(v_f, i - first), -2, -1);   // [B, H_v, V, 1]
            const ttnn::Tensor decay = ttnn::exp(token(g, i));                           // [B, H_v, 1, 1 | K]
            const ttnn::Tensor gate = token(beta, i);
            const ttnn::Tensor decayed = ttnn::multiply(m, decay, f32);
            const ttnn::Tensor mk = ttnn::mean(ttnn::multiply(decayed, k_row, f32), 3, /*keepdim=*/true, std::nullopt, cfg,
                static_cast<float>(S));
            const ttnn::Tensor delta = ttnn::multiply(ttnn::subtract(v_col, mk, f32), gate, f32);
            m = ttnn::add(decayed, ttnn::multiply(delta, k_row, f32), f32);
            const ttnn::Tensor o_col = ttnn::mean(ttnn::multiply(m, q_row, f32), 3, /*keepdim=*/true, std::nullopt,
                cfg, static_cast<float>(S));
            o_tokens.push_back(ttnn::permute(ttnn::transpose(o_col, -2, -1), heads_first));
            if(T - i <= snapshots) {
                snapshot_states.insert(snapshot_states.begin(), m);
            }
        }
    };
    if(!chunked) {
        std::vector<ttnn::Tensor> o_tokens;
        recurrent(state, 0, o_tokens);
        const ttnn::Tensor o_all = o_tokens.size() == 1 ? o_tokens.front() : ttnn::concat(o_tokens, 1);
        out_rows = ttnn::reshape(o_all, out_shape);
    } else {
        const uint32_t chunk = ggml_metalium_gdn_chunk_size();
        const uint32_t width = GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH;
        // The call window and count are the compute policy's.
        const uint32_t window = static_cast<uint32_t>(ggml_metalium_gdn_kernel_window(P));
        const int64_t calls = ggml_metalium_gdn_kernel_calls(P);
        const uint32_t group = static_cast<uint32_t>(ggml_metalium_gdn_chunk_sequences(H_v, B, head_cores));
        const std::array<std::array<int64_t, 3>, 4> keys = metalium_gdn_constant_keys();
        const ttnn::Tensor q_wide = widen(q, 3, width), k_wide = widen(k, 3, width), v_wide = widen(v, 3, width);
        const ttnn::Tensor g_tokens = ttnn::reshape(g, ttnn::Shape({B, T, H_v}));
        const ttnn::Tensor beta_tokens = ttnn::reshape(beta, ttnn::Shape({B, T, H_v}));
        const ttnn::Tensor state_wide = widen(widen(ttnn::transpose(state, -2, -1), 2, width), 3, width);   // [B, H_v, K, V]
        // One kernel call per window of tokens per group of sequences, the final state of one call the initial state of the next;
        // o returns [b, n, H_v, V] ROW_MAJOR FLOAT32. The program is pinned: phased, every scan core reading its own inputs, Horner's WY inverse.
        std::vector<ttnn::Tensor> o_groups, state_groups;
        for(uint32_t b0 = 0; b0 < B; b0 += group) {
            const uint32_t b1 = std::min(B, b0 + group);
            ttnn::Tensor carried = narrow(state_wide, 0, b0, b1);
            std::vector<ttnn::Tensor> windows;
            for(int64_t call = 0; call < calls; ++call) {
                const uint32_t t0 = static_cast<uint32_t>(call) * window, t1 = std::min(P, t0 + window), n = t1 - t0;
                const uint32_t padded = (n + chunk - 1) / chunk * chunk;
                auto tokens = [&](const ttnn::Tensor & t) {   // [B, T, ...] -> [b1 - b0, padded, ...], zeros past n
                    return widen(narrow(narrow(t, 0, b0, b1), 1, t0, t1), 1, padded);
                };
                const auto [o, final_state] = ttnn::transformer::chunk_gated_delta_rule(
                    tokens(q_wide), tokens(k_wide), tokens(v_wide), tokens(g_tokens), tokens(beta_tokens),
                    /*scale=*/1.0f, carried, /*output_final_state=*/true, chunk,
                    /*use_qk_l2norm=*/false, /*output_head_major=*/false,
                    ttnn::transformer::ChunkGdnPhasedProgramConfig{.use_mcast = false},
                    ttnn::transformer::ChunkGdnWyInverse::HORNER, /*memory_config=*/std::nullopt,
                    /*compute_kernel_config=*/std::nullopt,
                    metalium_gdn_constant(ctx, keys[0]), metalium_gdn_constant(ctx, keys[1]),
                    metalium_gdn_constant(ctx, keys[2]), metalium_gdn_constant(ctx, keys[3]));
                carried = *final_state;
                windows.push_back(narrow(narrow(o, 1, 0, n), 3, 0, S));
            }
            o_groups.push_back(windows.size() == 1 ? windows.front() : ttnn::concat(windows, 1));
            state_groups.push_back(narrow(narrow(carried, 2, 0, S), 3, 0, S));
        }
        const ttnn::Tensor o_all = o_groups.size() == 1 ? o_groups.front() : ttnn::concat(o_groups, 0);
        const ttnn::Tensor final_state = state_groups.size() == 1 ? state_groups.front() : ttnn::concat(state_groups, 0);
        snapshot_states.push_back(ttnn::transpose(final_state, -2, -1));
        if(P == T) {
            out_rows = as_f32(ttnn::tilize_with_zero_padding(ttnn::reshape(o_all, out_shape)));
        } else {
            // the last K - 1 tokens step from the prefix's final state, each leaving its snapshot
            std::vector<ttnn::Tensor> o_tokens{as_f32(ttnn::tilize_with_zero_padding(o_all))};   // [B, P, H_v, V]
            recurrent(ttnn::to_layout(snapshot_states.back(), tt::tt_metal::Layout::TILE), P, o_tokens);
            out_rows = ttnn::reshape(ttnn::concat(o_tokens, 1), out_shape);
        }
    }
    const ttnn::Tensor output = ttnn::multiply(out_rows, 1.0f / std::sqrt(static_cast<float>(S)));
    if(flat) {
        std::vector<ttnn::Tensor> rows{output};
        for(const ttnn::Tensor & snapshot : snapshot_states) {
            rows.push_back(ttnn::reshape(snapshot, ttnn::Shape({1, 1, S * B, S * H_v})));
        }
        ggml_metalium_store_tensor(dst_meta, widen(ttnn::concat(rows, 2), 2, B * T + snapshots * S * B));
        dst_meta->row_held = false;
        dst_meta->held_rotation = 0;
        dst_meta->state_in_store = false;
        return;
    }
    metalium_gdn_store_held(dst, output, snapshot_states, snapshots);
}

// A fused program's fidelity from the environment variable `name`: LoFi, HiFi2, HiFi3 or HiFi4, unset HiFi4.
static tt::tt_metal::MathFidelity metalium_fidelity_from_env(const char * name)
{
    const ggml_metalium_matmul_fidelity value = ggml_metalium_env_value(name, ggml_metalium_matmul_fidelity::hifi4,
        ggml_metalium_parse_fidelity, ggml_metalium_fidelity_values);
    switch(value) {
        case ggml_metalium_matmul_fidelity::lofi:  return tt::tt_metal::MathFidelity::LoFi;
        case ggml_metalium_matmul_fidelity::hifi2: return tt::tt_metal::MathFidelity::HiFi2;
        case ggml_metalium_matmul_fidelity::hifi3: return tt::tt_metal::MathFidelity::HiFi3;
        case ggml_metalium_matmul_fidelity::hifi4: return tt::tt_metal::MathFidelity::HiFi4;
    }
    return tt::tt_metal::MathFidelity::HiFi4;
}

// GGML_METALIUM_SSM_CONV_TILES: unset follows the ssm_conv_tiles verdict, 1 runs the token-major conv as one program,
// 0 keeps the composed form. Read once; any other value aborts.
static ggml_metalium_arch_switch metalium_ssm_conv_tiles_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_SSM_CONV_TILES");
    return setting;
}

// The first lowering of each token-major GDN prefill fusion in this process, printed under GGML_METALIUM_PRINT_REJECTED_OPS.
static void metalium_note_prefill_rows(const char * fusion, uint32_t tokens, uint32_t sequences)
{
    static constexpr std::array<const char *, 13> fusions = {"ssm_conv_rows", "gdn_chunk_rows", "ssm_conv_tiles", "gdn_heads_norm",
                                                             "attn_heads_join", "attn_heads_rope", "attn_heads_kv", "gdn_prefill_io",
                                                             "gdn_prefill_glue", "gdn_prefill_fused", "gdn_gated_norm", "gdn_wy_solve",
                                                             "gdn_heads_sigmoid_gate"};
    static std::atomic<bool> printed[fusions.size()];
    const bool print = g_debug_flags.print_rejected_ops;
    const size_t which = static_cast<size_t>(std::find_if(fusions.begin(), fusions.end(),
        [fusion](const char * name) { return std::strcmp(name, fusion) == 0; }) - fusions.begin());
    GGML_ASSERT(which < fusions.size());
    if(print && !printed[which].exchange(true)) {
        GGML_LOG_DEBUG("Metalium: gdn_prefill_rows: %s lowered (T %u, B %u)\n", fusion, tokens, sequences);
    }
}

// The ssm_conv_rows write-back: the window's last taps - 1 rows `tail` ([1, B, taps - 1, C] ROW_MAJOR) as [1, B, C, taps - 1] FLOAT32 for the CPY.
static void metalium_ssm_conv_rows_write_back(ggml_backend_metalium_context * ctx, const ggml_metalium_ssm_conv_rows_operands & op,
                                              const ttnn::Tensor & tail)
{
    const ttnn::Tensor last = ttnn::transpose(ttnn::typecast(ttnn::to_layout(tail, tt::tt_metal::Layout::TILE),
                                                             tt::tt_metal::DataType::FLOAT32), 2, 3);
    g_realize_handed[op.last] = std::make_shared<ttnn::Tensor>(last);
    struct handed_scope {
        const ggml_tensor * node;
        ~handed_scope() { g_realize_handed.erase(node); }
    } scope{op.last};
    ggml_backend_metalium_cpy(ctx, op.write_back);
}

// SILU(SSM_CONV(CONCAT(history, TRANSPOSE(x), 0), kernel)) over T >= taps - 1 tokens, token-major (the ssm_conv_rows fusion):
// x is held [1, B, T, C], the window is the history's rows over x's rows joined ROW_MAJOR, and tap k reads rows [k, k + T).
// The taps are row-broadcast multiplies by the kernel's tap row (FLOAT32), the last sum carrying the SiLU into BFLOAT16.
// The window's last taps - 1 rows are the write-back CPY's source. With the ssm_conv_tiles path on and BFLOAT16 operands
// the conv is one program over x's tiles instead.
void ggml_metalium_ssm_conv_rows(ggml_backend_metalium_context * ctx, const ggml_metalium_ssm_conv_rows_operands & op)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    ggml_tensor * root = op.root;
    const ggml_tensor * conv = root->src[0];
    const ggml_tensor * kernel = conv->src[1];
    const uint32_t taps = (uint32_t) kernel->ne[0], C = (uint32_t) op.x->ne[0], T = (uint32_t) op.x->ne[1], B = (uint32_t) op.x->ne[2];
    GGML_ASSERT(taps >= 1 && T + 1 >= taps && "metalium: the ssm_conv_rows plan takes T >= taps - 1");
    metalium_note_prefill_rows("ssm_conv_rows", T, B);
    const ttnn::Tensor x = ttnn::reshape(*realize_ggml_view(op.x), ttnn::Shape({1, B, T, C}));
    const ttnn::Tensor x_tiles = x.layout() == Layout::TILE ? x : ttnn::to_layout(x, Layout::TILE);
    const std::optional<const DataType> f32 = DataType::FLOAT32;
    const std::optional<const DataType> out_dtype = ggml2tt_type_for_tensor(root, ctx->device->arch());
    // the kernel's taps as rows, [1, 1, taps, C], tap k in row k
    const ttnn::Tensor taps_tiles = ttnn::to_layout(ttnn::transpose(*realize_ggml_view(kernel), 2, 3), Layout::TILE);
    const char * tiles_refusal = nullptr;
    if(taps >= 2 && taps <= 4 && C % tt::constants::TILE_WIDTH == 0 && x_tiles.dtype() == DataType::BFLOAT16 &&
       !x_tiles.is_sharded() && x_tiles.buffer()->is_dram() && taps_tiles.dtype() == DataType::BFLOAT16 && out_dtype.has_value() &&
       (*out_dtype == DataType::BFLOAT16 || *out_dtype == DataType::FLOAT32) &&
       ggml_metalium_ssm_conv_tiles_admits(metalium_ssm_conv_tiles_switch(), ctx->dev_ctx->admission, &tiles_refusal)) {
        // the conv as one program over x's tiles; the write-back rows untilized from x's last tile row alone
        // HiFi2: BFLOAT16 x BFLOAT16 products accumulate in the FP32 destination
        constexpr tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi2;
        metalium_note_prefill_rows("ssm_conv_tiles", T, B);
        // gdn_prefill_glue: the history gather and the write-back as one program each, where both are FLOAT32 folds of whole windows
        const bool glue = metalium_gdn_prefill_glue_on(x_tiles.device());
        auto usable_fold = [](const ggml_tensor_extra_metalium * f) {
            return f != nullptr && f->row_folded->dtype() == DataType::FLOAT32 && f->row_folded->layout() == Layout::TILE &&
                   !f->row_folded->is_sharded() && f->row_folded->buffer()->is_dram() && f->row_folded->padded_shape()[-1] == 32;
        };
        const ggml_tensor_extra_metalium * history_fold = glue ? ggml_metalium_resolve_folded(op.history) : nullptr;
        const bool history_from_fold = usable_fold(history_fold) && ggml_is_contiguous(op.history) &&
            history_fold->row_folded->logical_shape().volume() == (uint64_t) ggml_nelements(op.history) &&
            history_fold->row_folded->logical_shape()[1] == B;
        ttnn::Tensor history;
        if(history_from_fold) {
            metalium_note_prefill_rows("gdn_prefill_glue", T, B);
            history = ttggml::conv_history_from_fold(*history_fold->row_folded, 0, B, taps - 1, C);
        } else {
            history = ttnn::transpose(*realize_ggml_view(op.history), 2, 3);
            if(history.dtype() != DataType::BFLOAT16) {
                history = ttnn::typecast(history, DataType::BFLOAT16);
            }
        }
        ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) root->extra, ttggml::ssm_conv_tiles(x_tiles,
            ttnn::to_layout(history, Layout::TILE), taps_tiles, taps, true, *out_dtype, fidelity));
        if(glue && op.write_back->op == GGML_OP_CPY && op.write_back->src[1] != nullptr) {
            ggml_tensor * dst_view = op.write_back->src[1];
            ggml_tensor_extra_metalium * store_fold = ggml_metalium_resolve_folded(dst_view);
            const ggml_tensor * store = store_fold != nullptr ? metalium_rs_root(dst_view) : nullptr;
            const ggml_metalium_rs_row_plan rows = store != nullptr ? ggml_metalium_rs_plan_rows(dst_view, store) : ggml_metalium_rs_row_plan{};
            const uint64_t dim = store != nullptr ? (uint64_t) store->ne[0] : 0;
            if(usable_fold(store_fold) && rows.ok && rows.groups == 1 && rows.count == B && rows.offset == 0 && rows.width == dim &&
               dim == (uint64_t) (taps - 1) * C && dim % 32 == 0) {
                ttggml::conv_tokens_to_fold(x_tiles, taps - 1, *store_fold->row_folded, (uint32_t) (rows.first * (dim / 32)));
                ggml_metalium_store_row_folded((ggml_tensor_extra_metalium *) op.write_back->extra, store_fold->row_folded);
                return;
            }
        }
        const uint32_t from = T % tt::constants::TILE_HEIGHT == 0 ? T - tt::constants::TILE_HEIGHT : 0;
        const ttnn::Tensor block = ttnn::to_layout(from == 0 ? x_tiles : ttnn::slice(x_tiles, ttsl::SmallVector<uint32_t>{0, 0, from, 0},
            ttsl::SmallVector<uint32_t>{1, B, T, C}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1}), Layout::ROW_MAJOR);
        metalium_ssm_conv_rows_write_back(ctx, op, ttnn::slice(block, ttsl::SmallVector<uint32_t>{0, 0, T - (taps - 1) - from, 0},
            ttsl::SmallVector<uint32_t>{1, B, T - from, C}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1}));
        return;
    }
    const ttnn::Tensor taps_rows = ttnn::to_layout(taps_tiles, Layout::ROW_MAJOR);
    auto tap = [&](uint32_t k) {
        return ttnn::to_layout(ttnn::slice(taps_rows, ttsl::SmallVector<uint32_t>{0, 0, k, 0}, ttsl::SmallVector<uint32_t>{1, 1, k + 1, C},
                                           ttsl::SmallVector<uint32_t>{1, 1, 1, 1}), Layout::TILE);
    };
    ttnn::Tensor window;   // [1, B, T + taps - 1, C] ROW_MAJOR
    if(taps > 1) {
        ttnn::Tensor history = ttnn::transpose(*realize_ggml_view(op.history), 2, 3);   // [1, B, taps - 1, C]
        if(history.dtype() != x.dtype()) {
            history = ttnn::typecast(history, x.dtype());
        }
        window = ttnn::concat(std::vector<ttnn::Tensor>{ttnn::to_layout(history, Layout::ROW_MAJOR), ttnn::to_layout(x, Layout::ROW_MAJOR)}, 2);
    }
    const std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> silu{
        ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)};
    ttnn::Tensor sum;
    for(uint32_t k = 0; k < taps; ++k) {
        const ttnn::Tensor rows = k + 1 == taps ? x_tiles : ttnn::to_layout(ttnn::slice(window,
            ttsl::SmallVector<uint32_t>{0, 0, k, 0}, ttsl::SmallVector<uint32_t>{1, B, k + T, C}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1}),
            Layout::TILE);
        const bool last = k + 1 == taps;
        if(k == 0) {
            sum = last ? ttnn::multiply(rows, tap(k), out_dtype, std::nullopt, std::nullopt, silu) : ttnn::multiply(rows, tap(k), f32);
        } else {
            const ttnn::Tensor term = ttnn::multiply(rows, tap(k), f32);
            sum = last ? ttnn::add(sum, term, out_dtype, std::nullopt, std::nullopt, silu) : ttnn::add(sum, term, f32);
        }
    }
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) root->extra, std::move(sum));
    if(taps > 1) {
        metalium_ssm_conv_rows_write_back(ctx, op, ttnn::slice(window, ttsl::SmallVector<uint32_t>{0, 0, T, 0},
            ttsl::SmallVector<uint32_t>{1, B, T + taps - 1, C}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1}));
    }
}

// A multi-token GATED_DELTA_NET on the chunk kernel's token-major ("flat") inputs (the gdn_chunk_rows fusion): q, k, v are
// column ranges of SILU(conv) [1, B, T, C] read as [B, T, H S], key heads tiled to the value heads along the columns and
// L2-normalized by the kernel (epsilon 1e-6, q scaled by 1 / sqrt(S) in that norm). g and beta are the [B, T, H_v] rows; the
// state comes from the store gather's row fold by one reshape where it is held so. Calls, carry and result rows as the
// composed chunked schedule.
void ggml_metalium_gdn_chunk_rows(ggml_backend_metalium_context * ctx, const ggml_metalium_gdn_chunk_rows_operands & op)
{
    using tt::tt_metal::DataType;
    ggml_tensor * dst = op.gdn;
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    const uint32_t S = dst->src[2]->ne[0], H_v = dst->src[2]->ne[1], T = dst->src[2]->ne[2], B = dst->src[2]->ne[3];
    const uint32_t H_k = dst->src[0]->ne[1];
    const uint32_t C = (uint32_t) op.conv->ne[0];
    const uint32_t chunk = ggml_metalium_gdn_chunk_size();
    GGML_ASSERT(chunk == GGML_METALIUM_GDN_CHUNK_TOKENS && T % chunk == 0 && S == GGML_METALIUM_GDN_CHUNK_HEAD_WIDTH &&
                C == 2 * S * H_k + S * H_v && "metalium: the gdn_chunk_rows plan's geometry");
    metalium_note_prefill_rows("gdn_chunk_rows", T, B);
    auto as_f32 = [](const ttnn::Tensor & t) {
        return t.dtype() == DataType::FLOAT32 ? t : ttnn::typecast(t, DataType::FLOAT32);
    };
    ttnn::Tensor mix = ttnn::reshape(*realize_ggml_view(op.conv), ttnn::Shape({B, T, C}));
    if(mix.dtype() != DataType::BFLOAT16) {
        mix = ttnn::typecast(mix, DataType::BFLOAT16);
    }
    auto columns = [&](uint32_t begin, uint32_t end) {
        return ttnn::slice(mix, ttsl::SmallVector<uint32_t>{0, 0, begin}, ttsl::SmallVector<uint32_t>{B, T, end},
                           ttsl::SmallVector<uint32_t>{1, 1, 1});
    };
    auto value_heads = [&](const ttnn::Tensor & heads) {
        return H_v == H_k ? heads : ttnn::concat(std::vector<ttnn::Tensor>(H_v / H_k, heads), 2);
    };
    const ttnn::Tensor g = as_f32(ttnn::reshape(*realize_ggml_view(op.gate), ttnn::Shape({B, T, H_v})));
    const ttnn::Tensor beta = as_f32(ttnn::sigmoid(ttnn::reshape(*realize_ggml_view(op.beta_logits), ttnn::Shape({B, T, H_v}))));
    // [B, H_v, V, K] transposed into the kernel's [K, V]: from the gather's row fold [1, B, S S H_v / 32, 32] by one reshape where
    // it holds exactly the state's rows (one tile row per sequence, padded to 32), else as realized
    const ggml_tensor * state_node = dst->src[5];
    const ggml_tensor_extra_metalium * folded = state_node->op == GGML_OP_RESHAPE && ggml_is_contiguous(state_node->src[0])
        ? ggml_metalium_resolve_folded(state_node->src[0]) : nullptr;
    const bool fold_holds_state = folded != nullptr && folded->row_folded->logical_shape().volume() == (uint64_t) ggml_nelements(state_node) &&
        folded->row_folded->logical_shape()[1] == B;
    // gdn_prefill_io: q, k and v read from the conv output by the prep (no slices, no key-head repeat); the state relaid
    // between the store's rows and the scan's [K, V] by one program each way
    const bool io = S % tt::constants::TILE_WIDTH == 0 && mix.layout() == tt::tt_metal::Layout::TILE && !mix.is_sharded() &&
        mix.buffer()->is_dram() && metalium_gdn_prefill_io_on(mix.device());
    const ttnn::Tensor state_kv = [&] {
        if(io && fold_holds_state && folded->row_folded->dtype() == DataType::FLOAT32 &&
           folded->row_folded->layout() == tt::tt_metal::Layout::TILE && !folded->row_folded->is_sharded()) {
            metalium_note_prefill_rows("gdn_prefill_io", T, B);
            return ttnn::reshape(ttggml::gdn_state_fold_to_kv(*folded->row_folded, 0, B * H_v, S / 32, S / 32),
                                 ttnn::Shape({B, H_v, S, S}));
        }
        const ttnn::Tensor state = as_f32(fold_holds_state ? *folded->row_folded : *realize_ggml_view(state_node));
        return ttnn::transpose(ttnn::reshape(state, ttnn::Shape({B, H_v, S, S})), -2, -1);
    }();
    auto narrow_tokens = [](const ttnn::Tensor & t, uint32_t t0, uint32_t t1) {
        const auto shape = t.logical_shape();
        if(t0 == 0 && t1 == shape[1]) {
            return t;
        }
        return ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, t0, 0}, ttsl::SmallVector<uint32_t>{shape[0], t1, shape[2]},
                           ttsl::SmallVector<uint32_t>{1, 1, 1});
    };
    // the gated-norm root reads the output head-major ([H_v, T, S] TILE, the kernel's own order): no token-major rows
    const bool heads = op.heads_root != nullptr && B == 1;
    const uint32_t window = static_cast<uint32_t>(ggml_metalium_gdn_kernel_window(T));
    const int64_t calls = ggml_metalium_gdn_kernel_calls(T);
    const std::array<std::array<int64_t, 3>, 4> keys = metalium_gdn_constant_keys();
    ttnn::Tensor carried = state_kv;
    std::vector<ttnn::Tensor> windows;
    // the stock wrapper's compute config and the phased scan, the prep reading the conv output
    const ttnn::DeviceComputeKernelConfig io_config = ttnn::init_device_compute_kernel_config(
        mix.device()->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, /*default_approx_mode=*/false, /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);
    for(int64_t call = 0; io && call < calls; ++call) {
        const uint32_t t0 = static_cast<uint32_t>(call) * window, t1 = std::min(T, t0 + window), n = t1 - t0;
        GGML_ASSERT(n % chunk == 0);
        // gdn_wy_solve: each chunk's WY inverse by the SFPU forward-substitution solve (Blackhole, 32-token chunks)
        const char * solve_refusal = ggml_metalium_gdn_wy_solve_refusal(metalium_gdn_wy_solve_switch(),
                                                                        metalium_device_admission(mix.device()));
        if(solve_refusal == nullptr && !ttnn::prim::gdn_tinv_sfpu_supported(chunk, mix)) {
            solve_refusal = "the forward-substitution WY inverse runs on Blackhole with 32-token chunks only";
        }
        if(solve_refusal != nullptr && metalium_gdn_wy_solve_switch() != ggml_metalium_arch_switch::off) {
            metalium_log_once(fmt::format("gdn_wy_solve: {}", solve_refusal));
        }
        if(solve_refusal == nullptr) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::gdn_wy_solve);
            metalium_note_prefill_rows("gdn_wy_solve", T, B);
        }
        const ttnn::prim::GdnTinv tinv = solve_refusal == nullptr ? ttnn::prim::GdnTinv::SFPU_FP32 : ttnn::prim::GdnTinv::HORNER;
        // gdn_prefill_fused: the prep and the scan as one program a wave of heads, the intermediates over the NoC
        const char * fused_refusal = ggml_metalium_gdn_prefill_fused_refusal(metalium_gdn_prefill_fused_switch(),
                                                                             metalium_device_admission(mix.device()));
        const std::vector<uint32_t> waves = fused_refusal == nullptr
            ? ttggml::gdn_fused_mix_waves(mix.device(), B * H_v, n / chunk, S / tt::constants::TILE_WIDTH, &fused_refusal)
            : std::vector<uint32_t>{};
        std::vector<ttnn::Tensor> scan;
        if(!waves.empty()) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::gdn_prefill_fused);
            metalium_note_prefill_rows("gdn_prefill_fused", T, B);
            auto [o, final_state] = ttggml::gdn_fused_mix(mix, narrow_tokens(g, t0, t1), narrow_tokens(beta, t0, t1),
                metalium_gdn_constant(ctx, keys[0]), metalium_gdn_constant(ctx, keys[1]), metalium_gdn_constant(ctx, keys[2]),
                metalium_gdn_constant(ctx, keys[3]), ttnn::reshape(carried, ttnn::Shape({B * H_v, S, S})), waves, S, H_k, H_v,
                t0 / chunk, n / chunk, 1.0f / std::sqrt(static_cast<float>(S)), io_config, tinv);
            scan = {std::move(o), std::move(final_state)};
        } else {
            if(fused_refusal != nullptr && metalium_gdn_prefill_fused_switch() != ggml_metalium_arch_switch::off) {
                metalium_log_once(fmt::format("gdn_prefill_fused: {} heads x {} chunks: {}", B * H_v, n / chunk, fused_refusal));
            }
            const std::vector<ttnn::Tensor> prep = ttggml::gdn_prep_mix(mix, narrow_tokens(g, t0, t1), narrow_tokens(beta, t0, t1),
                metalium_gdn_constant(ctx, keys[0]), metalium_gdn_constant(ctx, keys[1]), metalium_gdn_constant(ctx, keys[2]),
                metalium_gdn_constant(ctx, keys[3]), S, H_k, H_v, t0 / chunk, n / chunk, 1.0f / std::sqrt(static_cast<float>(S)),
                io_config, tinv);
            scan = ttnn::prim::chunk_gdn_scan(prep[0], prep[1], prep[2], prep[3], prep[4], prep[5],
                prep[6], ttnn::reshape(carried, ttnn::Shape({B * H_v, S, S})), chunk, /*output_final_state=*/true,
                ttnn::DRAM_MEMORY_CONFIG, io_config, /*use_mcast=*/false, /*force_serial=*/false);
        }
        carried = ttnn::reshape(scan[1], ttnn::Shape({B, H_v, S, S}));
        // the stock wrapper's output forms: head-major [B H_v, n, S] TILE, or token-major [B, n, H_v, S] ROW_MAJOR
        if(heads) {
            windows.push_back(ttnn::reshape(scan[0], ttnn::Shape({B * H_v, n, S})));
        } else {
            ttnn::Tensor o = ttnn::reshape(ttnn::to_layout(scan[0], tt::tt_metal::Layout::ROW_MAJOR), ttnn::Shape({B, H_v, n, S}));
            windows.push_back(ttnn::permute(o, ttsl::SmallVector<int64_t>{0, 2, 1, 3}));
        }
    }
    ttnn::Tensor q, k, v;
    if(!io) {
        q = value_heads(columns(0, S * H_k));
        k = value_heads(columns(S * H_k, 2 * S * H_k));
        v = columns(2 * S * H_k, C);
    }
    for(int64_t call = 0; !io && call < calls; ++call) {
        const uint32_t t0 = static_cast<uint32_t>(call) * window, t1 = std::min(T, t0 + window);
        GGML_ASSERT((t1 - t0) % chunk == 0);
        const auto [o, final_state] = ttnn::transformer::chunk_gated_delta_rule(
            narrow_tokens(q, t0, t1), narrow_tokens(k, t0, t1), narrow_tokens(v, t0, t1), narrow_tokens(g, t0, t1),
            narrow_tokens(beta, t0, t1), /*scale=*/1.0f / std::sqrt(static_cast<float>(S)), carried, /*output_final_state=*/true,
            chunk, /*use_qk_l2norm=*/false, /*output_head_major=*/heads,
            ttnn::transformer::ChunkGdnPhasedProgramConfig{.use_mcast = false},
            ttnn::transformer::ChunkGdnWyInverse::HORNER, /*memory_config=*/std::nullopt,
            /*compute_kernel_config=*/std::nullopt,
            metalium_gdn_constant(ctx, keys[0]), metalium_gdn_constant(ctx, keys[1]),
            metalium_gdn_constant(ctx, keys[2]), metalium_gdn_constant(ctx, keys[3]), /*num_key_heads=*/H_v);
        carried = *final_state;
        windows.push_back(o);
    }
    const ttnn::Tensor o_all = windows.size() == 1 ? windows.front() : ttnn::concat(windows, 1);
    if(heads) {
        if(io) {
            metalium_gdn_store_held_state_kv(dst, ttnn::reshape(carried, ttnn::Shape({B * H_v, S, S})));
        } else {
            metalium_gdn_store_held_state(dst, ttnn::transpose(carried, -2, -1));
        }
        ggml_tensor_extra_metalium * dst_meta = (ggml_tensor_extra_metalium *) dst->extra;
        dst_meta->gdn_heads = std::make_shared<ttnn::Tensor>(as_f32(o_all));
        dst_meta->output_rows_unwritten = true;
        return;
    }
    const ttnn::Tensor output = as_f32(ttnn::tilize_with_zero_padding(ttnn::reshape(o_all, ttnn::Shape({1, 1, B * T * H_v, S}))));
    metalium_gdn_store_held(dst, output, {ttnn::transpose(carried, -2, -1)}, static_cast<uint32_t>(ggml_get_op_params_i32(dst, 0)));
}

// RMS_NORM [x weight] x gate(z), SILU or SIGMOID, of a chunked GDN core's output on [1, H_v, T, S] (the gated-norm root):
// the head-major output (or transposed rows), z [1, 1, T, H_v S] split into heads, the result joined back by tile-page copies;
// the joined rows go to the root MUL_MAT as its activation.
void ggml_metalium_gdn_heads_norm(ggml_backend_metalium_context * ctx, const ggml_metalium_gdn_heads_norm_operands & op)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    const uint32_t S = (uint32_t) op.view->ne[0], H = (uint32_t) op.view->ne[1], T = (uint32_t) op.view->ne[2];
    auto * gdn_meta = (ggml_tensor_extra_metalium *) op.gdn->extra;
    if(op.gate_forms) {
        metalium_note_prefill_rows("gdn_heads_sigmoid_gate", T, 1);
    }
    // gdn_gated_norm: the core's FLOAT32 heads normed, weighted, gated and joined into token rows by one program
    if(gdn_meta->gdn_heads != nullptr && op.weight != nullptr && gdn_meta->gdn_heads->dtype() == DataType::FLOAT32) {
        const char * refusal = ggml_metalium_gdn_gated_norm_refusal(metalium_gdn_gated_norm_switch(),
                                                                    metalium_device_admission(gdn_meta->gdn_heads->device()));
        if(refusal == nullptr) {
            const ttnn::Tensor x = ttnn::reshape(*gdn_meta->gdn_heads, ttnn::Shape({1, H, T, S}));
            ttnn::Tensor z = *realize_ggml_view(op.z);
            if(z.is_sharded()) {
                z = ttnn::to_memory_config(z, ttnn::DRAM_MEMORY_CONFIG);
            }
            if(z.layout() != Layout::TILE) {
                z = ttnn::to_layout(z, Layout::TILE);
            }
            z = ttnn::reshape(z, ttnn::Shape({1, 1, T, H * S}));
            const ttnn::Tensor gamma = ttnn::reshape(*realize_ggml_view(op.weight), ttnn::Shape({1, 1, 1, S}));
            const DataType out_dtype = ggml2tt_type(op.view->type, x.device()->arch());
            refusal = ttggml::gdn_gated_norm_operand_refusal(x, z, gamma);
            if(refusal == nullptr && (out_dtype == DataType::BFLOAT16 || out_dtype == DataType::FLOAT32)) {
                ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::gdn_gated_norm);
                metalium_note_prefill_rows("gdn_gated_norm", T, 1);
                float eps = 0.0f;
                memcpy(&eps, op.norm->op_params, sizeof(eps));
                g_realize_handed[op.joined] = std::make_shared<ttnn::Tensor>(
                    ttggml::gdn_gated_norm(x, z, gamma, eps, out_dtype, op.gate == GGML_UNARY_OP_SIGMOID));
                gdn_meta->gdn_heads.reset();
                struct handed_scope {
                    const ggml_tensor * node;
                    ~handed_scope() { g_realize_handed.erase(node); }
                } scope{op.joined};
                ggml_backend_metalium_mul_mat(ctx, op.root);
                return;
            }
        }
        if(refusal != nullptr && metalium_gdn_gated_norm_switch() != ggml_metalium_arch_switch::off) {
            metalium_log_once(fmt::format("gdn_gated_norm: {}", refusal));
        }
    }
    ttnn::Tensor x;
    if(gdn_meta->gdn_heads != nullptr) {
        metalium_note_prefill_rows("gdn_heads_norm", T, 1);
        x = ttnn::reshape(*gdn_meta->gdn_heads, ttnn::Shape({1, H, T, S}));
        gdn_meta->gdn_heads.reset();
        const DataType view_dtype = ggml2tt_type(op.view->type, x.device()->arch());
        if(x.dtype() != view_dtype) {
            x = ttnn::typecast(x, view_dtype);
        }
    } else {
        x = ttnn::transpose(*realize_ggml_view(op.view), 1, 2);
    }
    float eps = 0.0f;
    memcpy(&eps, op.norm->op_params, sizeof(eps));
    std::optional<const ttnn::Tensor> weight;
    std::shared_ptr<ttnn::Tensor> stored;
    if(op.weight != nullptr) {
        stored = realize_ggml_view(op.weight);
        weight.emplace(stored->dtype() == x.dtype() ? *stored : ttnn::typecast(*stored, x.dtype()));
    }
    const ttnn::Tensor normed = metalium_rms_norm(ctx->device, x, eps, weight, std::nullopt, false, stored.get());
    ttnn::Tensor z = *realize_ggml_view(op.z);
    if(z.is_sharded()) {
        z = ttnn::to_memory_config(z, ttnn::DRAM_MEMORY_CONFIG);
    }
    if(z.layout() != Layout::TILE) {
        z = ttnn::to_layout(z, Layout::TILE);
    }
    auto spec = [](ttnn::Shape shape, DataType dtype) {
        return tt::tt_metal::TensorSpec(shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(Layout::TILE),
                                                                          ttnn::DRAM_MEMORY_CONFIG));
    };
    ttnn::Tensor z_heads = ttnn::create_device_tensor(spec(ttnn::Shape({1, H, T, S}), z.dtype()), z.device());
    ttggml::copy_tile_blocks_transposed(z, z_heads, T / tile, H, S / tile);
    const std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> gate{ttnn::operations::unary::EltwiseUnaryWithParam(
        op.gate == GGML_UNARY_OP_SIGMOID ? ttnn::operations::unary::UnaryOpType::SIGMOID : ttnn::operations::unary::UnaryOpType::SILU)};
    const ttnn::Tensor gated = ttnn::multiply(normed, z_heads, std::nullopt, std::nullopt, std::nullopt, {}, {}, gate);
    ttnn::Tensor joined = ttnn::create_device_tensor(spec(ttnn::Shape({1, 1, T, H * S}), gated.dtype()), gated.device());
    ttggml::copy_tile_blocks_transposed(gated, joined, H, T / tile, S / tile);
    g_realize_handed[op.joined] = std::make_shared<ttnn::Tensor>(std::move(joined));
    struct handed_scope {
        const ggml_tensor * node;
        ~handed_scope() { g_realize_handed.erase(node); }
    } scope{op.joined};
    ggml_backend_metalium_mul_mat(ctx, op.root);
}

// The block-diagonal [width, width] BFLOAT16 matrix of a rotation's n x n blocks, held as a matmul weight is ([N, K], read
// transposed): each n-chunk of a row times rot transposed, which is ggml's MUL_MAT(rot, chunk). One per rotation and width.
static std::shared_ptr<ttnn::Tensor> metalium_rotation_blocks(MetaliumBackendRuntime * runtime, const ggml_tensor * rot, uint32_t width)
{
    const uint32_t n = (uint32_t) rot->ne[0];
    std::vector<float> a;
    auto known = runtime->rotation_hashes.find({rot, rot->buffer});
    if(known == runtime->rotation_hashes.end()) {
        a.resize((size_t) n * n);
        ggml_backend_metalium_buffer_get_tensor_impl(rot->buffer, rot, a.data(), 0, ggml_nbytes(rot));
        uint64_t hash = 0xcbf29ce484222325ull ^ n;
        for(float v : a) {
            uint32_t bits;
            memcpy(&bits, &v, sizeof(bits));
            hash = (hash ^ bits) * 0x100000001b3ull;
        }
        known = runtime->rotation_hashes.emplace(std::make_pair(rot, (const void *) rot->buffer), hash).first;
    }
    std::shared_ptr<ttnn::Tensor> & held = runtime->rotation_blocks[{known->second, width}];
    if(held == nullptr) {
        if(a.empty()) {
            a.resize((size_t) n * n);
            ggml_backend_metalium_buffer_get_tensor_impl(rot->buffer, rot, a.data(), 0, ggml_nbytes(rot));
        }
        std::vector<bfloat16> w((size_t) width * width, bfloat16(0.0f));
        for(uint32_t b = 0; b < width / n; b++) {
            for(uint32_t i = 0; i < n; i++) {
                for(uint32_t k = 0; k < n; k++) {
                    w[(size_t) (b * n + i) * width + b * n + k] = bfloat16(a[(size_t) i * n + k]);
                }
            }
        }
        const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, 1, width, width}), tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        held = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::move(w), spec, runtime->mesh));
    }
    return held;
}

ttnn::Tensor metalium_rotate_rows(ggml_backend_metalium_context * ctx, const ttnn::Tensor & rows, const ggml_tensor * rotation)
{
    const ggml_tensor * rot = rotation->src[0];
    const uint32_t width = rows.logical_shape()[-1];
    GGML_ASSERT(width % rot->ne[0] == 0 && "metalium: an attention rotation of rows");
    const std::shared_ptr<ttnn::Tensor> blocks = metalium_rotation_blocks(ctx->runtime, rot, width);
    const ttnn::DeviceComputeKernelConfig compute = make_matmul_compute_kernel_config(ctx->device, blocks->dtype(), rot, false,
        ggml_metalium_matmul_requested_prec(rotation));
    const std::optional<tt::tt_metal::DataType> dtype = rows.dtype();
    return ttnn::operations::matmul::matmul(rows, *blocks, false, true, std::nullopt, dtype,
        rows.padded_shape()[-2] == tt::constants::TILE_HEIGHT
            ? make_decode_matmul_program_config(rows, *blocks, dtype, std::nullopt, compute, std::nullopt)
            : make_prefill_matmul_program_config(rows, *blocks, dtype, compute, std::nullopt),
        std::nullopt, compute);
}

// The rotation of head-major heads [1, H, T, D] with T a tile multiple: each head's rows times the rotation of width D.
static ttnn::Tensor metalium_rotate_heads(ggml_backend_metalium_context * ctx, const ttnn::Tensor & heads, const ggml_tensor * rotation)
{
    const std::array<uint32_t, 4> shape = heads.logical_shape().to_array_4D();
    GGML_ASSERT(shape[0] == 1 && shape[2] % tt::constants::TILE_HEIGHT == 0 && "metalium: an attention rotation of head-major heads");
    return metalium_rotate_rows(ctx, heads.reshape(ttnn::Shape({1, 1, shape[1] * shape[2], shape[3]})), rotation)
        .reshape(heads.logical_shape());
}

// AttnHeadsJoinLowering's root (ggml_metalium_attn_heads_join_operands): the attention head-major, its join by one tile-page copy,
// then the root as itself over the joined rows.
void ggml_metalium_attn_heads_join(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_heads_join_operands & op)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    std::shared_ptr<ttnn::Tensor> heads;
    bool joined = false;
    // a rotation reads the heads head-major
    ggml_backend_metalium_flash_attn(ctx, op.attention, &heads, op.rotation == nullptr ? &joined : nullptr);
    if(heads != nullptr && joined) {
        const auto shape = heads->logical_shape().to_array_4D();
        GGML_ASSERT(shape[0] == 1 && shape[1] == 1 && static_cast<int64_t>(shape[3]) == op.attention->ne[0] * op.attention->ne[1] &&
                    "metalium: the attn_heads_join plan's joined SDPA result");
        metalium_note_prefill_rows("attn_heads_join", shape[2], static_cast<uint32_t>(op.attention->ne[1]));
    }
    std::shared_ptr<ttnn::Tensor> rows = joined ? heads : nullptr;
    if(heads == nullptr && op.rotation != nullptr) {
        // the token-major attention [1, T, H, Dv] rotated as heads
        heads = std::make_shared<ttnn::Tensor>(ttnn::transpose(*realize_ggml_view(op.attention), 1, 2));
    }
    if(heads != nullptr && op.rotation != nullptr) {
        heads = std::make_shared<ttnn::Tensor>(metalium_rotate_heads(ctx, *heads, op.rotation));
    }
    if(rows == nullptr && heads != nullptr) {
        const auto shape = heads->logical_shape().to_array_4D();
        const uint32_t H = shape[1], T = shape[2], Dv = shape[3];
        GGML_ASSERT(shape[0] == 1 && T % tile == 0 && Dv % tile == 0 && heads->layout() == Layout::TILE && !heads->is_sharded() &&
                    (heads->dtype() == DataType::BFLOAT16 || heads->dtype() == DataType::FLOAT32) &&
                    "metalium: the attn_heads_join plan's SDPA result");
        metalium_note_prefill_rows("attn_heads_join", T, H);
        rows = std::make_shared<ttnn::Tensor>(ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({1, 1, T, H * Dv}),
            tt::tt_metal::TensorLayout(heads->dtype(), tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)), heads->device()));
        ttggml::copy_tile_blocks_transposed(*heads, *rows, H, T / tile, Dv / tile);
    } else if(rows == nullptr) {
        rows = realize_ggml_view(op.joined);
    }
    if(op.root->op == GGML_OP_MUL_MAT) {
        // the root's operand: the join, or the rotation's reshape back of it (the same shape)
        const ggml_tensor * operand = op.root->src[1];
        g_realize_handed[operand] = rows;
        struct handed_scope {
            const ggml_tensor * node;
            ~handed_scope() { g_realize_handed.erase(node); }
        } scope{operand};
        ggml_backend_metalium_mul_mat(ctx, op.root);
        return;
    }
    std::shared_ptr<ttnn::Tensor> other = realize_ggml_view(op.other);
    std::shared_ptr<ttnn::Tensor> a = op.joined_first ? rows : other;
    std::shared_ptr<ttnn::Tensor> b = op.joined_first ? other : rows;
    metalium_widen_mixed_float_pair(a, b);
    const std::vector<ttnn::operations::unary::EltwiseUnaryWithParam> none;
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(op.root->extra);
    const auto out_config = metalium_l1_handoff_of(ctx, op.root) == ggml_metalium_handoff_reader::matmul
        ? metalium_matmul_handoff_layout(ctx->device, static_cast<uint32_t>(op.root->ne[0]) / tt::constants::TILE_WIDTH, *a, *b)
        : meta->memory_config;
    ttnn::Tensor out = ttnn::multiply(*a, *b,
        a->dtype() == DataType::FLOAT32 ? std::optional<const DataType>(DataType::FLOAT32) : std::optional<const DataType>{},
        out_config, std::nullopt, {}, op.joined_first ? none : op.other_activations, op.joined_first ? op.other_activations : none);
    ggml_metalium_store_handoff(ctx, op.root, std::move(out));
}

// MlaHeadsVLowering's root (ggml_metalium_mla_heads_v_operands): the MLA attention head-major, v_b's head-batched matmul over
// it as it is, the result joined to rows by one tile-page copy, then the root over the rows.
void ggml_metalium_mla_heads_v(ggml_backend_metalium_context * ctx, const ggml_metalium_mla_heads_v_operands & op)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    std::shared_ptr<ttnn::Tensor> heads;
    // one-token: the attention runs as its own node would (token-major), and v_b's result is joined by a view
    const bool one_row = op.attention->ne[2] < tile;
    {
        // the q side: q_absorbed's head-major result and q_pe's heads, concatenated on the last dim, as the attention's q
        std::optional<ttnn::Tensor> q;
        if(op.q != nullptr) {
            const std::shared_ptr<ttnn::Tensor> qa = realize_ggml_view(op.q_absorbed);   // [1, H, T, Dn]
            ttnn::Tensor pe = ttnn::transpose(*realize_ggml_view(op.q_pe), 1, 2);           // [1, T, H, Dr] -> [1, H, T, Dr]
            if(pe.dtype() != qa->dtype()) {
                pe = ttnn::typecast(pe, qa->dtype());
            }
            q = ttnn::concat(std::vector<ttnn::Tensor>{*qa, pe}, 3);
        }
        if(q.has_value()) {
            g_realize_handed[op.q] = std::make_shared<ttnn::Tensor>(std::move(*q));
        }
        struct handed_scope {
            const ggml_tensor * node;
            ~handed_scope() { if(node != nullptr) g_realize_handed.erase(node); }
        } scope{op.q};
        ggml_backend_metalium_flash_attn(ctx, op.attention, one_row ? nullptr : &heads, nullptr);
    }
    if(heads == nullptr) {
        // the token-major attention [1, T, H, Dv] the call stored
        heads = std::make_shared<ttnn::Tensor>(ttnn::transpose(*realize_ggml_view(op.attention), 1, 2));
    }
    {
        g_realize_handed[op.attention_perm] = heads;
        struct handed_scope {
            const ggml_tensor * node;
            ~handed_scope() { g_realize_handed.erase(node); }
        } scope{op.attention_perm};
        ggml_backend_metalium_mul_mat(ctx, op.v);
    }
    const std::shared_ptr<ttnn::Tensor> v = realize_ggml_view(op.v);
    const auto shape = v->logical_shape().to_array_4D();
    const uint32_t H = shape[1], T = shape[2], Dh = shape[3];
    GGML_ASSERT(shape[0] == 1 && H == op.v->ne[2] && T == op.v->ne[1] && Dh == op.v->ne[0] && "metalium: the mla_heads_v plan's v_b result");
    std::shared_ptr<ttnn::Tensor> rows;
    if(T % tile == 0 && Dh % tile == 0 && v->layout() == Layout::TILE && !v->is_sharded() &&
       (v->dtype() == DataType::BFLOAT16 || v->dtype() == DataType::FLOAT32)) {
        rows = std::make_shared<ttnn::Tensor>(ttnn::create_device_tensor(tt::tt_metal::TensorSpec(ttnn::Shape({1, 1, T, H * Dh}),
            tt::tt_metal::TensorLayout(v->dtype(), tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)), v->device()));
        ttggml::copy_tile_blocks_transposed(*v, *rows, H, T / tile, Dh / tile);
    } else if(std::optional<ttnn::Tensor> view = one_row ? metalium_one_row_tile_view(*v, ttnn::Shape({1, 1, T, H * Dh}))
                                                         : std::nullopt) {
        rows = std::make_shared<ttnn::Tensor>(std::move(*view));
    } else if(one_row) {
        rows = std::make_shared<ttnn::Tensor>(reshape_tt_tensor_into_ggml(ttnn::transpose(*v, 1, 2), op.root->src[1]));
    } else {
        rows = std::make_shared<ttnn::Tensor>(ttnn::reshape(ttnn::transpose(*v, 1, 2), ttnn::Shape({1, 1, T, H * Dh})));
    }
    // v is inert and read by the join alone: its head-major result goes with the local v, after the root (a view's pages)
    static_cast<ggml_tensor_extra_metalium *>(op.v->extra)->tensor.reset();
    const ggml_tensor * operand = op.root->src[1];
    g_realize_handed[operand] = rows;
    struct handed_scope {
        const ggml_tensor * node;
        ~handed_scope() { g_realize_handed.erase(node); }
    } scope{operand};
    ggml_backend_metalium_mul_mat(ctx, op.root);
}

// The heads [D, H, T] as [1, H, T, D] head-major without ggml's token-major frame: the per-head view gather of a fused
// projection or the tile-page copy of a reshape's head split (head_split_tiles); nullopt otherwise.
std::optional<ttnn::Tensor> metalium_heads_split_head_major(const ggml_tensor * heads)
{
    if(heads->op == GGML_OP_VIEW && heads->view_src != nullptr && !metalium_plan_slice_view(heads->view_src, heads).has_value()) {
        if(const std::optional<MetaliumPackedViewPlan> plan = metalium_plan_packed_view(heads->view_src, heads)) {
            const std::shared_ptr<ttnn::Tensor> parent = realize_ggml_view(heads->view_src);
            if(parent->logical_shape() != ttnn::Shape(plan->shape)) {
                if(std::optional<ttnn::Tensor> gathered = metalium_head_split_view(*parent, *plan, true)) {
                    return *gathered;
                }
            }
        }
    }
    if(heads->op == GGML_OP_RESHAPE) {
        const ggml_tensor * rows = heads->src[0];
        while(rows->op == GGML_OP_RESHAPE) {
            rows = rows->src[0];
        }
        const std::shared_ptr<ttnn::Tensor> flat = realize_ggml_view(rows);
        if(flat->logical_shape().rank() == 4 && flat->logical_shape()[0] == 1 && flat->logical_shape()[1] == 1) {
            if(std::optional<ttnn::Tensor> split = metalium_head_split_reshape(*flat, heads, true)) {
                return *split;
            }
        }
    }
    return std::nullopt;
}

// metalium_heads_split_head_major, or the token-major heads transposed.
static ttnn::Tensor metalium_heads_head_major(const ggml_tensor * heads)
{
    if(std::optional<ttnn::Tensor> split = metalium_heads_split_head_major(heads)) {
        return *split;
    }
    return ttnn::transpose(*realize_ggml_view(heads), 1, 2);
}

std::optional<ttnn::Tensor> ggml_metalium_kv_heads_head_major(const ggml_tensor * heads)
{
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(heads->extra);
    if(meta != nullptr && meta->heads_major != nullptr && meta->tensor == nullptr) {
        GGML_ASSERT(metalium_heads_gain(meta) == 0.0f);
        return *meta->heads_major;
    }
    if(meta != nullptr && meta->tensor != nullptr) {
        return std::nullopt;
    }
    return metalium_heads_split_head_major(heads);
}

// GGML_METALIUM_ROPE_HEADS_NORM, tri-state: unset takes the device's verdict of the rope_heads_norm path, 1 runs it, 0 keeps
// the head-split copy, the norm and the RoPE. On, a q / k norm + RoPE over the heads of a reshaped flat projection runs as
// one program (ttggml::rope_heads_norm) that reads the flat rows in place.
static bool metalium_rope_heads_norm_on(const ggml_metalium_admission & admission)
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_ROPE_HEADS_NORM");
    const char * reason = nullptr;
    return ggml_metalium_rope_heads_norm_admits(setting, admission, &reason);
}

// Path counter for tests: the programs rope_heads_norm ran.
static std::atomic<size_t> g_rope_heads_norm_runs{0};
extern "C" size_t ggml_backend_metalium_rope_heads_norm_runs(void);
extern "C" size_t ggml_backend_metalium_rope_heads_norm_runs(void) {
    return g_rope_heads_norm_runs.load();
}

// The flat rows [1, 1, T, H x D] a reshape to the heads [D, H, T] reads (DRAM interleaved TILE, BFLOAT16 or FLOAT32, T and D
// tile multiples), or nullopt.
static std::optional<ttnn::Tensor> metalium_heads_flat_rows(const ggml_tensor * heads)
{
    if(heads->op != GGML_OP_RESHAPE || ggml_n_dims(heads) != 3 || heads->ne[1] < 2) {
        return std::nullopt;
    }
    const ggml_tensor * rows = heads->src[0];
    while(rows->op == GGML_OP_RESHAPE) {
        rows = rows->src[0];
    }
    const std::shared_ptr<ttnn::Tensor> flat = realize_ggml_view(rows);
    using namespace tt::tt_metal;
    if(flat->storage_type() != ttnn::StorageType::DEVICE || flat->layout() != Layout::TILE || flat->is_sharded() ||
       flat->memory_config().buffer_type() != BufferType::DRAM || flat->logical_shape().rank() != 4 ||
       (flat->dtype() != DataType::BFLOAT16 && flat->dtype() != DataType::FLOAT32)) {
        return std::nullopt;
    }
    const auto in = flat->logical_shape().to_array_4D();
    if(in[0] != 1 || in[1] != 1 || in[2] != (uint32_t) heads->ne[2] || (uint64_t) heads->ne[0] * heads->ne[1] != in[3] ||
       in[2] % tt::constants::TILE_HEIGHT != 0 || heads->ne[0] % tt::constants::TILE_WIDTH != 0) {
        return std::nullopt;
    }
    return *flat;
}

void metalium_store_heads_major(ggml_tensor_extra_metalium * meta, ttnn::Tensor heads, float gain)
{
    if(meta->trace_anchor) {
        GGML_ASSERT(gain == 0.0f);
        // an anchor keeps the address a captured trace reads, in ggml's order
        ggml_metalium_store_tensor(meta, ttnn::transpose(heads, 1, 2));
        return;
    }
    meta->row_folded.reset();
    meta->slot_rows.reset();
    meta->group_rows.reset();
    meta->readers_hold_rows = false;
    meta->expert_slab = false;
    meta->l1_handoff.reset();
    meta->l1_handoff_copies.clear();
    meta->gdn_heads.reset();
    meta->output_rows_unwritten = false;
    meta->tensor.reset();
    meta->heads_major = std::make_shared<ttnn::Tensor>(std::move(heads));
    meta->heads_gain = gain;
}

void ggml_metalium_attn_heads_rope(ggml_backend_metalium_context * ctx, const ggml_metalium_attn_heads_rope_operands & op)
{
    const ggml_tensor * rope = op.rope;
    GGML_METALIUM_OP_SANITY_CHECK(rope);
    const ggml_metalium_rope_params params = metalium_rope_node_params(rope);
    const ggml_metalium_rope_lowering lowering = ggml_metalium_rope_lowering_of(params);
    std::optional<ttnn::Tensor> flat;
    if(op.norm != nullptr && op.weight != nullptr && metalium_rope_heads_norm_on(ctx->dev_ctx->admission) && lowering.first_active_tile == 0 &&
       lowering.active_tiles * 32 == lowering.head_cols && lowering.head_cols == (uint32_t) rope->ne[0] &&
       lowering.active_tiles <= 8 && ttggml::rope_heads_norm_partners(lowering).has_value()) {
        flat = metalium_heads_flat_rows(op.heads);
    }
    ttnn::Tensor x = flat.has_value() ? *flat : metalium_heads_head_major(op.heads);
    const uint32_t H = (uint32_t) rope->ne[1], T = (uint32_t) rope->ne[2];
    if(!flat.has_value()) {
        const auto shape = x.logical_shape().to_array_4D();
        GGML_ASSERT(shape[0] == 1 && H == shape[1] && T == shape[2] && shape[3] == rope->ne[0] && "metalium: attn_heads_rope heads");
    }
    if(op.norm != nullptr && !flat.has_value()) {
        float eps = 0.0f;
        memcpy(&eps, op.norm->op_params, sizeof(eps));
        std::optional<const ttnn::Tensor> weight;
        std::shared_ptr<ttnn::Tensor> stored;
        if(op.weight != nullptr) {
            stored = realize_ggml_view(op.weight);
            weight.emplace(stored->dtype() == x.dtype() ? *stored : ttnn::typecast(*stored, x.dtype()));
        }
        x = metalium_rms_norm(ctx->device, x, eps, weight, std::nullopt, false, stored.get());
    }
    const MetaliumRopeTables & tables = metalium_rope_tables(ctx, rope, params, lowering);
    const auto key = std::make_pair(static_cast<const ggml_tensor *>(rope->src[1]), metalium_rope_table_key(rope));
    // the window's cos / sin tables of the positions, once a graph pass for every q RoPE with the same coefficients
    std::map<std::pair<const ggml_tensor *, ggml_metalium_rope_table_key>, ttnn::Tensor> & heads_tables = ctx->runtime->rope_heads_tables;
    auto it = heads_tables.find(key);
    if(it == heads_tables.end()) {
        it = heads_tables.emplace(key, ttggml::rope_tables(*realize_ggml_view(rope->src[1]), tables.coefficients, lowering, T)).first;
        // With GGML_METALIUM_TRACE_OWN_HELD=1 the state holds the table: the capture bakes its address and the map drops it at the next pass.
        if(g_metalium_trace_capturing && ctx->runtime->trace_state != nullptr && metalium_trace_own_held_on(ctx->device)) {
            metalium_device_admission(ctx->device).mark_taken(ggml_metalium_arch_path::trace_own_held);
            ctx->runtime->trace_state->held.push_back(std::make_shared<ttnn::Tensor>(it->second));
        }
    }
    const char * stream_refusal = nullptr;
    const bool stream = ggml_metalium_rope_stream_admits(metalium_rope_stream_switch(), ctx->dev_ctx->admission,
                                                         &stream_refusal);
    metalium_note_prefill_rows(op.kv ? "attn_heads_kv" : "attn_heads_rope", T, H);
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(rope->extra);
    ttnn::Tensor rotated = [&]() {
        if(flat.has_value()) {
            float eps = 0.0f;
            memcpy(&eps, op.norm->op_params, sizeof(eps));
            g_rope_heads_norm_runs.fetch_add(1);
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::rope_heads_norm);
            metalium_log_once(fmt::format("rope_heads_norm: q/k norm + RoPE from the flat rows, {} heads of {}, {} tokens", H,
                lowering.head_cols, T));
            return ttggml::rope_heads_norm(x, H, it->second, tables.plan, lowering, metalium_rope_norm_weight(op.weight), eps);
        }
        return ttggml::rope_heads(x, it->second, tables.plan, lowering, std::nullopt, stream);
    }();
    if(op.rotation != nullptr) {
        // the q permute reads the attention rotation's result, which the rotation node holds head-major
        auto * held = static_cast<ggml_tensor_extra_metalium *>(op.rotation->extra);
        GGML_ASSERT(held != nullptr);
        held->tensor.reset();
        held->streams_rows.reset();
        held->l1_handoff.reset();
        held->l1_handoff_copies.clear();
        held->heads_major = std::make_shared<ttnn::Tensor>(metalium_rotate_heads(ctx, rotated, op.rotation));
        held->heads_gain = 0.0f;
    }
    metalium_store_heads_major(meta, std::move(rotated));
}

// GGML_METALIUM_SSM_SCAN_FUSED_FIDELITY: fidelity of the fused program's y reduce (LoFi, HiFi2, HiFi3 or HiFi4; default
// HiFi4). Read once; any other value aborts.
static tt::tt_metal::MathFidelity metalium_ssm_scan_fused_fidelity()
{
    static const tt::tt_metal::MathFidelity fidelity = metalium_fidelity_from_env("GGML_METALIUM_SSM_SCAN_FUSED_FIDELITY");
    return fidelity;
}

// The fused programs this process has issued, by state form (store, plain); a replayed trace issues none.
static std::atomic<size_t> g_ssm_scan_fused_runs[2];

// Test hook outside ggml-metalium.h: the fused SSM_SCAN programs issued so far over a store in place and over a plain state.
extern "C" void ggml_backend_metalium_ssm_scan_fused_runs(size_t * in_store, size_t * plain);
extern "C" void ggml_backend_metalium_ssm_scan_fused_runs(size_t * in_store, size_t * plain) {
    *in_store = g_ssm_scan_fused_runs[0].load();
    *plain = g_ssm_scan_fused_runs[1].load();
}

// An operand where a fused program reads it: the device tensor of its storage (the operand's own, or the one a view of it
// addresses whose rows are contiguous) and, in elements of that tensor's flat order, the first element and the token and
// sequence strides (dims token_dim and token_dim + 1; none for A and the ids, token_dim < 0). A storage held in another form
// gives the operand realized on its own (TILE, BFLOAT16 or FLOAT32, DRAM interleaved). A view read in place takes its strides
// from nb; an operand on its own is packed in its ne.
struct metalium_fused_source {
    std::shared_ptr<ttnn::Tensor> tensor;
    uint32_t first = 0, token_stride = 0, seq_stride = 0;
};

static metalium_fused_source metalium_fused_operand(const ggml_tensor * operand, int token_dim)
{
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    const bool index = operand->type == GGML_TYPE_I32;
    auto readable = [index](const ttnn::Tensor & t) {
        return t.storage_type() == ttnn::StorageType::DEVICE && !t.is_sharded() &&
            (index ? t.dtype() == DataType::UINT32 || t.dtype() == DataType::INT32
                   : t.layout() == Layout::TILE && (t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32));
    };
    const size_t element = ggml_type_size(operand->type);
    bool rows_contiguous = token_dim >= 0 || ggml_is_contiguous(operand);
    for(int d = 0; d < token_dim; ++d) {
        rows_contiguous &= operand->nb[d] == (d == 0 ? element : operand->nb[d - 1] * operand->ne[d - 1]);
    }
    // a tensor-parallel shadow's view of a split weight reads the weight's store, which holds the chip's shard: the view
    // is the storage (its ne are the shard's), not the whole leaf behind it
    const auto * leaf_meta = operand->view_src != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(operand->view_src->extra) : nullptr;
    const bool split_weight = leaf_meta != nullptr && operand->view_src->op == GGML_OP_NONE && leaf_meta->is_tp_split();
    const ggml_tensor * storage = operand->view_src != nullptr && rows_contiguous && !split_weight ? operand->view_src : operand;
    metalium_fused_source source{realize_ggml_view(storage)};
    if(!readable(*source.tensor) || !ggml_tt_tensors_shape_equal(storage, *source.tensor)) {
        storage = operand;
        ttnn::Tensor own = *realize_ggml_view(operand);
        if(!index && own.layout() != Layout::TILE) {
            own = ttnn::to_layout(own, Layout::TILE);
        }
        if(!index && own.dtype() != DataType::BFLOAT16 && own.dtype() != DataType::FLOAT32) {
            own = ttnn::typecast(own, DataType::FLOAT32);
        }
        if(own.is_sharded()) {
            own = ttnn::to_memory_config(own, ttnn::DRAM_MEMORY_CONFIG);
        }
        source.tensor = std::make_shared<ttnn::Tensor>(std::move(own));
    }
    if(storage != operand) {
        source.first = (uint32_t) metalium_view_offset_elements(storage, operand->view_offs);
        if(token_dim >= 0) {
            source.token_stride = (uint32_t) (operand->nb[token_dim] / element);
            source.seq_stride = (uint32_t) (operand->nb[token_dim + 1] / element);
        }
    } else if(token_dim >= 0) {
        uint64_t rows = 1;
        for(int d = 0; d < token_dim; ++d) {
            rows *= (uint64_t) operand->ne[d];
        }
        source.token_stride = (uint32_t) rows;
        source.seq_stride = (uint32_t) (rows * operand->ne[token_dim]);
    }
    return source;
}

ttnn::Tensor ggml_metalium_ssm_scan_fused(ggml_backend_metalium_context * ctx, const ggml_tensor * node,
                                          const ttnn::Tensor & state, ggml_metalium_ssm_scan_state_form form,
                                          uint32_t store_row, const ggml_tensor * gate_z, const ggml_tensor * gate_d)
{
    namespace fused = ttggml::ssm_scan_fused_device;
    constexpr std::array<int, fused::operand_count> token_dims = {2, 1, -1, 2, 2, -1};   // x, dt, A, B, C, ids
    std::array<metalium_fused_source, fused::operand_count> operands;
    fused::operation_attributes_t attributes{};
    for(uint32_t i = 0; i < fused::operand_count; ++i) {
        operands[i] = metalium_fused_operand(node->src[1 + i], token_dims[i]);
        attributes.first[i] = operands[i].first;
        attributes.token_stride[i] = operands[i].token_stride;
        attributes.seq_stride[i] = operands[i].seq_stride;
    }
    attributes.d_state = (uint32_t) node->src[0]->ne[0];
    attributes.head_dim = (uint32_t) node->src[1]->ne[0];
    attributes.n_head = (uint32_t) node->src[1]->ne[1];
    attributes.n_group = (uint32_t) node->src[4]->ne[1];
    attributes.tokens = (uint32_t) node->src[1]->ne[2];
    attributes.seqs = (uint32_t) node->src[1]->ne[3];
    attributes.snapshots = (uint32_t) ggml_get_op_params_i32(node, 0);
    attributes.form = form;
    attributes.store_row = store_row;
    attributes.fidelity = metalium_ssm_scan_fused_fidelity();
    attributes.output_mem_config = ttnn::DRAM_MEMORY_CONFIG;
    if(metalium_trace_exec_state * trace = ctx->runtime->trace_state) {
        trace->ssm_scan_fused_nodes.insert(node);
    }
    g_ssm_scan_fused_runs[form == ggml_metalium_ssm_scan_state_form::store ? 0 : 1]++;
    metalium_fused_source z{operands[0].tensor}, d{operands[0].tensor};
    if(gate_z != nullptr && gate_d != nullptr) {
        z = metalium_fused_operand(gate_z, -1);
        d = metalium_fused_operand(gate_d, -1);
        attributes.gate = true;
        attributes.z_first = z.first;
        attributes.d_first = d.first;
    }
    return ttggml::ssm_scan_fused(attributes, fused::tensor_args_t{*operands[0].tensor, *operands[1].tensor, *operands[2].tensor,
        *operands[3].tensor, *operands[4].tensor, *operands[5].tensor, state, *z.tensor, *d.tensor});
}

// The conv step programs this process has issued; a replayed trace issues none.
static std::atomic<size_t> g_ssm_conv_step_runs;

// Test hook outside ggml-metalium.h: the conv step programs issued so far.
extern "C" size_t ggml_backend_metalium_ssm_conv_step_runs(void);
extern "C" size_t ggml_backend_metalium_ssm_conv_step_runs(void) {
    return g_ssm_conv_step_runs.load();
}

// The one-token conv window as one program (the ssm_conv_step fusion): x, the kernel and the bias read where they live,
// the history and its rolled write-back in the store's row fold in place; the output leaves in the root's dtype.
void ggml_metalium_ssm_conv_step(const ggml_metalium_ssm_conv_step_operands & op)
{
    namespace step = ttggml::ssm_conv_step_device;
    ggml_tensor_extra_metalium * store = ggml_metalium_resolve_folded(op.store);
    GGML_ASSERT(store != nullptr && store->is_row_folded() && "metalium: the conv step's store is not held as its row fold");
    const metalium_fused_source x = metalium_fused_operand(op.x, -1);
    metalium_fused_source kernel = metalium_fused_operand(op.kernel, -1);
    const metalium_fused_source bias = op.bias != nullptr ? metalium_fused_operand(op.bias, -1) : kernel;
    const metalium_fused_source dyn = op.dyn != nullptr ? metalium_fused_operand(op.dyn, -1) : kernel;
    const tt::tt_metal::DataType dtype = ggml2tt_type_for_tensor(op.root, store->row_folded->device()->arch());
    step::operation_attributes_t attributes{};
    attributes.taps = op.taps;
    attributes.channels = op.channels;
    attributes.bias = op.bias != nullptr;
    attributes.silu = op.silu;
    attributes.first = {x.first, kernel.first, op.bias != nullptr ? bias.first : 0u, op.dyn != nullptr ? dyn.first : 0u};
    attributes.segment = op.segment;
    attributes.store_row = op.store_row;
    attributes.dyn_heads = op.dyn != nullptr ? op.dyn_heads : 0;
    attributes.residual = op.residual;
    attributes.scale = op.scale;
    // the node's BFLOAT16 mapping written by the program (no typecast after)
    attributes.out_bf16 = dtype == tt::tt_metal::DataType::BFLOAT16;
    g_ssm_conv_step_runs++;
    const ttnn::Tensor out = ttggml::ssm_conv_step(attributes,
        step::tensor_args_t{*x.tensor, *kernel.tensor, *bias.tensor, *store->row_folded, *dyn.tensor});
    ggml_metalium_store_tensor((ggml_tensor_extra_metalium *) op.root->extra,
                               reshape_tt_tensor_into_ggml(dtype == out.dtype() ? out : ttnn::typecast(out, dtype), op.root));
}

// The fused GDN step programs this process has issued; a replayed trace issues none.
static std::atomic<size_t> g_gdn_step_fused_runs;

// Test hook outside ggml-metalium.h: the fused GDN step programs issued so far.
extern "C" size_t ggml_backend_metalium_gdn_step_fused_runs(void);
extern "C" size_t ggml_backend_metalium_gdn_step_fused_runs(void) {
    return g_gdn_step_fused_runs.load();
}

ttnn::Tensor ggml_metalium_gdn_step_fused(const ggml_tensor * node, const ggml_metalium_gdn_qk_norm & q,
                                          const ggml_metalium_gdn_qk_norm & k, const ttnn::Tensor & store, uint32_t store_row)
{
    namespace fused = ttggml::gdn_step_fused_device;
    const std::array<const ggml_tensor *, fused::operand_count> sources = {
        q.input, k.input, node->src[2], node->src[3], node->src[4]};
    std::array<metalium_fused_source, fused::operand_count> operands;
    fused::operation_attributes_t attributes{};
    for(uint32_t i = 0; i < fused::operand_count; ++i) {
        operands[i] = metalium_fused_operand(sources[i], 2);
        attributes.first[i] = operands[i].first;
    }
    attributes.head_width = (uint32_t) node->src[2]->ne[0];
    attributes.value_heads = (uint32_t) node->src[2]->ne[1];
    attributes.key_heads = (uint32_t) node->src[0]->ne[1];
    attributes.q_eps = q.clamp_eps;
    attributes.k_eps = k.clamp_eps;
    attributes.q_root_eps = q.root_eps;
    attributes.k_root_eps = k.root_eps;
    attributes.store_row = store_row;
    attributes.output_mem_config = ttnn::DRAM_MEMORY_CONFIG;
    attributes.kda = node->src[3]->ne[0] != 1;   // the plan took it only where GGML_METALIUM_GDN_KDA_STEP admits it
    if (attributes.kda) {
        metalium_device_admission(operands[0].tensor->device()).mark_taken(ggml_metalium_arch_path::gdn_kda_step);
    }
    g_gdn_step_fused_runs++;
    return ttggml::gdn_step_fused(attributes, fused::tensor_args_t{*operands[0].tensor, *operands[1].tensor, *operands[2].tensor,
        *operands[3].tensor, *operands[4].tensor, store});
}

// The fused GDN layer programs this process has issued; a replayed trace issues none.
static std::atomic<size_t> g_gdn_layer_fused_runs;

// Test hook outside ggml-metalium.h: the fused GDN layer programs issued so far.
extern "C" size_t ggml_backend_metalium_gdn_layer_fused_runs(void);
extern "C" size_t ggml_backend_metalium_gdn_layer_fused_runs(void) {
    return g_gdn_layer_fused_runs.load();
}

// Test hook outside ggml-metalium.h: the kernel config buffer the fused GDN layer program takes at a geometry and output
// gate, and the buffer one core of the device has.
extern "C" void ggml_backend_metalium_gdn_layer_fused_config(ggml_backend_dev_t dev, uint32_t head_width, uint32_t value_heads,
                                                             uint32_t key_heads, enum ggml_unary_op gate, size_t * program_bytes,
                                                             size_t * kernel_config_bytes);
extern "C" void ggml_backend_metalium_gdn_layer_fused_config(ggml_backend_dev_t dev, uint32_t head_width, uint32_t value_heads,
                                                             uint32_t key_heads, enum ggml_unary_op gate, size_t * program_bytes,
                                                             size_t * kernel_config_bytes) {
    ttnn::IDevice & device = *((ggml_backend_metalium_device_context *) dev->context)->device;
    *program_bytes = metalium_gdn_layer_fused_program_bytes(device, head_width, value_heads, key_heads, gate);
    *kernel_config_bytes = metalium_kernel_config_bytes(device);
}

// The fused GDN layer's q / k conv taps copy of a FLOAT32 conv kernel leaf [taps, C] (ttggml gdn_layer_fused_device's
// tensor_args_t::conv_taps): per key head its 2 S / 32 q / k blocks, a 512 B page each, tap t of channel 16 h + c at word
// 64 h + 16 t + c. Made once from the leaf's bytes on an eager pass and kept on the leaf; nullptr while capturing before
// it exists, or for a leaf of another type or shape.
static std::shared_ptr<ttnn::Tensor> metalium_gdn_conv_taps(const ggml_tensor * kernel, ttnn::MeshDevice * mesh, uint32_t key_heads,
                                                            uint32_t head_width)
{
    auto * meta = (ggml_tensor_extra_metalium *) kernel->extra;
    constexpr int64_t taps = GGML_METALIUM_GDN_FUSED_LAYER_TAPS;
    const uint32_t k_blocks = head_width / 32;
    if (meta == nullptr || kernel->buffer == nullptr || kernel->view_src != nullptr || kernel->type != GGML_TYPE_F32 ||
        kernel->ne[0] != taps || !ggml_is_contiguous(kernel) || kernel->ne[1] < (int64_t) 2 * key_heads * head_width) {
        return nullptr;
    }
    if (meta->gdn_conv_taps != nullptr || ggml_metalium_trace_capturing()) {
        return meta->gdn_conv_taps;
    }
    std::vector<float> w((size_t) ggml_nelements(kernel));
    ggml_backend_metalium_buffer_get_tensor_impl(kernel->buffer, kernel, w.data(), 0, ggml_nbytes(kernel));
    const uint32_t pages = key_heads * 2 * k_blocks;
    std::vector<float> copy((size_t) pages * 128);
    for (uint32_t kh = 0; kh < key_heads; ++kh) {
        for (uint32_t i = 0; i < 2 * k_blocks; ++i) {
            const size_t channel = (i < k_blocks ? 0 : (size_t) key_heads * head_width) + (size_t) kh * head_width + (i % k_blocks) * 32;
            float * page = copy.data() + (size_t) (kh * 2 * k_blocks + i) * 128;
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t t = 0; t < taps; ++t) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        page[64 * h + 16 * t + c] = w[(channel + 16 * h + c) * taps + t];
                    }
                }
            }
        }
    }
    const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, 1, pages, 128}), tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32,
        tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    meta->gdn_conv_taps = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(std::move(copy), spec, mesh));
    return meta->gdn_conv_taps;
}

// gdn_ab_merge: the alpha weight leaf's store merged with b's, [1, 1, 2 P, K] in the narrower-rank type of the two
// (both one type here), alpha in rows 0 .. P, b from row P (P their tile-padded rows). Made on an eager pass from the two
// uploads and kept on the alpha leaf; nullptr while capturing before it exists or where an upload is not plain.
static std::shared_ptr<ttnn::Tensor> metalium_gdn_ab_store(const ggml_tensor * alpha_weight, const ggml_tensor * b_weight)
{
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(alpha_weight->extra);
    if(meta == nullptr) {
        return nullptr;
    }
    if(meta->gdn_ab_merged != nullptr || ggml_metalium_trace_capturing()) {
        return meta->gdn_ab_merged;
    }
    const std::shared_ptr<ttnn::Tensor> * alpha_upload = ggml_metalium_sibling_upload(alpha_weight);
    const std::shared_ptr<ttnn::Tensor> * b_upload = ggml_metalium_sibling_upload(b_weight);
    if(alpha_upload == nullptr || b_upload == nullptr || (*alpha_upload)->dtype() != (*b_upload)->dtype()) {
        return nullptr;
    }
    using namespace tt::tt_metal;
    const ttnn::Tensor & a = **alpha_upload;
    const ttnn::Tensor & b = **b_upload;
    const auto padded = a.padded_shape().to_array_4D();
    const uint32_t rows = padded[2];
    ttnn::Tensor store = ttnn::create_device_tensor(
        TensorSpec(ttnn::Shape({1, 1, 2 * rows, padded[3]}), TensorLayout(a.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        a.device());
    const uint32_t pages = rows / tt::constants::TILE_HEIGHT * (padded[3] / tt::constants::TILE_WIDTH);
    ttggml::copy_tile_pages(a, 0, store, 0, pages);
    ttggml::copy_tile_pages(b, 0, store, pages, pages);
    metalium_log_once(fmt::format("GDN alpha / b projections: two [{} x {}] {} weights merged into one store",
                                  alpha_weight->ne[1], alpha_weight->ne[0], ggml_type_name(alpha_weight->type)));
    meta->gdn_ab_merged = std::make_shared<ttnn::Tensor>(std::move(store));
    return meta->gdn_ab_merged;
}

// GGML_METALIUM_GDN_AB_SPLIT_K, tri-state: the gdn_ab_split_k path; GGML_METALIUM_GDN_AB_SPLIT_K_GROUPS sets its K groups.
static ggml_metalium_arch_switch metalium_gdn_ab_split_k_switch()
{
    static const ggml_metalium_arch_switch setting = ggml_metalium_env_switch("GGML_METALIUM_GDN_AB_SPLIT_K");
    return setting;
}

static uint32_t metalium_gdn_ab_split_k_groups()
{
    static const uint32_t groups = [] {
        const char * v = std::getenv("GGML_METALIUM_GDN_AB_SPLIT_K_GROUPS");
        return v != nullptr ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    return groups;
}

// gdn_ab_split_k: the merged store's product as one batched matmul over its K groups (the store kept beside the merged one
// on the alpha leaf, made on an eager pass) and the sum of the FLOAT32 partials, [1, 1, 1, 2 P] in the activation's type
// as the one matmul gives it; nullptr where the path is off or the plan or input does not fit, and the caller runs the one
// matmul.
static std::shared_ptr<ttnn::Tensor> metalium_gdn_ab_split_k(const ttnn::Tensor & input, const ttnn::Tensor & merged,
                                                            const ggml_tensor * alpha_weight)
{
    using namespace tt::tt_metal;
    ttnn::IDevice * device = input.device();
    const ggml_metalium_admission & admission = metalium_device_admission(device);
    const char * refusal = nullptr;
    if(!ggml_metalium_gdn_ab_split_k_admits(metalium_gdn_ab_split_k_switch(), admission, &refusal)) {
        return nullptr;
    }
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(alpha_weight->extra);
    const auto a = input.padded_shape().to_array_4D();
    const auto w = merged.padded_shape().to_array_4D();
    if(input.layout() != Layout::TILE || input.is_sharded() || a[0] != 1 || a[1] != 1 || a[2] != tt::constants::TILE_HEIGHT ||
       a[3] != w[3] || input.tensor_spec().tile().get_height() != tt::constants::TILE_HEIGHT) {
        return nullptr;
    }
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t k_tiles = w[3] / tt::constants::TILE_WIDTH;
    const uint32_t n_tiles = w[2] / tt::constants::TILE_HEIGHT;
    const ttnn::DeviceComputeKernelConfig compute_config =
        make_matmul_compute_kernel_config(device, merged.dtype(), alpha_weight, false, GGML_PREC_DEFAULT);
    const uint32_t l1_bank = static_cast<uint32_t>(device->allocator()->get_bank_size(BufferType::L1));
    const auto plan = ggml_metalium_gdn_ab_split_k_plan(
        k_tiles, n_tiles, grid.x * grid.y, tile_size(input.dtype()), tile_size(merged.dtype()),
        compute_config.fp32_dest_acc_en,
        ggml_metalium_l1_budget_above_tenants(l1_bank, metalium_l1_live_reserve(device)), metalium_gdn_ab_split_k_groups());
    if(!plan.has_value()) {
        return nullptr;
    }
    if(meta->gdn_ab_split == nullptr || meta->gdn_ab_split->padded_shape()[1] != plan->groups) {
        if(ggml_metalium_trace_capturing()) {
            return nullptr;
        }
        auto stored = std::make_shared<ttnn::Tensor>(ttnn::create_device_tensor(
            TensorSpec(ttnn::Shape({1, plan->groups, w[2], w[3] / plan->groups}),
                       TensorLayout(merged.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            merged.device()));
        ttggml::copy_tile_blocks_transposed(merged, *stored, n_tiles, plan->groups, k_tiles / plan->groups);
        metalium_log_once(fmt::format("GDN alpha / b projections: the merged store split-K, {} groups of {} K tiles, K block {}",
                                      plan->groups, k_tiles / plan->groups, plan->in0_block_w));
        meta->gdn_ab_split = std::move(stored);
    }
    admission.mark_taken(ggml_metalium_arch_path::gdn_ab_split_k);
    // One tile row: the [1, 1, 32, K] activation's pages are the [1, S, 32, K / S] groups' pages in order.
    const uint32_t group_width = k_tiles / plan->groups * tt::constants::TILE_WIDTH;
    const ttnn::Shape rows = input.logical_shape();
    const ttnn::Tensor grouped = ttnn::experimental::view(input,
        ttnn::Shape({1, plan->groups, rows[rows.rank() - 2], group_width}),
        ttnn::Shape({1, plan->groups, tt::constants::TILE_HEIGHT, group_width}));
    const ttnn::Tensor partials = ttnn::operations::matmul::matmul(
        grouped, *meta->gdn_ab_split, false, true, ttnn::DRAM_MEMORY_CONFIG, DataType::FLOAT32,
        ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig{
            .compute_with_storage_grid_size = grid, .in0_block_w = plan->in0_block_w, .out_subblock_h = 1,
            .out_subblock_w = plan->out_subblock_w, .per_core_M = 1, .per_core_N = n_tiles},
        std::nullopt, compute_config);
    const std::array<int32_t, 1> group_dim{1};
    const ttnn::Tensor sum = ttnn::experimental::reduction::fast_reduce_nc(
        partials, ttsl::Span<const int32_t>(group_dim.data(), group_dim.size()), std::nullopt, ttnn::DRAM_MEMORY_CONFIG,
        ttnn::WormholeComputeKernelConfig{.math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false,
                                          .fp32_dest_acc_en = true, .packer_l1_acc = false},
        std::nullopt, input.dtype());
    ttnn::Shape logical = rows, padded = input.padded_shape();
    logical[logical.rank() - 1] = w[2];
    padded[padded.rank() - 1] = w[2];
    return std::make_shared<ttnn::Tensor>(ttnn::experimental::view(sum, logical, padded));
}

// gdn_ab_merge: alpha and b of the one-row activation as fused-layer sources: one matmul over the merged store, [1, 1, 1,
// 2 P] with alpha at column 0 and b at column P; without the store (a capture before it exists) the two matmuls apart.
static std::pair<metalium_fused_source, metalium_fused_source> metalium_gdn_ab_sources(const ggml_metalium_gdn_layer_operands & layer)
{
    ttnn::Tensor input = *realize_ggml_view(layer.ab_activation);
    if(input.is_sharded()) {
        input = ttnn::to_memory_config(input, ttnn::DRAM_MEMORY_CONFIG);
    }
    auto matmul = [&](const ttnn::Tensor & weight, const ggml_tensor * leaf) {
        const ttnn::DeviceComputeKernelConfig compute_config = make_matmul_compute_kernel_config(
            input.device(), weight.dtype(), leaf, false, GGML_PREC_DEFAULT);
        return std::make_shared<ttnn::Tensor>(ttnn::operations::matmul::matmul(
            input, weight, false, true, ttnn::DRAM_MEMORY_CONFIG, std::nullopt,
            make_decode_matmul_program_config(input, weight, std::nullopt, std::nullopt, compute_config, ttnn::DRAM_MEMORY_CONFIG),
            std::nullopt, compute_config));
    };
    const std::shared_ptr<ttnn::Tensor> store = metalium_gdn_ab_store(layer.alpha_weight, layer.b_weight);
    if(store != nullptr) {
        std::shared_ptr<ttnn::Tensor> product = metalium_gdn_ab_split_k(input, *store, layer.alpha_weight);
        if(product == nullptr) {
            product = matmul(*store, layer.alpha_weight);
        }
        return {metalium_fused_source{product, 0}, metalium_fused_source{product, store->padded_shape()[-2] / 2}};
    }
    return {metalium_fused_source{matmul(*realize_ggml_view(layer.alpha_weight), layer.alpha_weight), 0},
            metalium_fused_source{matmul(*realize_ggml_view(layer.b_weight), layer.b_weight), 0}};
}

ttnn::Tensor ggml_metalium_gdn_layer_fused(const ggml_metalium_gdn_layer_operands & layer, const ttnn::Tensor & conv_store,
                                           uint32_t conv_row, const ttnn::Tensor & state_store, uint32_t state_row,
                                           uint32_t token, const ggml_metalium_gdn_layer_loop * loop,
                                           const ggml_metalium_gdn_layer_rows_out * out)
{
    namespace fused = ttggml::gdn_layer_fused_device;
    const std::array<const ggml_tensor *, fused::operand_count> sources = {
        layer.x, layer.conv_kernel, layer.alpha, layer.b, layer.dt_bias, layer.neg_exp_a, layer.z, layer.norm_weight};
    std::array<metalium_fused_source, fused::operand_count> operands;
    fused::operation_attributes_t attributes{};
    // gdn_ab_merge: alpha and b, the fusion's MUL_MATs, as one matmul here; the program reads them at their columns
    std::optional<std::pair<metalium_fused_source, metalium_fused_source>> ab;
    if(layer.ab_activation != nullptr) {
        ab = metalium_gdn_ab_sources(layer);
    }
    for(uint32_t i = 0; i < fused::operand_count; ++i) {
        if(ab.has_value() && (i == fused::operand_alpha || i == fused::operand_b)) {
            operands[i] = i == fused::operand_alpha ? ab->first : ab->second;
            attributes.first[i] = operands[i].first;
            continue;
        }
        operands[i] = metalium_fused_operand(sources[i], -1);
        // x, z and w are read in runs of 32 from a multiple of 32, the kernel whole: a view that starts elsewhere is
        // read realized on its own
        const bool runs = i == fused::operand_x || i == fused::operand_z || i == fused::operand_w;
        if((runs && operands[i].first % 32 != 0) || (i == fused::operand_kernel && operands[i].first != 0)) {
            operands[i] = metalium_fused_source{realize_ggml_view(sources[i])};
        }
        attributes.first[i] = operands[i].first;
    }
    const ggml_tensor * gdn = layer.gdn;
    // the token's x, z, alpha and b: the next run of each per-token operand (x [C, T], z [S, H_v, T], alpha and b [H_v, T])
    attributes.first[fused::operand_x] += token * (uint32_t) layer.x->ne[0];
    attributes.first[fused::operand_z] += token * (uint32_t) (layer.z->ne[0] * layer.z->ne[1]);
    attributes.first[fused::operand_alpha] += token * (uint32_t) gdn->src[2]->ne[1];
    attributes.first[fused::operand_b] += token * (uint32_t) gdn->src[2]->ne[1];
    attributes.head_width = (uint32_t) gdn->src[2]->ne[0];
    attributes.value_heads = (uint32_t) gdn->src[2]->ne[1];
    attributes.key_heads = (uint32_t) gdn->src[0]->ne[1];
    attributes.q_eps = layer.q.clamp_eps;
    attributes.k_eps = layer.k.clamp_eps;
    attributes.q_root_eps = layer.q.root_eps;
    attributes.k_root_eps = layer.k.root_eps;
    attributes.norm_eps = layer.norm_eps;
    attributes.gate = metalium_gdn_output_gate(layer.gate);
    attributes.conv_row = conv_row;
    attributes.state_row = state_row;
    attributes.output_mem_config = ttnn::DRAM_MEMORY_CONFIG;
    if (loop != nullptr) {
        GGML_ASSERT(loop->tokens >= 2 && loop->tokens <= GGML_METALIUM_GDN_LAYER_LOOP_TOKENS && loop->state_rows.size() == loop->tokens &&
                    !loop->windows.empty() && loop->windows.size() <= loop->tokens && loop->window_out != nullptr && loop->state_out != nullptr);
        attributes.tokens = loop->tokens;
        attributes.x_stride = (uint32_t) layer.x->ne[0];
        attributes.z_stride = (uint32_t) (layer.z->ne[0] * layer.z->ne[1]);
        attributes.gate_stride = (uint32_t) gdn->src[2]->ne[1];
        attributes.windows = (uint32_t) loop->windows.size();
        for (uint32_t t = 0; t < loop->tokens; ++t) {
            attributes.state_rows[t] = loop->state_rows[t];
        }
        for (uint32_t i = 0; i < attributes.windows; ++i) {
            attributes.window_tokens[i] = loop->windows[i].first;
            attributes.window_rows[i] = loop->windows[i].second;
        }
    }
    if (out != nullptr) {
        GGML_ASSERT(loop == nullptr && out->conv != nullptr && out->state != nullptr);
        attributes.rows_out = true;
        attributes.conv_out_row = out->conv_row;
        attributes.state_out_row = out->state_row;
    }
    const ggml_metalium_admission & admission = metalium_device_admission(operands[0].tensor->device());
    const char * refusal = nullptr;
    attributes.dest_chain = loop == nullptr && ggml_metalium_gdn_dest_chain_admits(g_gdn_dest_chain, admission, &refusal);
    attributes.reader_rows = loop == nullptr && ggml_metalium_gdn_reader_rows_admits(g_gdn_reader_rows, admission, &refusal);
    attributes.fast_feed = loop == nullptr && ggml_metalium_gdn_fast_feed_admits(g_gdn_fast_feed, admission, &refusal);
    attributes.lean_sfpu = attributes.fast_feed;
    attributes.lean_norm = loop == nullptr && attributes.dest_chain && attributes.lean_sfpu &&
        ggml_metalium_gdn_lean_norm_admits(g_gdn_lean_norm, admission, &refusal);
    // the unit chain builds on the lean norm's spread inverse
    attributes.unit_fused = attributes.lean_norm && ggml_metalium_gdn_unit_fused_admits(g_gdn_unit_fused, admission, &refusal);
    attributes.qk_relay = loop == nullptr && attributes.dest_chain && attributes.lean_sfpu &&
        ggml_metalium_gdn_qk_relay_admits(g_gdn_qk_relay, admission, &refusal);
    attributes.lean_tail = loop == nullptr && attributes.dest_chain && attributes.lean_sfpu &&
        ggml_metalium_gdn_lean_tail_admits(g_gdn_lean_tail, admission, &refusal);
    // the fast feed reads the q / k kernel taps from the conv kernel leaf's taps copy (made on an eager pass)
    std::shared_ptr<ttnn::Tensor> conv_taps;
    if (attributes.fast_feed && attributes.reader_rows) {
        conv_taps = metalium_gdn_conv_taps(layer.conv_kernel, operands[fused::operand_kernel].tensor->device(), attributes.key_heads,
                                           attributes.head_width);
    }
    attributes.conv_taps = conv_taps != nullptr;
    g_gdn_layer_fused_runs++;
    fused::tensor_args_t tensors{*operands[0].tensor, *operands[1].tensor,
        *operands[2].tensor, *operands[3].tensor, *operands[4].tensor, *operands[5].tensor, *operands[6].tensor,
        *operands[7].tensor, conv_store, state_store,
        loop != nullptr ? *loop->window_out : out != nullptr ? *out->conv : conv_store,
        loop != nullptr ? *loop->state_out : out != nullptr ? *out->state : state_store};
    if (conv_taps != nullptr) {
        tensors.conv_taps = *conv_taps;
    }
    const ttnn::Tensor gated = ttggml::gdn_layer_fused(attributes, tensors);
    // the gated output leaves in the dtype the root's composed MUL stores
    const tt::tt_metal::DataType dtype = ggml2tt_type_for_tensor(layer.root, gated.device()->arch());
    return dtype == gated.dtype() ? gated : ttnn::typecast(gated, dtype);
}

ttnn::Tensor ggml_metalium_gdn_layer_gathered_row(const ggml_tensor * gather)
{
    const ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(gather->src[0]);
    GGML_ASSERT(folded != nullptr && "metalium: the fused GDN layer's store gather does not read a row fold");
    return metalium_rs_gather_rows(folded, gather->src[1], 1);
}

void ggml_metalium_gdn_layer_write_store_row(const ggml_tensor * store, const ttnn::Tensor & row, uint32_t store_row)
{
    ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(store);
    GGML_ASSERT(folded != nullptr && "metalium: the fused GDN layer's snapshot store is not held as its row fold");
    ggml_metalium_rs_row_plan plan;
    plan.ok = true;
    plan.first = store_row;
    plan.count = 1;
    plan.width = static_cast<uint32_t>(store->ne[0]);
    ggml_metalium_rs_write_rows(folded, plan, row);
}

const ttnn::Tensor * ggml_metalium_gdn_layer_store_rows(const ggml_tensor * store)
{
    const ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(store);
    GGML_ASSERT(folded != nullptr && "metalium: the fused GDN layer's snapshot store is not held as its row fold");
    return folded->row_folded.get();
}

ttnn::Tensor ggml_metalium_gdn_layer_window_rows(const ttnn::Tensor & row, uint32_t windows)
{
    using namespace tt::tt_metal;
    const auto shape = row.logical_shape().to_array_4D();   // [1, 1, dim/32, 32]
    GGML_ASSERT(shape[0] == 1 && shape[1] == 1 && row.layout() == Layout::TILE);
    return ttnn::create_device_tensor(TensorSpec(ttnn::Shape({1, windows, shape[2], shape[3]}),
        TensorLayout(row.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)), row.device());
}

void ggml_metalium_gdn_layer_keep_window(const ttnn::Tensor & row, ttnn::Tensor & windows, uint32_t window)
{
    const uint32_t pages = row.buffer()->num_pages();
    GGML_ASSERT(windows.buffer()->num_pages() >= (window + 1) * pages);
    ttggml::copy_tile_pages(row, 0, windows, window * pages, pages);
}

// Rows of `rows` (a [1, n, dim/32, 32] TILE tensor of the store's row width) into rows of the conv store's row fold, as
// (row of `rows`, store row) pairs: the slot-copies form's windows (a folded row is its run of tile pages).
void ggml_metalium_gdn_layer_write_conv_rows(const ggml_tensor * store, const ttnn::Tensor & rows,
                                             const std::vector<std::pair<uint32_t, uint32_t>> & pairs)
{
    if(pairs.empty()) {
        return;
    }
    ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(store);
    GGML_ASSERT(folded != nullptr && "metalium: the fused GDN layer's conv store is not held as its row fold");
    folded->f32_vector_shadow.clear();
    folded->set_bytes.clear();
    folded->staged_host_bytes.clear();
    ttnn::Tensor & dst = *folded->row_folded;
    const uint32_t pages = dst.buffer()->num_pages() / dst.logical_shape().to_array_4D()[1];
    GGML_ASSERT(rows.dtype() == dst.dtype() && rows.layout() == dst.layout() &&
                rows.buffer()->num_pages() == pages * rows.logical_shape().to_array_4D()[1]);
    for(const auto & [from, to] : pairs) {
        ttggml::copy_tile_pages(rows, from * pages, dst, to * pages, pages);
    }
}

void ggml_metalium_gdn_layer_write_windows(ggml_tensor * set_rows, const ttnn::Tensor & windows)
{
    GGML_ASSERT(set_rows->op == GGML_OP_SET_ROWS);
    metalium_drop_host_copies(set_rows);
    const ggml_tensor * slots = set_rows->src[2];
    ttnn::Tensor index = *realize_ggml_view(set_rows->src[1]);
    if(index.dtype() != tt::tt_metal::DataType::UINT32 && index.dtype() != tt::tt_metal::DataType::INT32) {
        index = ttnn::typecast(index, tt::tt_metal::DataType::UINT32);
    }
    index = ttnn::to_layout(index, tt::tt_metal::Layout::ROW_MAJOR);
    if(index.memory_config() != ttnn::DRAM_MEMORY_CONFIG) {
        index = ttnn::to_memory_config(index, ttnn::DRAM_MEMORY_CONFIG);
    }
    // a window is a whole store row (the lowering's match): (taps - 1) x C values from the slot's first element
    const size_t element = ggml_type_size(slots->type);
    const ttggml::tile_rows_scatter_view view{(uint32_t) slots->ne[1],
        (uint32_t) (slots->view_src != nullptr ? slots->view_offs / element : 0), (uint32_t) (slots->nb[1] / element), 0, 0};
    metalium_scatter_into_storage(slots->view_src != nullptr ? slots->view_src : slots, windows, index,
        (uint32_t) (slots->ne[0] * slots->ne[2]), 1, 1, view);
}

// SSM_SCAN (ggml_ssm_scan): s [d_state, head_dim, n_head, rows], x [head_dim, n_head, T, B], dt [n_head, T, B], A [1 | d_state, n_head],
// B and C [d_state, n_group, T, B], ids [B] I32; the F32 result is y (x's shape, flat) then the state [d_state, head_dim, n_head, B]
// in the CPU kernel's flat order (b, h, v, k). Per token, dt' = softplus(dt): S = S exp(dt' A) + (dt' x) B^T; y = S C, head h
// reading group h / (n_head / n_group). FLOAT32 throughout, held as [T * B + B * d_state, head_dim * n_head] rows (row_held).
// Two schedules by T, a graph property (a trace replays the same one):
// * T == 1: the step in the state's own [B, H, V, K] orientation; y = sum_k S C by a FLOAT32 multiply and ttnn::mean with scalar = K.
// * T > 1 (per-head decay): chunked SSD over [B * H, chunks, C, .] operands, the tokens zero-padded to the chunk multiple
//   (a padded token has dt' = 0, x = B = C = 0: inert). With a_t = dt'_t A, G_i = sum_{t <= i} a_t (a matmul against the tril
//   ones tile) and L = tril(exp(G_i - G_j)): y_c = (L (*) C_c B_c^T) (dt' x)_c + (C_c (*) exp(G)) S;
//   S = exp(G_last) S + (B_c (*) exp(G_last - G))^T (dt' x)_c. The S-free terms batch over the chunks; the S terms run chunk by chunk.
// Tile padding is zero-filled wherever a matmul or outer product would read it.
static void ggml_backend_metalium_ssm_scan(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    for(int i = 0; i < 6; i++) {
        GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, i);
    }
    // The ids are I32, which the backend holds UINT32 ROW_MAJOR, so their check is residence only; the one-hot gather below
    // tilizes them where it reads them.
    GGML_ASSERT(dst->src[6] != nullptr && dst->src[6]->extra != nullptr);
    if(const ttnn::Tensor * ids_tensor = static_cast<ggml_tensor_extra_metalium *>(dst->src[6]->extra)->tensor.get()) {
        GGML_ASSERT(ids_tensor->storage_type() == ttnn::StorageType::DEVICE);
    }
    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    // A state that is no recurrent store (op tests, hand-built graphs) takes the fused program when its plan admits the node;
    // a store's node takes it as a fusion root (SsmScanFusedLowering) or not at all.
    const char * fused_reason = nullptr;
    if(ggml_metalium_resolve_folded(dst->src[0]) == nullptr) {
        const uint32_t l1_budget = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device), metalium_l1_live_reserve(ctx->device));
        if(ggml_metalium_admits_ssm_scan_fused(g_ssm_scan_fused_switch, g_ssm_scan_fused_loop_switch, g_ssm_scan_switch,
                                               ctx->dev_ctx->admission, dst, ggml_metalium_ssm_scan_state_form::plain,
                                               l1_budget, metalium_ssm_scan_fused_cores(*ctx->device), &fused_reason)) {
            ttnn::Tensor state = *realize_ggml_view(dst->src[0]);   // [rows, H, V, K]
            if(state.layout() != tt::tt_metal::Layout::TILE) {
                state = ttnn::to_layout(state, tt::tt_metal::Layout::TILE);
            }
            if(state.dtype() != tt::tt_metal::DataType::BFLOAT16 && state.dtype() != tt::tt_metal::DataType::FLOAT32) {
                state = ttnn::typecast(state, tt::tt_metal::DataType::FLOAT32);
            }
            if(state.is_sharded()) {
                state = ttnn::to_memory_config(state, ttnn::DRAM_MEMORY_CONFIG);
            }
            ggml_metalium_store_tensor(dst_meta,
                ggml_metalium_ssm_scan_fused(ctx, dst, state, ggml_metalium_ssm_scan_state_form::plain, 0));
            dst_meta->row_held = true;
            dst_meta->state_in_store = false;
            return;
        }
    }
    // One snapshot: the result rows hold y and one state. supports_op admits K > 1 only where the fused program takes the node,
    // so a refusal here has no other device form.
    if(ggml_get_op_params_i32(dst, 0) != 1) {
        GGML_ABORT("metalium: an SSM_SCAN of %d snapshots, admitted for the fused program, was refused at launch: %s",
                   ggml_get_op_params_i32(dst, 0), fused_reason != nullptr ? fused_reason : "its state is a recurrent store");
    }
    const ggml_tensor * s = dst->src[0], * x = dst->src[1], * dt = dst->src[2], * A = dst->src[3];
    const ggml_tensor * Bm = dst->src[4], * Cm = dst->src[5], * ids = dst->src[6];
    const uint32_t K = s->ne[0], V = x->ne[0], H = x->ne[1], T = x->ne[2], B = x->ne[3], G = Bm->ne[1], rows = s->ne[3];
    const uint32_t W = ggml_metalium_ssm_scan_result_width(dst), A_width = A->ne[0];
    const std::optional<const tt::tt_metal::DataType> f32 = tt::tt_metal::DataType::FLOAT32;
    const ttnn::WormholeComputeKernelConfig cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false
    };
    auto as_f32 = [](const ttnn::Tensor & t) {
        return t.dtype() == tt::tt_metal::DataType::FLOAT32 ? t : ttnn::typecast(t, tt::tt_metal::DataType::FLOAT32);
    };
    auto matmul = [&](const ttnn::Tensor & a, const ttnn::Tensor & b, bool transpose_a, bool transpose_b) {
        return ttnn::operations::matmul::matmul(a, b, transpose_a, transpose_b, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, cfg);
    };
    auto zero_padding = [](const ttnn::Tensor & t) {
        return ttnn::fill_implicit_tile_padding(t, ggml_metalium_pad_value{0.0f});
    };
    const ttsl::SmallVector<int64_t> heads_first{0, 2, 1, 3};   // [B, T, H, D] -> [B, H, T, D]

    // The state rows of this batch, [B, H, V, K] FLOAT32: the one-row store as it is; the rows of a recurrent store picked on the
    // device by ids (metalium_rs_gather_rows); a plain table picked through one_hot[b][r] = (ids[b] == r) and one matmul per head.
    // eq computes on whole tiles (0 == 0 -> 1 in the padding), so the one-hot and the table are zero-filled before the matmul.
    const ggml_tensor_extra_metalium * store = rows > 1 ? ggml_metalium_resolve_folded(s) : nullptr;
    ttnn::Tensor state = store != nullptr
        ? as_f32(ttnn::reshape(metalium_rs_gather_rows(store, ids, B), ttnn::Shape({B, H, V, K})))
        : as_f32(*realize_ggml_view(s));                                                                  // [rows | B, H, V, K]
    if(rows > 1 && store == nullptr) {
        ttnn::Tensor ids_t = *realize_ggml_view(ids); // [1, 1, 1, B] UINT32
        if(ids_t.layout() != tt::tt_metal::Layout::TILE) {
            ids_t = ttnn::tilize_with_zero_padding(ids_t);
        }
        const ttnn::Tensor picks = ttnn::reshape(as_f32(ids_t), ttnn::Shape({1, 1, B, 1}));
        const ttnn::Tensor one_hot = zero_padding(
            ttnn::eq(picks, metalium_ssm_scan_constant(ctx, {METALIUM_SSM_SCAN_CONST_IOTA, rows, 0})));      // [1, 1, B, rows]
        const ttnn::Tensor table = zero_padding(ttnn::reshape(ttnn::permute(state, ttsl::SmallVector<int64_t>{1, 0, 2, 3}),
            ttnn::Shape({1, H, rows, V * K})));
        const ttnn::Tensor picked = matmul(ttnn::repeat(one_hot, ttnn::Shape({1, H, 1, 1})), table, false, false);   // [1, H, B, V * K]
        state = ttnn::permute(ttnn::reshape(picked, ttnn::Shape({H, B, V, K})), ttsl::SmallVector<int64_t>{1, 0, 2, 3});
    }
    const ttnn::Tensor x_t = as_f32(*realize_ggml_view(x));                                                // [B, T, H, V]
    const ttnn::Tensor dt_sp = ttnn::softplus(ttnn::reshape(as_f32(*realize_ggml_view(dt)), ttnn::Shape({B, T, H, 1})),
        1.0f, 20.0f);                                                                                        // [B, T, H, 1]
    const ttnn::Tensor a_heads = ttnn::reshape(as_f32(*realize_ggml_view(A)), ttnn::Shape({1, 1, H, A_width}));   // [1, 1, H, 1 | K]
    // B or C [B, T, G, K] -> [B, T, H, K]: head h reads group h / (H / G). ttnn::repeat over one [B T G, 1, 1, K]
    // row-major tensor, not ttnn::repeat_interleave, whose batched concats hang Wormhole at thousands of heads.
    auto heads = [&](const ggml_tensor * grouped) {
        const ttnn::Tensor t = as_f32(*realize_ggml_view(grouped));
        ttnn::Tensor spread = t;
        if(G != H) {
            const ttnn::Tensor rows = ttnn::reshape(ttnn::to_layout(t, tt::tt_metal::Layout::ROW_MAJOR),
                ttnn::Shape({B * T * G, 1, 1, K}));
            const ttnn::Tensor repeated = ttnn::repeat(rows, ttnn::Shape({1, 1, H / G, 1}));
            spread = ttnn::to_layout(ttnn::reshape(repeated, ttnn::Shape({B, T, H, K})), tt::tt_metal::Layout::TILE);
        }
        return K % 32 == 0 ? spread : zero_padding(spread);
    };
    const ttnn::Tensor b_t = heads(Bm), c_t = heads(Cm);

    ttnn::Tensor y_rows;     // [1, 1, T * B, W] FLOAT32
    ttnn::Tensor new_state;  // [B, H, V, K] FLOAT32
    if(T == 1) {
        const ttnn::Tensor x_col = ttnn::transpose(ttnn::permute(x_t, heads_first), 2, 3);               // [B, H, V, 1]
        const ttnn::Tensor dt_h = ttnn::permute(dt_sp, heads_first);                                       // [B, H, 1, 1]
        const ttnn::Tensor decay = ttnn::exp(ttnn::multiply(dt_h, ttnn::reshape(a_heads, ttnn::Shape({1, H, 1, A_width})), f32));  // [B, H, 1, 1 | K]
        const ttnn::Tensor b_row = ttnn::permute(b_t, heads_first);                                        // [B, H, 1, K]
        const ttnn::Tensor c_row = ttnn::permute(c_t, heads_first);
        new_state = ttnn::add(ttnn::multiply(state, decay, f32),
            ttnn::multiply(ttnn::multiply(x_col, dt_h, f32), b_row, f32), f32);                           // [B, H, V, K]
        const ttnn::Tensor y_col = ttnn::mean(ttnn::multiply(new_state, c_row, f32), 3, /*keepdim=*/true, std::nullopt, cfg,
            static_cast<float>(K));                                                                         // [B, H, V, 1]
        y_rows = ttnn::reshape(ttnn::permute(ttnn::transpose(y_col, 2, 3), heads_first), ttnn::Shape({1, 1, B, W}));   // [B, 1, H, V]: row b
    } else {
        const uint32_t C = ggml_metalium_ssm_scan_chunk_tokens(T), NC = (T + C - 1) / C, Tp = NC * C, BH = B * H;
        auto chunks = [&](const ttnn::Tensor & t, uint32_t D) {   // [B, T, H, D] -> [B * H, NC, C, D], the tokens zero-padded to Tp
            ttnn::Tensor padded = t;
            if(Tp != T) {
                ttsl::SmallVector<ttnn::operations::data_movement::PadSpecDim> padding(4);
                for(auto & dim : padding) {
                    dim = {0, 0};
                }
                padding[1] = {0, Tp - T};
                padded = ttnn::pad(t, padding, 0.0f);
            }
            return ttnn::reshape(ttnn::permute(padded, heads_first), ttnn::Shape({BH, NC, C, D}));
        };
        auto chunk = [&](const ttnn::Tensor & t, uint32_t c) {   // chunk c of [BH, NC, R, D]
            const auto shape = t.logical_shape();
            return ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, c, 0, 0},
                ttsl::SmallVector<uint32_t>{BH, c + 1, shape[2], shape[3]}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        };
        const ttnn::Tensor a_c = chunks(ttnn::multiply(dt_sp, a_heads, f32), 1);                          // [BH, NC, C, 1]: a_t = dt'_t A_h
        const ttnn::Tensor x_dt = chunks(ttnn::multiply(x_t, dt_sp, f32), V);                            // [BH, NC, C, V]
        const ttnn::Tensor b_c = chunks(b_t, K), c_c = chunks(c_t, K);                                    // [BH, NC, C, K]
        const ttnn::Tensor tril = metalium_ssm_scan_constant(ctx, {METALIUM_SSM_SCAN_CONST_TRIL, C, 0});  // [1, 1, C, C]
        const ttnn::Tensor g_row = matmul(ttnn::transpose(a_c, 2, 3), tril, false, true);               // [BH, NC, 1, C]: G_i = sum_{j <= i} a_j
        const ttnn::Tensor g_col = ttnn::transpose(g_row, 2, 3);                                        // [BH, NC, C, 1]
        const ttnn::Tensor g_last = ttnn::slice(g_row, ttsl::SmallVector<uint32_t>{0, 0, 0, C - 1},
            ttsl::SmallVector<uint32_t>{BH, NC, 1, C}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});          // [BH, NC, 1, 1]
        // L[i][j] = exp(G_i - G_j) on and below the diagonal, 0 above it. G decreases along the chunk (a <= 0), so the
        // kept entries are <= 0; the clamp keeps the masked ones from overflowing before the mask zeroes them.
        const ttnn::Tensor l_mask = ttnn::multiply(ttnn::exp(ttnn::clamp(ttnn::subtract(g_col, g_row, f32),
            -std::numeric_limits<float>::max(), 0.0f)), tril, f32);                                      // [BH, NC, C, C]
        const ttnn::Tensor o_intra = matmul(ttnn::multiply(l_mask, matmul(c_c, b_c, false, true), f32), x_dt, false, false);   // [BH, NC, C, V]
        const ttnn::Tensor q_dec = ttnn::multiply(c_c, ttnn::exp(g_col), f32);                             // C_c (*) exp(G)
        const ttnn::Tensor b_dec = ttnn::multiply(b_c, ttnn::exp(ttnn::subtract(g_last, g_col, f32)), f32);   // B_c (*) exp(G_last - G)
        const ttnn::Tensor final_decay = ttnn::exp(g_last);                                                // [BH, NC, 1, 1]
        ttnn::Tensor carried = ttnn::reshape(K % 32 == 0 ? state : zero_padding(state), ttnn::Shape({BH, 1, V, K}));
        std::vector<ttnn::Tensor> outputs;
        for(uint32_t c = 0; c < NC; ++c) {
            outputs.push_back(ttnn::add(chunk(o_intra, c), matmul(chunk(q_dec, c), carried, false, true), f32));   // [BH, 1, C, V]
            carried = ttnn::add(ttnn::multiply(carried, chunk(final_decay, c), f32),
                matmul(chunk(x_dt, c), chunk(b_dec, c), true, false), f32);                                    // [BH, 1, V, K]
        }
        ttnn::Tensor y_tokens = ttnn::reshape(outputs.size() == 1 ? outputs.front() : ttnn::concat(outputs, 1),
            ttnn::Shape({B, H, Tp, V}));
        if(Tp != T) {
            y_tokens = ttnn::slice(y_tokens, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{B, H, T, V},
                ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        }
        y_rows = ttnn::reshape(ttnn::permute(y_tokens, heads_first), ttnn::Shape({1, 1, B * T, W}));       // [B, T, H, V]: row b * T + t
        new_state = ttnn::reshape(carried, ttnn::Shape({B, H, V, K}));
    }
    const ttnn::Tensor state_rows = ttnn::reshape(new_state, ttnn::Shape({1, 1, B * K, W}));   // the flat order (b, h, v, k) by rows
    ggml_metalium_store_tensor(dst_meta, ttnn::concat(std::vector<ttnn::Tensor>{y_rows, state_rows}, 2));
    dst_meta->row_held = true;
    dst_meta->state_in_store = false;
}

/// TTNN capture/replay for a single graph_compute call
std::atomic<uint64_t> g_metalium_graph_same_hits{0};
std::atomic<uint64_t> g_metalium_graph_same_missed{0};

struct metalium_trace_dispatch {
    ggml_cgraph* graph = nullptr;
    ttnn::MeshDevice* mesh = nullptr;
    MetaliumBackendRuntime * runtime = nullptr;
    metalium_trace_exec_state* state = nullptr;
    std::vector<metalium_trace_node_props> props;
    uint64_t graph_key = 0;
    uint64_t input_copies = 0;
    uint64_t producer_copies = 0;
    std::string host_fields;   // GGML_METALIUM_TRACE_STATS: a replay's host phases
    bool active = false;
    bool unchanged = false;   // the graph equals the captured content of graph_key
    // GGML_METALIUM_GRAPH_DIGEST: the pass graph's record where it equals the graph field for field (set before recognise),
    // and the key a full compare matched this pass (a record is made for it after)
    const metalium_graph_digest * digest_hit = nullptr;
    std::optional<uint64_t> full_match_key;
    // A row-bucket shadow whose capture releases by its own schedule: the results that schedule releases, freed inside the pass
    // (their bytes are in the temporaries term), not kept bound beside the next step's room
    const std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> * shadow_releases = nullptr;
    std::vector<ggml_metalium_decode_lowering> decode_lowerings;   // what this pass's proof gave its decode attention nodes
    bool capturing = false;
    size_t capture_oom_round = 0;   // capture passes undone for an allocator refusal and retried
    size_t overlap_round = 0;   // capture passes undone for a command buffer below a DRAM high water mark and retried
    int fault_node = -1;   // the node whose op threw under capture
    // What the activation-release schedule unbound during this capture pass and the pass did not free, with what each held:
    // a completed capture keeps them alive for its replays; an abandoned one gives them back to their nodes.
    std::vector<std::tuple<ggml_tensor*, std::shared_ptr<ttnn::Tensor>, std::shared_ptr<ttnn::Tensor>>> released;
    // What an eager pass of a traced key holds in L1 until its end, as a capture holds it (hold_warmup_l1); off for the rest of
    // the pass once an op failed beside it (give_back_warmup_l1)
    std::vector<std::shared_ptr<ttnn::Tensor>> warmup_l1_held;
    bool warmup_l1_given_back = false;
    // Results of this graph that a node outside it reads: a release of one is held, never freed by a capture.
    std::unordered_set<const ggml_tensor*> read_outside;
    // Releases an eager pass with the log on makes that a capture pass makes too: results the schedule frees after their last
    // reader here, excluding input copies, results copied to another backend and earlier splits' results.
    std::unordered_set<const ggml_tensor*> capture_releases;
    uint64_t capture_bytes = 0;        // result bytes of this capture pass, against the test budget
    // The reservation of this capture pass: the DRAM buffers the node loop allocates and frees, logged while the capture
    // records, and what reserving those ranges cost.
    metalium_capture_allocation_log allocation_log;
    // An eager pass's log starts at the allocator's free blocks and alignment read at its push.
    std::vector<ggml_metalium_dram_range> log_free_at_start;
    uint64_t log_alignment = 0;
    uint64_t hazard_bytes = 0;
    size_t plug_runs = 0;   // placeholders kept: hazardous runs that lay in free blocks
    size_t plug_decoys = 0;   // placeholders released once the plan ran: hazard-free blocks and gaps, and every split block's
    ggml_metalium_trace_capture_footprint footprint{0, 0};   // the plan this pass's capture was admitted on
    uint64_t planned_reserve = 0;   // the reservation the plan charged this capture
    uint64_t planned_command = 0;   // the command buffer the plan charged this capture
    ggml_metalium_trace_step_footprint step{};   // the step under the byte bound as the plan summed it
    uint64_t previous_pass = 0;   // this graph's previous pass serial: the boundary of the live set
    bool mapped = false;   // a split of the compute in flight: its step's members are known
    uint64_t dram_allocated_before = 0;   // GGML_METALIUM_TRACE_MEM: the allocator's DRAM in use when the capture was admitted
    // The command buffer slot of this capture pass, the plan's footprint without the command buffer (kept free under the slot),
    // and what the capture window did.
    metalium_trace_slot slot;
    ggml_metalium_trace_capture_footprint pass_footprint{0, 0};
    metalium_trace_window window;
    // GGML_METALIUM_TRACE_VERIFY: what the replay produced (bound nodes by index; in-place buffers by handle), read back before
    // the same pass runs again eagerly. The in-place buffers are restored in between so a non-idempotent write (the K-shift's
    // rotation of the cache) does not land twice.
    bool verifying = false;
    std::vector<std::pair<int, std::vector<float>>> replay_values;
    // GGML_METALIUM_TRACE_VERIFY: each node's eager values at the last verified pass, by name (static: across graphs)
    static inline std::unordered_map<std::string, std::vector<float>> verify_prior_eager;
    size_t verify_unselected = 0;   ///< GGML_METALIUM_TRACE_VERIFY: bound nodes not compared, no GGML_TENSOR_FLAG_COMPUTE
    std::vector<std::tuple<std::shared_ptr<ttnn::Tensor>, ttnn::Tensor, std::vector<float>>> written_snapshots;   // handle, pre-replay content (host), post-replay values

    // The stores' device addresses by meta, with the handle's identity: printed at capture and every replay so a moved handle shows.
    void verify_print_stores(const char* when) const {
        for(ggml_tensor_extra_metalium * folded : graph_stores()) {
            const ttnn::Tensor & t = *folded->row_folded;
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} {} store meta={} handle={} address={:#x} shape={} dtype={}", graph_key, when,
                (const void*)folded, (const void*)folded->row_folded.get(), (uint64_t)t.buffer()->address(), t.logical_shape(), (int)t.dtype());
        }
        // the buffers the pass writes in place with a non-finite value, by chip
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        int index = 0;
        for(const std::shared_ptr<ttnn::Tensor> & written : graph_written_in_place()) {
            const std::vector<std::vector<float>> chips = debug_values_by_chip(*written);
            for(size_t c = 0; c < chips.size(); c++) {
                const size_t bad = std::count_if(chips[c].begin(), chips[c].end(), [](float v) { return !std::isfinite(v); });
                if(bad != 0) {
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} {} pass={} in-place {} handle={} address={:#x} chip {}: {} of {} non-finite",
                        graph_key, when, state->passes, index, (const void*)written.get(), (uint64_t)written->buffer()->address(), c, bad,
                        chips[c].size());
                }
            }
            index++;
        }
    }

    // The logical values of a device tensor as floats (FLOAT32 and BFLOAT16 only; empty for other types), per chip in row-major
    // mesh order, decoded on the host so no device buffer is allocated beside the pass's.
    static std::vector<std::vector<float>> debug_values_by_chip(const ttnn::Tensor & t) {
        std::vector<std::vector<float>> out;
        if(t.storage_type() != ttnn::StorageType::DEVICE) return out;
        if(t.dtype() != tt::tt_metal::DataType::FLOAT32 && t.dtype() != tt::tt_metal::DataType::BFLOAT16) return out;
        const ttnn::MeshShape shape = t.device()->shape();
        for(uint32_t r = 0; r < shape[0]; r++) {
            for(uint32_t c = 0; c < shape[1]; c++) {
                const ttnn::Tensor chip = metalium_device_shard(t, {r, c});
                std::vector<float> & values = out.emplace_back();
                if(t.dtype() == tt::tt_metal::DataType::FLOAT32) {
                    values = chip.to_vector<float>();
                } else {
                    for(const bfloat16 & v : chip.to_vector<bfloat16>()) values.push_back(static_cast<float>(v));
                }
            }
        }
        return out;
    }
    static std::vector<float> debug_values(const ttnn::Tensor & t) {
        std::vector<float> out;
        for(const std::vector<float> & chip : debug_values_by_chip(t)) out.insert(out.end(), chip.begin(), chip.end());
        return out;
    }

    // The stores (row-folded leaves) this graph reads or writes, through the sources' alias chains. A row-folded
    // result (a GET_ROWS snapshot of a store) is not one: each pass writes it into a fresh buffer.
    std::vector<ggml_tensor_extra_metalium*> graph_stores() const {
        std::vector<ggml_tensor_extra_metalium*> stores;
        for(int i = 0; i < graph->n_nodes; i++) {
            for(int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = graph->nodes[i]->src[j];
                if(ggml_metalium_storage_leaf(src) == nullptr) continue;
                ggml_tensor_extra_metalium * folded = ggml_metalium_resolve_folded(src);
                if(folded != nullptr && std::find(stores.begin(), stores.end(), folded) == stores.end()) stores.push_back(folded);
            }
        }
        return stores;
    }

    // The device buffers this graph writes in place, by handle: the storage root of every computed node carrying view_src
    // (store CPY and SCALE, SET_ROWS, K-shift ROPE on a KV cache root), and every store the graph touches.
    std::vector<std::shared_ptr<ttnn::Tensor>> graph_written_in_place() const {
        std::vector<std::shared_ptr<ttnn::Tensor>> written;
        auto add = [&](const std::shared_ptr<ttnn::Tensor> & t) {
            if(t != nullptr && t->storage_type() == ttnn::StorageType::DEVICE && std::find(written.begin(), written.end(), t) == written.end()) written.push_back(t);
        };
        for(const ggml_tensor_extra_metalium * folded : graph_stores()) add(folded->row_folded);
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * n = graph->nodes[i];
            if(!ggml_metalium_node_computes(n) || n->view_src == nullptr) continue;
            const ggml_tensor * root = n->view_src;
            while(root->view_src != nullptr) root = root->view_src;
            if(root->extra == nullptr) continue;
            const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *)root->extra;
            add(meta->row_folded != nullptr ? meta->row_folded
                : meta->kv_cache != nullptr ? (meta->kv_cache->records != nullptr ? meta->kv_cache->records : meta->kv_cache->cache)
                : meta->tensor);
        }
        return written;
    }

    // Before a replay: keep the content of every in-place buffer on the host. Not a device clone: with GGML_METALIUM_TRACE_RESERVE=0
    // a buffer allocated while a trace is live may be overwritten by the replay. The verifying eager pass starts from the same state.
    void verify_before_replay() {
        verify_print_stores("replay");
        written_snapshots.clear();
        for(const std::shared_ptr<ttnn::Tensor> & written : graph_written_in_place()) {
            written_snapshots.emplace_back(written, written->cpu(), std::vector<float>{});
        }
    }

    // After a replay: read every bound node and in-place buffer, then restore those buffers (ttnn::copy keeps the address).
    void verify_after_replay() {
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        replay_values.clear();
        verify_unselected = 0;
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * n = graph->nodes[i];
            if(!ggml_metalium_node_computes(n) || n->extra == nullptr) continue;
            // a node of an unselected ggml_build_forward_select branch (no GGML_TENSOR_FLAG_COMPUTE): nothing reads it, so its values
            // are undefined on either run
            if((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { verify_unselected++; continue; }
            const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *)n->extra;
            if(meta->tensor != nullptr) replay_values.emplace_back(i, debug_values(*meta->tensor));
        }
        for(auto & [written, before, after] : written_snapshots) {
            after = debug_values(*written);
            ttnn::copy(before.to_device(mesh), *written);
        }
        verifying = true;
    }

    // After the eager pass: compare and report.
    void verify_report() {
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        size_t differing = 0;
        std::string first_differing;
        auto compare = [&](const std::vector<float> & replayed, const std::vector<float> & eager, const char * what, int index, const ggml_tensor * n) {
            if(replayed.empty() || replayed.size() != eager.size()) {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} {} {} '{}' ({}): not compared ({} vs {} values)", graph_key, what, index,
                    n ? n->name : "-", n ? ggml_op_name(n->op) : "-", replayed.size(), eager.size());
                return;
            }
            double scale = 0, worst = 0; size_t at = 0; bool nonfinite = false;
            for(size_t k = 0; k < eager.size(); k++) {
                scale = std::max<double>(scale, std::fabs(eager[k]));
                if(!std::isfinite(replayed[k])) { nonfinite = true; at = k; continue; }
                const double d = std::fabs((double)replayed[k] - (double)eager[k]);
                if(d > worst) { worst = d; at = k; }
            }
            const double rel = scale > 0 ? worst / scale : worst;
            if(rel > 1e-3 || nonfinite) {
                if(differing++ == 0) {
                    first_differing = fmt::format("{} {} '{}' ({}) rel {:.3g}{}", what, index, n ? n->name : "-", n ? ggml_op_name(n->op) : "-",
                        rel, nonfinite ? " NONFINITE" : "");
                }
                metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} {} {} '{}' ({}) ne=[{},{},{},{}] DIFFERS: max |replay - eager| {:.3g} of scale {:.3g} at {} (replay {} eager {}){}",
                    graph_key, what, index, n ? n->name : "-", n ? ggml_op_name(n->op) : "-",
                    n ? n->ne[0] : 0, n ? n->ne[1] : 0, n ? n->ne[2] : 0, n ? n->ne[3] : 0,
                    worst, scale, at, replayed[at], eager[at], nonfinite ? " NONFINITE" : "");
                // Where it differs: the elements and rows, the replayed zeros among them, whether the differing rows hold the previous
                // verified pass's values (a stale read), and the node's source and readers with addresses.
                const size_t width = n != nullptr && n->ne[0] > 0 ? (size_t)n->ne[0] : 1;
                size_t elems = 0, zeros = 0, rows = 0, first_row = SIZE_MAX, last_row = 0, stale_rows = 0;
                const std::vector<float> * prior = nullptr;
                if(n != nullptr) {
                    if(const auto it = verify_prior_eager.find(n->name); it != verify_prior_eager.end() && it->second.size() == eager.size()) prior = &it->second;
                }
                for(size_t r = 0; r * width < eager.size(); r++) {
                    bool differs = false, matches_prior = prior != nullptr;
                    for(size_t c = 0; c < width && r * width + c < eager.size(); c++) {
                        const size_t k = r * width + c;
                        const double scale_k = std::max<double>(1e-6, std::fabs(eager[k]));
                        if(std::fabs((double)replayed[k] - (double)eager[k]) > 1e-3 * std::max(scale, 1e-6) || !std::isfinite(replayed[k])) {
                            differs = true; elems++;
                            if(replayed[k] == 0.0f) zeros++;
                        }
                        if(prior != nullptr && std::fabs((double)replayed[k] - (double)(*prior)[k]) > 1e-3 * std::max(scale, 1e-6)) matches_prior = false;
                        (void)scale_k;
                    }
                    if(differs) { rows++; first_row = std::min(first_row, r); last_row = std::max(last_row, r); if(matches_prior) stale_rows++; }
                }
                std::string readers;
                if(n != nullptr) {
                    for(int j = 0; j < graph->n_nodes; j++) {
                        for(int q = 0; q < GGML_MAX_SRC; q++) if(graph->nodes[j]->src[q] == n) readers += fmt::format(" {}:'{}'({})", j, graph->nodes[j]->name, ggml_op_name(graph->nodes[j]->op));
                    }
                }
                const ggml_tensor * src0 = n != nullptr ? n->src[0] : nullptr;
                const auto * src_meta = src0 != nullptr ? (const ggml_tensor_extra_metalium *)src0->extra : nullptr;
                const auto * own_meta = n != nullptr ? (const ggml_tensor_extra_metalium *)n->extra : nullptr;
                metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} {} {} detail: {} elements in {} rows ({}..{}) of {} differ, {} replayed as 0, {} rows equal the prior pass's eager ({}); src0 '{}' ({}) at {:#x} flags {:#x}; node at {:#x} flags {:#x}; readers{}",
                    graph_key, what, index, elems, rows, first_row == SIZE_MAX ? 0 : first_row, last_row, eager.size() / width, zeros, stale_rows,
                    prior != nullptr ? "compared" : "no prior", src0 ? src0->name : "-", src0 ? ggml_op_name(src0->op) : "-",
                    src_meta && src_meta->tensor && src_meta->tensor->storage_type() == ttnn::StorageType::DEVICE ? (uint64_t)src_meta->tensor->buffer()->address() : 0,
                    src0 ? src0->flags : 0,
                    own_meta && own_meta->tensor && own_meta->tensor->storage_type() == ttnn::StorageType::DEVICE ? (uint64_t)own_meta->tensor->buffer()->address() : 0,
                    n ? n->flags : 0, readers.empty() ? " none" : readers);
            }
            if(n != nullptr && (n->op == GGML_OP_DUP || n->op == GGML_OP_CPY || n->op == GGML_OP_CONT)) verify_prior_eager[n->name] = eager;
        };
        for(const auto & [i, replayed] : replay_values) {
            const ggml_tensor * n = graph->nodes[i];
            const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *)n->extra;
            compare(replayed, meta->tensor != nullptr ? debug_values(*meta->tensor) : std::vector<float>{}, "node", i, n);
        }
        int index = 0;
        for(auto & [written, before, after] : written_snapshots) {
            compare(after, debug_values(*written), "in-place", index++, nullptr);
        }
        metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} pass={} nodes={} compared={} in_place={} unselected_skipped={}", graph_key, state->passes,
            graph->n_nodes, replay_values.size(), written_snapshots.size(), verify_unselected);
        // The key again from the graph as it stands: a replay taken through recognise() never re-hashed it.
        std::vector<metalium_trace_node_props> props_now;
        metalium_trace_graph_props(graph, props_now);
        const uint64_t key_now = metalium_trace_props_hash(props_now);
        static uint64_t verified = 0, mismatched = 0;
        verified++;
        if(differing != 0 || key_now != graph_key) mismatched++;
        // Straight to stderr: a host's log callback may keep only errors (llama-bench's does). No " compared=" field: tests count
        // the debug line above by it, one per verified split.
        if(differing != 0 || key_now != graph_key) {
            fmt::println(stderr, "[trace verify  ] MISMATCH key={:016x} key_now={:016x} pass={} replay={} nodes={}: {} of {} compared differ, first {} | verified={} mismatched={}",
                graph_key, key_now, state->passes, state->replays, graph->n_nodes, differing, replay_values.size() + written_snapshots.size(),
                first_differing.empty() ? std::string("-") : first_differing, verified, mismatched);
        } else {
            fmt::println(stderr, "[trace verify  ] ok key={:016x} pass={} replay={} nodes={} values={} | verified={} mismatched={}",
                graph_key, state->passes, state->replays, graph->n_nodes, replay_values.size() + written_snapshots.size(), verified, mismatched);
        }
        verifying = false;
    }

    // A retained trace as the plan sees it: its command buffer and every released output it holds, once per buffer address, with
    // the references alive and how many are this state's own, so the plan counts a buffer as freed only when the evicted traces
    // hold the last references. Invariant: every persistent reference to a released output is a copy of the producer's shared_ptr,
    // so use_count() counts them; a second Tensor over the same buffer (a ttnn::reshape view) would be invisible and is never bound.
    ggml_metalium_trace_retained retained_entry(uint64_t key, const metalium_trace_exec_state & s) const {
        // Its command buffer and the placeholders of its reservation go with the trace whatever else it holds.
        ggml_metalium_trace_retained entry{key, s.last_used, s.trace_bytes + s.reserved_bytes, {}};
        std::unordered_map<const ttnn::Tensor*, uint32_t> own;   // Tensor object -> this state's references to it
        for(const auto & t : s.held) own[t.get()]++;
        for(const auto & t : s.node_tensors) own[t.get()]++;
        for(const metalium_trace_rebind & r : s.rebind_plan) own[r.tensor.get()]++;
        for(const auto & pin : s.pin_plan) own[pin.anchor.get()]++;
        std::unordered_set<const ttnn::Tensor*> seen;
        for(const std::shared_ptr<ttnn::Tensor> & t : s.held) {
            if(t == nullptr || t->storage_type() != ttnn::StorageType::DEVICE || !seen.insert(t.get()).second) continue;
            const uint64_t address = (uint64_t)t->buffer()->address();
            auto same = std::find_if(entry.buffers.begin(), entry.buffers.end(),
                [address](const ggml_metalium_trace_retained_buffer & b) { return b.address == address; });
            if(same == entry.buffers.end()) {
                entry.buffers.push_back({address, (uint64_t)t->buffer()->size(), (uint32_t)t.use_count(), own[t.get()]});
            } else {
                same->owners += (uint32_t)t.use_count();
                same->held += own[t.get()];
            }
        }
        return entry;
    }

    // The free DRAM as the plan sees it: total free bytes and the largest free block across banks. `freed` is what this plan's
    // evictions freed; the largest block stays (an eviction frees bytes, not a block).
    std::pair<uint64_t, uint64_t> free_dram(uint64_t freed) const {
        if(g_metalium_trace_plan_free_dram != 0) return { g_metalium_trace_plan_free_dram + freed, g_metalium_trace_plan_largest_free_block };
        const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        const uint64_t banks = mesh->num_dram_channels();
        return { (uint64_t)stats.total_free_bytes * banks, (uint64_t)stats.largest_free_block_bytes * banks };
    }

    // The step as the trace byte bound sees it: every other state that can still capture, at what its trace holds (captured) or
    // would hold (planned), whether it is a member of this graph's step, and whether it holds a standing tombstone.
    std::vector<ggml_metalium_trace_step_split> step_splits() const {
        std::vector<ggml_metalium_trace_step_split> splits;
        const std::unordered_set<uint64_t> * members = mapped ? &runtime->compute_batch.keys : nullptr;
        for(const auto & kv : runtime->trace_exec_states) {
            const metalium_trace_exec_state & s = kv.second;
            if(&s == state || s.capture_refused) continue;
            const uint64_t command = s.captured ? (uint64_t)s.trace_bytes
                : ggml_metalium_trace_command_bytes_estimate(s.n_nodes, g_metalium_captured_command_bytes, g_metalium_captured_command_nodes,
                    s.eager_programs, g_metalium_captured_command_programs);
            const uint64_t reserved = s.captured ? s.reserved_bytes : (g_metalium_trace_reserve_enabled ? s.planned_reservation() : 0);
            const bool member = members != nullptr ? members->count(kv.first) != 0 : s.last_used > previous_pass;
            splits.push_back({kv.first, s.last_used, s.captured, command, reserved, s.captured && s.replays > 0, member, s.tombstoned()});
        }
        return splits;
    }

    // plan_capture's read-only judgement of this capture at the key's planned figures: the step under the bound, then for a step
    // under it the room (held term, footprint, attention windows' block, kept room, allocator statistics, retained entries).
    // The decision is ggml_metalium_trace_capture_plan's.
    struct capture_judgement {
        uint64_t command_bytes = 0, temporaries = 0, planned_reserve = 0;
        ggml_metalium_trace_step_footprint step;
        bool prefix = false;                         // a capture of the step retained: judged on the retained set
        uint64_t judged = 0;
        ggml_metalium_trace_capture_footprint footprint{0, 0}, pass_footprint{0, 0};   // (0, 0): not judged for room
        uint64_t held_bytes = 0, held = 0, kept_free = 0, free_bytes = 0, largest_block = 0;
        uint64_t kept_room = 0, kept_results = 0;   // the two terms of kept_free
        ggml_metalium_trace_capture_decision decision;
        bool crosses_at_plan(uint64_t bound) const { return ggml_metalium_trace_step_crosses_at_plan(prefix, step, bound); }
    };
    capture_judgement judge_capture(const MetaliumReleaseScheduler * release, const std::vector<ggml_metalium_trace_step_split> & splits,
            uint64_t bound) {
        const tt::ARCH arch = mesh->arch();
        const uint64_t banks = mesh->num_dram_channels();
        const auto bytes_of = [&](const ggml_tensor * t) { return metalium_estimated_device_bytes(t, banks, ggml2tt_type(t->type, arch)); };
        if(state->result_bytes == 0) {
            for(int i = 0; i < graph->n_nodes; i++) {
                const ggml_tensor * node = graph->nodes[i];
                if(!metalium_reorder_materializes(node, nullptr)) continue;
                const uint64_t bytes = bytes_of(node);
                state->result_bytes += bytes;
                state->largest_result_bytes = std::max(state->largest_result_bytes, bytes);
            }
            state->result_bytes = std::max<uint64_t>(state->result_bytes, 1);
        }
        capture_judgement j;
        j.command_bytes = ggml_metalium_trace_command_bytes_estimate(graph->n_nodes, g_metalium_captured_command_bytes,
            g_metalium_captured_command_nodes, state->eager_programs, g_metalium_captured_command_programs);
        j.temporaries = g_metalium_trace_reserve_enabled ? state->eager_hazard_bytes : 0;
        // The reservation term against the bound: the prediction of what the capture's reservation keeps where the latest eager log
        // was reproduced, else the merged ranges (also the DRAM plan's temporaries term).
        j.planned_reserve = g_metalium_trace_reserve_enabled ? state->planned_reservation() : 0;
        // The step under the trace byte bound: with a capture of the step retained, the retained set; else the prediction.
        j.prefix = ggml_metalium_trace_step_has_prefix(splits, previous_pass);
        j.step = ggml_metalium_trace_step_bytes(splits, previous_pass, j.command_bytes, j.planned_reserve);
        j.judged = j.prefix ? j.step.measured : j.step.total;
        // The held term, footprint, allocator statistics and retained entries are built only for a step under the bound, the
        // entries only for a plan short of room.
        std::vector<ggml_metalium_trace_retained> retained;
        if(j.judged <= bound) {
            uint64_t freed_inside_bytes = 0, held_inside_bytes = 0;
            if(release != nullptr) {
                std::unordered_set<const ggml_tensor*> releasable;
                for(const auto & item : release->final_release_at) releasable.insert(item.second.begin(), item.second.end());
                // Results released inside this graph that a capture frees are in the temporaries term; those a node outside reads are held.
                std::unordered_set<const ggml_tensor*> freed_inside, held_inside;
                for(int i = 0; g_metalium_trace_reserve_enabled && i < graph->n_nodes; i++) {
                    const auto at = release->final_release_at.find(graph->nodes[i]);
                    if(at == release->final_release_at.end()) continue;
                    for(const ggml_tensor * t : at->second) {
                        if(read_outside.count(t) != 0) held_inside.insert(t);
                        else if(releasable.erase(t) != 0) freed_inside.insert(t);
                    }
                }
                for(int i = 0; i < graph->n_nodes; i++) {
                    const ggml_tensor * node = graph->nodes[i];
                    if(!metalium_reorder_materializes(node, nullptr)) continue;
                    if(releasable.count(node) != 0) {
                        j.held_bytes += bytes_of(node);
                        if(held_inside.count(node) != 0) held_inside_bytes += bytes_of(node);
                    } else if(freed_inside.count(node) != 0) {
                        freed_inside_bytes += bytes_of(node);
                    }
                }
            }
            if(release == nullptr && shadow_releases != nullptr) {
                std::unordered_set<const ggml_tensor *> released;
                for(const auto & item : *shadow_releases) released.insert(item.second.begin(), item.second.end());
                for(int i = 0; i < graph->n_nodes; i++) {
                    const ggml_tensor * node = graph->nodes[i];
                    if(metalium_reorder_materializes(node, nullptr) && released.count(node) != 0) freed_inside_bytes += bytes_of(node);
                }
            }
            j.held = ggml_metalium_trace_capture_held_bytes(j.held_bytes, held_inside_bytes, state->eager_released_held_bytes);
            j.footprint = ggml_metalium_trace_capture_footprint_for(j.held, state->largest_result_bytes, j.command_bytes, j.temporaries,
                g_metalium_trace_reserve_enabled ? state->eager_largest_temporary : 0);
            j.pass_footprint = ggml_metalium_trace_capture_footprint_for(j.held, state->largest_result_bytes, /*command_bytes*/0, j.temporaries,
                g_metalium_trace_reserve_enabled ? state->eager_largest_temporary : 0);
            // A prefill attention node allocates its K and V windows together: the capture needs them in one block or in two that each
            // hold the larger (metalium_attention_windows_fit), so a cut-up free list is evicted for or the capture refused before the
            // pass asks the allocator.
            uint64_t largest_now = 0;   // per bank, read once for the graph's attention nodes
            for(int i = 0; i < graph->n_nodes; i++) {
                const auto [kb, vb] = metalium_attention_window_spans(graph->nodes[i], arch, banks);
                if(std::max(kb, vb) == 0) continue;
                if(largest_now == 0 && g_metalium_trace_plan_free_dram == 0) {
                    largest_now = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).largest_free_block_bytes;
                }
                const bool two_blocks = g_metalium_trace_plan_free_dram == 0 && largest_now < kb + vb &&
                    metalium_attention_windows_fit(mesh, kb, vb, largest_now);
                const uint64_t windows = (two_blocks ? std::max(kb, vb) : kb + vb) * banks;
                j.footprint.largest = std::max(j.footprint.largest, windows);
                j.pass_footprint.largest = std::max(j.pass_footprint.largest, windows);
            }
            // A retained trace keeps every result bound for its replays while the next step runs: the capture leaves that step's planned room free.
            j.kept_room = metalium_graph_footprint_peak(mesh, /*released*/true);
            j.kept_results = state->result_bytes - j.held_bytes - freed_inside_bytes;
            j.kept_free = j.kept_room + j.kept_results;
            std::tie(j.free_bytes, j.largest_block) = free_dram(0);
            if(j.footprint.planned + j.kept_free > j.free_bytes) {
                for(const auto & kv : runtime->trace_exec_states) {
                    if(kv.second.captured && &kv.second != state) retained.push_back(retained_entry(kv.first, kv.second));
                }
            }
        }
        j.decision = ggml_metalium_trace_capture_plan(j.footprint.planned, j.footprint.largest, j.free_bytes, j.largest_block, previous_pass,
            std::move(retained), j.judged, bound, j.kept_free);
        return j;
    }

    // Plan this capture pass's footprint and make room for it (compute-policy.hpp, "Trace capture planning"). A key whose step was
    // measured over the trace byte bound is refused while its tombstone stands; a bound change or a vanished key lifts it. Then the
    // step is judged against GGML_METALIUM_TRACE_MAX_BYTES (a refused split runs eagerly), then the room: stale retained traces are
    // evicted least recently used first until the largest allocation fits the largest free block and the free DRAM covers the
    // shortfall; with nothing stale left the pass is refused and asks again next pass. `release` is the step's release schedule,
    // null when this graph runs without one. The graph is not analyzed yet, so an inert node counts as a result (a small over-estimate).
    bool plan_capture(const MetaliumReleaseScheduler * release) {
        const uint64_t banks = mesh->num_dram_channels();
        g_metalium_trace_last_plan_programs = state->eager_programs;
        const uint64_t bound = trace_bytes_bound();
        std::vector<ggml_metalium_trace_step_split> splits = step_splits();
        if(state->tombstone != nullptr) {
            if(state->tombstoned()) {
                if(ggml_metalium_trace_tombstone_holds(*state->tombstone, bound, splits, previous_pass, graph_key)) {
                    // The hooks read the crossing's figures: no footprint (the room was not judged), the step as measured.
                    footprint = {0, 0};
                    g_metalium_trace_last_plan_bytes = 0;
                    g_metalium_trace_last_plan_largest = 0;
                    g_metalium_trace_last_plan_kept_free = 0;
                    g_metalium_trace_last_step_total = state->tombstone->measured + state->tombstone->predicted;
                    g_metalium_trace_last_step_command = 0;
                    g_metalium_trace_last_step_reserved = 0;
                    count_refusal();
                    report_tombstone_refusal();
                    return false;
                }
                // One lift per record: the other keys of the step drop it at their next plan, and this plan charges them again so the step is judged whole.
                state->tombstone->lifted = true;
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} ({} nodes): the tombstone of its step is lifted ({}); the step's {} splits plan again",
                    graph_key, graph->n_nodes, bound != state->tombstone->bound ? "the bound changed" : "a key the step was measured with is gone",
                    state->tombstone->refuse.size());
                splits = step_splits();
            }
            state->tombstone_history = std::move(state->tombstone);   // the record's keys feed the step's next record
            state->tombstone.reset();
            state->refusal_reported = nullptr;
        }
        plan_from_live();
        capture_judgement j = judge_capture(release, splits, bound);
        const uint64_t command_bytes = j.command_bytes, temporaries = j.temporaries, judged = j.judged, held = j.held;
        planned_reserve = j.planned_reserve;
        planned_command = command_bytes;
        step = j.step;
        g_metalium_trace_last_step_total = step.total;
        g_metalium_trace_last_step_command = step.command;
        g_metalium_trace_last_step_reserved = step.reserved;
        if(j.crosses_at_plan(bound)) {
            // The retained set is over the bound with a capture of this step in it: the same release and tombstone as
            // a measured crossing at a capture (tombstone_step), this key refused as one of the step.
            tombstone_step(std::make_shared<ggml_metalium_trace_step_tombstone>(
                ggml_metalium_trace_step_tombstone_for(splits, previous_pass, bound, graph_key, command_bytes, planned_reserve, /*captured*/false)), /*own_capture*/false);
            footprint = {0, 0};
            g_metalium_trace_last_plan_bytes = 0;
            g_metalium_trace_last_plan_largest = 0;
            g_metalium_trace_last_plan_kept_free = 0;
            count_refusal();
            report_tombstone_refusal();
            return false;
        }
        if(judged <= bound) state->held_bytes = j.held_bytes;
        footprint = j.footprint;
        pass_footprint = j.pass_footprint;
        const uint64_t kept_free = j.kept_free;
        uint64_t free_bytes = j.free_bytes, largest_block = j.largest_block;
        std::vector<ggml_metalium_trace_retained> retained;
        g_metalium_trace_last_plan_bytes = footprint.planned;     // (0, 0) for a plan the bound refused before the room
        g_metalium_trace_last_plan_largest = footprint.largest;
        g_metalium_trace_last_plan_kept_free = kept_free;
        using outcome = ggml_metalium_trace_capture_decision::outcome;
        ggml_metalium_trace_capture_decision decision = std::move(j.decision);
        if(decision.what == outcome::refuse && decision.reason == GGML_METALIUM_TRACE_REFUSAL_BLOCK) {
            // The block: this runtime's stale retained traces go, least recently used first, until it fits or none is left; then the room
            // is decided on what is left.
            ggml_metalium_dram_request block;
            block.bytes = footprint.largest;
            block.banks = (uint32_t)banks;
            block.per_bank = (footprint.largest + banks - 1) / banks;
            const oom_eviction evicted = evict_for_request(block, metalium_eviction_asker::plan, /*reserve*/0, /*again*/false);
            if(evicted.traces != 0) {
                std::tie(free_bytes, largest_block) = free_dram(0);
                metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: capturing key {:016x} ({} nodes): its largest allocation needs a block of {} MB per bank, the largest free was {} MB; evicted {} stale retained traces, the largest free block is now {} MB per bank",
                    graph_key, graph->n_nodes, block.per_bank >> 20, evicted.largest_before >> 20, evicted.traces, evicted.largest_after >> 20);
                retained.clear();
                if(footprint.planned + kept_free > free_bytes) {
                    for(const auto & kv : runtime->trace_exec_states) {
                        if(kv.second.captured && &kv.second != state) retained.push_back(retained_entry(kv.first, kv.second));
                    }
                }
                decision = ggml_metalium_trace_capture_plan(
                    footprint.planned, footprint.largest, free_bytes, largest_block, previous_pass, std::move(retained), judged, bound,
                    kept_free);
            }
        }
        if(decision.what == outcome::evict_then_capture) {
            tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of an evicted trace may still be queued
            for(const uint64_t key : decision.evict) metalium_trace_evict(mesh, runtime, runtime->trace_exec_states.find(key));
            runtime->evicted_traces += decision.evict.size();
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: capturing key {:016x} ({} nodes) needs {} MB beside {} MB kept free with {} MB free; evicted {} retained traces ({} MB)",
                graph_key, graph->n_nodes, footprint.planned >> 20, kept_free >> 20, free_bytes >> 20, decision.evict.size(), decision.freed_bytes >> 20);
            std::tie(free_bytes, largest_block) = free_dram(decision.freed_bytes);
            if(footprint.planned + kept_free <= free_bytes && footprint.largest <= largest_block) {
                decision.what = outcome::capture;
            } else {
                decision.what = outcome::refuse;
                decision.reason = "the traces evicted did not make the room planned";
            }
        }
        state->room_lent = false;
        if(decision.what == outcome::refuse && decision.reason != GGML_METALIUM_TRACE_REFUSAL_STEP_BOUND && !runtime->room_lending_off &&
           ggml_metalium_trace_room_lend({footprint.planned, footprint.largest, j.kept_room, j.kept_results, free_bytes, largest_block, bound})) {
            decision.what = outcome::capture;
            state->room_lent = true;
            static size_t lent_lines = 0;   // log only the first few
            if(lent_lines < 4) {
                lent_lines++;
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capturing key {:016x} ({} nodes) on lent room: it needs {} MB and keeps {} MB of results bound, the planned room of {} MB is not free beside it ({} MB free); a step short of its room evicts it",
                    graph_key, graph->n_nodes, footprint.planned >> 20, j.kept_results >> 20, j.kept_room >> 20, free_bytes >> 20);
            }
        }
        if(decision.what == outcome::capture) {
            if(!seat_slot()) return false;   // counted and said there
            // The measured delta of the [trace-mem captured] line starts here: after the evictions, before the pass allocates.
            if(g_debug_flags.print_trace_mem) {
                uint64_t held_by_slot = slot.placeholder != nullptr ? (uint64_t)slot.placeholder->size() : 0;
                for(const auto & fence : slot.fences) held_by_slot += fence->size();
                dram_allocated_before = ggml_metalium_dram_allocated(mesh) - held_by_slot;
            }
            return true;
        }
        count_refusal();
        if(state->refusal_reported == nullptr || std::strcmp(state->refusal_reported, decision.reason) != 0) {
            state->refusal_reported = decision.reason;
            if(decision.reason == GGML_METALIUM_TRACE_REFUSAL_STEP_BOUND) {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: not capturing key {:016x} ({} nodes) this pass: {}; its step's {} splits would hold {} MB ({} MB of command buffers and {} MB reserved for the temporaries their captures free; this split {} MB + {} MB) against GGML_METALIUM_TRACE_MAX_BYTES = {} MB; running it eagerly",
                    graph_key, graph->n_nodes, decision.reason, step.splits, step.total >> 20, step.command >> 20, step.reserved >> 20,
                    command_bytes >> 20, planned_reserve >> 20, bound >> 20);
            } else {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: not capturing key {:016x} ({} nodes) this pass: {}; it needs {} MB (the largest allocation {} MB, results {} MB, held {} MB of which {} MB measured on its eager pass, temporaries {} MB) beside {} MB kept free (the release schedule's planned room and the results it keeps bound) and the device has {} MB free in blocks of at most {} MB; running it eagerly",
                    graph_key, graph->n_nodes, decision.reason, footprint.planned >> 20, footprint.largest >> 20, state->result_bytes >> 20,
                    held >> 20, state->eager_released_held_bytes >> 20, temporaries >> 20, kept_free >> 20, free_bytes >> 20, largest_block >> 20);
                static bool warned = false;
                if(!warned) {
                    warned = true;
                    metalium_log(GGML_LOG_LEVEL_WARN, "Metalium: too little free DRAM to record a step ({} MB beside {} MB kept free, {} MB are free): it runs op by op, several times slower. A shorter context (-c) or a smaller -ub makes room",
                        footprint.planned >> 20, kept_free >> 20, free_bytes >> 20);
                }
            }
        }
        return false;
    }

    // What the captures so far say of this key's command buffer.
    ggml_metalium_trace_command_history command_history() const {
        ggml_metalium_trace_command_history history;
        history.own = state->last_command_bytes;
        if(const auto family = g_metalium_command_families.find({mesh, (uint64_t)graph->n_nodes, state->eager_programs});
           family != g_metalium_command_families.end()) {
            history.family = family->second;
        }
        history.per_program = g_metalium_captured_command_per_program;
        return history;
    }

    // Whether a capture of this graph seats a command buffer slot: the slot on, tt-metal's trace region dynamic.
    bool slot_seated() const {
        if(!g_metalium_trace_slot_enabled) return false;
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        const auto cache = g_metalium_program_caches.find(mesh);
        return cache != g_metalium_program_caches.end() && cache->second.dynamic_trace_region;
    }

    // The capture as the prediction models it: the command buffer as seat_slot bounds it, in the slot where one sits.
    ggml_metalium_trace_capture_model capture_model() const {
        ggml_metalium_trace_capture_model model;
        model.command_bytes = ggml_metalium_trace_slot_bytes(command_history(), graph->n_nodes, state->eager_programs, mesh->num_dram_channels());
        model.slot_bytes = slot_seated() ? model.command_bytes : 0;
        model.live_mark = live_trace_mark();
        return model;
    }

    // The highest mark of the traces captured on the mesh, this key's own excluded.
    uint64_t live_trace_mark() const {
        uint64_t mark = 0;
        for(const MetaliumBackendRuntime * owner : g_metalium_runtimes) {
            if(owner->mesh != mesh) continue;
            for(const auto & [key, s] : owner->trace_exec_states) {
                if(s.captured && &s != state) mark = std::max(mark, s.dram_high_water_mark);
            }
        }
        return mark;
    }

    // Seat this capture's command buffer slot before it begins (compute-policy.hpp, "Trace command buffer slot"), against the
    // highest mark of every captured trace on the mesh and the plan's footprint without the command buffer. An invalid seat
    // evicts retained traces before begin, highest mark first, never this runtime's live traces nor the trace whose capture
    // evicted this key (so the two never evict each other in turn). With nothing left to evict the pass is refused, runs eagerly
    // and plans again next pass: false. A placement elsewhere than the seat gives the slot up for the pass. True otherwise,
    // and with the slot off or with tt-metal's own trace region.
    bool seat_slot() {
        slot = {};
        window = {};
        if(!slot_seated()) return true;
        const uint64_t banks = mesh->num_dram_channels();
        uint64_t bytes = ggml_metalium_trace_slot_bytes(command_history(), graph->n_nodes, state->eager_programs, banks);
        if(g_metalium_test_trace_slot_bytes != 0) bytes = std::exchange(g_metalium_test_trace_slot_bytes, 0);   // the test hook's, for one seat
        const uint64_t pass_bytes = (pass_footprint.planned + banks - 1) / banks;
        const uint64_t pass_largest = std::max((pass_footprint.largest + banks - 1) / banks, state->slot_refused_block);
        std::vector<MetaliumBackendRuntime *> owners{runtime};
        for(MetaliumBackendRuntime * owner : g_metalium_runtimes) {
            if(owner->mesh == mesh && owner != runtime) owners.push_back(owner);
        }
        std::optional<std::pair<const MetaliumBackendRuntime *, uint64_t>> evictor;
        if(const auto it = runtime->overlap_evicted_by.find(graph_key); it != runtime->overlap_evicted_by.end()) evictor = it->second;
        ggml_metalium_trace_slot_obstacle first = ggml_metalium_trace_slot_obstacle::none;
        size_t evicted = 0;
        uint64_t evicted_bytes = 0;
        std::string keys;
        for(;;) {
            uint64_t live_mark = 0;
            std::vector<ggml_metalium_trace_slot_candidate> candidates;
            for(size_t o = 0; o < owners.size(); o++) {
                for(const auto & [key, s] : owners[o]->trace_exec_states) {
                    if(!s.captured || &s == state) continue;
                    live_mark = std::max(live_mark, s.dram_high_water_mark);
                    const bool live = owners[o] == runtime && ggml_metalium_trace_retained_is_live(s.last_used, previous_pass);
                    const bool evicted_this_key = evictor.has_value() && evictor->first == owners[o] && evictor->second == key;
                    if(!live && !evicted_this_key) candidates.push_back({key, s.dram_high_water_mark, o, s.last_used});
                }
            }
            const ggml_metalium_trace_slot_seat seat =
                ggml_metalium_trace_slot_seat_for(metalium_dram_free_blocks(mesh), bytes, live_mark, pass_bytes, pass_largest);
            if(seat.obstacle == ggml_metalium_trace_slot_obstacle::none) {
                if(evicted != 0) {
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capturing key {:016x} ({} nodes): {}; evicted {} retained traces ({} B of command buffers and reservations:{}) before the capture began, the slot of {} B per bank is at {}",
                        graph_key, graph->n_nodes, ggml_metalium_trace_slot_obstacle_text(first), evicted, evicted_bytes, keys, bytes, seat.slot.begin);
                }
                slot = metalium_trace_slot_place(mesh, seat, (uint32_t)banks);
                if(!slot.failure.empty()) {
                    runtime->slot_misses++;
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capture of key {:016x} ({} nodes): its command buffer slot was not placed ({}); capturing without it",
                        graph_key, graph->n_nodes, slot.failure);
                    slot = {};
                    return true;
                }
                window.live_mark = live_mark;
                window.slot_bytes = bytes;
                window.slot_begin = seat.slot.begin;
                window.fences = seat.fences.size();
                if(metalium_trace_reserve_debug()) {
                    metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} seat: slot {:#x}-{:#x} ({} B a bank), live mark {:#x}, {} fences",
                        graph_key, seat.slot.begin, seat.slot.end, bytes, live_mark, seat.fences.size());
                    for(const ggml_metalium_dram_range & f : seat.fences) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   fence {:#x}-{:#x}", f.begin, f.end);
                }
                return true;
            }
            if(first == ggml_metalium_trace_slot_obstacle::none) first = seat.obstacle;
            const auto victim = ggml_metalium_trace_slot_victim(candidates.begin(), candidates.end());
            if(victim == candidates.end()) {
                count_refusal();
                runtime->slot_refusals++;
                const char * reason = ggml_metalium_trace_slot_obstacle_text(seat.obstacle);
                if(state->refusal_reported == nullptr || std::strcmp(state->refusal_reported, reason) != 0) {
                    state->refusal_reported = reason;
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: not capturing key {:016x} ({} nodes) this pass: {} (a slot of {} B per bank at {}, the highest live mark {}, {} B per bank free under it in blocks of at most {} B against the pass's {} B and largest {} B{}), and no retained trace that may go is left{}; running it eagerly",
                        graph_key, graph->n_nodes, reason, bytes, seat.slot.begin, live_mark, seat.free_below, seat.largest_below, pass_bytes, pass_largest,
                        state->slot_refused_block != 0 && pass_largest == state->slot_refused_block ? ", the block a capture of it ran out of under its slot" : "",
                        evicted != 0 ? fmt::format(" after {} were evicted", evicted) : std::string());
                }
                return false;
            }
            if(evicted == 0) tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of a victim may still be queued
            MetaliumBackendRuntime * owner = owners[victim->owner];
            const auto it = owner->trace_exec_states.find(victim->key);
            evicted_bytes += it->second.trace_bytes + it->second.reserved_bytes;
            if(evicted < 4) keys += fmt::format(" {:016x}", victim->key);
            else if(evicted == 4) keys += " ...";
            evicted++;
            owner->slot_evictions++;
            metalium_trace_evict(mesh, owner, it);
            owner->overlap_evicted_by[victim->key] = {runtime, graph_key};
        }
    }

    // The activation-release schedule frees `tensor` after its last reader in this pass. With the reservation on, a result whose
    // every device handle is a DRAM buffer this pass allocated and that no node outside the graph reads is a temporary of the
    // pass: freed and logged as freed, which a capture's reservation keeps and an eager pass's log predicts. Any other release
    // (an earlier split's result, one read outside the graph, a host tensor, every release with GGML_METALIUM_TRACE_RESERVE=0)
    // is held by a capture (hold_released) and logged as released. A ttnn view owns no buffer and is a temporary only with
    // GGML_METALIUM_TRACE_RELEASE_VIEWS=1; holding it holds its root's buffer, which is the one counted.
    void release(ggml_tensor * tensor) {
        ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *)tensor->extra;
        if(meta == nullptr) return;
        // a result held head-major (attn_heads_rope) is released as the result it is; a materialized copy goes with it
        if(meta->heads_major != nullptr) {
            if(meta->tensor == nullptr) meta->tensor = std::move(meta->heads_major);
            meta->heads_major.reset();
        }
        // held token rows (hc_rows_held) are released as the result they are; a materialized copy goes with them
        if(meta->streams_rows != nullptr) {
            if(meta->tensor == nullptr) meta->tensor = std::move(meta->streams_rows);
            meta->streams_rows.reset();
        }
        const auto allocated_here = [this](const std::shared_ptr<ttnn::Tensor> & t) {
            if(t == nullptr) return true;
            if(t->storage_type() != ttnn::StorageType::DEVICE || !t->is_allocated()) return false;
            const tt::tt_metal::Buffer * buffer = t->mesh_buffer().get_backing_buffer();
            if(buffer == nullptr && metalium_trace_release_views_on(mesh, false)) {
                try {
                    buffer = t->device_storage().get_root_mesh_buffer().get_backing_buffer();
                } catch(const std::exception &) {
                    return false;
                }
                const bool freed = buffer != nullptr && allocation_log.live.count(buffer) != 0;
                if(freed) metalium_trace_release_views_on(mesh, true);
                return freed;
            }
            return buffer != nullptr && allocation_log.live.count(buffer) != 0;
        };
        const auto count_held = [this](const std::shared_ptr<ttnn::Tensor> & t) {
            if(t == nullptr || t->storage_type() != ttnn::StorageType::DEVICE || !t->is_allocated()) return;
            const tt::tt_metal::Buffer * buffer = t->mesh_buffer().get_backing_buffer();
            if(buffer == nullptr) {
                try {
                    buffer = t->device_storage().get_root_mesh_buffer().get_backing_buffer();
                } catch(const std::exception &) {
                    return;   // the root was deallocated under the view: nothing held
                }
            }
            allocation_log.count_release(buffer);
        };
        const bool temporary = g_metalium_trace_reserve_enabled && allocation_log.pushed && read_outside.count(tensor) == 0
            && (meta->tensor != nullptr || meta->row_folded != nullptr)
            && allocated_here(meta->tensor) && allocated_here(meta->row_folded);
        if(!temporary) {
            hold_released(tensor);
            hold_warmup_l1(tensor);
            if(capture_releases.count(tensor) != 0) {
                const uint64_t counted_before = allocation_log.released_bytes;
                count_held(meta->tensor);
                count_held(meta->row_folded);
                if(metalium_trace_reserve_debug() && allocation_log.released_bytes != counted_before) {
                    const bool view = meta->tensor != nullptr && meta->tensor->storage_type() == ttnn::StorageType::DEVICE &&
                        meta->tensor->is_allocated() && meta->tensor->mesh_buffer().get_backing_buffer() == nullptr;
                    metalium_log(GGML_LOG_LEVEL_INFO, "[trace-held] key {:016x} {} pass: '{}' ({}) holds {} B per bank: {}",
                        graph_key, capturing ? "capture" : "eager", tensor->name, ggml_op_name(tensor->op),
                        allocation_log.released_bytes - counted_before,
                        read_outside.count(tensor) != 0 ? "read outside the graph"
                            : view ? "a view of another buffer" : "a buffer the pass did not allocate");
                }
            }
            allocation_log.release_scope(true);
        }
        meta->tensor.reset();
        meta->row_folded.reset();
        if(!temporary) allocation_log.release_scope(false);
    }

    // An eager pass ran with the allocation log on: the log comes off, and the merged ranges the pass allocated and freed, scaled
    // by the allocator's bank count, raise the state's figure when larger (the temporaries and reservation a capture of this key
    // is planned with; a prediction that only rises across the key's eager passes). The programs the pass enqueued replace the
    // key's count, the command estimate its capture is planned with.
    void record_eager_log() {
        if(!allocation_log.pushed) return;
        log_allocations(false);
        state->eager_programs = allocation_log.programs;
        const uint64_t banks = mesh->num_dram_channels();
        hazard_bytes = ggml_metalium_dram_ranges_bytes(ggml_metalium_dram_ranges_merge(allocation_log.freed)) * banks;
        state->eager_hazard_bytes = std::max(state->eager_hazard_bytes, hazard_bytes);
        state->eager_largest_temporary = std::max(state->eager_largest_temporary, ggml_metalium_dram_largest_range(allocation_log.freed) * banks);
        state->eager_released_held_bytes = std::max(state->eager_released_held_bytes, allocation_log.released_bytes * banks);
        g_metalium_trace_eager_held_largest = std::max<size_t>(g_metalium_trace_eager_held_largest, allocation_log.released_bytes * banks);
        predict_reserve(banks);
        state->logged_eager_passes++;
        if(metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} eager pass: {} live, {} freed ({} bytes merged, {} bytes summed; the capture's planned reservation {}), {} bytes a capture holds at the schedule's releases, {} bytes per bank freed that were allocated before the pass",
                graph_key, allocation_log.live.size(), allocation_log.freed.size(), hazard_bytes,
                ggml_metalium_dram_ranges_bytes(allocation_log.freed) * banks, state->planned_reservation(),
                allocation_log.released_bytes * banks, ggml_metalium_dram_ranges_bytes(allocation_log.freed_before));
        }
    }

    // The reservation a capture of this key will keep (compute-policy.hpp, "Trace reservation prediction"): this eager pass's
    // log replayed from the free blocks at its push, with the slot seat_slot would seat and the command buffer the close
    // places. A log the model reproduces sets the prediction; one it does not leaves the merged figure charged.
    void predict_reserve(uint64_t banks) {
        if(log_free_at_start.empty() || log_alignment == 0) return;
        const ggml_metalium_trace_reserve_prediction p =
            ggml_metalium_trace_predict_reserve(log_free_at_start, log_alignment, allocation_log.events, capture_model());
        state->plan_events = allocation_log.events;   // replayed again against the live free list at the capture
        state->plan_free_at_start = log_free_at_start;
        state->plan_alignment = log_alignment;
        log_free_at_start.clear();
        if(g_metalium_test_trace_unpredicted) {
            state->reserve_predicted = false;
            return;
        }
        if(p.reproduced && p.steady && p.capture_placed) {
            state->reserve_predicted = true;
            state->predicted_reserve_bytes = std::max(state->predicted_reserve_bytes, p.reserve_bytes * banks);
            if(metalium_trace_reserve_debug()) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} predicted: the capture keeps {} bytes of {} merged (the eager pass's {} merged); charged {}",
                    graph_key, p.reserve_bytes * banks, p.hazard_bytes * banks, p.eager_hazard_bytes * banks, state->predicted_reserve_bytes);
            }
            return;
        }
        state->reserve_predicted = false;
        if(p.reproduced && !p.steady) {
            // a key's first pass, a node whose result no free of the next pass stands for, or a tie: the merged ranges stand (conservative)
            if(metalium_trace_reserve_debug()) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} not steady: {} results unmatched{}; the merged ranges are charged, {}",
                    graph_key, p.unmatched, p.tie ? ", a tie" : "", state->eager_hazard_bytes);
            }
            return;
        }
        if(!state->reserve_unreproduced_reported) {
            state->reserve_unreproduced_reported = true;
            if(!p.reproduced && p.mismatch < allocation_log.events.size()) {
                const ggml_metalium_trace_alloc_event & e = allocation_log.events[p.mismatch];
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} ({} nodes): the allocator's model does not reproduce its eager pass (allocation {} of {} at {:#x}, {} B per bank, modelled at {:#x}); its reservation is charged at the merged ranges, {} MB",
                    graph_key, graph->n_nodes, p.mismatch, allocation_log.events.size(), e.range.begin, e.range.size(), p.modelled, state->eager_hazard_bytes >> 20);
            } else {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} ({} nodes): the modelled capture of its eager pass does not place every allocation; its reservation is charged at the merged ranges, {} MB",
                    graph_key, graph->n_nodes, state->eager_hazard_bytes >> 20);
            }
        }
    }

    // A key whose first eager pass logged for the prediction left none runs one more eager pass before its capture where the
    // plan, judged read-only at its merged ranges, would not capture it now: a deferral, never a refusal. A key never defers
    // when it holds a tombstone record or when its step crosses the bound at its plan, since another eager pass changes neither.
    // The deferred pass needs its own largest allocation in one free block, so stale retained traces go first, least recently
    // used first, as plan_capture evicts for the block.
    bool defers_to_steady_pass(const MetaliumReleaseScheduler * release) {
        if(!g_metalium_trace_reserve_enabled) return false;
        const uint64_t bound = trace_bytes_bound();
        std::optional<capture_judgement> judged;
        const bool waits = ggml_metalium_trace_capture_waits_for_steady_pass(state->tombstone != nullptr, state->reserve_predicted,
            state->logged_eager_passes, [&] {
                judged = judge_capture(release, step_splits(), bound);
                return judged->decision;
            });
        const bool crossing = judged && judged->crosses_at_plan(bound);
        const bool defers = waits && !crossing;
        if(judged && metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} its first eager pass left no prediction: {}", graph_key, crossing
                ? "no deferral: its step's retained set is over the bound; the plan releases and tombstones the step"
                : defers ? "one more eager pass before its capture, the plan does not admit its merged ranges now"
                : "captured at its merged ranges, the plan admits them");
        }
        if(!defers) return false;
        runtime->deferred_captures++;
        state->deferrals++;
        if(judged->pass_footprint.largest > judged->largest_block) {
            const uint64_t banks = mesh->num_dram_channels();
            ggml_metalium_dram_request block;
            block.bytes = judged->pass_footprint.largest;
            block.banks = (uint32_t)banks;
            block.per_bank = (judged->pass_footprint.largest + banks - 1) / banks;
            const oom_eviction evicted = evict_for_request(block, metalium_eviction_asker::plan, /*reserve*/0, /*again*/false);
            if(evicted.traces != 0) {
                metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: key {:016x} ({} nodes) runs one more eager pass before its capture: its largest allocation needs a block of {} MB per bank, the largest free was {} MB; evicted {} stale retained traces, the largest free block is now {} MB per bank",
                    graph_key, graph->n_nodes, block.per_bank >> 20, evicted.largest_before >> 20, evicted.traces, evicted.largest_after >> 20);
            }
        }
        return true;
    }

    // The capture's reservation planned from the allocator's free blocks as they are at the capture's start, with the key's last
    // logged eager pass replayed against them: the allocator can move what is free between that pass's end and this start.
    // A steady pass replaces the prediction (never below a released trace's measured reservation); otherwise the eager plan stands.
    void plan_from_live() {
        if(!g_metalium_trace_reserve_enabled || state->plan_events.empty() || state->plan_alignment == 0) return;
        const uint64_t banks = mesh->num_dram_channels();
        const std::vector<ggml_metalium_dram_range> live = metalium_dram_free_blocks(mesh);
        const ggml_metalium_trace_reserve_prediction p = ggml_metalium_trace_predict_reserve(
            state->plan_free_at_start, state->plan_alignment, state->plan_events, capture_model(), &live);
        if(!p.reproduced || !p.steady || !p.capture_placed) return;
        const uint64_t before = state->planned_reservation();
        state->reserve_predicted = true;
        state->predicted_reserve_bytes = std::max(p.reserve_bytes * banks, state->measured_reserve_bytes);
        if(metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x} planned from the live free list: the capture keeps {} bytes (the eager end state's plan {})",
                graph_key, state->predicted_reserve_bytes, before);
        }
    }

    // A pass whose capture was planned and refused: the runtime's count and the key's.
    void count_refusal() {
        runtime->refused_captures++;
        state->refusals++;
    }

    // One line per key for a tombstoned key's refusal, with the crossing's figures; a key lifted and tombstoned again reports again.
    void report_tombstone_refusal() {
        const ggml_metalium_trace_step_tombstone & t = *state->tombstone;
        if(state->refusal_reported == GGML_METALIUM_TRACE_REFUSAL_STEP_MEASURED) return;
        state->refusal_reported = GGML_METALIUM_TRACE_REFUSAL_STEP_MEASURED;
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: not capturing key {:016x} ({} nodes) this pass: refused: step measured {} MB retained over the bound {} MB"
            " ({} MB more predicted for its splits not captured; its step's {} splits, {} captured traces released; GGML_METALIUM_TRACE_MAX_BYTES); running it eagerly",
            graph_key, graph->n_nodes, t.measured >> 20, t.bound >> 20, t.predicted >> 20, t.splits, t.release.size());
    }

    // A released trace's state, cleared: the trace is gone (or about to go), the key's anchors, held outputs, node tensors and
    // reservation with it. Common to give_back, refuse_capture, abandon_capture and tombstone_step.
    static void clear_trace(metalium_trace_exec_state & s) {
        s.captured = false;
        s.l1_empty_at_capture = false;
        s.l1_freed = false;
        s.trace_bytes = 0;
        s.replays = 0;
        s.pin_plan.clear();
        s.held.clear();
        s.readback_rows.clear();
        s.node_tensors.clear();
        s.rebind_plan.clear();
        s.bound_nodes.clear();
        s.buffers.clear();
        s.reserved.clear();
        s.reserved_bytes = 0;
        s.unowned_outputs = 0;
        s.dram_high_water_mark = 0;
        s.command_range = {0, 0};
        s.plan_events.clear();   // a recapture plans from a pass logged after it
    }

    // The nodes of a released trace leave the traced set (replay_inject reads it: a moved input a captured trace produces means a stale trace).
    void unregister_nodes(uint64_t key) const {
        for(auto node = runtime->traced_nodes.begin(); node != runtime->traced_nodes.end(); ) {
            node = node->second == key ? runtime->traced_nodes.erase(node) : std::next(node);
        }
    }

    // The step was measured over the trace byte bound (compute-policy.hpp, "The step against the trace byte bound"): at this
    // pass's capture or at this pass's plan. Every trace of `release` goes: this pass's, having only recorded, is run once for
    // its outputs first (refuse_capture's way); the others were captured this step and never replayed, so nothing computed is
    // lost and nothing downstream reads a freed buffer. What each released trace reserved folds into its key's prediction
    // (eager_hazard_bytes), so the re-planned step is refused before any capture while nothing changed. Every key of `refuse`
    // is tombstoned with the one record, which accumulates the records it replaces. The state is cleared before the device
    // calls, so a fault propagates from an eager state.
    void tombstone_step(std::shared_ptr<ggml_metalium_trace_step_tombstone> tomb, bool own_capture) {
        for(const uint64_t key : tomb->refuse) {
            const auto it = runtime->trace_exec_states.find(key);
            if(it == runtime->trace_exec_states.end()) continue;
            for(const std::shared_ptr<const ggml_metalium_trace_step_tombstone> & old : {
                    std::shared_ptr<const ggml_metalium_trace_step_tombstone>(it->second.tombstone), it->second.tombstone_history}) {
                if(old != nullptr) tomb->known.insert(old->known.begin(), old->known.end());
            }
        }
        metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} ({} nodes): its step was measured over the trace byte bound at its {}: {} MB retained over its"
            " captured splits against GGML_METALIUM_TRACE_MAX_BYTES = {} MB ({} MB more predicted for the {} splits not captured); releasing the {} traces"
            " captured this step and running the step's {} splits eagerly until the bound changes or a key the step was measured with is gone{}",
            graph_key, graph->n_nodes, own_capture ? "capture" : "plan", tomb->measured >> 20, tomb->bound >> 20, tomb->predicted >> 20,
            tomb->refuse.size() - tomb->release.size(), tomb->release.size(), tomb->refuse.size(),
            tomb->known.size() > tomb->keys.size() ? fmt::format(" ({} keys over the step's crossings)", tomb->known.size()) : std::string());
        std::vector<std::pair<uint64_t, ttnn::MeshTraceId>> traces;
        for(const uint64_t key : tomb->release) {
            auto it = runtime->trace_exec_states.find(key);
            if(it == runtime->trace_exec_states.end() || !it->second.captured) continue;
            metalium_trace_exec_state & s = it->second;
            traces.emplace_back(key, s.tid);
            s.eager_hazard_bytes = std::max(s.eager_hazard_bytes, s.reserved_bytes);   // the measurement folds into the prediction
            s.measured_reserve_bytes = std::max(s.measured_reserve_bytes, s.reserved_bytes);
            s.predicted_reserve_bytes = std::max(s.predicted_reserve_bytes, s.measured_reserve_bytes);
            clear_trace(s);
            s.recapture = false;
            unregister_nodes(key);
        }
        for(const uint64_t key : tomb->refuse) {
            auto it = runtime->trace_exec_states.find(key);
            if(it == runtime->trace_exec_states.end()) continue;
            if(runtime->tombstoned_ever.insert(key).second) runtime->tombstoned_keys++;
            it->second.tombstone = tomb;
        }
        released.clear();
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a capture's one run, or a replay, may still be queued
        for(const auto & [key, tid] : traces) {
            if(own_capture && key == graph_key) {
                ttnn::operations::trace::execute_trace(mesh, tid, std::nullopt, /*blocking*/true);   // this pass's outputs
            }
            try {
                ttnn::operations::trace::release_trace(mesh, tid);
            } catch(const std::exception& e) {
                metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: releasing the trace of key {:016x} with its tombstoned step: {}", key,
                    std::string_view(e.what()).substr(0, std::string_view(e.what()).find('\n')));
            }
        }
    }

    // A node the key's node loop runs: it computes, and no fusion folded it away on the last eager pass. A folded node writes
    // none of the constants below, so a gate that asked it would hold the key eager for good.
    bool runs(const ggml_tensor * node) const {
        return ggml_metalium_node_computes(node) && state->inert_nodes.count(node) == 0;
    }

    // Every ARANGE row of this graph exists in the state (an eager pass wrote it), so a capture can reuse them. Here and in the
    // checks below a node that computes nothing (ggml_metalium_admits_empty_result) wrote and reads none.
    bool arange_rows_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op == GGML_OP_ARANGE && runs(node) &&
               state->arange_rows.count(metalium_arange_bounds(node)) == 0) {
                return false;
            }
        }
        return true;
    }

    // Every MUL_MAT_ID node of this graph has its expert stack transposed and its sparsity operand in the state, a one-token
    // folded node its diagonal-sum selector, and a multi-token node the calls of an eager pass: all are written on an eager pass.
    bool expert_operands_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_MUL_MAT_ID || !runs(node)) {
                continue;
            }
            const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *) node->src[0]->extra;
            const bool gguf = meta != nullptr && meta->gguf != nullptr;  // no transpose, sparsity or fold
            if(meta == nullptr ||
               (!gguf && (!meta->is_expert_stack() || state->expert_sparsity.count(node->src[0]->ne[2]) == 0))) {
                return false;
            }
            if(node->src[2]->ne[1] > 1) {
                if(state->mul_mat_id_call_plans.count(metalium_mul_mat_id_call_key_of(node)) == 0) {
                    return false;
                }
                continue;
            }
            if(gguf) {
                continue;
            }
            const std::optional<std::array<int64_t, 3>> fold_key = metalium_mul_mat_id_fold_key(mesh, node);
            if(fold_key.has_value() && state->mul_mat_id_fold_selectors.count(*fold_key) == 0) {
                return false;
            }
        }
        return true;
    }

    // The graph's sources that read `t` (directly or through views).
    size_t source_reads(const ggml_tensor * t) const {
        size_t reads = 0;
        for(int i = 0; i < graph->n_nodes; i++) {
            for(const ggml_tensor * s : graph->nodes[i]->src) {
                for(; s != nullptr; s = is_view(s) ? (s->view_src != nullptr ? s->view_src : s->src[0]) : nullptr) {
                    if(s == t) {
                        reads++;
                        break;
                    }
                }
            }
        }
        return reads;
    }

    // A weight leaf whose store this key's latest eager pass built (DRAM-sharded or split-K) at its only read: that read ran
    // the program over the built store, the program its capture loads.
    bool store_built_at_only_read(const ggml_tensor * s, const ggml_tensor_extra_metalium * meta) const {
        return s->op == GGML_OP_NONE && (meta->dram_sharded != nullptr || meta->split_k != nullptr) &&
            meta->store_generation <= state->eager_end_store_generation && source_reads(s) == 1;
    }

    // Every tensor this graph reads, and the storage behind each view of one, keeps the stored form it had when the key's last
    // eager pass began: a store built or dropped since then gives its readers programs that pass did not compile, and tt-metal
    // loads none under capture. A store that pass built at the weight's only read is the exception (store_built_at_only_read).
    bool stores_settled() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            for(const ggml_tensor * s : graph->nodes[i]->src) {
                for(; s != nullptr; s = is_view(s) ? (s->view_src != nullptr ? s->view_src : s->src[0]) : nullptr) {
                    const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *) s->extra;
                    if(meta != nullptr && meta->store_generation > state->eager_store_generation && !store_built_at_only_read(s, meta)) {
                        metalium_log_once("trace: a weight leaf changed its stored form after its graph's eager pass began and is "
                            "not one built at its only read: the graph runs one more eager pass before its capture");
                        if(g_debug_flags.print_trace_stats) {
                            metalium_log(GGML_LOG_LEVEL_INFO, "[trace store    ] key={:016x} nodes={}: '{}' changed its stored form after the last eager pass "
                                "began (generation {} > {}), one more eager pass before the capture", graph_key, graph->n_nodes, s->name,
                                meta->store_generation, state->eager_store_generation);
                        }
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Every decode attention node runs on the lowering and sliding window the key's last eager pass ran it on: a program that
    // pass did not run may be one it did not compile.
    bool decode_lowerings_settled() const {
        if(state->eager_decode_lowerings == decode_lowerings) return true;
        if(g_debug_flags.print_trace_stats) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace lowering ] key={:016x} nodes={}: decode attention [{}] after an eager pass on [{}], "
                "one more eager pass before the capture", graph_key, graph->n_nodes, metalium_decode_lowerings_text(decode_lowerings),
                metalium_decode_lowerings_text(state->eager_decode_lowerings));
        }
        return false;
    }

    // Every selector of this graph's multi-token SSM_CONV nodes exists in the state, the same rule.
    bool ssm_conv_selectors_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_SSM_CONV || node->ne[1] == 1 || !runs(node)) {
                continue;
            }
            for(int64_t first = 0; first < node->ne[1]; first += GGML_METALIUM_SSM_CONV_TOKENS_MAX) {
                for(int64_t k = 0; k < node->src[1]->ne[0]; ++k) {
                    const auto [window_key, tap_key] =
                        metalium_ssm_conv_selector_keys(node, k, ggml_metalium_ssm_conv_call_tokens(node->ne[1], first));
                    if(state->ssm_conv_selectors.count(window_key) == 0 || state->ssm_conv_selectors.count(tap_key) == 0) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Every constant tile of this graph's chunked GATED_DELTA_NET nodes exists in the state, the same rule.
    bool gdn_constants_ready() const {
        const int64_t head_cores = metalium_gdn_head_cores(*mesh);
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_GATED_DELTA_NET || !runs(node) || !ggml_metalium_gdn_chunked(node, head_cores)) {
                continue;
            }
            for(const std::array<int64_t, 3> & key : metalium_gdn_constant_keys()) {
                if(state->gdn_constants.count(key) == 0) {
                    return false;
                }
            }
        }
        return true;
    }

    // Every constant tile of this graph's composed SSM_SCAN nodes exists in the state, the same rule; a node the fused program took reads none.
    bool ssm_scan_constants_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_SSM_SCAN || !runs(node) || state->ssm_scan_fused_nodes.count(node) != 0) {
                continue;
            }
            for(const std::array<int64_t, 3> & key : metalium_ssm_scan_constant_keys(node)) {
                if(state->ssm_scan_constants.count(key) == 0) {
                    return false;
                }
            }
        }
        return true;
    }

    // Every chunked TOP_K's labels exist in the state, the same rule (the chunked plan does not depend on the operand's dtype).
    bool topk_chunk_labels_ready() const {
        const ggml_metalium_router_policy policy = metalium_router_policy(*mesh);
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_TOP_K || !runs(node)) {
                continue;
            }
            const ggml_metalium_selection_plan plan = ggml_metalium_selection_plan_for(node->src[0]->ne[0], node->ne[0],
                ggml_metalium_row_tiles(node->src[0]), /*f32_operand*/ true, policy.topk_ids, policy.geometry, /*chunked_ok*/ true);
            if(plan.kernel == ggml_metalium_selection_kernel::topk_chunked &&
               state->topk_chunk_labels.count(metalium_topk_chunk_key(ggml_nrows(node->src[0]), plan)) == 0) {
                return false;
            }
        }
        return true;
    }

    // Every row id of this graph's view writes exists in the state, the same rule.
    bool view_write_ids_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(runs(node) && metalium_view_write_takes(node) &&
               state->view_write_ids.count({static_cast<int64_t>(ggml_metalium_view_write_of(node).rows), 0, 0}) == 0) {
                return false;
            }
        }
        return true;
    }

    // Every RoPE coefficient table of this graph exists in the state or the runtime, the same rule; the state's copy counts
    // because the runtime keeps only the recent keys.
    bool rope_tables_ready() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if(node->op != GGML_OP_ROPE || !runs(node)) {
                continue;
            }
            const ggml_metalium_rope_table_key key = metalium_rope_table_key(node);
            if(state->rope_tables.count(key) == 0 && runtime->rope_tables.count(key) == 0) {
                return false;
            }
        }
        return true;
    }

    // The device tensors a graph reads an input through, by slot: slot 0 the input's own (a KV position input's [steps, users]
    // index table, a MUL_MAT_ID weight's expert stack, any other input's tensor), slots 1.. a KV position input's row pages,
    // one per 256-row chunk of a multi-token update, then its quantized writer's row page, or a K/V rows mask's page tables and
    // mask rows. Null past the last slot.
    static std::shared_ptr<ttnn::Tensor> * input_slot(ggml_tensor_extra_metalium * meta, size_t slot) {
        if(slot == 0) {
            return meta->is_kv_position() ? &meta->kv_position->tensor
                : meta->is_expert_stack() ? &meta->expert_stack
                : meta->is_dram_sharded() ? &meta->dram_sharded
                : meta->is_split_k() ? &meta->split_k : &meta->tensor;
        }
        if(meta->is_kv_position()) {
            MetaliumKvPositionInput & input = *meta->kv_position;
            return slot <= input.rows.size() ? &input.rows[slot - 1]
                : slot == input.rows.size() + 1 && input.all_rows != nullptr ? &input.all_rows : nullptr;
        }
        return meta->rows_read_slot(slot - 1);
    }
    static size_t input_slots(const ggml_tensor_extra_metalium * meta) {
        return 1 + (meta->is_kv_position() ? meta->kv_position->rows.size() + (meta->kv_position->all_rows != nullptr ? 1 : 0)
                                           : meta->rows_read.size());
    }

    // Snapshot the device tensor of every node the capture pass left bound, so a replay can bind them again. Only the node loop
    // binds a node's extra and a replay skips that loop, so without the re-bind a reader hits a null binding, and without the
    // stored form (metalium_trace_rebind) a host reader of a held result takes its rows for the node's shape. Not only the
    // INPUT/OUTPUT-flagged nodes: ggml flags neither an intermediate a later Metalium split reads directly nor one the host
    // copies out. Three cases:
    // - an intermediate the release schedule unbinds after its last reader in a later split: its buffer is held for the life
    //   of the trace, only the binding was lost, so a later eager split would find a null binding;
    // - an intermediate unbound inside this split because its reader in a later split computed nothing in the capture pass
    //   (a zero-row output gather): its buffer is held and the snapshot takes it from `released`;
    // - an intermediate nothing releases (a host-copied output, a producer used outside this backend): its extra was the only
    //   owner of the tensor, and an eager pass of the captured graph would free the buffer the trace writes next.
    // The state owns every snapshot tensor, so the baked addresses stay allocated for the life of the trace. A row-folded result
    // is snapshot in its own slot for the same reason. Indexing by position is valid because identical content implies identical topology.
    static bool bound(const ggml_tensor* n) {
        if(n->extra == nullptr) return false;
        const ggml_tensor_extra_metalium* m = (const ggml_tensor_extra_metalium*)n->extra;
        return m->tensor != nullptr || m->is_row_folded() || metalium_kv_state(n) != nullptr;
    }

    static const ggml_backend_metalium_buffer_context* metalium_buffer_of(const ggml_tensor* t) {
        if(t->buffer == nullptr || t->buffer->buft->iface.get_name != ggml_backend_metalium_buffer_type_name) return nullptr;
        return (const ggml_backend_metalium_buffer_context*)t->buffer->context;
    }

    // The release schedule unbinds an intermediate after its last reader, which may sit in a later split: such a node is
    // legitimately unbound when its own split replays.
    static bool release_scheduled(const MetaliumReleaseScheduler& sched, const ggml_tensor* t) {
        for(const auto& item : sched.final_release_at) {
            for(const ggml_tensor* producer : item.second) if(producer == t) return true;
        }
        return false;
    }

    void snapshot_nodes() {
        state->node_tensors.assign(graph->n_nodes, nullptr);
        state->rebind_plan.clear();
        state->bound_nodes.clear();
        state->buffers.clear();
        std::unordered_set<const ggml_tensor*> releasable;
        for(const auto& item : runtime->release_sched.final_release_at) {
            releasable.insert(item.second.begin(), item.second.end());
        }
        std::unordered_map<const ggml_tensor*, std::pair<std::shared_ptr<ttnn::Tensor>, std::shared_ptr<ttnn::Tensor>>> freed;
        for(const auto& [tensor, result, folded_result] : released) freed.emplace(tensor, std::make_pair(result, folded_result));
        for(int i = 0; i < graph->n_nodes; i++) {
            ggml_tensor* n = graph->nodes[i];
            if(bound(n) && releasable.count(n) == 0) state->bound_nodes.push_back(i);
            // Released by a later split: the buffer this capture baked has to outlive that release. The snapshot below owns a `tensor`
            // already; this still keeps a row-folded result alive.
            if(bound(n) && releasable.count(n) != 0) hold_released(n);
            record_buffer(n);
            for(int j = 0; j < GGML_MAX_SRC; j++) if(n->src[j] != nullptr) record_buffer(n->src[j]);
            if(n->extra == nullptr) continue;
            // Views resolve lazily through their storage and a cache-writing node carries its data in the cache: neither holds a
            // tensor here. A row-folded result is bound through `row_folded`.
            const ggml_tensor_extra_metalium* meta = (const ggml_tensor_extra_metalium*)n->extra;
            bool folded = meta->tensor == nullptr && meta->row_folded != nullptr;
            std::shared_ptr<ttnn::Tensor> tensor = folded ? meta->row_folded : meta->tensor;
            if(const auto was = freed.find(n); tensor == nullptr && was != freed.end() && read_outside.count(n) != 0) {
                folded = was->second.first == nullptr;
                tensor = folded ? was->second.second : was->second.first;
            }
            if(tensor == nullptr) continue;
            state->node_tensors[i] = tensor;
            state->rebind_plan.push_back({i, tensor, folded, meta->row_held, meta->held_rotation, meta->state_in_store, meta->topk_prefix});
        }
    }

    // The release schedule unbinds `tensor`, an output of the trace this pass captures that the pass does not free: the trace
    // writes that address on every replay, so the buffer stays alive in the state. Only a capture pass bakes an address.
    void hold_released(ggml_tensor* tensor) {
        if(!capturing || tensor->extra == nullptr) return;
        const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *)tensor->extra;
        if(meta->tensor != nullptr || meta->row_folded != nullptr) released.emplace_back(tensor, meta->tensor, meta->row_folded);
    }

    // An eager pass of a key that may capture keeps the L1 results it releases to its end, as the capture does (hold_released), so an
    // op that plans from the lowest live L1 address (moe_compute's expert rows) builds the program the capture loads. =0 turns it off.
    void hold_warmup_l1(ggml_tensor* tensor) {
        static const bool on = ggml_metalium_env_flag("GGML_METALIUM_TRACE_WARMUP_L1_HOLD", true);
        if(!on || capturing || !active || state == nullptr || state->capture_refused || warmup_l1_given_back ||
           tensor->extra == nullptr) return;
        const ggml_tensor_extra_metalium * meta = (const ggml_tensor_extra_metalium *)tensor->extra;
        for(const std::shared_ptr<ttnn::Tensor> * t : {&meta->tensor, &meta->row_folded}) {
            if(*t != nullptr && (*t)->storage_type() == ttnn::StorageType::DEVICE && (*t)->is_allocated() &&
               (*t)->memory_config().buffer_type() == tt::tt_metal::BufferType::L1) {
                warmup_l1_held.push_back(*t);
            }
        }
    }

    // An op of an eager pass failed while the pass held L1 results: they go and the pass holds no more, so the op is tried again
    // over the L1 an eager pass had before the hold. true: give the op another try.
    bool give_back_warmup_l1(const ggml_tensor * node, const std::exception & e) {
        if(capturing || !ggml_metalium_warmup_l1_gives_back(e.what(), warmup_l1_held.size())) return false;
        metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: node '{}' failed beside {} L1 results held to the end of the eager pass; "
            "they are given back for the rest of the pass: {}", node->name, warmup_l1_held.size(), e.what());
        warmup_l1_held.clear();
        warmup_l1_given_back = true;
        return true;
    }

    // A capture pass charges each computed node's result against the test budget; past it the pass fails the way the allocator
    // fails on a full device (the op that asks throws).
    void charge_capture_budget(const ggml_tensor* node, tt::ARCH arch) {
        if(!capturing || g_metalium_trace_capture_budget == 0) return;
        capture_bytes += metalium_reorder_estimated_device_bytes(node, arch, metalium_storage_channels(arch));
        if(capture_bytes > g_metalium_trace_capture_budget) {
            throw std::runtime_error(fmt::format("Out of Memory: the trace capture budget of {} B is exceeded at node '{}' ({} B)",
                g_metalium_trace_capture_budget, node->name, capture_bytes));
        }
    }

    // The node loop of a capture pass runs with the allocation log on this thread's tracker; it comes off before the capture
    // closes or is undone. The freed ranges are what the reservation holds, the live ones what a pass undone for an allocator
    // refusal allocates again and, counted as unowned_outputs, what decides whether a compute-buffer reset keeps the trace.
    // The log is on for every capture pass; only the reservation is behind GGML_METALIUM_TRACE_RESERVE.
    void log_allocations(bool on) {
        if(on) {
            allocation_log.push();
        } else {
            allocation_log.pop();
        }
    }

    // After end_trace_capture and snapshot_nodes: every buffer the pass allocated that is still alive is checked against what the
    // state owns. One it does not own opens the same hazard when its owner frees it, so it is counted (unowned_outputs):
    // a compute-buffer reset keeps a trace only when the count is 0. Then, behind GGML_METALIUM_TRACE_RESERVE, the ranges the
    // pass allocated and freed are held by placeholders the state owns. false: a range could not be reserved, reported once
    // (the key runs eagerly from then on).
    bool reserve_after_capture() {
        state->reserved.clear();
        state->reserved_bytes = 0;
        state->unowned_outputs = 0;
        hazard_bytes = 0;
        plug_runs = 0;
        plug_decoys = 0;
        // By DRAM address (the log's ranges are DRAM): an L1 buffer at the same number is not the logged one.
        std::unordered_set<uint64_t> owned;
        auto own = [&](const std::shared_ptr<ttnn::Tensor>& t) {
            if(t != nullptr && t->storage_type() == ttnn::StorageType::DEVICE && t->buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM) {
                owned.insert((uint64_t)t->buffer()->address());
            }
        };
        for(const auto& t : state->node_tensors) own(t);
        for(const auto& t : state->held) own(t);
        for(const auto& t : state->readback_rows) own(t);
        for(const auto& kv : state->arange_rows) own(kv.second);
        for(const auto& kv : state->ssm_conv_selectors) own(kv.second);
        for(const auto& kv : allocation_log.live) {
            if(owned.count(kv.second.begin) == 0) state->unowned_outputs++;
        }
        if(metalium_trace_reserve_debug() && state->unowned_outputs > 0) report_unowned(owned);
        if(!g_metalium_trace_reserve_enabled || g_metalium_trace_test_skip_reservation) return true;
        if(metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] key {:016x}: {} live, {} freed, {} bytes per bank freed that were allocated before the pass, {} unowned",
                graph_key, allocation_log.live.size(), allocation_log.freed.size(), ggml_metalium_dram_ranges_bytes(allocation_log.freed_before), state->unowned_outputs);
        }
        metalium_trace_reservation reservation = metalium_trace_reserve(mesh, allocation_log.freed);
        hazard_bytes = reservation.hazard_bytes;
        plug_runs = reservation.plugs.size();
        plug_decoys = reservation.requests - reservation.plugs.size();
        if(!reservation.failure.empty()) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: key {:016x} ({} nodes): the DRAM its capture freed could not be reserved, running this graph eagerly from now on: {}",
                graph_key, graph->n_nodes, reservation.failure);
            return false;
        }
        state->reserved = std::move(reservation.plugs);
        state->reserved_bytes = reservation.reserved_bytes;
        return true;
    }

    // GGML_METALIUM_TRACE_RESERVE_DEBUG: each buffer the capture left alive that the state does not own, with the node whose
    // dispatch allocated it and the extra field of a graph node that holds it now.
    void report_unowned(const std::unordered_set<uint64_t>& owned) const {
        std::unordered_map<uint64_t, uint32_t> node_of;
        for(const auto& e : allocation_log.events) if(e.allocate) node_of[e.id] = e.node;
        std::unordered_map<uint64_t, std::string> holder;
        auto note = [&](const ggml_tensor* t, const char* field, const std::shared_ptr<ttnn::Tensor>& held) {
            if(held != nullptr && held->storage_type() == ttnn::StorageType::DEVICE && held->is_allocated() &&
               held->buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM) {
                holder.emplace((uint64_t)held->buffer()->address(), fmt::format("{} of '{}' ({})", field, t->name, ggml_op_name(t->op)));
            }
        };
        auto note_all = [&](const ggml_tensor* t) {
            const auto* m = (const ggml_tensor_extra_metalium*)t->extra;
            if(m == nullptr) return;
            note(t, "tensor", m->tensor); note(t, "row_folded", m->row_folded); note(t, "heads_major", m->heads_major);
            note(t, "streams_rows", m->streams_rows); note(t, "gdn_heads", m->gdn_heads); note(t, "l1_handoff", m->l1_handoff);
            note(t, "prefill_mask_block_map", m->prefill_mask_block_map); note(t, "split_k", m->split_k);
            note(t, "sibling_merged", m->sibling_merged); note(t, "stream_block", m->stream_block);
            note(t, "attention_sink_prefill", m->attention_sink_prefill); note(t, "f32_vector_exact", m->f32_vector_exact);
            for(const auto& c : m->l1_handoff_copies) note(t, "l1_handoff_copies", c);
            for(const auto& kv : m->rows_page_tables) note(t, "rows_page_tables", kv.second);
            for(const auto& kv : m->rows_masks) note(t, "rows_masks", kv.second);
            if(m->slot_rows != nullptr) note(t, "slot_rows", m->slot_rows->rows);
        };
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor* t = graph->nodes[i];
            note_all(t);
            for(int j = 0; j < GGML_MAX_SRC; j++) if(t->src[j] != nullptr) note_all(t->src[j]);
        }
        size_t shown = 0;
        for(const auto& kv : allocation_log.live) {
            if(owned.count(kv.second.begin) != 0 || shown++ >= 64) continue;
            const auto n = node_of.find(kv.second.id);
            const uint32_t at = n != node_of.end() ? n->second : UINT32_MAX;
            const auto h = holder.find(kv.second.begin);
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace-unowned] key {:016x}: {} B per bank at {:#x}, allocated at node {} '{}' ({}), held as {}",
                graph_key, kv.second.size(), kv.second.begin, at == UINT32_MAX ? -1 : (int64_t)at,
                at < (uint32_t)graph->n_nodes ? graph->nodes[at]->name : "-",
                at < (uint32_t)graph->n_nodes ? ggml_op_name(graph->nodes[at]->op) : "-",
                h != holder.end() ? h->second : std::string("nothing in the graph's extras"));
            if(const auto bt = allocation_log.backtraces.find(kv.first); bt != allocation_log.backtraces.end()) {
                metalium_print_backtrace(bt->second);
            }
        }
    }

    // A captured trace whose freed ranges are not reserved is not kept: one run of it produces this pass's outputs, then the
    // trace goes and the key runs eagerly from now on. The state is cleared before the run, so a device fault propagates from
    // an eager state; a fault in the release is printed and the state stays eager.
    void refuse_capture() {
        runtime->abandoned_captures++;
        const auto tid = state->tid;
        clear_trace(*state);
        state->capture_refused = true;
        state->recapture = false;
        unregister_nodes(graph_key);
        released.clear();
        ttnn::operations::trace::execute_trace(mesh, tid, std::nullopt, /*blocking*/true);
        try {
            ttnn::operations::trace::release_trace(mesh, tid);
        } catch(const std::exception& e) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: releasing the refused capture of key {:016x}: {}", graph_key,
                std::string_view(e.what()).substr(0, std::string_view(e.what()).find('\n')));
        }
    }

    // Close and drop a capture pass that failed part-way. Nothing of the pass ran on the device (capture only records), so the
    // pass is undone: the recording is closed (`recording`: the queue is still recording; false: end_trace_capture itself
    // failed), the trace given back, the unbound tensors returned to their nodes, and the unexecuted results dropped (they
    // hold DRAM the next pass needs). The state keeps its plans.
    void undo_capture(bool recording) {
        g_metalium_trace_capturing = false;
        capturing = false;
        log_allocations(false);
        state->reserved.clear();
        state->reserved_bytes = 0;
        state->unowned_outputs = 0;
        try {
            if(recording) {
                close_recording();
            }
        } catch(const std::exception& e) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: closing the failed capture of key {:016x}: {}", graph_key,
                std::string_view(e.what()).substr(0, std::string_view(e.what()).find('\n')));
        }
        try {
            ttnn::operations::trace::release_trace(mesh, state->tid);
        } catch(const std::exception& e) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: releasing the failed capture of key {:016x}: {}", graph_key,
                std::string_view(e.what()).substr(0, std::string_view(e.what()).find('\n')));
        }
        for(auto& [tensor, held_tensor, held_folded] : released) {
            if(tensor->extra == nullptr) continue;
            ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)tensor->extra;
            meta->tensor = held_tensor;
            meta->row_folded = held_folded;
        }
        released.clear();
        for(int i = 0; i < graph->n_nodes; i++) {
            ggml_tensor* n = graph->nodes[i];
            if(!ggml_metalium_node_computes(n) || n->extra == nullptr) continue;
            ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)n->extra;
            meta->tensor.reset();
            meta->row_folded.reset();
        }
        capture_bytes = 0;
        g_metalium_capture_window_owner = std::thread::id();
        slot = {};
    }

    // After undo_capture: the key is refused for good (every later pass runs eagerly, which the eager pass before it showed the
    // device can serve), every retained trace is given back with its state kept (their DRAM is what the eager pass about to
    // run needs; each captures again on its next pass), and the caller runs the node loop again eagerly. `what` is printed once per key.
    void refuse_capture_pass(const char* what) {
        std::string_view line(what == nullptr ? "" : what);
        line = line.substr(0, line.find('\n'));
        const int at = fault_node;
        fault_node = -1;
        metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: capture of key {:016x} ({} nodes) failed{}, running this graph eagerly from now on: {}",
            graph_key, graph->n_nodes,
            at >= 0 ? fmt::format(" at node {} '{}' ({} [{}, {}, {}, {}])", at, graph->nodes[at]->name,
                ggml_op_desc(graph->nodes[at]), graph->nodes[at]->ne[0], graph->nodes[at]->ne[1], graph->nodes[at]->ne[2],
                graph->nodes[at]->ne[3]) : std::string(),
            line);
        static const bool fault_detail = ggml_metalium_env_flag("GGML_METALIUM_TRACE_FAULT_DETAIL");
        if(what != nullptr && fault_detail) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capture fault of key {:016x} in full:\n{}", graph_key, what);
        }
        runtime->abandoned_captures++;
        clear_trace(*state);
        state->capture_refused = true;
        state->recapture = false;
        unregister_nodes(graph_key);
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of a retained trace may still be queued
        for(auto& kv : runtime->trace_exec_states) {
            if(kv.second.captured && &kv.second != state) give_back(kv.second);
        }
    }

    // A capture pass that failed: the node loop threw (tt-metal's allocator has no room for an op's result: capture results land
    // in fresh buffers beside the eager pass's and the retained traces', so a graph that ran eagerly on a full device does not
    // fit twice), or end_trace_capture could not place the command buffer. The pass is undone and the key refused for good.
    // false: not capturing, nothing to undo (the caller rethrows). Out of Memory and every other tt-metal fault are the same
    // std::runtime_error, so the caller's catch cannot tell them apart; recover_capture_fault tries the eviction first.
    bool abandon_capture(const char* what, bool recording) {
        if(!capturing) return false;
        if(fault_node >= 0 && fault_node < graph->n_nodes) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: the capture of key {:016x} faulted at node {} '{}' ({})", graph_key, fault_node,
                graph->nodes[fault_node]->name, ggml_op_desc(graph->nodes[fault_node]));
        }
        fault_node = -1;
        undo_capture(recording);
        refuse_capture_pass(what);
        return true;
    }

    // The node whose op threw under capture, for the recovery's line.
    void note_capture_fault(int index) {
        if(capturing) fault_node = index;
    }

    // The other captured traces of this runtime whose state keeps a result in L1 (an output it writes on every replay, a held
    // output, an input anchor or a readback row) give that L1 up before an eager or capture pass of this key, or a replay of it
    // that needs an empty L1. They are evicted, or with GGML_METALIUM_TRACE_KEEP_ACROSS_PROMPTS=1 lose only the L1 results
    // where the trace may be kept without them (trace-l1-guard.hpp).
    void release_l1_pinning_traces() {
        static const bool keep = ggml_metalium_env_flag("GGML_METALIUM_TRACE_KEEP_ACROSS_PROMPTS");
        const auto in_l1 = [](const std::shared_ptr<ttnn::Tensor> & t) {
            return t != nullptr && t->storage_type() == ttnn::StorageType::DEVICE && t->buffer() != nullptr && t->buffer()->is_l1();
        };
        const auto holdings_of = [&](const metalium_trace_exec_state & s) {
            ggml_metalium_trace_l1_holdings h;
            h.empty_at_capture = s.l1_empty_at_capture;
            h.held = std::count_if(s.held.begin(), s.held.end(), in_l1);
            h.held_shared = std::count_if(s.held.begin(), s.held.end(), [&](const auto & t) { return in_l1(t) && t.use_count() > 1; });
            h.bound = std::count_if(s.node_tensors.begin(), s.node_tensors.end(), in_l1) +
                std::count_if(s.readback_rows.begin(), s.readback_rows.end(), in_l1) +
                std::count_if(s.pin_plan.begin(), s.pin_plan.end(), [&](const metalium_trace_pinned_input & p) { return in_l1(p.anchor); });
            return h;
        };
        bool finished = false;
        size_t evicted = 0;
        for(auto it = runtime->trace_exec_states.begin(); it != runtime->trace_exec_states.end();) {
            metalium_trace_exec_state & s = it->second;
            // a freed state keeps nothing in L1
            const ggml_metalium_trace_l1_release release = &s == state || !s.captured || s.l1_freed
                ? ggml_metalium_trace_l1_release::nothing : ggml_metalium_trace_l1_release_for(keep, holdings_of(s));
            if(release == ggml_metalium_trace_l1_release::nothing) {
                ++it;
                continue;
            }
            if(!finished) {
                tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of it may still be queued
                finished = true;
            }
            if(release == ggml_metalium_trace_l1_release::free_and_keep) {
                s.l1_freed = true;   // before the results go: a marked state replays only over an empty L1
                const size_t freed = std::erase_if(s.held, in_l1);
                if(runtime->l1_kept++ == 0) {
                    metalium_log(GGML_LOG_LEVEL_INFO, "Metalium trace: key {:016x} is kept without its {} L1 results: key {:016x} needs the L1, and the trace replays "
                        "again once L1 is empty (further ones are counted in l1_kept)", it->first, freed, graph_key);
                }
                print_l1_event(fmt::format("[trace l1 kept  ] key={:016x} freed={} before key={:016x}", it->first, freed, graph_key));
                ++it;
                continue;
            }
            if(release == ggml_metalium_trace_l1_release::give_back) {
                give_back(s);
                s.own_eager_pass = false;
                runtime->l1_given_back++;
                print_l1_event(fmt::format("[trace l1 given ] key={:016x} before key={:016x}", it->first, graph_key));
                ++it;
                continue;
            }
            it = metalium_trace_evict(mesh, runtime, it);
            evicted++;
        }
        if(evicted != 0) {
            runtime->l1_pin_evictions += evicted;
            metalium_log(runtime->l1_pin_evictions == evicted ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG,
                "Metalium trace: key {:016x} runs after {} retained traces that keep results in L1 were released (L1 reserve now {} B){}",
                graph_key, evicted, metalium_l1_live_reserve(mesh),
                runtime->l1_pin_evictions == evicted ? " (further releases are logged at debug level and counted in l1_pin_evictions)" : "");
        }
    }

    // One line per event where the per-pass lines go under GGML_METALIUM_TRACE_STATS, else at debug level.
    static void print_l1_event(const std::string & line) {
        if(ggml_metalium_trace_stats_to_stderr(g_debug_flags.print_trace_stats)) {
            fmt::println(stderr, "{}", line);
        } else {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", line);
        }
    }

    // GGML_METALIUM_TEST_L1_TENANT_AT=N (test hook): at the process's N-th check of a freed trace, one L1 page a bank with a
    // pattern, where the top of the freed results was. The next pass reads it back: a replay over it shows.
    static constexpr uint32_t test_tenant_words = 1024;   // a page
    static std::optional<ttnn::Tensor> & test_l1_tenant() {
        static std::optional<ttnn::Tensor> tenant;
        return tenant;
    }

    void place_test_l1_tenant() const {
        static const int64_t at = ggml_metalium_env_int("GGML_METALIUM_TEST_L1_TENANT_AT", 0, 0, INT64_MAX);
        static int64_t checks = 0;
        if(at == 0 || ++checks != at) return;
        std::vector<uint32_t> words(mesh->allocator()->get_num_banks(tt::tt_metal::BufferType::L1) * test_tenant_words);
        for(size_t i = 0; i < words.size(); i++) words[i] = 0xA5000000u | (uint32_t)i;
        const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, 1, (uint32_t)(words.size() / test_tenant_words), test_tenant_words}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::L1_MEMORY_CONFIG));
        test_l1_tenant() = ttnn::Tensor::from_vector(std::move(words), spec, mesh);
        fmt::println(stderr, "[trace l1 test  ] tenant placed at {:#x} before key={:016x}", test_l1_tenant()->buffer()->address(), graph_key);
    }

    void check_test_l1_tenant() const {
        if(!test_l1_tenant().has_value()) return;
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        const std::vector<uint32_t> words = metalium_device_shard(*test_l1_tenant(), {0, 0}).to_vector<uint32_t>();
        size_t wrong = 0;
        for(size_t i = 0; i < words.size(); i++) wrong += words[i] != (0xA5000000u | (uint32_t)i);
        fmt::println(stderr, "{}", wrong == 0 ? std::string("[trace l1 test  ] tenant intact")
            : fmt::format("[trace l1 test  ] tenant overwritten: {} of {} words", wrong, words.size()));
        test_l1_tenant().reset();
    }

    // Start recording this pass: begin(), and a capture fault's retry.
    void arm_capture() {
        if(g_debug_flags.trace_verify) verify_print_stores("capture");
        state->l1_empty_at_capture = !mesh->lowest_occupied_compute_l1_address().has_value();
        state->tid = ttnn::operations::trace::begin_trace_capture(mesh, std::nullopt);
        state->readback_rows.clear();
        capturing = true;
        g_metalium_trace_capturing = true;
        g_metalium_capture_window_owner = std::this_thread::get_id();
        window.programs_at_begin = mesh->num_program_cache_entries();
        window.foreign_at_begin = g_metalium_capture_window_foreign.load();
        log_allocations(true);
    }

    // Close the recording: end_trace_capture in a guarded scope, with the slot's hand-back in it while a slot is held, against the
    // higher of the seat's live mark and the window's own (the allocation log's, popped by now). The window's premises are read
    // first: what it freed at or above the slot, the programs the program cache gained, calls from another thread. A slot the
    // hook did not hand back, or whose command buffer did not land at p + U - S, counts slot_misses with one line. Rethrows what
    // end_trace_capture throws, the slot released.
    void close_recording() {
        g_metalium_capture_window_owner = std::thread::id();
        window.closed = true;
        window.window_programs = mesh->num_program_cache_entries() - window.programs_at_begin;
        window.foreign = g_metalium_capture_window_foreign.load() - window.foreign_at_begin;
        for(const ggml_metalium_dram_range & r : allocation_log.freed_before) {
            if(window.slot_bytes != 0 && r.end > window.slot_begin) window.freed_before += r.end - std::max(r.begin, window.slot_begin);
        }
        const uint64_t mark = std::max(window.live_mark, allocation_log.high_water_mark);
        std::optional<metalium_trace_slot_hook> hook;
        if(slot.placeholder != nullptr) hook.emplace(mesh, slot, mark);
        std::optional<metalium_allocation_guard_scope> judged(std::in_place, state, hook.has_value() ? &*hook : nullptr);
        const bool installed = judged->hooked();
        // `closed`: end_trace_capture returned, so the command buffer is alive in the trace and its address is read.
        const auto settle = [&](bool closed) {
            judged.reset();
            if(hook.has_value()) {
                if(closed && hook->command != nullptr) {
                    window.command_bytes = hook->command_bytes;
                    window.landed = hook->command->address();
                }
                const uint64_t at = window.slot_begin + window.slot_bytes - hook->command_bytes;
                const std::string miss = !installed ? std::string("another graph hook is set on this thread")
                    : hook->command == nullptr ? std::string("the hook saw no command buffer")
                    : !hook->decision.release ? fmt::format("the slot was not handed to the command buffer of {} B per bank under the mark {}", hook->command_bytes, mark)
                    : !closed ? std::string("tt-metal refused the command buffer the slot was handed to")
                    : window.landed != at ? fmt::format("the command buffer landed at {}, not at the slot's {}", window.landed, at)
                    : std::string();
                if(!miss.empty()) {
                    runtime->slot_misses++;
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capture of key {:016x} ({} nodes): its command buffer slot of {} B per bank at {} missed: {}",
                        graph_key, graph->n_nodes, window.slot_bytes, window.slot_begin, miss);
                }
            }
            runtime->last_window = window;
            slot = {};
        };
        try {
            ttnn::operations::trace::end_trace_capture(mesh, state->tid, std::nullopt);
        } catch(...) {
            settle(false);
            throw;
        }
        settle(true);
    }

    enum class capture_fault { rethrow, retry, abandoned, refused };

    // A capture pass undone for a retry whose slot could not be seated: this pass runs eagerly and the key plans again next pass.
    capture_fault refuse_retry() {
        clear_trace(*state);
        unregister_nodes(graph_key);
        return capture_fault::refused;
    }

    // A capture pass threw (`recording`: from the node loop; false: from end_trace_capture). On the DRAM allocator's Out of Memory
    // the pass is undone, retained traces are evicted least recently used first until the refused request fits the largest free
    // block with room to spare for what the retry allocates again (evict_for_request; the graph in flight wins over a retained
    // trace), and the capture is armed again for one more run of the node loop. The room is judged with the failing op's own
    // allocations live at the fault added. The retry may be refused again: another round follows while the previous round
    // evicted a trace, so the rounds are bounded by the retained set. A pass that held a command buffer slot keeps what the
    // allocator refused in its key's later seats (slot_refused_block, last_command_bytes); the seat evicts for it before the
    // retry or the pass runs eagerly (refuse_retry). A command buffer below a DRAM high water mark: recover_trace_overlap.
    // Any other fault, a refusal with nothing to evict, or one the evictions cannot fix: abandoned (abandon_capture).
    // rethrow: not capturing (an eager fault is the caller's).
    capture_fault recover_capture_fault(const std::exception & e, bool recording) {
        if(!capturing) return capture_fault::rethrow;
        ggml_metalium_dram_request request;
        if(!ggml_metalium_parse_dram_out_of_memory(e.what(), request)) {
            ggml_metalium_trace_overlap overlap;
            if(ggml_metalium_parse_trace_overlap(e.what(), overlap)) {
                return recover_trace_overlap(e, recording, overlap);
            }
            const bool counts = ggml_metalium_trace_miss_counts(state->own_eager_pass);
            if(ggml_metalium_is_trace_program_miss(e.what()) && (!counts || state->program_misses < ggml_metalium_trace_program_miss_retries)) {
                state->program_misses += counts;
                state->own_eager_pass = true;   // this pass runs eagerly
                const int at = fault_node;
                fault_node = -1;
                undo_capture(recording);
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: capture of key {:016x} ({} nodes) loaded a program its eager pass did not compile{} ({}); this pass runs eagerly and the next captures again",
                    graph_key, graph->n_nodes,
                    at >= 0 ? fmt::format(" at node {} '{}' ({})", at, graph->nodes[at]->name, ggml_op_desc(graph->nodes[at])) : std::string(),
                    counts ? fmt::format("{} of {}", state->program_misses, ggml_metalium_trace_program_miss_retries)
                           : std::string("not counted: no eager pass since its trace was given back"));
                return refuse_retry();
            }
            abandon_capture(e.what(), recording);
            return capture_fault::abandoned;
        }
        g_metalium_unexpected_ooms++;
        const size_t round = capture_oom_round++;
        const int at = fault_node;
        fault_node = -1;
        undo_capture(recording);   // closes the recording first: the queue is Finished and traces released outside a capture
        // Per bank, what the retry allocates again before it asks: the pass's results live at the fault (freed by the undo) and
        // the failing op's own allocations (freed by the unwinding before this catch ran; the log kept them).
        uint64_t reserve = 0;
        for(const auto & kv : allocation_log.live) reserve += kv.second.size();
        for(const ggml_metalium_dram_range & range : allocation_log.unwound) reserve += range.size();
        if(window.slot_bytes != 0) {
            if(recording) {
                state->slot_refused_block = std::max(state->slot_refused_block, request.per_bank + reserve);
            } else {
                state->last_command_bytes = std::max<uint64_t>(state->last_command_bytes, request.bytes);
            }
        }
        const oom_eviction evicted = evict_for_request(request, metalium_eviction_asker::capture, reserve, /*again*/round > 0);
        const bool retry = metalium_oom_round_report(fmt::format("Metalium trace: capture of key {:016x} ({} nodes): {} {} B ({} B per bank across {} banks{}) at {}{}, with {} B free in blocks of at most {} B per bank",
            graph_key, graph->n_nodes, ggml_metalium_dram_refusal_words(request), request.bytes, request.per_bank, request.banks,
            request.kind == ggml_metalium_dram_request_kind::trace ? ", the command buffer" : "",
            at >= 0 ? fmt::format("node {} '{}' ({})", at, graph->nodes[at]->name, ggml_op_name(graph->nodes[at]->op)) : std::string("the capture's close"),
            round == 0 ? "" : " again", request.free_per_bank, request.largest_free_block),
            evicted, round, "capturing this pass again", "abandoning the capture");
        if(!retry) {
            refuse_capture_pass(e.what());
            return capture_fault::abandoned;
        }
        if(!seat_slot()) return refuse_retry();
        arm_capture();
        return capture_fault::retry;
    }

    // end_trace_capture refused the command buffer below a DRAM high water mark (compute-policy.hpp, "Trace command buffer below
    // a DRAM high water mark"). The pass is undone, retained traces are evicted and the capture runs again; each round evicts a
    // trace, so the rounds are bounded by the retained set. Retained traces whose mark is above the refused address go; for the
    // capture's own mark, traces go in the shared order until a free block holds the refused command buffer above the mark.
    // Two kinds stay (this runtime's live traces, and the trace of the capture that evicted this key, so the two never evict
    // each other on every pass); when the others cannot do it the capture is abandoned as any other fault.
    capture_fault recover_trace_overlap(const std::exception & e, bool recording, const ggml_metalium_trace_overlap & overlap) {
        const size_t round = overlap_round++;
        fault_node = -1;
        uint64_t command = 0;   // the refused command buffer per bank, read before the undo releases it
        if(!overlap.live) {
            for(const tt::tt_metal::Buffer * buffer : mesh->allocator()->get_allocated_buffers()) {
                if(buffer->buffer_type() == tt::tt_metal::BufferType::DRAM && buffer->is_allocated() && buffer->address() == overlap.address) {
                    command = buffer->aligned_size_per_bank();
                }
            }
        }
        undo_capture(recording);
        const auto evicted_by = runtime->overlap_evicted_by.find(graph_key);
        std::vector<MetaliumBackendRuntime *> owners{runtime};
        for(MetaliumBackendRuntime * owner : g_metalium_runtimes) {
            if(owner->mesh == mesh && owner != runtime) owners.push_back(owner);
        }
        std::vector<std::pair<MetaliumBackendRuntime *, uint64_t>> victims;
        size_t live = 0;
        bool evictor = false;
        for(MetaliumBackendRuntime * owner : owners) {
            std::vector<ggml_metalium_trace_eviction_candidate> candidates;
            for(const auto & [key, s] : owner->trace_exec_states) {
                if(!s.captured || &s == state || (overlap.live && s.dram_high_water_mark <= overlap.address)) continue;
                if(owner == runtime && ggml_metalium_trace_retained_is_live(s.last_used, previous_pass)) {
                    live++;
                } else if(evicted_by != runtime->overlap_evicted_by.end() && evicted_by->second.first == owner && evicted_by->second.second == key) {
                    evictor = true;
                } else {
                    candidates.push_back({key, s.last_used, {}});
                }
            }
            std::sort(candidates.begin(), candidates.end(), ggml_metalium_trace_lru_before<ggml_metalium_trace_eviction_candidate>);
            for(const auto & c : candidates) victims.emplace_back(owner, c.key);
        }
        const std::string head = fmt::format("Metalium trace: capture of key {:016x} ({} nodes): tt-metal placed its command buffer at {} below the DRAM high water mark {} of {}{}",
            graph_key, graph->n_nodes, overlap.address, overlap.mark,
            overlap.live ? std::string("a live trace") : fmt::format("this capture ({} B per bank)", command), round == 0 ? "" : " again");
        const std::string kept = fmt::format("{} live traces of this step {}stay{}", live, overlap.live ? "above it " : "",
            !overlap.live && evictor ? ", and the trace whose capture evicted this key for an overlap is not evicted back" : "");
        if(overlap.live ? evictor || victims.empty() : command == 0 || victims.empty()) {
            const char * why = overlap.live ? (evictor ? "the trace whose capture evicted this key for an overlap is above it and is not evicted back" : "nothing evictable is above it")
                                            : (command == 0 ? "the refused command buffer is not among the allocated buffers" : "nothing evictable is retained");
            metalium_log(GGML_LOG_LEVEL_DEBUG, "{}; {} ({}): abandoning the capture", head, why, kept);
            refuse_capture_pass(e.what());
            return capture_fault::abandoned;
        }
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of a victim may still be queued
        uint64_t bytes = 0;
        std::string keys;
        size_t evicted = 0;
        bool room = overlap.live;
        for(const auto & [owner, key] : victims) {
            const auto victim = owner->trace_exec_states.find(key);
            bytes += victim->second.trace_bytes + victim->second.reserved_bytes;
            if(evicted < 4) keys += fmt::format(" {:016x}", key);
            else if(evicted == 4) keys += " ...";
            evicted++;
            owner->overlap_evictions++;
            metalium_trace_evict(mesh, owner, victim);
            owner->overlap_evicted_by[key] = {runtime, graph_key};
            if(!overlap.live && (room = ggml_metalium_dram_room_above(metalium_dram_free_blocks(mesh), overlap.mark, command))) break;
        }
        const std::string evictions = fmt::format("evicted {} retained traces{} ({} B of command buffers and reservations:{})", evicted,
            overlap.live ? " whose marks are above it" : "", bytes, keys);
        if(!room) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "{}; {} and no free block holds it above the mark ({}): abandoning the capture", head, evictions, kept);
            refuse_capture_pass(e.what());
            return capture_fault::abandoned;
        }
        metalium_log(GGML_LOG_LEVEL_DEBUG, "{}; {}{}, {}: capturing this pass again", head, evictions, overlap.live ? "" : " for a free block that holds it above the mark", kept);
        if(!seat_slot()) return refuse_retry();
        arm_capture();
        return capture_fault::retry;
    }

    using oom_eviction = metalium_oom_eviction;

    // Evict retained traces until `request` fits the largest free block with `reserve` bytes per bank to spare
    // (metalium_trace_evict_for_request): this runtime's traces first, stale ones before live ones, never the graph in flight;
    // for the plan (`asker`), this runtime's stale ones only. `again`: the request was refused after a round the statistics said it fit.
    oom_eviction evict_for_request(const ggml_metalium_dram_request & request, metalium_eviction_asker asker, uint64_t reserve, bool again,
                                   const std::function<bool(uint64_t)> & room = {}) const {
        return metalium_trace_evict_for_request(mesh, request, state, runtime, previous_pass, asker, reserve, again, room);
    }

    // Before an eager prefill attention node realizes its K and V windows of the cache, the free DRAM blocks are read: when
    // neither one block holds both windows nor two blocks one each (metalium_attention_windows_fit), retained traces are
    // evicted until they do, in the order of the refusal path (this runtime's stale traces, then its live ones, then the other
    // runtimes'). A retained trace keeps the ranges its capture freed reserved, so the room can be there in bytes and not in
    // blocks. Taking the traces before the fault avoids asking the allocator for blocks the reservations have cut up; two blocks
    // keep it from evicting where the allocator has room. Nothing retained, or blocks already there: the node runs as it is.
    void make_room_for_attention(const ggml_tensor * node, int index, tt::ARCH arch) {
        if(capturing || mesh == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return;
        const uint64_t banks = mesh->num_dram_channels();
        const auto [kb, vb] = metalium_attention_window_spans(node, arch, banks);
        if(std::max(kb, vb) == 0) return;
        const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        ttnn::MeshDevice * const device = mesh;
        const auto room = [device, kb = kb, vb = vb](uint64_t largest) { return metalium_attention_windows_fit(device, kb, vb, largest); };
        if(room(stats.largest_free_block_bytes)) return;
        ggml_metalium_dram_request request;
        request.bytes = (kb + vb) * banks;
        request.per_bank = kb + vb;
        request.banks = (uint32_t) banks;
        const oom_eviction evicted = evict_for_request(request, metalium_eviction_asker::eager, /*reserve*/0, /*again*/false, room);
        if(evicted.traces == 0) return;
        metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: node {} '{}' ({}){}: its K and V windows need {} and {} B per bank in one block or two, the largest free block was {} B per bank of {} B free; evicted {} retained traces ({} B of command buffers and reservations{}), the largest free block is now {} B per bank of {} B free{}",
            index, node->name, ggml_op_name(node->op), active ? fmt::format(" of key {:016x}", graph_key) : std::string(),
            kb, vb, (uint64_t) stats.largest_free_block_bytes, (uint64_t) stats.total_free_bytes,
            evicted.traces, evicted.bytes, evicted.keys, evicted.largest_after, evicted.free_after,
            evicted.fits ? "" : "; still short, the node asks (the refusal path decides)");
    }

    // An eager node threw, in round `round` of its retries (0: the first). On the DRAM allocator's Out of Memory while traces are
    // retained: evict them for the room (evict_for_request; nothing was undone, so nothing is re-taken) and say whether the node
    // can be tried again. A retry may be refused again: another round follows while the previous one evicted a trace. false:
    // another fault, a refusal after a round that evicted nothing, or one nothing retained can make room for (the caller
    // rethrows; for a refusal the line is already printed and graph_compute returns GGML_STATUS_ALLOC_FAILED). Runs whether or
    // not this pass is traced; `cgraph` is the graph whose node loop threw.
    bool recover_eager_oom(const std::exception & e, const ggml_cgraph * cgraph, const ggml_tensor * node, int index, size_t round) {
        ggml_metalium_dram_request request;
        if(!ggml_metalium_parse_dram_out_of_memory(e.what(), request)) return false;
        g_metalium_unexpected_ooms++;
        // the results idle TP shadows left on their extras go first: what a trace evicted below held is then freed
        if(round == 0) {
            metalium_tp_drop_idle_shadow_results(runtime);
            const bool lent = std::any_of(runtime->trace_exec_states.begin(), runtime->trace_exec_states.end(),
                [](const auto & kv) { return kv.second.captured && kv.second.room_lent; });
            if(lent && !runtime->room_lending_off) {
                runtime->room_lending_off = true;
                metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: an eager pass ran out of DRAM beside a trace on lent room; the lent traces go first and no trace is lent room from now on");
            }
            if(lent) {
                tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of a lent trace may still be queued
                for(auto it = runtime->trace_exec_states.begin(); it != runtime->trace_exec_states.end();) {
                    if(it->second.captured && it->second.room_lent && &it->second != state) {
                        it = metalium_trace_evict(mesh, runtime, it);
                        runtime->eager_oom_evictions++;
                    } else {
                        ++it;
                    }
                }
            }
        }
        const oom_eviction evicted = evict_for_request(request, metalium_eviction_asker::eager, /*reserve*/0, /*again*/round > 0);
        const ggml_tensor * unrolled = metalium_step_unrolled_write(cgraph, runtime->compute_batch);
        const std::string verdict = unrolled == nullptr ? std::string("out of memory, the graph fails (GGML_STATUS_ALLOC_FAILED)")
            : fmt::format("out of memory, the graph fails (GGML_STATUS_ALLOC_FAILED); node '{}' ({}) of this step wrote '{}' in place, which removing the ubatch's positions from the memory does not undo: clear the sequence before decoding it again",
                unrolled->name, ggml_op_name(unrolled->op), unrolled->view_src->name);
        const auto [held_at_start, added] = metalium_dram_graph_figures(mesh);
        return metalium_oom_round_report(fmt::format("Metalium trace: node {} '{}' ({}){}: {} {} B ({} B per bank across {} banks) in an eager pass{}, with {} B free in blocks of at most {} B per bank; {:.1f} MiB a chip held when the graph began, {:.1f} MiB more at most since",
            index, node->name, ggml_op_name(node->op), active ? fmt::format(" of key {:016x}", graph_key) : std::string(),
            ggml_metalium_dram_refusal_words(request), request.bytes, request.per_bank, request.banks, round == 0 ? "" : " again",
            request.free_per_bank, request.largest_free_block, held_at_start / 1048576.0, added / 1048576.0),
            evicted, round, "retrying the node", verdict.c_str());
    }

    // The node loop left this eager pass on a fault graph_compute returns as a status, in place of finish. The ops issued
    // before the fault are finished, so the caller may free what they write. The pass is not the key's warm-up (the nodes after
    // the fault built no program a capture could load) and its allocation log is not recorded. The results the pass computed are
    // dropped (undo_capture's rule). A KV or recurrent-store alias holds the state, not a result, and stays. `cgraph` is the
    // failed graph (an untraced pass has no `graph`).
    void fail_pass(const ggml_cgraph * cgraph) {
        tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
        runtime->trace_state = nullptr;
        if(active) state->passes--;
        for(int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * n = cgraph->nodes[i];
            if(!ggml_metalium_node_computes(n) || n->extra == nullptr || metalium_kv_state(n) != nullptr ||
               (n->view_src != nullptr && ggml_metalium_resolve_folded(n->view_src) != nullptr)) continue;
            ggml_tensor_extra_metalium * meta = (ggml_tensor_extra_metalium *)n->extra;
            meta->tensor.reset();
            meta->row_folded.reset();
        }
    }


    void record_buffer(const ggml_tensor* t) const {
        const ggml_backend_metalium_buffer_context* bufctx = metalium_buffer_of(t);
        if(bufctx == nullptr) return;
        for(const auto& b : state->buffers) if(b.first == bufctx) return;
        state->buffers.emplace_back(bufctx, bufctx->generation);
    }

    // Every buffer the trace reads still holds what the capture baked: an unmoved generation, or a compute buffer whose resets
    // keep its addresses. The extras behind a reset are fresh: replay_inject re-anchors the inputs and replay_rebind binds the outputs.
    bool buffers_current() const {
        for(const auto& b : state->buffers) {
            if(!ggml_metalium_trace_buffer_current(b.second, b.first->generation, b.first->reset_in_place)) return false;
        }
        return true;
    }

    // A replay must leave every node the capture pass bound still bound. A node the release schedule takes in a later split is
    // not counted (its reader's split frees it after the read); anything else is a stale trace that a reader would hit as a null binding.
    void check_bound() const {
        for(int i : state->bound_nodes) {
            if(bound(graph->nodes[i]) || release_scheduled(runtime->release_sched, graph->nodes[i])) continue;
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: node {} '{}' ({}) is unbound after replay of key {:016x}",
                i, graph->nodes[i]->name, ggml_op_name(graph->nodes[i]->op), graph_key);
            GGML_ASSERT(false && "a replayed trace left a node unbound");
        }
    }

    // Record every device tensor this graph reads but does not produce, with the tensor it holds now: weights and graph inputs
    // (a KV position input through every slot it is read through), and the outputs of earlier splits that reach this split
    // without a host copy. The capture about to start bakes these addresses, so every replay has to find the values there
    // again (replay_inject). A node with an empty result reads nothing.
    void pin_inputs() const {
        state->pin_plan.clear();
        std::unordered_set<const ggml_tensor*> produced(graph->nodes, graph->nodes + graph->n_nodes);
        // An in-place collective of a tensor-parallel shadow stores its whole result into its destination, which the shadow's
        // readers read in its place: this graph produces it.
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor* n = graph->nodes[i];
            if(n->view_src != nullptr && ggml_metalium_tp_node(n).has_value()) produced.insert(n->view_src);
        }
        std::unordered_set<const ggml_tensor*> seen;
        auto pin = [&](ggml_tensor* t) {
            if(t->extra == nullptr || !seen.insert(t).second) return;
            ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)t->extra;
            for(size_t slot = 0; slot < input_slots(meta); slot++) {
                const std::shared_ptr<ttnn::Tensor> * slot_ptr = input_slot(meta, slot);
                if(slot_ptr == nullptr) continue;
                const std::shared_ptr<ttnn::Tensor> & held = *slot_ptr;
                if(held == nullptr || held->storage_type() != ttnn::StorageType::DEVICE) continue;
                ggml_metalium_anchor_record(meta, runtime->anchor_serial);
                state->pin_plan.push_back({t, slot, held});
            }
        };
        for(int i = 0; i < graph->n_nodes; i++) {
            if(ggml_is_empty(graph->nodes[i])) continue;
            for(int j = 0; j < GGML_MAX_SRC; j++) {
                ggml_tensor* s = graph->nodes[i]->src[j];
                if(s == nullptr || produced.count(s) != 0) continue;
                pin(s);
                for(ggml_tensor* storage = s; is_view(storage); ) {
                    storage = storage->view_src != nullptr ? storage->view_src : storage->src[0];
                    if(storage == nullptr || produced.count(storage) != 0) break;
                    pin(storage);
                }
            }
        }
    }

    // The leaves this graph writes whole in place (a CPY or an in-place SCALE) take the anchor mark pin_inputs gives them, on an
    // eager pass of a key that may capture: the eager write-back then goes into the leaf's tensor as the capture's does, so
    // the copy the capture records is a program an eager pass compiled (tt-metal loads none under capture).
    void mark_inplace_anchors() const {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor* node = graph->nodes[i];
            if(node->op != GGML_OP_CPY && node->op != GGML_OP_SCALE) continue;
            ggml_tensor* root = metalium_inplace_view_root(node);
            if(root != NULL && root->op == GGML_OP_NONE) {
                ((ggml_tensor_extra_metalium*)root->extra)->trace_anchor = true;
            }
        }
    }

    // The tensor in a pinned input's slot is a captured trace's own output: the state its producer node is registered to holds
    // the tensor among the outputs it owns and binds on every replay. The registration alone does not decide it: llama rebuilds
    // every graph into the same context, so a node of another graph can sit at the address a captured split's node had, and the
    // registration outlives the graph it was made for. Such a node's output is an eager result, copied into the anchor like any
    // eager producer's.
    bool slot_holds_trace_output(const ggml_tensor* t, const ttnn::Tensor* held) const {
        const auto reg = runtime->traced_nodes.find(t);
        if(reg == runtime->traced_nodes.end()) return false;
        const auto st = runtime->trace_exec_states.find(reg->second);
        if(st == runtime->trace_exec_states.end() || !st->second.captured) return false;
        for(const auto& owned : st->second.node_tensors) if(owned != nullptr && owned.get() == held) return true;
        return false;
    }

    // Per-replay hot path: every input the trace reads must sit where the capture found it. An uploaded input (op == NONE)
    // still in its anchor costs nothing; one uploaded into a new tensor is copied over and rebound so later uploads land in the
    // anchor. An input another graph produces is read where that graph writes it: if that graph is itself a captured trace and
    // moved its output, this trace is stale (false; the caller captures it again against the final address); if it runs eagerly
    // its output can move every pass and is copied into the anchor by one program, where a recapture would cost far more. An input
    // held in another form than its anchor (dtype, layout, shape or tile) is not copied: the trace is stale. Every pinned
    // input's extra gets the anchor mark pin_inputs gave it at the capture: a fresh extra lost it, and without it an upload
    // or eager store of that tensor adopts a new buffer instead of writing into the one it holds (metalium_write_into_trace_anchor).
    bool replay_inject() {
        for(auto& pin : state->pin_plan) {
            ggml_tensor* t = pin.tensor;
            const std::shared_ptr<ttnn::Tensor>& anchor = pin.anchor;
            if(t->extra == nullptr) continue;
            ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)t->extra;
            ggml_metalium_anchor_record(meta, runtime->anchor_serial);
            std::shared_ptr<ttnn::Tensor> * slot = input_slot(meta, pin.slot);
            // An input read through fewer slots than the capture pinned (a KV position input re-chunked) leaves the trace stale, like a moved producer output.
            if(slot == nullptr) return false;
            if(*slot == nullptr || slot->get() == anchor.get()) continue;
            const bool produced_by_trace = t->op != GGML_OP_NONE && slot_holds_trace_output(t, slot->get());
            // Tile::operator== compares the tile and face shapes only: a store of transposed tiles (a square DRAM-sharded weight)
            // and an upload of its shape differ in the transpose flags alone.
            const tt::tt_metal::Tile tile = (*slot)->tensor_spec().tile();
            const tt::tt_metal::Tile pinned_tile = anchor->tensor_spec().tile();
            const bool same_representation = (*slot)->storage_type() == ttnn::StorageType::DEVICE
                && (*slot)->dtype() == anchor->dtype()
                && (*slot)->layout() == anchor->layout()
                && (*slot)->logical_shape() == anchor->logical_shape()
                && (*slot)->padded_shape() == anchor->padded_shape()
                && tile == pinned_tile
                && tile.get_transpose_within_face() == pinned_tile.get_transpose_within_face()
                && tile.get_transpose_of_faces() == pinned_tile.get_transpose_of_faces();
            if(g_debug_flags.print_trace_stats && (produced_by_trace || !same_representation)) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace moved    ] key={:016x} input '{}' ({}) dtype/layout/shape {}/{}/{} -> {}/{}/{}", graph_key, t->name,
                    ggml_op_name(t->op), (int)anchor->dtype(), (int)anchor->layout(), anchor->logical_shape(),
                    (int)(*slot)->dtype(), (int)(*slot)->layout(), (*slot)->logical_shape());
            }
            if(produced_by_trace || !same_representation) return false;
            if(g_debug_flags.print_trace_stats) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace copied   ] key={:016x} {} '{}' ({}) slot {} shape {}", graph_key,
                    t->op != GGML_OP_NONE ? "producer output" : "input", t->name, ggml_op_name(t->op), pin.slot, anchor->logical_shape());
            }
            ttnn::copy(**slot, *anchor);
            if(g_debug_flags.trace_verify) {
                // the anchor after the copy against the moved tensor, chip by chip, and each chip against chip 0
                tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
                const std::vector<std::vector<float>> fresh = debug_values_by_chip(**slot), held = debug_values_by_chip(*anchor);
                for(size_t c = 0; c < held.size(); c++) {
                    size_t differ = 0, first = 0;
                    const bool sized = c < fresh.size() && fresh[c].size() == held[c].size();
                    for(size_t k = 0; sized && k < held[c].size(); k++) {
                        if(!(held[c][k] == fresh[c][k]) && !(std::isnan(held[c][k]) && std::isnan(fresh[c][k]))) { if(differ++ == 0) first = k; }
                    }
                    size_t vs0 = 0;
                    for(size_t k = 0; c > 0 && held[c].size() == held[0].size() && k < held[c].size(); k++) vs0 += !(held[c][k] == held[0][k]);
                    metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace verify  ] key={:016x} copied input '{}' slot {} chip {}: {} values, {} differ from the moved tensor{}{}, {} from chip 0's anchor",
                        graph_key, t->name, pin.slot, c, held[c].size(), sized ? differ : held[c].size(),
                        sized ? "" : " (sizes differ)", differ ? fmt::format(" (first at {}: anchor {} moved {})", first, held[c][first], fresh[c][first]) : std::string(), vs0);
                }
            }
            if(t->op == GGML_OP_NONE) {
                // The slot points at the anchor again, so later uploads write in place.
                *slot = anchor;
                input_copies++;
            } else {
                producer_copies++;
            }
        }
        return true;
    }
    void replay_rebind() const {
        for(const metalium_trace_rebind & r : state->rebind_plan) {
            ggml_tensor* n = graph->nodes[r.node];
            if(n->extra == nullptr) continue;
            ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)n->extra;
            if(r.folded) {
                meta->tensor.reset();
                meta->row_folded = r.tensor;
            } else {
                meta->tensor = r.tensor;
            }
            meta->row_held = r.row_held;
            meta->held_rotation = r.held_rotation;
            meta->state_in_store = r.state_in_store;
            meta->topk_prefix = r.topk_prefix;
        }
    }

    size_t trace_bytes_bound() const {
        return metalium_trace_retention_bound(*mesh);
    }

    // Give a captured trace back and keep its state: the content's next pass captures it again without the eager pass a state
    // seen for the first time runs. For a stale trace and for every retained trace when a capture is abandoned. The caller has
    // Finished the queue first: a replay of the trace may still be queued.
    void give_back(metalium_trace_exec_state & s) const {
        ttnn::operations::trace::release_trace(mesh, s.tid);
        clear_trace(s);
        s.recapture = true;
    }

    // Drop the least recently used states of one kind beyond the bounds: `keep` states, and for captured states also
    // `keep_bytes` of command buffers and reserved ranges (the most recent one stays whatever its size). A captured state
    // gives back its device trace; erasing either kind releases what it holds.
    void retire(bool captured, size_t keep, size_t keep_bytes) const {
        std::unordered_map<uint64_t, metalium_trace_exec_state>& states = runtime->trace_exec_states;
        size_t count = 0, bytes = 0;
        for(const auto& kv : states) {
            if(kv.second.captured != captured) continue;
            count++;
            bytes += kv.second.trace_bytes + kv.second.reserved_bytes;
        }
        auto over = [&]() { return count > keep || (captured && count > 1 && bytes > keep_bytes); };
        if(!over()) return;
        if(captured) tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // an evicted trace may still be queued
        while(over()) {
            auto victim = states.end();
            for(auto it = states.begin(); it != states.end(); ++it) {
                if(it->second.captured != captured || &it->second == state) continue;
                if(victim == states.end() || it->second.last_used < victim->second.last_used) victim = it;
            }
            if(victim == states.end()) break;
            bytes -= victim->second.trace_bytes + victim->second.reserved_bytes;
            if(captured) {
                metalium_trace_evict(mesh, runtime, victim);
            } else {
                runtime->warmup.retired(victim->first, victim->second.last_used, runtime->pass_serial);
                metalium_trace_erase_state(runtime, victim);
            }
            count--;
        }
    }

    // GGML_METALIUM_TRACE_STATS, a graph seen for the first time: what makes its key new against the last new key of its node
    // count, the nodes that differ and the first field that does.
    void report_new_key() {
        if(!g_debug_flags.print_trace_stats) return;
        auto & last = runtime->stats_new_keys[props.size()];
        if(!last.second.empty()) {
            size_t differ = 0, first = 0;
            for(size_t i = 0; i < props.size(); i++) {
                if(!(props[i] == last.second[i]) && differ++ == 0) first = i;
            }
            const metalium_trace_node_props & was = last.second[first];
            const metalium_trace_node_props & now = props[first];
            std::string field;
            const auto compare = [&field](const std::string & name, int64_t a, int64_t b) {
                if(field.empty() && a != b) field = fmt::format("{} {} -> {}", name, a, b);
            };
            compare("op", was.op, now.op);
            compare("type", was.type, now.type);
            for(int d = 0; d < GGML_MAX_DIMS; d++) compare(fmt::format("ne[{}]", d), was.ne[d], now.ne[d]);
            for(int d = 0; d < GGML_MAX_DIMS; d++) compare(fmt::format("nb[{}]", d), (int64_t)was.nb[d], (int64_t)now.nb[d]);
            compare("view_offs", (int64_t)was.view_offs, (int64_t)now.view_offs);
            for(size_t k = 0; k < std::size(was.op_params); k++) compare(fmt::format("op_params[{}]", k), was.op_params[k], now.op_params[k]);
            compare("flags", was.flags, now.flags);
            compare("uses", was.uses, now.uses);
            for(int j = 0; j < GGML_MAX_SRC; j++) {
                for(int d = 0; d < GGML_MAX_DIMS; d++) compare(fmt::format("src[{}].ne[{}]", j, d), was.src[j].ne[d], now.src[j].ne[d]);
                for(int d = 0; d < GGML_MAX_DIMS; d++) compare(fmt::format("src[{}].nb[{}]", j, d), (int64_t)was.src[j].nb[d], (int64_t)now.src[j].nb[d]);
                compare(fmt::format("src[{}].type", j), was.src[j].type, now.src[j].type);
            }
            compare("node", (int64_t)(uintptr_t)was.node, (int64_t)(uintptr_t)now.node);
            compare("data", (int64_t)(uintptr_t)was.data, (int64_t)(uintptr_t)now.data);
            for(int j = 0; j < GGML_MAX_SRC; j++) {
                compare(fmt::format("src[{}].tensor", j), (int64_t)(uintptr_t)was.src[j].tensor, (int64_t)(uintptr_t)now.src[j].tensor);
                compare(fmt::format("src[{}].data", j), (int64_t)(uintptr_t)was.src[j].data, (int64_t)(uintptr_t)now.src[j].data);
            }
            metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace new key  ] key={:016x} nodes={} against key={:016x}: {} nodes differ, the first node {} '{}' ({}) in {}",
                graph_key, props.size(), last.first, differ, first, graph->nodes[first]->name, ggml_op_name(graph->nodes[first]->op),
                !field.empty() ? field : differ == 0 ? std::string("nothing (the same content)") : std::string("n_src"));
        }
        last = {graph_key, props};
    }

    void print_stats(const char* outcome) const {
        if(!g_debug_flags.print_trace_stats) return;
        size_t retained = 0, retained_bytes = 0, retained_reserved = 0, warmup_states = 0;
        for(const auto& kv : runtime->trace_exec_states) {
            retained += kv.second.captured;
            warmup_states += !kv.second.captured;
            retained_bytes += kv.second.trace_bytes;
            retained_reserved += kv.second.reserved_bytes;
        }
        // A pass that closed a capture window: its slot and the window's premises.
        const std::string window_fields = !window.closed ? std::string() : fmt::format(" slot={}@{} fences={} landed={} freed_before={} window_programs={} foreign={}",
            window.slot_bytes, window.slot_begin, window.fences, window.landed, window.freed_before, window.window_programs, window.foreign);
        const std::string line = fmt::format(
            "[trace {:<9}] key={:016x} nodes={} pass={} pinned={} copies={} bytes={} reserved={} freed={} runs={} decoys={} unowned={} mark={}{} | passes: eager={} capture={} recapture={} replay={} abandoned={} refused={} evicted={} tombstoned={} eager_oom_evictions={} capture_oom_evictions={} unexpected_oom={} overlap_evictions={} "
            "slot_evictions={} slot_refusals={} slot_misses={} guarded_oom={} guard_passthrough={} guard_unarmed={} | input copies={} producer copies={} in-place writes={} host attention={} | retained traces={} bytes={} reserved={} | warm-up states={} budget={} | command bytes/node={} "
            "| replaced extras kept={} | deferred={} | key refusals={} deferrals={}{}",
            outcome, graph_key, graph->n_nodes, state->passes, state->pin_plan.size(), input_copies + producer_copies, state->trace_bytes,
            state->reserved_bytes, hazard_bytes, plug_runs, plug_decoys, state->unowned_outputs, state->dram_high_water_mark, window_fields,
            runtime->eager_passes, runtime->captures, runtime->recaptures, runtime->replays, runtime->abandoned_captures,
            runtime->refused_captures, runtime->evicted_traces, runtime->tombstoned_keys, runtime->eager_oom_evictions, runtime->capture_oom_evictions,
            g_metalium_unexpected_ooms.load(), runtime->overlap_evictions, runtime->slot_evictions, runtime->slot_refusals, runtime->slot_misses,
            g_metalium_allocation_guard.guarded_oom.load(), g_metalium_allocation_guard.passthrough.load(), g_metalium_allocation_guard.unarmed.load(),
            runtime->input_copies, runtime->producer_copies, g_metalium_input_in_place_writes, g_metalium_host_attention_passes,
            retained, retained_bytes, retained_reserved, warmup_states, runtime->warmup.budget,
            ggml_metalium_trace_command_bytes_estimate(1, g_metalium_captured_command_bytes, g_metalium_captured_command_nodes),
            metalium_replaced_extras_kept(), runtime->deferred_captures, state->refusals, state->deferrals,
            metalium_host_times_fields() + host_fields);
        if(ggml_metalium_trace_stats_to_stderr(g_debug_flags.print_trace_stats)) {
            fmt::println(stderr, "{}", line);
        } else {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "{}", line);
        }
    }

    // Before metalium_kv_prepare_graph: a captured graph passed again in the same node array is compared with its captured
    // content node for node, the fields its key hashes. On a match the pass takes that key, and this returns the K/V plan slot
    // of its state; null for any other graph, which begin keys by building and hashing its content.
    // `seen`, `same`: the graph's record and whether it still describes the graph (metalium_graph_seen_of), null when off.
    std::optional<MetaliumKvGraphPlan> * recognise(ggml_backend_metalium_context* ctx, const ggml_cgraph* cgraph, metalium_graph_seen * seen, bool same) {
        if(!g_metalium_trace_enabled) return nullptr;
        const auto known = ctx->runtime->keys_by_nodes.find(cgraph->nodes);
        if(known == ctx->runtime->keys_by_nodes.end()) return nullptr;
        const auto it = ctx->runtime->trace_exec_states.find(known->second);
        if(it == ctx->runtime->trace_exec_states.end() || !it->second.captured || it->second.props.size() != (size_t)cgraph->n_nodes) {
            return nullptr;
        }
        // GGML_METALIUM_GRAPH_SAME: a graph seen unchanged since its content last matched this key's props (metalium_graph_seen)
        // is not compared again, except every GGML_METALIUM_GRAPH_SAME_CHECK_EVERY passes (0: never).
        static const uint64_t check_every = (uint64_t) ggml_metalium_env_int("GGML_METALIUM_GRAPH_SAME_CHECK_EVERY", 256, 0, INT64_MAX);
        const bool kept = same && seen != nullptr && seen->recognised == known->second;
        // GGML_METALIUM_GRAPH_DIGEST_VERIFY=1: a digest hit also runs the full compare and aborts where they disagree
        static const bool digest_verify = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_VERIFY");
        if(!kept && digest_hit != nullptr && digest_hit->key == known->second) {
            if(digest_verify) {
                metalium_trace_node_props p;
                for(int i = 0; i < cgraph->n_nodes; i++) {
                    const size_t size = metalium_trace_node_props_of(cgraph, i, p);
                    GGML_ASSERT(std::memcmp(&p, &it->second.props[i], size) == 0 &&
                                "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the digest matched a graph the full compare does not");
                }
            }
            unchanged = true;
            graph_key = known->second;
            return &it->second.kv_plan;
        }
        if(!kept || digest_verify || (check_every != 0 && seen->same_passes % check_every == 0)) {
            // GGML_METALIUM_TRACE_RECOGNISE_FAST=1: the same comparison field by field, without building each node's props
            static const bool fast = ggml_metalium_env_flag("GGML_METALIUM_TRACE_RECOGNISE_FAST");
            bool match = true;
            if(fast) {
                for(int i = 0; match && i < cgraph->n_nodes; i++) {
                    match = metalium_trace_node_props_match(cgraph, i, it->second.props[i]);
                }
            } else {
                metalium_trace_node_props p;
                for(int i = 0; match && i < cgraph->n_nodes; i++) {
                    const size_t size = metalium_trace_node_props_of(cgraph, i, p);
                    match = std::memcmp(&p, &it->second.props[i], size) == 0;
                }
            }
            if(!match) {
                GGML_ASSERT((!kept || !digest_verify) && "GGML_METALIUM_GRAPH_DIGEST_VERIFY: a graph kept as unchanged no longer matches its key");
                if(kept) {
                    metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: a graph of {} nodes changed in place with no buffer or tensor "
                        "initialised since its last pass; its key {:016x} is compared in full from now on (GGML_METALIUM_GRAPH_SAME=0 "
                        "unset or =0 keeps the shortcut off)", cgraph->n_nodes, known->second);
                    g_metalium_graph_same_missed++;
                }
                if(seen != nullptr) seen->recognised.reset();
                return nullptr;
            }
            if(seen != nullptr) seen->recognised = known->second;
            full_match_key = known->second;
        } else {
            g_metalium_graph_same_hits++;
        }
        unchanged = true;
        graph_key = known->second;
        return &it->second.kv_plan;
    }

    // Returns true if the graph was fully served by REPLAY, false to run the node loop eagerly (on the capture pass, with
    // capture recording active). Pass 1 is the eager warmup (JIT compile, weight pre-transpose, allocs), pass 2 captures,
    // pass 3+ replay. The stateful exclusions (metalium_trace_exclusion_reason) run eagerly and leave the graph's trace state
    // untouched. `release`: the activation-release schedule this graph's node loop frees under, null when it runs without one;
    // `kv_plan`: the graph's K/V structure metalium_kv_prepare_graph ran under.
    bool begin(ggml_backend_metalium_context* ctx, ggml_cgraph* cgraph, const MetaliumReleaseScheduler * release,
            const MetaliumKvGraphPlan & kv_plan) {
        ctx->runtime->trace_state = nullptr;
        // Set before the pass is judged: an eager node's recovery evicts retained traces whether or not this pass is one the trace machinery sees.
        mesh  = ctx->device->get_mesh_device().get();
        runtime = ctx->runtime;
        if(!g_metalium_trace_enabled) {
            return false;
        }
        if(const char * reason = metalium_trace_exclusion_reason(cgraph, kv_plan, unchanged); reason != nullptr) {
            metalium_log_once(fmt::format("Metalium trace: a graph runs eagerly and keeps no trace state: {}", reason));
            return false;
        }
        metalium_host_step("exclusion");
        check_test_l1_tenant();
        active = true;
        graph = cgraph;
        decode_lowerings = metalium_kv_decode_lowerings(cgraph, kv_plan);
        metalium_host_step("decode_lowerings");
        if(!unchanged) {
            metalium_trace_graph_props(cgraph, props);
            graph_key = metalium_trace_props_hash(props);
            runtime->keys_by_nodes[cgraph->nodes] = graph_key;
            metalium_host_step("props_hash");
        }
        // a split of the compute in flight, or a member's tensor-parallel shadow: its step's members are known
        mapped = runtime->compute_batch.holds(cgraph, graph_key) || runtime->compute_batch.holds_shadow(cgraph, graph_key);
        metalium_host_step("batch_holds");
        const uint64_t pass_serial = ++runtime->pass_serial;
        auto it = runtime->trace_exec_states.find(graph_key);
        if(it == runtime->trace_exec_states.end()) {
            // A graph that comes back after its warm-up state was retired tells the budget the working set it needed (a step's split
            // count); the retirement below then covers it from the next pass on.
            runtime->warmup.arrived(graph_key, pass_serial);
            retire(/*captured*/false, runtime->warmup.budget - 1, 0);
            it = runtime->trace_exec_states.emplace(graph_key, metalium_trace_exec_state{}).first;
            report_new_key();
        }
        state = &it->second;
        previous_pass = state->last_used;   // 0 for a graph seen for the first time
        state->passes++;
        state->last_used = pass_serial;
        state->n_nodes = (uint32_t)cgraph->n_nodes;

        if(state->captured) {
            if(!unchanged && !(state->props == props)) {
                metalium_log(GGML_LOG_LEVEL_WARN, "Metalium trace: graph content hash collision on key {:016x}, running the graph eagerly", graph_key);
                active = false;
                return false;
            }
            metalium_host_step("state");
            const bool current = buffers_current();
            metalium_host_step("buffers_current");
            const bool same_lowerings = state->decode_lowerings == decode_lowerings;
            static const bool l1_guard = ggml_metalium_env_flag("GGML_METALIUM_TRACE_L1_GUARD", true);
            const bool l1_freed = state->l1_freed;
            if(l1_freed) {
                release_l1_pinning_traces();   // another trace that may be kept gives its L1 up first
                place_test_l1_tenant();
            }
            const std::optional<uint64_t> l1_now = l1_guard || l1_freed ? std::optional<uint64_t>(mesh->lowest_occupied_compute_l1_address()) : std::nullopt;
            const bool l1_current = ggml_metalium_trace_l1_replays(l1_freed, l1_guard, state->l1_lowest_at_capture, l1_now);
            metalium_host_step("l1_guard");
            const metalium_host_phases::clock::time_point injecting = g_debug_flags.print_trace_stats
                ? metalium_host_phases::clock::now() : metalium_host_phases::clock::time_point{};
            if(current && same_lowerings && l1_current && replay_inject()) {
                const bool verify = g_debug_flags.trace_verify
                    && ggml_metalium_trace_verify_due(state->replays + 1, g_debug_flags.trace_verify_every);
                metalium_host_step("replay_inject");
                if(verify) verify_before_replay();
                const metalium_host_phases::clock::time_point queued = g_debug_flags.print_trace_stats
                    ? metalium_host_phases::clock::now() : metalium_host_phases::clock::time_point{};
                if(g_debug_flags.print_trace_stats) g_metalium_host_ledger.replay_enqueued_now();
                ttnn::operations::trace::execute_trace(mesh, state->tid, std::nullopt, /*blocking*/false);
                if(g_debug_flags.print_trace_stats) {
                    metalium_host_phases & h = g_metalium_host_phases;
                    const auto now = metalium_host_phases::clock::now();
                    host_fields = fmt::format(" | graph_same hits={} missed={} | host us: since_return={} uploads={} readbacks={} (rows wait={} copy={} widen={}) before_inject={} inject={} queue={}",
                        g_metalium_graph_same_hits.load(), g_metalium_graph_same_missed.load(),
                        h.returned == metalium_host_phases::clock::time_point{} ? -1 : metalium_host_phases::ns(h.returned, h.entered) / 1000,
                        h.upload_ns / 1000, h.readback_ns / 1000, h.rows_wait_ns / 1000, h.rows_copy_ns / 1000, h.rows_widen_ns / 1000,
                        metalium_host_phases::ns(h.entered, injecting) / 1000,
                        metalium_host_phases::ns(injecting, queued) / 1000, metalium_host_phases::ns(queued, now) / 1000);
                    h.upload_ns = h.readback_ns = 0;
                    h.rows_wait_ns = h.rows_copy_ns = h.rows_widen_ns = 0;
                }
                metalium_host_step("execute_trace");
                replay_rebind();
                metalium_host_step("rebind");
                check_bound();
                metalium_host_step("check_bound");
                if(g_debug_flags.print_trace_stats) host_fields += g_metalium_host_steps.take_fields();
                runtime->replays++;
                state->replays++;
                runtime->input_copies += input_copies;
                runtime->producer_copies += producer_copies;
                print_stats("replay");
                if(verify) {
                    // The same pass again, eagerly, from the pre-replay stores; finish() compares.
                    verify_after_replay();
                    runtime->trace_state = state;
                    return false;
                }
                return true;
            }
            // The trace is stale: a producer moved its output since the capture, a buffer it read (not a compute buffer, whose reset
            // keeps the addresses) moved its generation without releasing it, or the proof gave a decode attention node another
            // lowering or sliding window than the capture ran. Give the trace back and capture again: this pass against the current
            // addresses, the next one on new lowerings, after this eager pass ran them.
            if(!current) {
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} outlived the reset of a buffer it read, capturing it again", graph_key);
            } else if(!l1_current && !l1_freed) {
                // The first of a runtime at INFO with what it means, the rest at DEBUG: on a mesh every collective's first
                // call for a new shape (a new prompt length) moves the L1 floor, so a long-lived server recaptures routinely.
                const ggml_log_level level = runtime->l1_recaptures++ == 0 ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG;
                metalium_log(level, "Metalium trace: key {:016x} ({} nodes): a live L1 buffer at {:#x} lies below the lowest one at its capture ({}), capturing it again{}",
                    graph_key, graph->n_nodes, l1_now.value_or(0),
                    state->l1_lowest_at_capture ? fmt::format("{:#x}", *state->l1_lowest_at_capture) : std::string("none"),
                    level == GGML_LOG_LEVEL_INFO ? " (a replay does not check its circular buffers against L1 buffers placed after "
                        "the capture; further recaptures are logged at debug level and counted in l1_recaptures)" : "");
            } else if(!same_lowerings && g_debug_flags.print_trace_stats) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace lowering ] key={:016x} nodes={}: decode attention [{}] against the captured [{}], "
                    "the trace given back", graph_key, graph->n_nodes, metalium_decode_lowerings_text(decode_lowerings),
                    metalium_decode_lowerings_text(state->decode_lowerings));
            }
            const bool l1_busy = l1_freed && !l1_current;
            if(l1_busy) {
                runtime->l1_busy++;
                print_l1_event(fmt::format("[trace l1 busy  ] key={:016x} live={}", graph_key, metalium_l1_live_reserve(mesh)));
            }
            tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());
            give_back(*state);
            if(l1_busy) state->own_eager_pass = false;   // an op that plans from the free L1 may ask for another program
            if(unchanged) metalium_trace_graph_props(cgraph, props);   // the capture that follows keeps them
        }
        // The node loop of this pass reads and fills the state's constant rows (ARANGE rows, SSM_CONV selectors, GDN constants,
        // RoPE tables, SSM_SCAN constants, view write ids, the MUL_MAT_ID expert stack and its sparsity operand).
        runtime->trace_state = state;
        // A retained trace of another key that keeps results in L1 holds that span below every program this pass lays out, and
        // the pass's own results stack on it: it goes first (a row-bucket shadow at another key after the KV shrank or grew, or
        // a graph the compute buffer's reset did not reach).
        release_l1_pinning_traces();
        read_outside = ggml_metalium_split_results_read_outside(cgraph, [cgraph](int i) { return metalium_graph_node_uses(cgraph, i); });
        // These constants are written from the host in an eager pass, never under capture. A capture loads only programs an eager
        // pass compiled: a leaf whose stored form changed since the key's last eager pass began asks for one more. A key whose
        // capture failed stays eager; a capture is planned and made room for last, so a refused one costs nothing else; a tombstoned
        // key runs eagerly without the log while its tombstone holds. A key whose first eager pass logged for the prediction left
        // none, and whose merged ranges the plan would not admit now, runs a second before its capture. A key that waits on a
        // constant gate past its second eager pass says which, once per key and gate: a gate that never opens keeps the key eager
        // without a refusal.
        const char * waits = nullptr;
        if(state->passes >= 2 && !state->capture_refused && runtime->warmup.settled(previous_pass)) {
            waits = metalium_graph_lacks_sink_layout(cgraph, *ctx->device) ? "an attention sink layout"
                : !arange_rows_ready() ? "an ARANGE row" : !ssm_conv_selectors_ready() ? "an SSM_CONV selector"
                : !gdn_constants_ready() ? "a GATED_DELTA_NET constant tile" : !rope_tables_ready() ? "a RoPE table"
                : !ssm_scan_constants_ready() ? "an SSM_SCAN constant tile" : !view_write_ids_ready() ? "a view write's row ids"
                : !topk_chunk_labels_ready() ? "a chunked TOP_K's labels"
                : !expert_operands_ready() ? "a MUL_MAT_ID expert operand" : nullptr;
            if(waits != nullptr && state->passes >= 3 && state->wait_reported != waits) {
                state->wait_reported = waits;
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: key {:016x} ({} nodes) still waits for {} its eager passes write, after {} passes",
                    graph_key, graph->n_nodes, waits, state->passes - 1);
            }
        }
        if(state->passes >= 2 && !state->capture_refused && runtime->warmup.settled(previous_pass) && waits == nullptr
                && stores_settled() && decode_lowerings_settled() && !defers_to_steady_pass(release)
                && plan_capture(release)) {
            // The inputs already sit in the tensors the capture bakes; nothing is copied before or during it.
            pin_inputs();
            for(int i = 0; i < cgraph->n_nodes; i++) runtime->traced_nodes[cgraph->nodes[i]] = graph_key;
            arm_capture();
            return false;
        }
        if(g_debug_flags.trace_verify) verify_print_stores("eager");
        state->eager_store_generation = g_metalium_store_generation;
        state->own_eager_pass = true;
        state->eager_decode_lowerings = decode_lowerings;
        state->inert_nodes.clear();   // this pass's node loop names the nodes its fusions fold away
        if(!state->capture_refused && !state->tombstoned()) {
            mark_inplace_anchors();
        }
        if(g_metalium_trace_reserve_enabled && !state->capture_refused && !state->tombstoned()) {
            // An eager pass of a key that may capture later runs with the log on too, behind the reservation's switch: what it
            // allocates and frees is the reservation its capture is planned with. A capture pass logs whatever the switch says: its
            // retry reads the log. The allocator's free blocks and alignment now are where the log's replay starts.
            log_free_at_start = metalium_dram_free_blocks(mesh);
            log_alignment = mesh->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
            log_allocations(true);
            if(release != nullptr) {
                const std::unordered_set<const ggml_tensor*> nodes(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
                for(const auto & item : release->final_release_at) {
                    for(ggml_tensor * t : item.second) {
                        if(nodes.count(t) != 0 && release->input_copies.count(t) == 0) capture_releases.insert(t);
                    }
                }
            }
        } else {
            state->plan_events.clear();   // a pass without the log: the last log is stale for the capture's plan
        }
        return false;
    }

    // Run after the node loop to close an in-progress capture; no-op unless this pass is capturing. false: the capture failed
    // placing its command buffer and the caller runs the node loop again (under capture after an eviction made room, eagerly
    // after the capture was abandoned) and calls finish once more. Capture only RECORDS the command stream, so execute_trace
    // runs once here to populate this pass's outputs.
    bool finish() {
        // Tracing off or an ineligible stateful graph: nothing to settle.
        if(!active) return true;
        warmup_l1_held.clear();
        if(verifying) {
            runtime->trace_state = nullptr;
            verify_report();
            return true;
        }
        if(!capturing) {
            runtime->trace_state = nullptr;
            state->eager_end_store_generation = g_metalium_store_generation;
            record_eager_log();
            runtime->eager_passes++;
            print_stats("eager");
            return true;
        }
        log_allocations(false);
        const uint32_t trace_bytes_before = mesh->get_trace_buffers_size();
        try {
            close_recording();   // writes the command buffer to DRAM, in the slot when one is held
        } catch(const std::exception& e) {
            // The command buffer had no room, or the close failed otherwise: the caller runs the node loop again, under capture when
            // retained traces were evicted for the room, eagerly when the capture was abandoned; then calls finish once more.
            recover_capture_fault(e, /*recording*/false);
            return false;
        }
        runtime->trace_state = nullptr;
        g_metalium_trace_capturing = false;
        state->captured = true;
        state->replays = 0;
        state->trace_bytes = mesh->get_trace_buffers_size() - trace_bytes_before;
        state->last_command_bytes = state->trace_bytes;
        state->command_range = window.landed != 0 ? ggml_metalium_dram_range{window.landed, window.landed + window.command_bytes}
                                                  : ggml_metalium_dram_range{0, 0};
        state->l1_lowest_at_capture = mesh->lowest_occupied_compute_l1_address();
        state->dram_high_water_mark = allocation_log.high_water_mark;   // the log came off before end_trace_capture: tt-metal's window
        g_metalium_captured_command_bytes += state->trace_bytes;   // the estimate learns from every capture, kept or not
        g_metalium_captured_command_nodes += graph->n_nodes;
        g_metalium_captured_command_programs += allocation_log.programs;   // the log came off before end_trace_capture
        uint64_t & family = g_metalium_command_families[{mesh, (uint64_t)graph->n_nodes, state->eager_programs}];
        family = std::max<uint64_t>(family, state->trace_bytes);
        if(allocation_log.programs != 0) {
            g_metalium_captured_command_per_program = std::max<uint64_t>(g_metalium_captured_command_per_program,
                (state->trace_bytes + allocation_log.programs - 1) / allocation_log.programs);
        }
        // What the capture pass took, read before the retention bounds below free anything (GGML_METALIUM_TRACE_MEM).
        const int64_t dram_measured = g_debug_flags.print_trace_mem
            ? (int64_t)ggml_metalium_dram_allocated(mesh) - (int64_t)dram_allocated_before : 0;
        state->props = std::move(props);
        state->decode_lowerings = decode_lowerings;
        state->kv_plan.reset();
        snapshot_nodes();
        // The tensors the release schedule unbound during the capture stay alive for the trace's replays.
        for(auto& item : released) {
            if(std::get<1>(item) != nullptr) state->held.push_back(std::get<1>(item));
            if(std::get<2>(item) != nullptr) state->held.push_back(std::get<2>(item));
        }
        // GGML_METALIUM_TRACE_OWN_HELD=1: a result still alive in a held form (head-major, hc token rows, GDN heads) that no reader
        // outside the graph reads is owned by the state too, so the compute-buffer reset between a step's ubatch graphs keeps the trace.
        if(metalium_trace_own_held_on(mesh)) {
            for(int i = 0; i < graph->n_nodes; i++) {
                const ggml_tensor * n = graph->nodes[i];
                const auto * meta = (const ggml_tensor_extra_metalium *)n->extra;
                if(meta == nullptr || read_outside.count(n) != 0) continue;
                for(const std::shared_ptr<ttnn::Tensor> * form : {&meta->heads_major, &meta->streams_rows, &meta->gdn_heads}) {
                    if(*form != nullptr) state->held.push_back(*form);
                }
            }
        }
        released.clear();
        if(!reserve_after_capture()) {
            refuse_capture();
            print_stats("refused");
            return true;
        }
        // The retained set judged on the measurement (compute-policy.hpp, "The step against the trace byte bound"): live retained
        // traces at their measured bytes, this trace at its measured command buffer and reservation. Over the bound the step does
        // not fit: this capture and the step's other captures are released and the step is tombstoned.
        {
            const uint64_t bound = trace_bytes_bound();
            const std::vector<ggml_metalium_trace_step_split> splits = step_splits();
            const ggml_metalium_trace_step_footprint measured =
                ggml_metalium_trace_step_bytes(splits, previous_pass, state->trace_bytes, state->reserved_bytes, /*planned_captured*/true);
            if(measured.measured > bound) {
                // A capture paid (capture=), not a refused pass (this pass ran the trace once); the key's line names the crossing.
                runtime->captures++;
                runtime->recaptures += state->recapture;
                state->recapture = false;
                const uint32_t own_command = state->trace_bytes;
                const uint64_t own_reserved = state->reserved_bytes;
                tombstone_step(std::make_shared<ggml_metalium_trace_step_tombstone>(
                    ggml_metalium_trace_step_tombstone_for(splits, previous_pass, bound, graph_key, own_command, own_reserved, /*captured*/true)), /*own_capture*/true);
                report_tombstone_refusal();
                ggml_metalium_trace_mem_report(mesh, runtime, "tombstone", graph_key, footprint.planned, footprint.largest, dram_measured, own_command,
                    planned_reserve, own_reserved, planned_command);
                print_stats("tombstone");
                return true;
            }
        }
        ttnn::operations::trace::execute_trace(mesh, state->tid, std::nullopt, /*blocking*/false);
        runtime->captures++;
        runtime->recaptures += state->recapture;
        const char* outcome = state->recapture ? "recapture" : "capture";
        state->recapture = false;

        // Retire the least recently used captured states beyond the bounds; their anchors go with them.
        retire(/*captured*/true, std::max(MAX_CAPTURED_TRACES, runtime->warmup.budget), trace_bytes_bound());
        ggml_metalium_trace_mem_report(mesh, runtime, "captured", graph_key, footprint.planned, footprint.largest, dram_measured, state->trace_bytes,
            planned_reserve, state->reserved_bytes, planned_command);
        print_stats(outcome);
        return true;
    }
};

static void metalium_release_tensor(ggml_tensor * tensor) {
    auto * meta = (ggml_tensor_extra_metalium *)tensor->extra;
    if(meta == nullptr) {
        return;
    }
    if(meta->tensor == nullptr && meta->row_folded == nullptr && meta->heads_major == nullptr && meta->streams_rows == nullptr) {
        return;
    }
    meta->tensor.reset();
    meta->row_folded.reset();
    meta->gdn_heads.reset();
    meta->heads_major.reset();
    meta->streams_rows.reset();
    meta->released = true;
    meta->l1_handoff.reset();
    meta->l1_handoff_copies.clear();
}

static void metalium_release_finalize_schedule(MetaliumReleaseScheduler & sched, const ggml_cgraph * cgraph,
        const metalium_trace_compute_batch * batch) {
    auto global_use_count = [&](const ggml_tensor * t) { return metalium_graph_use_count(cgraph, t); };

    auto fully_local = [&](ggml_tensor * t) -> bool {
        const int32_t global_uses = global_use_count(t);
        const auto it = sched.metalium_direct_uses.find(t);
        const int32_t metalium_uses = it == sched.metalium_direct_uses.end() ? 0 : it->second;
        return global_uses >= 1 && metalium_uses == global_uses;
    };

    // A copy the scheduler made of another backend's result replaced that source in its readers and is not in the graph; only
    // this backend's nodes read it, so it goes after its last reader too.
    auto in_graph = [&](const ggml_tensor * t) {
        const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
        return pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, pos);
    };
    auto input_copy = [&](const ggml_tensor * t) {
        return !in_graph(t) && t->op == GGML_OP_NONE && t->view_src == nullptr &&
            (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0 && metalium_resident_leaf(t);
    };
    auto views_local = [&](ggml_tensor * t) {
        const auto views = sched.views_by_source.find(t);
        return views == sched.views_by_source.end() ||
            std::all_of(views->second.begin(), views->second.end(), [&](ggml_tensor * view) { return fully_local(view); });
    };

    std::unordered_set<ggml_tensor *> releasable;
    for(const auto & item : sched.last_reader) {
        ggml_tensor * producer = item.first;
        if(input_copy(producer)) {
            releasable.insert(producer);
            sched.input_copies.insert(producer);
            continue;
        }
        if(metalium_release_can_release_structural(producer) && fully_local(producer) && views_local(producer)) {
            releasable.insert(producer);
        }
    }

    // A result of these splits with one use outside them (a node of a CPU split between two of them) is copied out once, into
    // a copy that node's split reads. Several outside uses (copies for more than one backend) keep the result to the end.
    if(batch != nullptr) {
        std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
        for(size_t k = 0; k < batch->splits.size(); k++) {
            const ggml_cgraph & split = batch->splits[k].view;
            for(int i = 0; i < split.n_nodes; i++) {
                ggml_tensor * node = split.nodes[i];
                const auto uses = sched.metalium_direct_uses.find(node);
                const int32_t local_uses = uses == sched.metalium_direct_uses.end() ? 0 : uses->second;
                if(!ggml_metalium_node_computes(node) || !metalium_release_can_release_structural(node) ||
                    global_use_count(node) != local_uses + 1 || !views_local(node)) {
                    continue;
                }
                const auto reader = sched.release_reader.find(node);
                sched.copy_out_at[reader == sched.release_reader.end() ? nullptr : reader->second].push_back(node);
                g_metalium_copy_out[node] = &sched;
            }
            if(k + 1 == batch->splits.size()) {
                break;
            }
            for(ggml_tensor ** gap = split.nodes + split.n_nodes; gap < batch->splits[k + 1].view.nodes; gap++) {
                for(int j = 0; j < GGML_MAX_SRC; j++) {
                    const ggml_tensor * src = (*gap)->src[j];
                    if(src != nullptr && src->data != nullptr && src->buffer != nullptr &&
                        ggml_backend_buffer_is_host(src->buffer) && !in_graph(src)) {
                        sched.copy_targets.insert(src->data);
                    }
                }
            }
        }
    }

    sched.final_release_at.clear();
    for(const auto & item : sched.release_at) {
        ggml_tensor * reader = item.first;
        for(ggml_tensor * producer : item.second) {
            const auto final_reader = sched.release_reader.find(producer);
            if(final_reader != sched.release_reader.end() &&
                final_reader->second == reader &&
                releasable.contains(producer)) {
                sched.final_release_at[reader].push_back(producer);
            }
        }
    }
    // A node the compiler folded into a fusion root has no position above (the last-reader rule reads through it) and no storage
    // when its split computes whole. A part an eval callback computes is analyzed alone, so the node can compute there: it goes
    // after its last reader in graph order (a no-op where it did not compute).
    for(ggml_tensor * producer : releasable) {
        if(sched.release_reader.count(producer) == 0) {
            sched.final_release_at[sched.last_reader.at(producer)].push_back(producer);
        }
    }

    sched.finalized = true;
}

// Results a step's nodes still hold from the previous step. A graph llama.cpp reuses (llm_graph_result::can_reuse) skips
// ggml_backend_sched_alloc_graph, so no compute buffer reset frees them. At the step's first compute an op node's result in
// a compute buffer is dropped as the reset would drop it (a trace that baked its buffer keeps it); inputs, views, KV roots
// and trace anchors stay. Returns the results dropped. A step short of its planned room takes it back from the traces
// captured on lent room (trace-room.hpp) that are not its members, least recently used first.
static void metalium_trace_reclaim_lent_room(ggml_backend_metalium_context * ctx, metalium_trace_compute_batch & batch) {
    MetaliumBackendRuntime * runtime = ctx->runtime;
    if(runtime == nullptr || runtime->mesh == nullptr) return;
    const auto lent = [&](const metalium_trace_exec_state & s) { return s.captured && s.room_lent; };
    if(std::none_of(runtime->trace_exec_states.begin(), runtime->trace_exec_states.end(), [&](const auto & kv) { return lent(kv.second); })) {
        return;
    }
    ttnn::MeshDevice * mesh = runtime->mesh;
    const auto free_now = [mesh] {
        const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        return (uint64_t) stats.total_free_bytes * mesh->num_dram_channels();
    };
    const uint64_t room = metalium_graph_footprint_step_room(ctx->device);
    const uint64_t before = free_now();
    if(ggml_metalium_trace_room_reclaim(room, before) == 0) return;
    metalium_tp_drop_idle_shadow_results(runtime);
    batch.key_members();
    bool finished = false;
    size_t evicted = 0;
    while(ggml_metalium_trace_room_reclaim(room, free_now()) != 0) {
        auto victim = runtime->trace_exec_states.end();
        for(auto it = runtime->trace_exec_states.begin(); it != runtime->trace_exec_states.end(); ++it) {
            if(!lent(it->second) || batch.keys.count(it->first) != 0) continue;
            if(victim == runtime->trace_exec_states.end() || it->second.last_used < victim->second.last_used ||
               (it->second.last_used == victim->second.last_used && it->first < victim->first)) {
                victim = it;
            }
        }
        if(victim == runtime->trace_exec_states.end()) break;
        if(!finished) {
            tt::tt_metal::distributed::Finish(mesh->mesh_command_queue());   // a replay of the victim may still be queued
            finished = true;
        }
        metalium_trace_evict(mesh, runtime, victim);
        runtime->evicted_traces++;
        evicted++;
    }
    if(evicted != 0 && g_debug_flags.print_trace_stats) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium trace: a step planning {} MB of room with {} MB free evicted {} traces on lent room; {} MB free now",
            room >> 20, before >> 20, evicted, free_now() >> 20);
    }
}

// `digest`: the matching graph digest of a step that is one split over the digest's node array (GGML_METALIUM_GRAPH_DIGEST),
// whose kept node list replaces the split's scan; null otherwise. `own`: the record of the computed graph's node array
// (GGML_METALIUM_BUCKET_SEEN_SCANS), which keeps the list of the split over that array.
static size_t metalium_release_stale_step_results(ggml_backend_metalium_context * ctx, const metalium_trace_compute_batch & batch,
                                                  metalium_graph_digest * digest, metalium_graph_seen * own) {
    static const bool digest_verify = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_VERIFY");
    size_t dropped = 0;
    for(const metalium_trace_compute_batch::split & split : batch.splits) {
        // the split's nodes that may hold a result of this device's compute buffer, kept while the graph is seen the same or
        // its digest matches; the buffer's usage and type are checked per node below
        bool same = false;
        metalium_graph_seen * seen = metalium_graph_seen_of(ctx->runtime, &split.view, same);
        if(seen == nullptr && own != nullptr && own->epoch == metalium_tensor_epoch() && own->nodes.size() == (size_t) split.view.n_nodes &&
           own->nodes.data() != nullptr &&
           std::memcmp(own->nodes.data(), split.view.nodes, own->nodes.size() * sizeof(ggml_tensor *)) == 0) {
            seen = own;
        }
        metalium_graph_digest * const dg = digest != nullptr && batch.splits.size() == 1 &&
            (const void *) split.view.nodes == digest->nodes_base && (size_t) split.view.n_nodes == digest->nodes.size() ? digest : nullptr;
        const std::vector<ggml_tensor *> * list = nullptr;
        std::vector<ggml_tensor *> found;
        if(seen != nullptr && seen->results && !digest_verify) {
            list = &*seen->results;
        } else if(dg != nullptr && dg->stale_nodes && !digest_verify) {
            list = &*dg->stale_nodes;
        } else {
            for(int i = 0; i < split.view.n_nodes; i++) {
                ggml_tensor * node = split.view.nodes[i];
                if(node->op == GGML_OP_NONE || node->view_src != nullptr || node->extra == nullptr || node->buffer == nullptr) {
                    continue;
                }
                found.push_back(node);
            }
            // GGML_METALIUM_GRAPH_DIGEST_VERIFY=1: the kept list against the scan, aborting where they differ
            GGML_ASSERT((dg == nullptr || !dg->stale_nodes || *dg->stale_nodes == found) &&
                        (seen == nullptr || !seen->results || *seen->results == found) &&
                        "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the kept stale-result list differs from the graph's");
            if(seen != nullptr) {
                seen->results = std::move(found);
                list = &*seen->results;
            } else if(dg != nullptr) {
                dg->stale_nodes = std::move(found);
                list = &*dg->stale_nodes;
            } else {
                list = &found;
            }
        }
        for(ggml_tensor * node : *list) {
            if(node->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE || !ggml_backend_metalium_device_supports_buft(ctx->dev, node->buffer->buft)) {
                continue;
            }
            auto * meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
            if(meta->trace_anchor || meta->is_kv_cache() || (meta->tensor == nullptr && meta->row_folded == nullptr &&
               meta->slot_rows == nullptr && meta->group_rows == nullptr && meta->heads_major == nullptr &&
               meta->streams_rows == nullptr)) {
                continue;
            }
            meta->tensor.reset();
            meta->row_folded.reset();
            meta->slot_rows.reset();
            meta->group_rows.reset();
            meta->heads_major.reset();
            meta->streams_rows.reset();
    meta->expert_slab = false;
            dropped++;
        }
    }
    return dropped;
}

bool metalium_release_activations_enabled(
        const ggml_cgraph * cgraph,
        uint64_t l1_size_per_core) {
    if(g_debug_flags.release_activations) {
        return true;
    }
    for(int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if(ggml_metalium_requires_automatic_activation_release(
                node->op, node->ne[0], l1_size_per_core)) {
            return true;
        }
    }
    return false;
}

// The persistent leaves of this device that a step's graphs show to be KV roots or recurrent stores, adopted before any node
// runs (kv-cache.hpp): every use of a plain leaf in the step is judged together, its device storage made from its plain
// bytes, and every trace state that read its buffer released. A storage the allocator refuses evicts retained traces and is
// made again, round after round while a round evicts something; refused with nothing more to give back, the leaf stays plain
// and the step fails (GGML_STATUS_ALLOC_FAILED) before any node runs. A KV root a split's tensor-parallel plan splits by
// head (`kv_placed`) is adopted as each chip's heads, a recurrent store it splits (`store_placed`) as each chip's slice of every row.
static enum ggml_status metalium_adopt_step_leaves(ggml_backend_metalium_context * ctx, const std::vector<const ggml_cgraph *> & step,
        const std::unordered_map<const ggml_tensor *, ggml_metalium_split_state> & kv_placed,
        const std::unordered_map<const ggml_tensor *, ggml_metalium_tp_upload> & store_placed) {
    std::unordered_map<ggml_tensor *, std::vector<const ggml_tensor *>> uses;
    std::vector<ggml_tensor *> leaves;
    const auto use = [&](const ggml_tensor * tensor, const ggml_tensor * node) {
        ggml_tensor * leaf = const_cast<ggml_tensor *>(metalium_persistent_leaf(tensor));
        if(leaf == nullptr || leaf->extra == nullptr || metalium_leaf_kind(leaf) != ggml_metalium_leaf_kind::plain ||
           !ggml_backend_metalium_device_supports_buft(ctx->dev, leaf->buffer->buft)) {
            return;
        }
        auto [it, fresh] = uses.try_emplace(leaf);
        if(fresh) {
            leaves.push_back(leaf);
        }
        if(it->second.empty() || it->second.back() != node) {
            it->second.push_back(node);
        }
    };
    for(const ggml_cgraph * graph : step) {
        for(int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            use(node, node);
            for(const ggml_tensor * source : node->src) {
                if(source != nullptr) use(source, node);
            }
        }
    }
    ttnn::MeshDevice * mesh = ctx->runtime->mesh;
    const uint64_t banks = mesh->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    for(ggml_tensor * leaf : leaves) {
        const std::vector<const ggml_tensor *> & nodes = uses.at(leaf);
        const ggml_metalium_leaf_form shown = ggml_metalium_leaf_form_of(leaf, nodes.data(), nodes.size());
        const ggml_metalium_leaf_form form = metalium_leaf_admit(leaf, shown, ctx->dev);
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(leaf->extra);
        if(form.kind == ggml_metalium_leaf_kind::plain && meta->shown_kind.has_value()) {
            continue;
        }
        // The leaf's ggml bytes: its host copy (a whole upload before its first step, a part write's staging), else its device copy read back.
        std::vector<std::byte> image = meta->staged_host_bytes;
        if(image.empty() && meta->tensor != nullptr && form.kind != ggml_metalium_leaf_kind::plain) {
            image.resize(ggml_nbytes(leaf));
            ggml_backend_metalium_buffer_get_tensor_impl(leaf->buffer, leaf, image.data(), 0, image.size());
        }
        if(form.kind == ggml_metalium_leaf_kind::plain) {
            // A state held plain whose copy the judgement made FLOAT32 releases what read the old copy, as an adoption does.
            const std::shared_ptr<ttnn::Tensor> copy = meta->tensor;
            metalium_leaf_judge(leaf, shown.kind, mesh, image);
            if(meta->tensor != copy) {
                std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
                metalium_trace_release_states_reading(static_cast<const ggml_backend_metalium_buffer_context *>(leaf->buffer->context),
                    [](const metalium_trace_exec_state &) { return true; }, nullptr, nullptr);
            }
            continue;
        }
        const auto placed = kv_placed.find(leaf);
        const ggml_metalium_split_state placement = placed != kv_placed.end() ? placed->second : ggml_metalium_split_state{};
        const auto stored = store_placed.find(leaf);
        const ggml_metalium_tp_upload store_split = stored != store_placed.end() ? stored->second : ggml_metalium_tp_upload{};
        const uint64_t bytes = form.kind == ggml_metalium_leaf_kind::kv
            ? ggml_metalium_kv_root_bank_bytes(metalium_kv_held_geometry(form.kv, placement, {mesh->shape()[0], mesh->shape()[1]}), banks)
            : (ggml_nbytes(leaf) + banks - 1) / banks;
        for(size_t round = 0;; round++) {
            try {
                // Judged by the allocation guard (trace-reserve.hpp), as the node loop's requests are.
                metalium_allocation_guard_scope judged;
                metalium_leaf_adopt(leaf, form, placement, mesh, image, &store_split);
                break;
            } catch(const std::exception & e) {
                ggml_metalium_dram_request request;
                if(!ggml_metalium_parse_dram_out_of_memory(e.what(), request)) throw;
                g_metalium_unexpected_ooms++;
                const metalium_oom_eviction evicted = metalium_trace_evict_for_request(mesh, request, nullptr, ctx->runtime,
                    /*previous_pass*/0, metalium_eviction_asker::eager, /*reserve*/0, /*again*/round > 0);
                const tt::tt_metal::Statistics stats = mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
                const std::string head = fmt::format("Metalium: out of memory for the {} of '{}': it needs about {} B per bank, and "
                    "the DRAM has {} B per bank free in blocks of at most {} B per bank",
                    form.kind == ggml_metalium_leaf_kind::kv ? "KV cache" : "recurrent store", leaf->name, bytes,
                    (uint64_t) stats.total_free_bytes, (uint64_t) stats.largest_free_block_bytes);
                if(!metalium_oom_round_report(head, evicted, round, "making it again",
                        "the leaf stays plain memory and the graph fails (GGML_STATUS_ALLOC_FAILED) before any node runs",
                        "a smaller context (-c), which sizes every layer's KV cache")) {
                    return GGML_STATUS_ALLOC_FAILED;
                }
            }
        }
        // The adoption dropped the leaf's plain tensor: a trace captured over it reads and writes a buffer no reader of the leaf
        // sees, and a warm-up state's next pass would capture programs no eager pass built over the new storage. Every state that
        // read the leaf's buffer goes, and its key warms up again.
        size_t released = 0;
        {
            std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
            metalium_trace_release_states_reading(static_cast<const ggml_backend_metalium_buffer_context *>(leaf->buffer->context),
                [](const metalium_trace_exec_state &) { return true; }, nullptr, &released);
        }
        if(g_debug_flags.print_trace_stats && released > 0) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace adopt    ] '{}' adopted as a {}: {} trace states that read its buffer released", leaf->name,
                form.kind == ggml_metalium_leaf_kind::kv ? "KV cache" : "recurrent store", released);
        }
    }
    return GGML_STATUS_SUCCESS;
}

// GGML_METALIUM_TP: the one point a split weight's shadow view (placement-plan.hpp) meets the weight's device store, which
// set_tensor uploaded as each chip's shard; the view reads it through the weight's extra. A store that is not the chip's shard refuses.
static const char * metalium_tp_bind_weight(ggml_tensor * view) {
    ggml_metalium_tp_bind_view(view);
    return ggml_metalium_tp_weight_refusal(view, metalium_weight_store_held(
        static_cast<const ggml_tensor_extra_metalium *>(view->extra), view->ne[0], view->ne[1]));
}

// A shadow's collective or partition. A collective reads a partial sum (reduce_scatter, all_reduce) or the split it gathers,
// from its last source (an in-place collective's first is its destination); a partition reads a replicated tensor as this chip's slice.
static void ggml_backend_metalium_tp_node(ggml_backend_metalium_context * ctx, ggml_tensor * node,
                                          const std::unordered_set<const ggml_tensor *> * kept_partitions) {
    const std::optional<ggml_metalium_tp_node_params> params = ggml_metalium_tp_node(node);
    GGML_ASSERT(params.has_value() && "metalium: a GGML_OP_CUSTOM node outside a tensor-parallel shadow");
    const ggml_metalium_ccl_call & call = params->call;
    const std::shared_ptr<ttnn::Tensor> input = realize_ggml_view(node->src[node->view_src != nullptr ? 1 : 0]);
    ttnn::Tensor result;
    // GGML_METALIUM_TP_SELECT_PARTITION: unset follows the tp_select_partition verdict
    static const ggml_metalium_arch_switch select_setting = ggml_metalium_env_switch("GGML_METALIUM_TP_SELECT_PARTITION");
    const char * select_refusal = nullptr;
    std::optional<ttnn::Tensor> selected;
    if(params->kind == ggml_metalium_tp_node_kind::partition && params->pieces > 1 && call.dim == 3 &&
       ggml_metalium_tp_select_partition_admits(select_setting, ctx->dev_ctx->admission, &select_refusal)) {
        selected = metalium_tp_select_partition(ctx->runtime->tp_select, *input, static_cast<uint32_t>(params->pieces), call.axis,
                                                g_metalium_trace_capturing);
        if(selected) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::tp_select_partition);
        } else if(!g_metalium_trace_capturing) {
            metalium_log_once(fmt::format("a partition in pieces of node '{}' keeps the row-major slice (dtype {}, layout {})",
                                          node->name, static_cast<int>(input->dtype()), static_cast<int>(input->layout())));
        }
    }
    if(selected) {
        result = std::move(*selected);
    } else if(params->kind == ggml_metalium_tp_node_kind::partition && params->pieces > 1) {
        // the chip's slice of each of `pieces` equal pieces along dim: [outer, pieces, P, inner], partitioned on P
        const auto shape = input->logical_shape().to_array_4D();
        uint32_t outer = 1, inner = 1;
        for(int32_t d = 0; d < call.dim; d++) outer *= shape[d];
        for(int32_t d = call.dim + 1; d < 4; d++) inner *= shape[d];
        const uint32_t pieces = static_cast<uint32_t>(params->pieces);
        GGML_ASSERT(shape[call.dim] % pieces == 0);
        // ROW_MAJOR: a piece's slice need not be whole tiles (g and beta: H_k / chips heads of each block)
        const ttnn::Tensor rows = ttnn::to_layout(*input, tt::tt_metal::Layout::ROW_MAJOR);
        const ttnn::Tensor blocks = ttnn::reshape(rows, ttnn::Shape({outer, pieces, shape[call.dim] / pieces, inner}));
        const ttnn::Tensor sliced = ttnn::mesh_partition(blocks, 2, call.axis);
        result = ttnn::to_layout(ttnn::reshape(sliced, ttnn::Shape({static_cast<uint32_t>(node->ne[3]), static_cast<uint32_t>(node->ne[2]),
                                                                    static_cast<uint32_t>(node->ne[1]), static_cast<uint32_t>(node->ne[0])})),
                                 input->layout());
    } else if(params->kind == ggml_metalium_tp_node_kind::partition) {
        // a padded split's slice: the source zero-padded to every chip's share first
        const auto partition = [&] {
            const ttnn::Shape shape = input->logical_shape();
            const uint32_t padded = static_cast<uint32_t>(node->ne[3 - call.dim]) * input->device()->shape()[call.axis];
            if(padded > shape[call.dim]) {
                GGML_ASSERT(shape.rank() == 4);
                ttsl::SmallVector<std::array<uint32_t, 2>> padding(shape.rank(), {0, 0});
                padding[call.dim] = {0, padded - shape[call.dim]};
                return ttnn::mesh_partition(ttnn::pad(*input, padding, 0.0f), call.dim, call.axis);
            }
            return ttnn::mesh_partition(*input, call.dim, call.axis);
        };
        // moe_decode_bias: a carried down bias on the first chip is the same every pass, made once
        result = kept_partitions != nullptr && kept_partitions->count(node) != 0
            ? metalium_kept_weight_tiles(node, 1 + call.dim, *input->device(), partition) : partition();
    } else {
        ggml_metalium_split_state state{};
        state[call.axis] = call.op == ggml_metalium_ccl_op::all_gather
            ? ggml_metalium_axis_split{ggml_metalium_axis_split_kind::split, call.dim}
            : ggml_metalium_axis_split{ggml_metalium_axis_split_kind::partial, -1};
        result = metalium_ccl(*input, call, state, g_metalium_trace_capturing);
        // a padded split's gather holds every chip's zero-padded share: the node's extent of it
        const uint32_t extent = static_cast<uint32_t>(node->ne[3 - call.dim]);
        if(call.op == ggml_metalium_ccl_op::all_gather && result.logical_shape()[call.dim] > extent) {
            ttsl::SmallVector<uint32_t> begins{0, 0, 0, 0}, ends, step{1, 1, 1, 1};
            for(int d = 0; d < 4; d++) ends.push_back(result.logical_shape()[d]);
            ends[call.dim] = extent;
            result = ttnn::slice(result, begins, ends, step);
        }
    }
    ggml_metalium_store_tensor(static_cast<ggml_tensor_extra_metalium *>(node->extra), std::move(result));
}

// The storage paths supports_op placed a dispatched node's tensors on, marked where the node runs: a block-float source
// outside the weight roles (block_float_operand), a 16-bit float weight leaf read as a matmul weight or gather table
// (float_weight_leaf), and a 16-bit float result, src0 or src1 that is no weight, persistent leaf or copy of one (float16_activation).
static void metalium_mark_storage_paths(const ggml_metalium_admission & admission, const ggml_tensor * node) {
    const auto latched = [&](ggml_metalium_arch_path path) { return admission.taken[static_cast<size_t>(path)]; };
    if(latched(ggml_metalium_arch_path::block_float_operand) && latched(ggml_metalium_arch_path::float_weight_leaf) &&
       latched(ggml_metalium_arch_path::float16_activation)) {
        return;
    }
    const bool weight_reader = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_GET_ROWS;
    const auto float16 = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16; };
    const auto weight = [](const ggml_tensor * t) {
        while(t->view_src != nullptr) {
            t = t->view_src;
        }
        return t->op == GGML_OP_NONE && t->buffer != nullptr &&
            ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    const auto activation16 = [&](const ggml_tensor * t) {
        return float16(t) && !weight(t) && metalium_persistent_leaf(metalium_kv_lineage(t)) == nullptr &&
            admission.admits(ggml_metalium_arch_path::float16_activation);
    };
    if(activation16(node)) {
        admission.mark_taken(ggml_metalium_arch_path::float16_activation);
    }
    for(int index = 0; index < GGML_MAX_SRC; ++index) {
        const ggml_tensor * source = node->src[index];
        if(source == nullptr) {
            continue;
        }
        const bool weight_role = index == 0 && weight_reader;
        if(ggml_metalium_block_float_type(source->type) && !weight_role &&
           admission.admits(ggml_metalium_arch_path::block_float_operand)) {
            admission.mark_taken(ggml_metalium_arch_path::block_float_operand);
        }
        if(weight_role && ggml_metalium_admits_float_weight_leaf(admission, source)) {
            admission.mark_taken(ggml_metalium_arch_path::float_weight_leaf);
        }
        // supports_op's type gate reads the result, src0 and src1 of every op (a FLASH_ATTN_EXT mask, src3, it never reads)
        if(index < 2 && activation16(source)) {
            admission.mark_taken(ggml_metalium_arch_path::float16_activation);
        }
    }
}

// A graph output held as one tile row of at least STAGED_MIN values (the decode logits): its rows copied ROW_MAJOR in this
// pass, inside a capture too, so the readback after a replay reads them as they are. Rows of a width that is not whole tiles
// are copied padded to whole tiles (GGML_METALIUM_READBACK_ROWS_PADDED=0: not staged).
static void metalium_stage_output_rows(ggml_tensor * node)
{
    constexpr uint64_t STAGED_MIN = 4096;
    static const bool padded_on = ggml_metalium_env_flag("GGML_METALIUM_READBACK_ROWS_PADDED", true);
    auto * meta = static_cast<ggml_tensor_extra_metalium *>(node->extra);
    if(meta == nullptr) {
        return;
    }
    meta->readback_rows.reset();
    meta->readback_rows_of = nullptr;
    if(node->view_src != nullptr || meta->tensor == nullptr || meta->tensor->logical_shape().volume() < STAGED_MIN ||
       !ttggml::tile_row_readback_takes(*meta->tensor) || (!padded_on && meta->tensor->logical_shape()[-1] % tt::constants::TILE_WIDTH != 0)) {
        return;
    }
    const ttnn::Tensor & tiles = *meta->tensor;
    ttnn::Shape shape = tiles.logical_shape();
    shape[-1] = tiles.padded_shape()[-1];
    const tt::tt_metal::TensorSpec rows(shape, tt::tt_metal::TensorLayout(tiles.dtype(),
        tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    meta->readback_rows = std::make_shared<ttnn::Tensor>(ttggml::tile_row_readback(tiles, ttnn::create_device_tensor(rows, tiles.device())));
    meta->readback_rows_of = meta->tensor.get();
}

extern "C" void ggml_backend_metalium_trace_footprint(ggml_backend_t backend, size_t * captured_traces, size_t * pinned_inputs, size_t * trace_bytes, size_t * held_outputs, size_t * reserved_bytes, size_t * unowned_outputs);
extern "C" void ggml_backend_metalium_program_cache_footprint(ggml_backend_t backend, size_t * entries, size_t * dram_bytes,
        size_t * flushes, size_t * max_bytes);

void metalium_dump_node(const ggml_tensor * node);

static enum ggml_status ggml_backend_metalium_graph_compute_pass(ggml_backend_t backend, struct ggml_cgraph * cgraph);

// GGML_METALIUM_ROW_BUCKET_WARMUP: `cgraph` (a runtime's first graph of at most 32 tokens) run at each of the member's sweep
// shadows before its own pass, one eager pass each: the programs of every first-turn bucket built and cached, so a first
// prompt compiles nothing; its capture stays with real traffic. Every pass reads the graph's own inputs: pad rows repeat its
// last row, so they write the K/V cells its own rows write, and its own pass, last, writes them again. The outputs keep the
// binding they had. GGML_METALIUM_ROW_BUCKET_WARMUP_CAPTURE=1 also captures each (passes until one is kept, at most two
// more): a kept trace holds its pass's activations (about 3.4 MB a row on Qwen3-8B, 12.9 GB for 16 buckets), so from the
// first bucket the trace bound refuses, the rest run eagerly. Stops when the program cache passes 3/4 of its bound (a flush
// would release every trace).
static void metalium_row_bucket_sweep(ggml_backend_t backend, ggml_cgraph * cgraph, metalium_trace_compute_batch::split & member) {
    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    ctx->runtime->bucket_warmup_done = true;
    std::vector<std::pair<std::shared_ptr<metalium_tp_split>, ggml_metalium_row_bucket_binding>> sweep = std::move(member.sweep);
    member.sweep.clear();
    std::vector<std::pair<ggml_tensor *, std::vector<std::byte>>> waiting;
    std::vector<std::pair<ggml_tensor *, ggml_tensor_extra_metalium>> bound;
    for(const ggml_metalium_row_bucket_binding::input & in : sweep.front().second.inputs) {
        const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(in.tensor->extra);
        if(!in.written && (meta == nullptr || meta->deferred_input.size() != ggml_nbytes(in.tensor))) {
            metalium_log_once(fmt::format("Metalium row bucket warm-up: input '{}' does not wait whole on the host: no sweep", in.tensor->name));
            if(member.bucket.rows == 0) {
                for(const ggml_metalium_row_bucket_binding::input & held : sweep.front().second.inputs) {
                    g_metalium_held_inputs.erase(held.tensor);
                }
            }
            return;
        }
        if(!in.written) {
            waiting.emplace_back(in.tensor, meta->deferred_input);
        }
    }
    for(const auto & [output, twin] : sweep.front().second.outputs) {
        if(const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(output->extra); meta != nullptr) {
            bound.emplace_back(output, *meta);
        }
    }
    ttnn::MeshDevice * mesh = ctx->device->get_mesh_device().get();
    const auto start = std::chrono::steady_clock::now();
    size_t entries = 0, program_bytes = 0, flushes = 0, max_bytes = 0, captured = 0, trace_bytes = 0;
    // the kept captures' command buffers and the DRAM they keep reserved
    const auto trace_footprint = [&]() {
        size_t command = 0, reserved = 0;
        ggml_backend_metalium_trace_footprint(backend, &captured, nullptr, &command, nullptr, &reserved, nullptr);
        trace_bytes = command + reserved;
    };
    ggml_backend_metalium_program_cache_footprint(backend, &entries, &program_bytes, &flushes, &max_bytes);
    trace_footprint();
    const size_t program_bytes_before = program_bytes, flushes_before = flushes, captured_before = captured, trace_bytes_before = trace_bytes;
    const std::shared_ptr<metalium_tp_split> own_tp = member.tp;
    const ggml_metalium_row_bucket_binding own_bucket = member.bucket;
    static const bool capture = ggml_metalium_env_flag("GGML_METALIUM_ROW_BUCKET_WARMUP_CAPTURE");
    size_t warmed = 0, passes = 0;
    bool eager_only = !capture;
    std::string stop;
    for(const auto & [split, binding] : sweep) {
        if(max_bytes != 0 && program_bytes > max_bytes / 4 * 3) {
            stop = fmt::format("the program cache holds {:.1f} MB of its {:.1f} MB bound", program_bytes / 1048576.0, max_bytes / 1048576.0);
            break;
        }
        const size_t captured_at = captured;
        for(int pass = 0; pass < (eager_only ? 1 : 3) && (pass == 0 || captured == captured_at) && stop.empty(); ++pass) {
            for(const auto & [input, bytes] : waiting) {
                static_cast<ggml_tensor_extra_metalium *>(input->extra)->deferred_input = bytes;
            }
            member.tp = split;
            member.bucket = binding;
            if(ggml_backend_metalium_graph_compute_pass(backend, cgraph) != GGML_STATUS_SUCCESS) {
                stop = fmt::format("its pass at {} rows failed", binding.bucket);
            }
            ++passes;
            ggml_backend_metalium_program_cache_footprint(backend, &entries, &program_bytes, &flushes, &max_bytes);
            trace_footprint();
            if(flushes != flushes_before) {
                stop = "the program cache was flushed";
            }
        }
        if(!stop.empty()) {
            break;
        }
        eager_only = eager_only || captured == captured_at;
        ++warmed;
    }
    member.tp = own_tp;
    member.bucket = own_bucket;
    for(auto & [input, bytes] : waiting) {
        static_cast<ggml_tensor_extra_metalium *>(input->extra)->deferred_input = std::move(bytes);
    }
    // a graph that runs at its own rows (an expert graph under 16 tokens) uploads them whole at its settle: not held for a shadow
    if(own_bucket.rows == 0) {
        for(const auto & [input, bytes] : waiting) {
            g_metalium_held_inputs.erase(input);
        }
    }
    for(const auto & [output, meta] : bound) {
        *static_cast<ggml_tensor_extra_metalium *>(output->extra) = meta;
    }
    {
        const ggml_metalium_node_dispatch_scope dispatch;   // a mark counts inside a dispatch
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::row_bucket_warmup);
    }
    const double MB = 1048576.0;
    const uint64_t dram_free = (uint64_t)mesh->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_free_bytes *
        mesh->num_dram_channels();
    const size_t decode_steps = static_cast<size_t>(std::count_if(sweep.begin(), sweep.end(), [](const auto & e) { return e.second.bucket == 1; }));
    int64_t decode_cells = 0;   // the last decode step's cells: its widest mask's bucket
    if(decode_steps != 0) {
        for(const ggml_metalium_row_bucket_binding::input & in : sweep.back().second.inputs) {
            decode_cells = std::max(decode_cells, in.kv_bucket);
        }
    }
    metalium_log(GGML_LOG_LEVEL_INFO, "Metalium row bucket warm-up: {} of {} shadows ({} first-turn buckets, {} decode K/V steps to {} cells) in {} passes, "
        "{} captures kept ({:.1f} MB of command buffers and reservations), program cache {:.1f} -> {:.1f} MB ({} entries), "
        "DRAM free {:.1f} MB, {} ms{}",
        warmed, sweep.size(), sweep.size() - decode_steps, decode_steps, decode_cells, passes, captured - captured_before, (trace_bytes - trace_bytes_before) / MB,
        program_bytes_before / MB, program_bytes / MB, entries, dram_free / MB,
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count(),
        stop.empty() ? std::string() : fmt::format("; stopped: {}", stop));
}

static enum ggml_status ggml_backend_metalium_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    metalium_file_report();
    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    if(metalium_trace_compute_batch::split * member = ctx->runtime->compute_batch.member_of(cgraph);
       member != nullptr && !member->sweep.empty() && !ctx->runtime->bucket_warmup_done) {
        metalium_row_bucket_sweep(backend, cgraph, *member);
    }
    return ggml_backend_metalium_graph_compute_pass(backend, cgraph);
}

// GGML_METALIUM_L1_HANDOFF_LOG=1 (diagnosis): once per distinct graph, the planned L1 handoffs by producer op and reader layout,
// and the refused one-row producers by op and first refusing condition (stderr)
static std::map<std::string, int> g_metalium_l1_handoff_refused;
static std::function<void(const ggml_tensor *, const char *)> metalium_l1_handoff_why() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_L1_HANDOFF_LOG");
    if(!on) return {};
    return [](const ggml_tensor * t, const char * reason) { g_metalium_l1_handoff_refused[fmt::format("{} {}: {}", ggml_op_name(t->op), t->ne[0], reason)]++; };
}
static void metalium_l1_handoff_log(const ggml_cgraph * graph, const ggml_metalium_l1_handoff_plan & plan, bool store_runs, bool norm_runs) {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_L1_HANDOFF_LOG");
    if(!on) return;
    static std::set<std::string> said;
    std::map<std::string, int> taken;
    for(const auto & [t, r] : plan.producers) taken[fmt::format("{} {} -> {}", ggml_op_name(t->op), t->ne[0], r == ggml_metalium_handoff_reader::norm ? "norm" : "matmul")]++;
    std::string line = fmt::format("Metalium l1 handoff: nodes {} store {} norm {} gguf_reads {} narrow_reads {} | taken:", graph->n_nodes, store_runs, norm_runs, plan.gguf_reads, plan.narrow_reads);
    for(const auto & [k, v] : taken) line += fmt::format(" [{} x{}]", k, v);
    line += " | refused:";
    for(const auto & [k, v] : g_metalium_l1_handoff_refused) line += fmt::format(" [{} x{}]", k, v);
    g_metalium_l1_handoff_refused.clear();
    if(said.insert(line).second) fmt::println(stderr, "{}", line);
}

static enum ggml_status ggml_backend_metalium_graph_compute_pass(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    metalium_host_mark(g_metalium_host_times.enter);
    metalium_count_foreign_call();
    const metalium_device_call call;
    struct metalium_host_return_mark {
        ~metalium_host_return_mark() { if(g_debug_flags.print_trace_stats) g_metalium_host_phases.returned = metalium_host_phases::clock::now(); }
    } returned;
    if(g_debug_flags.print_trace_stats) g_metalium_host_phases.entered = metalium_host_phases::clock::now();
    if(g_debug_flags.print_trace_stats) g_metalium_host_steps.start();
    if(call.process_exiting()) return GGML_STATUS_FAILED;
    if(g_debug_flags.print_trace_stats) {
        g_metalium_host_ledger.next_period();
    }
    const metalium_host_span span(&metalium_host_ledger::compute);
    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    // The state IO left staged token rows and patched host mirrors: write them before this graph reads the caches
    // (metalium_kv_flush_pending), then close the previous graph's footprint.
    metalium_host_step("ledger");
    metalium_kv_flush_pending();
    metalium_host_step("kv_flush");
    // GGML_METALIUM_TEST_MOE_GIVE_BACK_AT=N (test hook): at the start of the process's N-th graph compute every packed MoE layer
    // gives its stacks back, as a read outside the claim would, with captured traces of them standing
    static const int64_t give_back_at = ggml_metalium_env_int("GGML_METALIUM_TEST_MOE_GIVE_BACK_AT", 0, 0, INT64_MAX);
    static int64_t computes = 0;
    if(give_back_at > 0 && ++computes == give_back_at) {
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium test: {} packed MoE layers given back at graph compute {}",
            ggml_metalium_moe_compute_give_back_all(), computes);
    }
    // Weights whose device storage moved (moe_compute packing or giving back an expert stack): the captured traces that read
    // them baked the old addresses and go now, before this pass can replay one.
    if(!g_metalium_moved_weight_buffers.empty()) {
        std::vector<const ggml_backend_metalium_buffer_context *> moved;
        moved.swap(g_metalium_moved_weight_buffers);
        std::sort(moved.begin(), moved.end());
        moved.erase(std::unique(moved.begin(), moved.end()), moved.end());
        size_t released = 0;
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        for(const ggml_backend_metalium_buffer_context * bufctx : moved) {
            metalium_trace_release_states_reading(bufctx, [](const metalium_trace_exec_state & s) { return s.captured; }, nullptr, &released);
        }
        if(released != 0) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium trace: {} captured traces released: an expert stack they read was packed or given back", released);
        }
    }
    // GGML_METALIUM_ROW_BUCKET: a member bound to a row-bucket shadow runs it once its inputs' waiting bytes are padded into the
    // shadow's; without them all it runs as it is, and the settle below uploads what waits
    const metalium_trace_compute_batch::split * const bucketed = ctx->runtime->compute_batch.member_of(cgraph);
    const bool bucket_pass = bucketed != nullptr && bucketed->bucket.rows != 0 && metalium_row_bucket_write_inputs(bucketed->bucket);
    if(bucket_pass) {
        const ggml_metalium_node_dispatch_scope dispatch;
        ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::row_bucket);
        if(bucketed->bucket.kv_bucketed) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::kv_bucket);
        }
    }
    metalium_host_step("bucket");
    bool same = false;
    metalium_graph_seen * const seen = metalium_graph_seen_of(ctx->runtime, cgraph, same);
    // GGML_METALIUM_GRAPH_DIGEST (default on, where GGML_METALIUM_GRAPH_SAME is off): the graph checked field for field
    // against its node array's record; a match keeps the settle's input scan and recognise's key (trace-node-props.hpp)
    static const bool digest_on = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST", true);
    static const bool digest_verify = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_VERIFY");
    metalium_graph_digest * digest_rec = nullptr;
    bool digest_hit = false;
    metalium_graph_seen settle_scratch;
    if(digest_on && seen == nullptr && g_metalium_trace_enabled) {
        const auto rec = ctx->runtime->graph_digests.find(cgraph->nodes);
        // GGML_METALIUM_GRAPH_DIGEST_LOG=1: each pass's lookup and the first difference (stderr)
        static const bool digest_log = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_LOG");
        std::string why;
        if(rec != ctx->runtime->graph_digests.end()) {
            digest_rec = &rec->second;
            digest_hit = metalium_graph_digest_matches(cgraph, rec->second, digest_log ? &why : nullptr);
            metalium_host_step("digest");
        }
        if(digest_log) {
            fmt::println(stderr, "Metalium graph digest: nodes {} n {} leafs {} records {} found {} hit {}{}", (const void *) cgraph->nodes,
                cgraph->n_nodes, cgraph->n_leafs, ctx->runtime->graph_digests.size(), digest_rec != nullptr, digest_hit,
                why.empty() ? std::string() : " first difference: " + why);
        }
    }
    // GGML_METALIUM_BUCKET_SEEN (default on, =0 off): a bucket pass's graph keeps its settle input list while its node array
    // and the tensor epoch are unchanged (the digest above records only graphs that run themselves); with
    // GGML_METALIUM_GRAPH_DIGEST_VERIFY=1 the list is scanned again and must equal the kept one
    static const bool bucket_seen_on = ggml_metalium_env_flag("GGML_METALIUM_BUCKET_SEEN", true);
    metalium_graph_seen * const bucket_seen = seen == nullptr && bucket_pass && bucket_seen_on ? &bucketed->bucket_seen : nullptr;
    if(bucket_seen != nullptr) {
        const bool kept = metalium_graph_seen_same(*bucket_seen, cgraph, metalium_tensor_epoch()) && bucket_seen->inputs.has_value();
        std::optional<std::vector<std::pair<ggml_tensor *, bool>>> kept_inputs;
        if(kept && digest_verify) {
            kept_inputs = std::move(bucket_seen->inputs);
            bucket_seen->inputs.reset();
        }
        metalium_settle_unread_inputs(cgraph, bucket_seen);
        GGML_ASSERT((!kept_inputs || *kept_inputs == *bucket_seen->inputs) &&
                    "GGML_METALIUM_GRAPH_DIGEST_VERIFY: a bucket pass's kept settle input list differs from the graph's");
    } else if(seen != nullptr || !digest_on) {
        metalium_settle_unread_inputs(cgraph, seen);
    } else {
        if(digest_hit && digest_rec->inputs && !digest_verify) {
            settle_scratch.inputs = std::move(digest_rec->inputs);
        }
        metalium_settle_unread_inputs(cgraph, &settle_scratch);
        if(digest_hit && digest_verify && digest_rec->inputs) {
            GGML_ASSERT(*digest_rec->inputs == *settle_scratch.inputs &&
                        "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the kept input scan differs from the graph's");
        }
        if(digest_hit) {
            digest_rec->inputs = std::move(settle_scratch.inputs);
        }
    }
    metalium_host_step("settle_inputs");
    // GGML_METALIUM_BUCKET_SEEN_SCANS (default on, =0 off): the same record also keeps a bucket pass's head-dim-512 scan, its
    // activation-release check and its stale-result list; under GGML_METALIUM_GRAPH_DIGEST_VERIFY=1 each is scanned again and
    // must equal the kept one
    static const bool bucket_scans_on = ggml_metalium_env_flag("GGML_METALIUM_BUCKET_SEEN_SCANS", true);
    metalium_graph_seen * const scans_seen = seen != nullptr ? seen : bucket_scans_on ? bucket_seen : nullptr;
    ctx->runtime->rope_heads_tables.clear();
    ctx->runtime->rope_rows_tables.clear();
    const ggml_metalium_rms_norm_wide_graph_scope norm_wide_scope(ctx->runtime->norm_wide_pending);
    ctx->has_head_dim_512_attention = false;
    if(scans_seen != nullptr && scans_seen->head_dim_512 && !digest_verify) {
        ctx->has_head_dim_512_attention = *scans_seen->head_dim_512;
    } else {
        for(int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if(node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1] != nullptr && node->src[2] != nullptr &&
               ggml_metalium_attention_is_head_dim_512(node->src[1]->ne[0], node->src[2]->ne[0])) {
                ctx->has_head_dim_512_attention = true;
                break;
            }
        }
        if(scans_seen != nullptr) {
            GGML_ASSERT((!scans_seen->head_dim_512 || *scans_seen->head_dim_512 == ctx->has_head_dim_512_attention) &&
                        "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the kept head-dim-512 scan differs from the graph's");
            scans_seen->head_dim_512 = ctx->has_head_dim_512_attention;
        }
    }
    metalium_host_step("hd512_scan");
    metalium_graph_footprint_close(*ctx);
    metalium_host_step("footprint_close");
    metalium_program_cache_bound_pass(ctx->device->get_mesh_device().get());
    metalium_host_step("program_cache_bound");
    metalium_release_replaced_extras();
    metalium_dram_high_water_begin(*ctx);
    metalium_host_step("high_water_begin");
    if(g_debug_flags.print_trace_stats) g_metalium_host_ledger.mark(0);
    metalium_trace_compute_batch & batch = ctx->runtime->compute_batch;
    const metalium_trace_compute_batch::split * const recorded = batch.member_of(cgraph);
    const bool member = recorded != nullptr;
    const bool part = batch.part_of(cgraph);
    // GGML_METALIUM_TP: a member whose plan places a tensor runs its shadow (placement-plan.hpp) once the shadow is bound to this
    // pass's storage and each split weight to its chip's shard. A graph that reads a weight split at upload any other way (the
    // plan's mismatch, a shard that does not bind, no plan) does not run: one log line per reason, GGML_STATUS_FAILED. The
    // step's bookkeeping stays the split's; the pass, its trace and its use counts are the shadow's.
    const std::shared_ptr<metalium_tp_split> tp = member && (recorded->bucket.rows == 0 || bucket_pass) ? recorded->tp : nullptr;
    ggml_cgraph * pass_graph = cgraph;
    std::optional<ggml_metalium_tp_mismatch> tp_refused = tp != nullptr ? tp->plan.mismatch : std::nullopt;
    if(tp != nullptr && !tp_refused) {
        if(const std::optional<ggml_metalium_tp_bind_refusal> refusal = ggml_metalium_tp_bind(tp->shadow, metalium_tp_bind_weight)) {
            tp_refused = ggml_metalium_tp_mismatch{refusal->weight, refusal->reason};
        } else {
            // the views of twins and of bound KV roots once (the KV writers bind at every pass, metalium_kv_prepare_graph)
            if(!tp->views_ready) {
                for(ggml_tensor * t : tp->shadow.views) {
                    GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
                }
                tp->views_ready = true;
            }
            pass_graph = tp->shadow.graph;
            tp->use.computed = ++ctx->runtime->tp_serial;
        }
    }
    for(int i = 0; tp == nullptr && g_tp_switch && !tp_refused && i < cgraph->n_nodes; i++) {
        for(const ggml_tensor * src : cgraph->nodes[i]->src) {
            const ggml_tensor * storage = src == nullptr || src->view_src == nullptr ? src : src->view_src;
            if(storage != nullptr && metalium_resident_leaf(storage) &&
               static_cast<const ggml_tensor_extra_metalium *>(storage->extra)->is_tp_split()) {
                tp_refused = ggml_metalium_tp_mismatch{storage, "a weight split at upload is read by a graph with no tensor-parallel plan"};
                break;
            }
        }
    }
    if(tp_refused) {
        std::string line = fmt::format("Metalium TP: the graph does not run: {} ('{}')", tp_refused->reason, tp_refused->weight->name);
        if(line != ctx->runtime->tp_refused) {
            metalium_log(GGML_LOG_LEVEL_ERROR, "{}", line);
            ctx->runtime->tp_refused = std::move(line);
        }
        return GGML_STATUS_FAILED;
    }
    ctx->tp_f32_results = pass_graph != cgraph ? &tp->shadow.f32_results : nullptr;
    // The step's first split (this graph alone when the step is not known) adopts the leaves the step's nodes show.
    if(!part || (!batch.leaves_adopted && batch.splits.front().view.nodes == cgraph->nodes)) {
        std::vector<const ggml_cgraph *> step;
        std::unordered_map<const ggml_tensor *, ggml_metalium_split_state> kv_placed;
        std::unordered_map<const ggml_tensor *, ggml_metalium_tp_upload> store_placed;
        const auto place = [&kv_placed, &store_placed](const metalium_tp_split * split) {
            for(const ggml_tensor * root : split != nullptr ? split->plan.kv_roots : std::vector<const ggml_tensor *>{}) {
                kv_placed.emplace(root, split->plan.placement.at(root));
            }
            for(const ggml_tensor * root : split != nullptr ? split->plan.store_roots : std::vector<const ggml_tensor *>{}) {
                const auto pieces = split->plan.pieces.find(root);
                store_placed.emplace(root, ggml_metalium_tp_upload{split->plan.placement.at(root),
                    pieces != split->plan.pieces.end() ? pieces->second : std::vector<int64_t>{root->ne[0]}});
            }
        };
        if(part) {
            for(const metalium_trace_compute_batch::split & s : batch.splits) {
                step.push_back(&s.view);
                place(s.tp.get());
            }
        } else {
            step.push_back(cgraph);
            place(tp.get());
        }
        if(const enum ggml_status adopted = metalium_adopt_step_leaves(ctx, step, kv_placed, store_placed); adopted != GGML_STATUS_SUCCESS) {
            return adopted;
        }
        // A store adopted earlier under another split is laid over the mesh again, its rows carried over.
        for(const auto & [root, split] : store_placed) {
            auto * meta = static_cast<ggml_tensor_extra_metalium *>(root->extra);
            if(meta != nullptr && meta->is_row_folded() && !(meta->tp_upload == split)) {
                std::vector<std::byte> image(ggml_nbytes(root));
                ggml_backend_metalium_get_tensor_folded(root, meta, image.data(), 0, image.size());
                metalium_store_refold(const_cast<ggml_tensor *>(root), ctx->runtime->mesh, image, split);
                std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
                metalium_trace_release_states_reading(static_cast<const ggml_backend_metalium_buffer_context *>(root->buffer->context),
                    [](const metalium_trace_exec_state &) { return true; }, nullptr, nullptr);
            }
        }
        // A root adopted earlier under another placement is laid over the mesh again, its values carried over; what read its former cache goes.
        for(const auto & [root, placement] : kv_placed) {
            if(metalium_kv_place(root, placement)) {
                std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
                metalium_trace_release_states_reading(static_cast<const ggml_backend_metalium_buffer_context *>(root->buffer->context),
                    [](const metalium_trace_exec_state &) { return true; }, nullptr, nullptr);
            }
        }
        batch.leaves_adopted = part;
    }
    metalium_host_mark(g_metalium_host_times.prelude);
    metalium_host_step("tp_adopt");
    // The graph's K/V structure: kept by the captured trace this graph compares equal with, taken here otherwise.
    metalium_trace_dispatch trace;
    std::optional<MetaliumKvGraphPlan> taken;
    bool pass_same = same;
    metalium_graph_seen * pass_seen = pass_graph == cgraph ? seen : metalium_graph_seen_of(ctx->runtime, pass_graph, pass_same);
    // GGML_METALIUM_BUCKET_SEEN: a row-bucket shadow (backend-owned, its twins and their placement fixed while it is placed)
    // recognised unchanged is not compared again (recognise's GRAPH_SAME path: a full compare every 256 passes, and on every
    // pass under GGML_METALIUM_GRAPH_DIGEST_VERIFY=1)
    if(pass_seen == nullptr && bucket_pass && bucket_seen_on && tp != nullptr && pass_graph == tp->shadow.graph &&
       g_metalium_graph_same_missed.load(std::memory_order_relaxed) == 0) {
        pass_same = metalium_graph_seen_same(tp->pass_seen, pass_graph, metalium_tensor_epoch());
        pass_seen = &tp->pass_seen;
    }
    trace.digest_hit = digest_hit && pass_graph == cgraph ? digest_rec : nullptr;
    std::optional<MetaliumKvGraphPlan> * const kept_plan = trace.recognise(ctx, pass_graph, pass_seen, pass_seen != nullptr && pass_same &&
        pass_seen->epoch == metalium_tensor_epoch());
    metalium_host_step("recognise");
    if(digest_on && seen == nullptr && pass_graph == cgraph) {
        auto & streak = ctx->runtime->graph_digest_streaks[cgraph->nodes];
        if(trace.full_match_key.has_value()) {
            streak = {*trace.full_match_key, streak.first == *trace.full_match_key ? streak.second + 1 : 1};
        } else if(kept_plan == nullptr) {
            streak = {0, 0};
        }
        // consecutive misses of this node array's record: a hit clears them, so a graph that differs now and then (Inkling's
        // recurrent cache view gets a new extra every 256 tokens) keeps its digest, while one that never matches twice in a row
        // never gets a record (the streak rule below) and one whose record misses 3 times running stops being recorded
        uint32_t & misses = ctx->runtime->graph_digest_misses[cgraph->nodes];
        if(digest_rec != nullptr && !digest_hit) {
            misses++;
        } else if(digest_hit) {
            misses = 0;
        }
        if(trace.full_match_key.has_value() && streak.second >= 2 && misses < 3) {
            // a second full match in a row of the same key: this graph's record for the next pass of its node array (a graph
            // that never matches twice never pays for one)
            metalium_graph_digest made;
            static const bool digest_log = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_LOG");
            if(digest_log) {
                fmt::println(stderr, "Metalium graph digest: make for nodes {} key {:016x}", (const void *) cgraph->nodes, *trace.full_match_key);
            }
            if(metalium_graph_digest_make(cgraph, made)) {
                made.key = *trace.full_match_key;
                made.inputs = std::move(settle_scratch.inputs);
                ctx->runtime->graph_digests[cgraph->nodes] = std::move(made);
            } else {
                ctx->runtime->graph_digests.erase(cgraph->nodes);
            }
            metalium_host_step("digest_make");
        } else if(digest_rec != nullptr && !digest_hit) {
            ctx->runtime->graph_digests.erase(cgraph->nodes);
        } else if(digest_hit && kept_plan != nullptr) {
            digest_rec->hits++;
        }
    }
    // the record that describes this pass's graph: matched, or made from it just now (its scans' lists are taken this pass)
    metalium_graph_digest * digest_now = nullptr;
    if(digest_on && seen == nullptr && pass_graph == cgraph) {
        const auto rec = ctx->runtime->graph_digests.find(cgraph->nodes);
        if(rec != ctx->runtime->graph_digests.end() && (digest_hit || rec->second.hits == 0)) {
            digest_now = &rec->second;
        }
    }
    std::optional<MetaliumKvGraphPlan> & kv_plan = kept_plan != nullptr ? *kept_plan : taken;
    if(!kv_plan.has_value()) {
        kv_plan = metalium_kv_graph_plan(pass_graph);
        metalium_host_step("kv_graph_plan");
    }
    if(g_debug_flags.print_trace_stats) g_metalium_host_ledger.mark(1);
    if(const enum ggml_status prepared = metalium_kv_prepare_graph(pass_graph, g_attention_switches, metalium_device_facts(*ctx->dev_ctx),
           ctx->runtime->mesh, &*kv_plan);
       prepared != GGML_STATUS_SUCCESS) {
        return prepared;
    }
    if(g_debug_flags.print_trace_stats) g_metalium_host_ledger.mark(2);
    metalium_host_mark(g_metalium_host_times.kv);
    metalium_host_step("kv_prepare");

    // under the activation-release schedule when this split or another member of its step needs it
    batch.computed = true;
    // The step's first compute (the scheduler's reset has freed the previous graph's results) prices what the step keeps at the
    // dtypes the allocation gave it (a SWIGLU F32 mark stores FLOAT32 tiles, twice the BF16 mapping) against the free DRAM
    // (compute-policy.hpp, ggml_metalium_keep_all_exceeds_dram). Every step starts at its first split's first node (a reused
    // step included): what its nodes still hold from the previous step goes first (metalium_release_stale_step_results).
    if(part && !batch.splits.empty() && batch.splits.front().view.nodes == cgraph->nodes) {
        const uint64_t stale_before = g_debug_flags.print_reorder_mem ? metalium_dram_allocated_now(*ctx->device) : 0;
        if(const size_t stale = metalium_release_stale_step_results(ctx, batch, digest_now, scans_seen); stale != 0) {
            metalium_dram_high_water_begin(*ctx);   // the graph starts from what the drop left
            metalium_host_step("stale_high_water");
            if(g_debug_flags.print_reorder_mem) {
                const double mb = 1024.0 * 1024.0;
                GGML_LOG_INFO("[metalium-release] step of %zu splits: %zu results of the previous pass still bound (a reused graph), "
                    "dropped: DRAM allocated %.2fMB -> %.2fMB\n", batch.splits.size(), stale, stale_before / mb,
                    metalium_dram_allocated_now(*ctx->device) / mb);
            }
        }
    }
    metalium_host_step("release_stale");
    if(part && !batch.dram_checked) {
        metalium_trace_reclaim_lent_room(ctx, batch);
        batch.dram_checked = true;
        const tt::ARCH arch = ctx->device->arch();
        const uint64_t banks = metalium_storage_channels(arch);
        uint64_t kept = 0;
        for(const ggml_tensor * tensor : batch.footprint.kept) {
            kept += metalium_graph_footprint_tensor_bytes(tensor, banks, ggml_metalium_is_swiglu_f32_tensor(tensor)
                ? tt::tt_metal::DataType::FLOAT32 : ggml2tt_type_internal(tensor->type, arch));
        }
        const tt::tt_metal::Statistics stats = ctx->device->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        const uint64_t free_dram = (uint64_t) stats.total_free_bytes * ctx->device->num_dram_channels();
        const uint64_t reserve = metalium_trace_bytes_bound(*ctx->runtime->mesh);
        const uint64_t planned = metalium_graph_footprint_peak(ctx->device);
        // Another runtime on the device (a draft model's context) runs its steps while this step's kept results stay bound, up to
        // this runtime's next graph: kept, the step leaves the planned activations free beside the reserve.
        bool shared = false;
        {
            std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
            shared = std::any_of(g_metalium_runtimes.begin(), g_metalium_runtimes.end(), [ctx](const MetaliumBackendRuntime * other) {
                return other != ctx->runtime && other->mesh == ctx->runtime->mesh;
            });
        }
        const bool exceeds = ggml_metalium_keep_all_exceeds_dram(kept, reserve + (shared ? planned : 0), free_dram);
        if(g_debug_flags.print_reorder_mem) {
            const double mb = 1024.0 * 1024.0;
            GGML_LOG_INFO("[metalium-release] step of %zu splits keeps %.2fMB, free %.2fMB, runtime reserve %.2fMB, planned "
                "activations %.2fMB%s: %s\n", batch.splits.size(), kept / mb, free_dram / mb, reserve / mb, planned / mb,
                shared ? " (kept beside another runtime's)" : "",
                batch.release ? "schedule on (a member needs it)" : exceeds ? "schedule on" : "kept");
        }
        batch.release = batch.release || exceeds;
    }
    // the step's schedule; a shadow's pass releases nothing (the schedule names the split's readers)
    metalium_host_step("release_dram");
    bool release_needed = false;
    if(scans_seen != nullptr && scans_seen->release_needed && scans_seen->epoch == metalium_tensor_epoch() && !digest_verify) {
        release_needed = *scans_seen->release_needed;
    } else {
        release_needed = metalium_release_activations_enabled(cgraph, ctx->device->l1_size_per_core());
        if(scans_seen != nullptr && scans_seen->epoch == metalium_tensor_epoch()) {
            GGML_ASSERT((!scans_seen->release_needed || *scans_seen->release_needed == release_needed) &&
                        "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the kept activation-release check differs from the graph's");
            scans_seen->release_needed = release_needed;
        }
    }
    const bool release_step = release_needed || (batch.release && part);
    metalium_host_step("release_enabled");
    const bool release_activations = release_step && pass_graph == cgraph;
    // a shadow's pass (eager and capture) releases by its own schedule: each result after its last reader in the shadow
    const bool tp_release = pass_graph != cgraph && tp != nullptr;
    static const bool capture_release = ggml_metalium_env_flag("GGML_METALIUM_ROW_BUCKET_CAPTURE_RELEASE", true);
    MetaliumReleaseScheduler & release_sched = ctx->runtime->release_sched;
    // a schedule graph_optimize collected for another graph (a direct compute has none) names that graph's tensors
    const bool other_graph = release_sched.graph_keys != cgraph->visited_hash_set.keys ||
        release_sched.graph_used != cgraph->visited_hash_set.used;
    if(release_step && (!release_sched.finalized || other_graph)) {
        if(other_graph) {
            release_sched.reset();
            release_sched.graph_keys = cgraph->visited_hash_set.keys;
            release_sched.graph_used = cgraph->visited_hash_set.used;
        }
        metalium_release_finalize_schedule(release_sched, cgraph, part ? &batch : nullptr);
    }
    // the step's first split starts a pass: no result is copied out yet, and none read here but those with no reader here
    if(release_step && part && batch.splits.front().view.nodes == cgraph->nodes) {
        std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
        release_sched.copied_out.clear();
        release_sched.read_out.clear();
        if(const auto it = release_sched.copy_out_at.find(nullptr); it != release_sched.copy_out_at.end()) {
            release_sched.read_out.insert(it->second.begin(), it->second.end());
        }
    }
    // what the previous part's last node released goes before this part runs: the eval callback has read them
    if(release_step && part) {
        for(ggml_tensor * tensor : release_sched.deferred) {
            metalium_release_tensor(tensor);
        }
        release_sched.deferred.clear();
    }

    if(g_debug_flags.print_trace_stats) g_metalium_host_ledger.mark(3);
    metalium_host_mark(g_metalium_host_times.release);
    metalium_host_step("release_plan");
    if(tp_release && bucket_pass && capture_release && tp->releases_ready) {
        trace.shadow_releases = &tp->releases;
    }
    if(trace.begin(ctx, pass_graph, release_activations && release_sched.finalized ? &release_sched : nullptr, *kv_plan)) {
        // The replay writes what the capture pass wrote: a tensor re-uploaded whole since then and written in place by the graph
        // reads back from the device, not from that upload.
        // with a matching digest, only the nodes the drop clears (the digest's written list, made on the first such pass)
        static const bool digest_verify_drop = ggml_metalium_env_flag("GGML_METALIUM_GRAPH_DIGEST_VERIFY");
        if(digest_now != nullptr && digest_now->written_nodes && !digest_verify_drop) {
            for(ggml_tensor * node : *digest_now->written_nodes) {
                metalium_drop_host_copies(node);
            }
        } else {
            std::vector<ggml_tensor *> written;
            for(int i = 0; i < pass_graph->n_nodes; i++) {
                ggml_tensor * node = pass_graph->nodes[i];
                if(digest_now != nullptr && metalium_drop_host_copies_clears(node)) {
                    written.push_back(node);
                }
                metalium_drop_host_copies(node);
            }
            if(digest_now != nullptr) {
                GGML_ASSERT((!digest_verify_drop || !digest_now->written_nodes || *digest_now->written_nodes == written) &&
                            "GGML_METALIUM_GRAPH_DIGEST_VERIFY: the kept host-copy drop list differs from the graph's");
                digest_now->written_nodes = std::move(written);
            }
        }
        metalium_host_step("prev_drop_host_copies");
        if(bucket_pass) {
            metalium_row_bucket_bind_outputs(recorded->bucket);
        }
        return GGML_STATUS_SUCCESS;
    }

    // Recognise multi-node fusions once for this graph (only the eager / trace-capture passes reach here; replay returned above).
    // Populates the inert set and fusion roots consulted in the loop.
    if(ctx->compiler != nullptr) {
        // a row-bucket shadow outlives the steps: its plan is made again when the weights' stored forms moved, and its release
        // schedule with it
        if(ctx->compiler->analyzeGraph(pass_graph, /*refresh_stale=*/ bucket_pass && pass_graph != cgraph) && tp_release) {
            tp->releases_ready = false;
        }
    }
    if(tp_release && !tp->releases_ready) {
        const auto last = ggml_metalium_release_last_readers(pass_graph,
            [ctx](const ggml_tensor * t) {
                return ctx->compiler != nullptr && ctx->compiler->isInert(t) && ctx->compiler->rootWriter(t) == nullptr;
            },
            [ctx](const ggml_tensor * t) { return ctx->compiler != nullptr ? ctx->compiler->rootReads(t) : nullptr; });
        tp->releases = ggml_metalium_tp_shadow_releases(cgraph, tp->shadow,
            [cgraph](const ggml_tensor * t) { return metalium_graph_use_count(cgraph, t); }, last,
            [ctx](const ggml_tensor * t) {
                return t->buffer != nullptr && t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    ggml_backend_metalium_device_supports_buft(ctx->dev, t->buffer->buft);
            });
        tp->releases_ready = true;
    }

    // This pass's prefix claims: an ARGSORT read only through k-column prefix views stores the k ids; read on the eager and the capture pass alike.
    ctx->argsort_prefix.clear();
    if(g_topk_ids_mode != ggml_metalium_topk_ids_mode::off) {
        for(int i = 0; i < pass_graph->n_nodes; i++) {
            if(pass_graph->nodes[i]->op == GGML_OP_ARGSORT) {
                ctx->argsort_prefix[pass_graph->nodes[i]] = ggml_metalium_argsort_prefix_columns(pass_graph, pass_graph->nodes[i]);
            }
        }
    }

    ctx->index_f32_operands = ggml_metalium_index_f32_operands(metalium_router_policy(*ctx->device), pass_graph,
        [pass_graph](const ggml_tensor * tensor) { return metalium_graph_use_count(pass_graph, tensor); });

    // This pass's MUL_MAT_ID nodes that share the index operands of one ids tensor: those the loop below lowers itself, and the
    // inert products a gguf_glu GLU runs in its place (ggml_metalium_gguf_glu_run takes the ids stick as they would).
    std::unordered_set<const ggml_tensor *> glu_products;
    if (ctx->compiler != nullptr) {
        for (int i = 0; i < ggml_graph_n_nodes(pass_graph); ++i) {
            ggml_tensor * node = ggml_graph_node(pass_graph, i);
            if (node->op != GGML_OP_GLU || ctx->compiler->isInert(node)) {
                continue;
            }
            const std::optional<ggml_metalium_gguf_glu_site> site = ggml_metalium_match_gguf_glu(node,
                [pass_graph](const ggml_tensor * t) { return metalium_graph_use_count(pass_graph, t); });
            if (site && site->product->op == GGML_OP_MUL_MAT_ID && ctx->compiler->isInert(site->product)) {
                glu_products.insert(site->product);
            }
        }
    }
    ctx->mul_mat_id_ids.readers = ggml_metalium_mul_mat_id_ids_readers(pass_graph, [ctx, &glu_products](const ggml_tensor * node) {
        return ggml_nelements(node) != 0 &&
            (ctx->compiler == nullptr || !ctx->compiler->isInert(node) || glu_products.count(node) != 0);
    });
    // This pass's FLASH_ATTN_EXT nodes that share the static window mask prepared from one mask node: the same nodes.
    ctx->decode_masks.readers = ggml_metalium_decode_mask_readers(cgraph, [ctx](const ggml_tensor * node) {
        return ggml_nelements(node) != 0 && (ctx->compiler == nullptr || !ctx->compiler->isInert(node));
    });

    // This pass's L1 handoffs between the programs of the DRAM-sharded store and of the width-sharded norm where those run. A
    // graph without use counts (a hand-built graph) cannot tell whether a result is read outside it and takes none, nor does a
    // tensor-parallel shadow's. A 1-row row-bucket shadow (the decode warm-up's) plans them with its planned graph's use counts,
    // so it builds the programs a decode runs.
    ctx->l1_handoff = {};
    const ggml_metalium_admission & handoff_admission = ctx->dev_ctx->admission;
    const bool decode_shadow = pass_graph != cgraph && bucket_pass && recorded->bucket.bucket == 1 && tp != nullptr && !tp->bucket_uses.empty();
    if(((pass_graph == cgraph && cgraph->use_counts != nullptr) || decode_shadow) &&
       ggml_metalium_arch_switch_on(g_l1_handoffs_switch, ggml_metalium_arch_path::decode_l1_handoffs, handoff_admission)) {
        const bool store_runs = handoff_admission.admits(ggml_metalium_arch_path::decode_matmul_l1_blocks) &&
            ggml_metalium_dense_decode_switch_on(metalium_dram_sharded_switch(), ggml_metalium_arch_path::decode_matmul_dram_sharded,
                                                 handoff_admission);
        const bool norm_runs = ggml_metalium_dense_decode_switch_on(metalium_norm_sharded_setting().mode,
                                                                    ggml_metalium_arch_path::rms_norm_sharded, handoff_admission);
        const tt::tt_metal::CoreCoord grid = ctx->device->compute_with_storage_grid_size();
        ctx->l1_handoff = ggml_metalium_plan_l1_handoffs(pass_graph, store_runs, norm_runs, static_cast<uint32_t>(grid.x * grid.y),
            [&](const ggml_tensor * t) { return ctx->compiler != nullptr && ctx->compiler->isInert(t); },
            [&](const ggml_tensor * t) { return ctx->compiler != nullptr ? ctx->compiler->plannedLoweringName(t) : nullptr; },
            [cgraph, decode_shadow, &tp](const ggml_tensor * t) -> int32_t {
                if(!decode_shadow) return metalium_graph_use_count(cgraph, t);
                const auto it = tp->bucket_uses.find(t);
                return it != tp->bucket_uses.end() ? it->second : 0;
            },
            [](const ggml_tensor * t) { return ggml_metalium_reads_activation_from_dram(t, ggml_metalium_holds_gguf); },
            norm_runs && ggml_metalium_arch_switch_on(g_norm_gguf_handoff_switch, ggml_metalium_arch_path::norm_gguf_handoff,
                                                      handoff_admission),
            norm_runs && ggml_metalium_arch_switch_on(g_norm_narrow_handoff_switch, ggml_metalium_arch_path::norm_narrow_handoff,
                                                      handoff_admission),
            metalium_l1_handoff_why());
        metalium_l1_handoff_log(pass_graph, ctx->l1_handoff, store_runs, norm_runs);
    }

    std::vector<ggml_tensor *> pending_release;
    const bool partial = part && !member;
    // an eager pass releases the results copied out for another backend whose readers here ran in earlier splits
    if(release_activations && release_sched.finalized && !trace.capturing) {
        std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
        for(auto it = release_sched.read_out.begin(); it != release_sched.read_out.end();) {
            if(release_sched.copied_out.count(*it) == 0) {
                ++it;
                continue;
            }
            pending_release.push_back(*it);
            it = release_sched.read_out.erase(it);
        }
    }
    // The node loop. Under capture every op is recorded; a capture pass whose op threw the DRAM allocator's Out of Memory is
    // undone, retained traces are evicted for the room and the capture is tried once more, and one that fails otherwise, or
    // again, is abandoned and followed by one more run of this loop, eagerly (recover_capture_fault). An eager node that hits the
    // same refusal evicts retained traces and is tried again, round after round while a round evicts something
    // (recover_eager_oom); a refusal nothing more can make room for fails the graph with a status where the step's writes
    // allow it, any other fault is the caller's.
    auto run_nodes = [&]() {
    // Every DRAM request of the node loop is judged by the allocation guard (trace-reserve.hpp), whose refusal the recoveries
    // take as the allocator's; the state it excludes is the one they never evict.
    metalium_allocation_guard_scope guard(trace.state);
    // The MUL_MAT_ID index operands live within one run of the loop, also one that ends on a fault: freed while a capture's
    // allocation log is on, they are temporaries of the pass.
    struct ids_operands_scope {
        ggml_metalium_mul_mat_id_ids_pass<ttnn::Tensor> & pass;
        ~ids_operands_scope() { pass.clear(); }
    } ids_operands{ctx->mul_mat_id_ids};
    // The prepared static window masks likewise (compute-policy.hpp ggml_metalium_decode_mask_pass).
    struct decode_masks_scope {
        ggml_metalium_decode_mask_pass<ttnn::Tensor> & pass;
        ~decode_masks_scope() { pass.clear(); }
    } decode_masks{ctx->decode_masks};
    for (int i = 0; i < pass_graph->n_nodes; i++) {
        struct ggml_tensor * node = pass_graph->nodes[i];
        if(i > 0) metalium_dram_high_water_sample(*ctx);   // the level after the previous op
        // GGML_METALIUM_LOG_PROGRAM_MISSES=1: each node after which the program cache gained entries (a program built)
        static const bool log_program_misses = ggml_metalium_env_flag("GGML_METALIUM_LOG_PROGRAM_MISSES");
        if(log_program_misses) {
            static size_t entries_seen = 0;
            static const ggml_tensor * previous = nullptr;
            static std::chrono::steady_clock::time_point previous_at;
            const size_t entries = ctx->device->get_mesh_device()->num_program_cache_entries();
            const auto now = std::chrono::steady_clock::now();
            if(previous != nullptr && entries > entries_seen) {
                // each tensor's device form: layout (0 row-major, 1 tile), dtype, buffer type (0 DRAM, 1 L1), memory layout
                const auto form = [](const ggml_tensor * t) -> std::string {
                    const auto * meta = t != nullptr ? static_cast<const ggml_tensor_extra_metalium *>(t->extra) : nullptr;
                    if(meta == nullptr || meta->tensor == nullptr || meta->tensor->storage_type() != ttnn::StorageType::DEVICE) return "-";
                    const ttnn::Tensor & d = *meta->tensor;
                    return fmt::format("{}/{}/{}/{}", static_cast<int>(d.layout()), static_cast<int>(d.dtype()),
                        static_cast<int>(d.memory_config().buffer_type()), static_cast<int>(d.memory_config().memory_layout()));
                };
                std::string srcs;
                for(const ggml_tensor * src : previous->src) {
                    if(src != nullptr) srcs += fmt::format(" '{}' {}", src->name, form(src));
                }
                metalium_log(GGML_LOG_LEVEL_INFO, "[program miss   ] key={:016x} +{} after '{}' ({}) [{}, {}, {}, {}] {:.1f} ms; out {} src{}", trace.graph_key,
                    entries - entries_seen, previous->name, ggml_op_name(previous->op), previous->ne[0], previous->ne[1], previous->ne[2],
                    previous->ne[3], std::chrono::duration<double, std::milli>(now - previous_at).count(), form(previous), srcs);
            }
            entries_seen = entries;
            previous = i + 1 < pass_graph->n_nodes ? node : nullptr;
            previous_at = now;
        }
        // a row-bucket shadow's capture too: what the trace keeps of a released result is its reservation (trace.release), so
        // a trace holds about its pass's high water, not every result (GGML_METALIUM_ROW_BUCKET_CAPTURE_RELEASE=0: every
        // result, as a TP shadow's capture still does)
        if(tp_release && (!trace.capturing || (bucket_pass && capture_release))) {
            if(const auto it = tp->releases.find(node); it != tp->releases.end()) {
                pending_release.insert(pending_release.end(), it->second.begin(), it->second.end());
            }
        }
        if(release_activations && release_sched.finalized) {
            if(const auto it = release_sched.final_release_at.find(node); it != release_sched.final_release_at.end()) {
                for(ggml_tensor * tensor : it->second) {
                    // an input copy a trace reads at its address (capturing, or the anchor of a captured trace) stays
                    // there: the next upload writes it in place
                    if(release_sched.input_copies.count(tensor) != 0) {
                        const auto * meta = (const ggml_tensor_extra_metalium *) tensor->extra;
                        if(trace.capturing || (meta != nullptr && meta->trace_anchor)) {
                            continue;
                        }
                    }
                    pending_release.push_back(tensor);
                }
            }
            if(const auto it = release_sched.copy_out_at.find(node); it != release_sched.copy_out_at.end() && !trace.capturing) {
                std::lock_guard<std::mutex> lock(g_metalium_copy_out_mutex);
                for(ggml_tensor * tensor : it->second) {
                    if(release_sched.copied_out.count(tensor) != 0) {
                        pending_release.push_back(tensor);
                    } else {
                        release_sched.read_out.insert(tensor);
                    }
                }
            }
        }

        // A node that computes nothing has no result to check: a lazy view, an empty result, or a GGML_OP_NONE node (a PARAM leaf,
        // which ggml lists among the nodes), whose device copy may be a weight store an earlier pass built.
        if(!ggml_metalium_node_computes(node)) {
            continue;
        }
        // a node of an unselected ggml_build_forward_select branch: nothing reads it
        if((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // Folded into a fusion root (e.g. the SUB/REPEAT/MUL of a lerp): its work is subsumed by the root, so skip it and keep it
        // out of a trace capture.
        if(ctx->compiler != nullptr && ctx->compiler->isInert(node)) {
            if(metalium_trace_exec_state * trace_state = ctx->runtime->trace_state) {
                trace_state->inert_nodes.insert(node);
            }
            continue;
        }

        // A tensor this node writes loses its whole-upload host copy: the readback is the device's from here on.
        metalium_drop_host_copies(node);
        auto compute_node = [&]() {
        const ggml_metalium_node_dispatch_scope dispatch;   // the path marks of this node's programs count
        metalium_mark_storage_paths(ctx->dev_ctx->admission, node);
        if (ctx->dev_ctx->kernel_config_ring) {
            ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::kernel_config_ring);
        }
        if (ctx->compiler != nullptr && ctx->compiler->tryLowerNode(ctx, node)) {
            // handled by the graph compiler
        } else switch (node->op) {
            case GGML_OP_UNARY: {
                ggml_unary_op unary_op = ggml_get_unary_op(node);
                bool ok = false;
                switch (unary_op) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ROUND:
                    ok = ggml_backend_metalium_activations(ctx, node, unary_op);
                    break;
                default:
                    GGML_LOG_ERROR("%s: unsupported unary op %s\n", __func__, ggml_unary_op_name(unary_op));
                }
                GGML_ASSERT(ok && "Failed to execute unary op");
                break;
            }
            case GGML_OP_LEAKY_RELU:
                ggml_backend_metalium_leaky_relu(ctx, node);
                break;
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_MUL:
                ggml_backend_metalium_bin_op(ctx, node, node->op);
                break;
            case GGML_OP_MUL_MAT:
                ggml_backend_metalium_mul_mat(ctx, node);
                break;
            case GGML_OP_MUL_MAT_ID:
                ggml_backend_metalium_mul_mat_id(ctx, node);
                metalium_mul_mat_id_zero_skipped(node);
                break;
            case GGML_OP_CUSTOM:
                if(tp != nullptr && tp->late_reduced) {
                    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::tp_late_reduce);
                }
                if(tp != nullptr && tp->split_gates) {
                    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::tp_split_gates);
                }
                if(tp != nullptr && tp->gate_vectors) {
                    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::tp_gate_vectors);
                }
                if(tp != nullptr && tp->bank_pad) {
                    ctx->dev_ctx->admission.mark_taken(ggml_metalium_arch_path::tp_bank_pad);
                }
                ggml_backend_metalium_tp_node(ctx, node, tp != nullptr ? &tp->shadow.kept_partitions : nullptr);
                break;
            case GGML_OP_OUT_PROD:
                ggml_backend_metalium_outer_product(ctx, node);
                break;
            case GGML_OP_DSV4_HC_PRE:
                ggml_backend_metalium_dsv4_hc_pre(ctx, node);
                break;
            case GGML_OP_DSV4_HC_POST:
                ggml_backend_metalium_dsv4_hc_post(ctx, node);
                break;

            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_DUP:
                ggml_backend_metalium_cpy(ctx, node);
                break;
            case GGML_OP_SET:
                ggml_backend_metalium_set(ctx, node);
                break;

            case GGML_OP_CLAMP:
                ggml_backend_metalium_clamp(ctx, node);
                break;

            case GGML_OP_SCALE:
                ggml_backend_metalium_scale(ctx, node);
                break;

            case GGML_OP_GET_ROWS:
                ggml_backend_metalium_get_rows(ctx, node);
                break;

            case GGML_OP_NORM:
                ggml_backend_metalium_norm(ctx, node, false);
                break;

            case GGML_OP_RMS_NORM:
                ggml_backend_metalium_norm(ctx, node, true);
                break;

            case GGML_OP_L2_NORM:
                ggml_backend_metalium_l2_norm(ctx, node);
                break;

            case GGML_OP_ADD1:
                ggml_backend_metalium_add1(ctx, node);
                break;

            case GGML_OP_SQRT:
                ggml_backend_metalium_sqrt(ctx, node);
                break;

            case GGML_OP_SQR:
                ggml_backend_metalium_sqr(ctx, node);
                break;

            case GGML_OP_CONCAT:
                ggml_backend_metalium_concat(ctx, node);
                break;

            case GGML_OP_PAD:
                ggml_backend_metalium_pad(ctx, node);
                break;

            case GGML_OP_SOFT_MAX:
                ggml_backend_metalium_softmax(ctx, node);
                break;

            case GGML_OP_COS:
                ggml_backend_metalium_cos(ctx, node);
                break;

            case GGML_OP_SIN:
                ggml_backend_metalium_sin(ctx, node);
                break;

            case GGML_OP_LOG:
                ggml_backend_metalium_log(ctx, node);
                break;

            case GGML_OP_ARANGE:
                ggml_backend_metalium_arange(ctx, node);
                break;

            case GGML_OP_SSM_CONV:
                ggml_backend_metalium_ssm_conv(ctx, node);
                break;
            case GGML_OP_SSM_SCAN:
                ggml_backend_metalium_ssm_scan(ctx, node);
                break;

            case GGML_OP_GATED_DELTA_NET:
                ggml_backend_metalium_gated_delta_net(ctx, node);
                break;

            case GGML_OP_GROUP_NORM:
                ggml_backend_metalium_group_norm(ctx, node);
                break;

            case GGML_OP_REPEAT:
                ggml_backend_metalium_repeat(ctx, node);
                break;

            case GGML_OP_SUM:
                ggml_backend_metalium_sum(ctx, node);
                break;

            case GGML_OP_SUM_ROWS:
            case GGML_OP_MEAN:
                ggml_backend_metalium_row_reduce(ctx, node);
                break;

            case GGML_OP_ARGMAX:
                ggml_backend_metalium_argmax(ctx, node);
                break;
            case GGML_OP_ARGSORT:
                ggml_backend_metalium_argsort(ctx, node);
                break;
            case GGML_OP_TOP_K:
                ggml_backend_metalium_top_k(ctx, node);
                break;
            case GGML_OP_FILL:
                ggml_backend_metalium_fill(ctx, node);
                break;
            case GGML_OP_TOP_K_MASK:
                ggml_backend_metalium_top_k_mask(ctx, node);
                break;
            case GGML_OP_LIGHTNING_INDEXER:
                ggml_backend_metalium_lightning_indexer(ctx, node);
                break;
            case GGML_OP_ADD_ID:
                ggml_backend_metalium_add_id(ctx, node);
                break;

            case GGML_OP_GLU:
                ggml_backend_metalium_glu(ctx, node);
                break;

            case GGML_OP_ROPE:
                ggml_backend_metalium_rope(ctx, node);
                break;

            case GGML_OP_FLASH_ATTN_EXT:
                ggml_backend_metalium_flash_attn(ctx, node);
                break;

            case GGML_OP_SET_ROWS:
                ggml_backend_metalium_set_rows(ctx, node);
                break;

            case GGML_OP_RWKV_WKV7:
                ggml_backend_metalium_rwkv_wkv7(ctx, node);
                break;

            default:
                GGML_LOG_ERROR("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
                GGML_ASSERT(false);
        }
        ggml_tensor_extra_metalium* meta = (ggml_tensor_extra_metalium*)node->extra;
        GGML_ASSERT(meta != NULL);
        // A row-folded result carries its device data in `row_folded` (its `tensor` is null); its logical shape differs from the
        // ggml node, so skip the canonical post-checks. So does a SET_ROWS the row scatter ran (it wrote its destination's
        // storage), the pair rows a MUL_MAT_ID hands its moe_combine_rows root (`slot_rows`) and the GLU results in the groups'
        // order of moe_glu_groups (`group_rows`).
        // So does a depth mix that wrote its readers' rows and holds nothing itself (readers_hold_rows).
        // A RoPE held head-major alone (attn_heads_rope) is [1, H, T, D], its q permute's shape.
        const bool heads_major = meta->heads_major != nullptr && meta->tensor == nullptr;
        if(heads_major) {
            GGML_ASSERT(meta->heads_major->logical_shape() ==
                        ttnn::Shape({1, (uint32_t) node->ne[1], (uint32_t) node->ne[2], (uint32_t) node->ne[0]}));
        }
        // Hyper-connection streams held as their token rows alone (hc_rows_held) are [1, 1, T, hc x n_embd].
        const bool streams_rows = meta->streams_rows != nullptr && meta->tensor == nullptr;
        if(streams_rows) {
            GGML_ASSERT(meta->streams_rows->logical_shape() ==
                        ttnn::Shape({1, 1, (uint32_t) node->ne[2], (uint32_t) (node->ne[0] * node->ne[1])}));
        }
        if(!heads_major && !streams_rows && !meta->is_row_folded() && metalium_kv_state(node) == nullptr &&
           !(node->op == GGML_OP_SET_ROWS && meta->tensor == nullptr) && meta->slot_rows == nullptr && meta->group_rows == nullptr &&
           !(meta->readers_hold_rows && meta->tensor == nullptr)) {
            GGML_ASSERT(meta->tensor != NULL);
            GGML_ASSERT(meta->tensor->storage_type() == ttnn::StorageType::DEVICE);
            if(meta->memory_config.has_value() && meta->tensor->memory_config() != *meta->memory_config) {
                metalium_log(GGML_LOG_LEVEL_ERROR, "Memory config mismatch for node '{}' ({}): expected {}, got {}",
                    node->name, ggml_op_name(node->op), *meta->memory_config, meta->tensor->memory_config());
                GGML_ASSERT(false && "Metalium output memory_config contract broken");
            }
            // A result held as rows (row_held) is not in the node's shape: an SSM_SCAN result is [1, 1, T * B + B * d_state, d_inner],
            // ggml's flat order folded, or its T * B y rows alone where the fused lowering wrote the state into the store in place
            // (state_in_store); a GATED_DELTA_NET result is its rows of S rotated (ggml_metalium_gdn_held_layout), or its output rows
            // alone where the fused step wrote the state into the store; a depth mix of one query (depth_mix_rows) is its [T, W]
            // rows. A prefix-stored ARGSORT holds its k ids, not the node's shape.
            // The row counts read the node's sources, so they are taken only for a row-held result.
            bool row_held = false;
            if(meta->row_held && node->op == GGML_OP_GATED_DELTA_NET) {
                const ggml_metalium_held_rows held = ggml_metalium_gdn_held_layout(node);
                const int64_t rows = meta->state_in_store ? held.rotation : held.rows;
                row_held = meta->held_rotation == (meta->state_in_store ? 0 : held.rotation) &&
                    meta->tensor->logical_shape() == ttnn::Shape({1, 1, (uint32_t) rows, (uint32_t) held.width});
            } else if(meta->row_held && node->op == GGML_OP_MUL_MAT) {
                row_held = node->ne[1] == 1 && meta->held_rotation == 0 &&
                    meta->tensor->logical_shape() == ttnn::Shape({1, 1, (uint32_t) node->ne[2], (uint32_t) node->ne[0]});
            } else if(meta->row_held) {
                row_held = meta->tensor->logical_shape() == ttnn::Shape({1, 1,
                    (uint32_t) (meta->state_in_store ? ggml_nelements(node->src[1]) / ggml_metalium_ssm_scan_result_width(node)
                                                     : ggml_metalium_ssm_scan_result_rows(node)),
                    (uint32_t) ggml_metalium_ssm_scan_result_width(node)});
            }
            // A product held in slab form (moe_slab_decode) is [1, T k, 1, N]
            const bool slab = meta->expert_slab && node->ne[3] == 1 &&
                meta->tensor->logical_shape() == ttnn::Shape({1, (uint32_t) (node->ne[1] * node->ne[2]), 1, (uint32_t) node->ne[0]});
            // A per-head mask rel_bias_mask wrote in the decode SDPA's form is [1, 1, NQ, n_kv]
            const bool head_mask = meta->head_mask_prescaled && node->ne[1] == 1 && node->ne[3] == 1 &&
                meta->tensor->logical_shape() == ttnn::Shape({1, 1, (uint32_t) node->ne[2], (uint32_t) node->ne[0]});
            if(!row_held && !slab && !head_mask && meta->topk_prefix == 0 && !ggml_tt_tensors_shape_equal(node, *meta->tensor)) {
                metalium_log(GGML_LOG_LEVEL_ERROR, "Mismatched tensor shapes for node '{}' ({}): GGML wants [{}, {}, {}, {}], TTNN generates {}\n"
                    , node->name, ggml_op_name(node->op), node->ne[0], node->ne[1], node->ne[2], node->ne[3], meta->tensor->logical_shape());
                abort();
            }
        }

        };
        trace.make_room_for_attention(node, i, ctx->device->arch());
        trace.allocation_log.node = (uint32_t) i;   // the node the log's events come at
        const int64_t node_ids_first = ggml_metalium_node_ids_on() ? ttnn::CoreIDs::instance().get_device_operation_id() : 0;
        for(size_t round = 0; ; ) {   // counts the eviction recovery's rounds only
            try {
                const ggml_metalium_op_names_scope op_names;
                compute_node();
                break;
            } catch(const std::exception & e) {
                if(trace.capturing) {
                    trace.note_capture_fault(i);
                    throw;   // the capture pass is undone and tried again or abandoned by the caller
                }
                if(trace.give_back_warmup_l1(node, e)) {
                    continue;
                }
                if(!trace.recover_eager_oom(e, pass_graph, node, i, round)) {
                    if(const auto * held = dynamic_cast<const metalium_file_stack_error *>(&e)) {
                        metalium_file_stack_abort(held->stack, e.what());
                    }
                    throw;
                }
                round++;
            }
        }
        if(node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            metalium_stage_output_rows(node);
            const auto * staged = static_cast<const ggml_tensor_extra_metalium *>(node->extra);
            if(trace.capturing && staged != nullptr && staged->readback_rows != nullptr) {
                trace.state->readback_rows.push_back(staged->readback_rows);
            }
        }
        if(ggml_metalium_node_ids_on()) {
            ggml_metalium_node_ids_log(node, i, node_ids_first, ttnn::CoreIDs::instance().get_device_operation_id(), trace.capturing);
        }
        if(ggml_metalium_op_names_on()) ggml_metalium_op_names_node_end(node, i, trace.capturing);
        if(!trace.capturing) metalium_dump_node(node);
        trace.charge_capture_budget(node, ctx->device->arch());
        if(const auto ended = ctx->l1_handoff.release_after.find(node); ended != ctx->l1_handoff.release_after.end()) {
            for(const ggml_tensor * producer : ended->second) {
                metalium_drop_l1_handoff(producer);
            }
        }

        if((release_activations || tp_release) && !(partial && i == pass_graph->n_nodes - 1)) {
            for(ggml_tensor * tensor : pending_release) {
                metalium_drop_l1_handoff(tensor);   // a capture holds what the schedule releases: the L1 shards go first
                if(g_debug_flags.trace_verify) {
                    metalium_log(GGML_LOG_LEVEL_INFO, "[release        ] key={:016x} after node {} '{}' ({}): '{}' ({})", trace.graph_key, i, node->name,
                        ggml_op_name(node->op), tensor->name, ggml_op_name(tensor->op));
                }
                trace.release(tensor);
            }
            pending_release.clear();
        }
    }
    trace.allocation_log.node = UINT32_MAX;

    // An eval callback's part leaves what its last node released (and a trailing view's) to the next part: the callback reads
    // that node and its sources after the part. A capture pass keeps them bound: a trace holds only what its own pass released.
    if(release_activations && partial) {
        if(!trace.capturing) {
            release_sched.deferred.insert(release_sched.deferred.end(), pending_release.begin(), pending_release.end());
        }
        pending_release.clear();
    }
    if(release_activations || tp_release) {
        for(ggml_tensor * tensor : pending_release) {
            metalium_drop_l1_handoff(tensor);
            trace.release(tensor);
        }
        pending_release.clear();
    }
    // no handoff outlives the pass: a capture keeps no L1 buffer, and a pass that stopped early leaves none behind
    for(const auto & item : ctx->l1_handoff.producers) {
        metalium_drop_l1_handoff(item.first);
    }
    };

    // A capture pass whose op threw: tt-metal raises the allocator's Out of Memory and every other TT_FATAL as std::runtime_error,
    // so the catch takes every std::exception and reads the allocator's refusal off its text (ggml_metalium_parse_dram_out_of_memory).
    // That refusal undoes the pass, evicts retained traces for the room and runs the loop again under capture, round after round
    // while a round evicts something; any other fault, or a refusal the evictions cannot fix, abandons the capture and runs the
    // loop again eagerly (reported once per key). An eager pass's fault leaves it.
    auto run_nodes_recovering = [&]() {
        for(;;) {
            try {
                run_nodes();
                return;
            } catch(const std::exception & e) {
                pending_release.clear();
                if(trace.recover_capture_fault(e, /*recording*/true) == metalium_trace_dispatch::capture_fault::rethrow) {
                    throw;
                }
            }
        }
    };
    // An eager node's DRAM refusal the eviction could not serve fails the graph with a status the caller acts on
    // (ggml_metalium_node_loop_fault_status): the trace state forgets the pass, its results are dropped and a parked KV update
    // is dropped. Any other fault is the caller's.
    try {
        run_nodes_recovering();
        // finish closes the capture; false: the node loop runs once more (under capture after an eviction made room for the command
        // buffer, eagerly after the capture was abandoned) and finish is called again. Bounded: a capture is tried again only after
        // a round that evicted a trace, and an abandoned pass is not capturing.
        while(!trace.finish()) {
            pending_release.clear();
            run_nodes_recovering();
        }
    } catch(const std::exception & e) {
        const std::optional<ggml_status> status = ggml_metalium_node_loop_fault_status(e.what());
        if(!status.has_value()) throw;
        trace.fail_pass(pass_graph);
        metalium_kv_fail_graph(pass_graph);
        return *status;
    }
    metalium_kv_finish_graph(pass_graph);
    if(bucket_pass) {
        metalium_row_bucket_bind_outputs(recorded->bucket);
    }

    const metalium_dram_high_water high_water = metalium_dram_high_water_sample(*ctx);
    if(g_debug_flags.print_reorder_mem) {
        const double mb = 1024.0 * 1024.0;
        const tt::tt_metal::Statistics dram = ctx->device->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        GGML_LOG_INFO("[metalium-release] graph of %d nodes (%s): DRAM high water %.2fMB over its start (%.2fMB allocated at "
            "its start), process peak %.2fMB, planned activations %.2fMB, largest free block %.2fMB per bank of %.2fMB free "
            "per bank\n", pass_graph->n_nodes,
            release_activations ? "release schedule" : "kept", high_water.in_graph / mb, high_water.graph_start / mb,
            high_water.peak / mb, metalium_graph_footprint_peak(ctx->device) / mb, dram.largest_free_block_bytes / mb,
            dram.total_free_bytes / mb);
    }
    if(ggml_metalium_profile_programs_on()) ggml_metalium_profile_programs_dump(*ctx->runtime->mesh, pass_graph->n_nodes);
    return GGML_STATUS_SUCCESS;
    GGML_UNUSED(backend);
}

static bool ggml_backend_metalium_device_supports_op_internal(ggml_backend_dev_t device, const struct ggml_tensor * op);

// The operand types of a fused lowering's tree, on every architecture: the stored-type rule and the block-float role rule of
// compute-policy.hpp over the root and its sources, the matmul weight's storage and accumulation contract where the tree holds one.
static bool metalium_lowering_shape_admitted(
    const ggml_tensor * tensor,
    tt::ARCH arch,
    const ggml_metalium_admission & admission,
    int depth = 0)
{
    if(tensor == nullptr) {
        return true;
    }
    if(depth > 8) {
        return false;
    }
    if(!ggml_metalium_admits_stored_type(tensor->type, admission)) {
        return false;
    }
    // A weight type with no device storage (Q8_1, Q8_K: no ggml dequantizer) is refused here; ggml2tt_type asserts on it.
    if(tensor->op == GGML_OP_MUL_MAT && tensor->src[0] != nullptr &&
       !is_ggml_type_supported_by_metalium(tensor->src[0]->type, arch)) {
        return false;
    }
    if(tensor->op == GGML_OP_MUL_MAT && tensor->src[0] != nullptr &&
       ggml_metalium_matmul_weight_fp32_accumulated(
           admission,
           metalium_block_float_dtype(ggml2tt_type(tensor->src[0]->type, arch)),
           tensor->src[0]) &&
       !ggml_metalium_admits_bf8_matmul(ggml_metalium_bf8_matmul_accumulation_policy())) {
        return false;
    }
    for(int index = 0; index < GGML_MAX_SRC; ++index) {
        const ggml_tensor * source = tensor->src[index];
        if(source != nullptr &&
           !ggml_metalium_admits_block_float_use(
               tensor->op,
               index,
               source->type,
               admission)) {
            return false;
        }
        // A 16-bit float weight leaf is admitted past the stored-type rule; nothing lies below a leaf.
        if(ggml_metalium_blackhole_admits_float_weight(tensor->op, index, source)) {
            continue;
        }
        if(!metalium_lowering_shape_admitted(
               source, arch, admission, depth + 1)) {
            return false;
        }
    }
    return true;
}

// A placement probe: the model loader asks whether a weight may live in a buffer type by building the weight's op with the
// weight in a bare buffer of size zero (ggml_backend_buft_alloc_buffer(buft, 0), freed right after the answer), before any
// graph exists. Nothing can be computed from a buffer that holds no bytes, so the query decides where the weight is stored,
// never which backend runs a node: a refusal here is not a CPU fallback. A no_alloc model load (the memory-fit pass) parks
// every weight in one zero-size dummy buffer declared GGML_BACKEND_BUFFER_USAGE_WEIGHTS, and the scheduler then asks about
// the real graph nodes over those weights.
static bool metalium_is_placement_probe(const ggml_tensor * op) {
    for(int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * source = op->src[i];
        if(source != nullptr && source->buffer != nullptr && ggml_backend_buffer_get_size(source->buffer) == 0 &&
           ggml_backend_buffer_get_usage(source->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return true;
        }
    }
    return false;
}

// GGML_METALIUM_REFUSE_OPS: a comma list of ggml op names (FLASH_ATTN_EXT, ...) the device refuses, so the scheduler runs
// them on the CPU; the CPU fallback under test.
static bool metalium_refused_by_env(const ggml_tensor * op) {
    static const std::vector<std::string> refused = [] {
        std::vector<std::string> names;
        const char * value = ggml_metalium_env_string("GGML_METALIUM_REFUSE_OPS");
        for(std::string_view rest = value != nullptr ? value : ""; !rest.empty();) {
            const size_t comma = rest.find(',');
            if(comma != 0) {
                names.emplace_back(rest.substr(0, comma));
            }
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        }
        return names;
    }();
    return std::find(refused.begin(), refused.end(), ggml_op_name(op->op)) != refused.end();
}

static bool ggml_backend_metalium_device_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    const metalium_host_call_timer timed(metalium_host_times::supports);
    const ggml_metalium_plan_query_scope planning;
    bool ok = !metalium_refused_by_env(op) && ggml_backend_metalium_device_supports_op_internal(device, op);
    // Under GGML_METALIUM_PRINT_REJECTED_OPS a refused node prints `REJECT op <OP> (<name>)` with its operands; a refused
    // placement probe prints `PROBE op <OP> (<name>)` the same way.
    if(!ok && g_debug_flags.print_rejected_ops) {
        METALIUM_DIAG("%s op %s (%s)\n", metalium_is_placement_probe(op) ? "PROBE" : "REJECT", ggml_op_name(op->op), op->name);
        for(int i = 0; i < GGML_MAX_SRC; i++) {
            if(!op->src[i]) {
                continue;
            }
            METALIUM_DIAG("  src%d shape [%ld %ld %ld %ld], dtype = %s, name = '%s'\n", i, op->src[i]->ne[0], op->src[i]->ne[1], op->src[i]->ne[2], op->src[i]->ne[3], ggml_type_name(op->src[i]->type), op->src[i]->name);
        }

        // Follow op details
        if(op->op == GGML_OP_FLASH_ATTN_EXT) {
            METALIUM_DIAG("  FlashAttention debug details:\n");
            const char* names[] = {"query", "key", "value", "mask", "sinks"};
            for(int i = 0; i < 5; i++) {
                if(!op->src[i]) {
                    continue;
                }
                ggml_tensor* t = op->src[i];
                while(t->op == GGML_OP_PERMUTE) {
                    t = t->src[0];
                }
                METALIUM_DIAG("    src%d follow - %s shape [%ld %ld %ld %ld], dtype = %s, name = '%s'\n", i, names[i], t->ne[0], t->ne[1], t->ne[2], t->ne[3], ggml_type_name(t->type), t->name);
            }
        }
    }
    return ok;
}

// The launch-time fact of an admitted MUL_MAT_ID that needs the device: the sparse matmul core grid of its shape on this
// device's compute grid and L1 bank (ggml_metalium_sparse_matmul_grid_policy) with the widest tiles the lowering can pick,
// and the L1 the live tenants hold at the query (metalium_l1_live_reserve). The lowering calls the same function at launch:
// the tiles it picks only ever fit better, and the reserve is read again then, larger by whatever tenants were allocated
// between scheduling and execution. The grid reads the L1 inputs only through the l1 refusal at its first rectangle, which
// takes a reserve of most of the bank, so an admitted node launches on the grid admitted here with a K block re-derived
// under the reserve then live; a launch-time l1 refusal is the contract break the lowering aborts on. A refusal prints
// its reason under GGML_METALIUM_PRINT_REJECTED_OPS and keeps the node on the CPU. The stack's one-time transpose needs no
// admission: it holds one expert's matrix at a time. A one-tile-wide expert is judged on its folded geometry
// (ggml_metalium_sparse_matmul_k_fold), as the lowering runs it, and a node over more than one token with its E-entry
// sparsity page in both sparsity buffers (metalium_mul_mat_id_tokens).
static const char * metalium_mul_mat_id_launch_refusal(ggml_backend_metalium_device_context * ctx, const ggml_tensor * op) {
    const ggml_tensor * as = op->src[0];
    const ggml_tensor * ids = op->src[2];
    const auto grid = ctx->device->compute_with_storage_grid_size();
    const ggml_metalium_expert_stack_geometry held = metalium_mul_mat_id_geometry(ctx->device.get(), op);
    const uint32_t fold = held.fold;
    const uint32_t k_tiles = static_cast<uint32_t>(held.k / tt::constants::TILE_WIDTH) / fold;
    const uint32_t n_tiles = static_cast<uint32_t>(held.n / tt::constants::TILE_WIDTH) * fold;
    const ggml_metalium_experts_stack * from_file = metalium_file_stack(as);
    const tt::tt_metal::DataType stack_dtype = from_file != nullptr ? metalium_store_dtype(from_file->store)
                                                                    : ggml2tt_type(as->type, ctx->device->arch());
    const uint32_t stack_tile_bytes = static_cast<uint32_t>(tt::tt_metal::tile_size(stack_dtype));
    ggml_metalium_sparse_matmul_grid_refusal grid_refusal = ggml_metalium_sparse_matmul_grid_refusal::none;
    const auto plan = ggml_metalium_sparse_matmul_grid_policy(
        static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), 1, k_tiles, n_tiles,
        static_cast<uint32_t>(as->ne[2]), static_cast<uint32_t>(ids->ne[1] > 1 ? as->ne[2] : ids->ne[0]),
        static_cast<uint32_t>(GGML_METALIUM_TILE_BYTES_FLOAT32), stack_tile_bytes,
        static_cast<uint32_t>(GGML_METALIUM_TILE_BYTES_FLOAT32),
        /* fp32_dest_acc = */ true,
        static_cast<uint32_t>(ctx->device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)),
        metalium_l1_live_reserve(ctx->device.get()),
        &grid_refusal);
    if(!plan.has_value() && g_debug_flags.print_rejected_ops) {
        METALIUM_DIAG("Metalium MUL_MAT_ID: '%s' stays on the CPU: K %u x N %u tiles on the %u x %u grid: %s\n",
                op->name, k_tiles, n_tiles, (unsigned) grid.x, (unsigned) grid.y,
                ggml_metalium_sparse_matmul_grid_refusal_reason(grid_refusal));
    }
    return plan.has_value() ? nullptr : ggml_metalium_sparse_matmul_grid_refusal_reason(grid_refusal);
}

// A MUL_MAT_ID the device refuses, with the reason printed once a node by default (not under GGML_METALIUM_MUL_MAT_ID=0).
static bool metalium_mul_mat_id_cpu(const ggml_tensor * op, const char * reason) {
    if(g_mul_mat_id_switch != ggml_metalium_mul_mat_id_switch::off) {
        metalium_log_once(fmt::format("MUL_MAT_ID '{}' runs on the CPU: {}", op->name, reason));
    }
    return metalium_admits(op, reason);
}


// A write into a block-quantized KV cache in the device's buffer that the device's writer does not take. The scheduler
// aborts on a refused node over a pre-allocated tensor, so the node is admitted and the context is refused instead: the
// cache's buffer is marked, and the next buffer the device allocates (the context's compute buffer) fails, which fails the
// context's creation. A buffer of no bytes (llama's no_alloc pass) only logs.
static bool metalium_kv_quantized_root_refusal(const ggml_tensor * root, const char * reason) {
    static std::once_flag logged;
    std::call_once(logged, [root, reason] {
        metalium_log(GGML_LOG_LEVEL_ERROR, "Metalium: a {} KV cache is not supported on the device here ({}); use -ctk/-ctv f16 "
                     "or bf16, or --no-kv-offload", ggml_type_name(root->type), reason);
    });
    if(root->buffer->context != nullptr) {
        // alloc_buffer reads the mark under the lifetime lock
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        static_cast<ggml_backend_metalium_buffer_context *>(root->buffer->context)->unwritable_kv_root =
            fmt::format("{} ('{}')", ggml_type_name(root->type), root->name);
    }
    return true;
}

static bool ggml_backend_metalium_device_supports_op_internal(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(op != NULL);
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)device->context;
    const ggml_metalium_admission & admission = ctx->admission;
    const tt::ARCH arch = ctx->device->arch();

    if(!ggml_metalium_admits_f8_use(op)) {
        metalium_type_refusal(GGML_TYPE_F8_E4M3, op->op, "an 8-bit float is read only as a matmul weight");
        return false;
    }

    if(ggml_metalium_admits_empty_result(op)) {
        return true;
    }

    if(op->op == GGML_OP_SET_ROWS) {
        if(const ggml_tensor * root = ggml_metalium_kv_quantized_root(op); root != nullptr && metalium_persistent_leaf(root) == root &&
           ggml_backend_metalium_device_supports_buft(device, root->buffer->buft)) {
            const metalium_kv_writer_limits limits = metalium_kv_writer_limits_for(*ctx->device);
            const ggml_metalium_leaf_form seen = metalium_leaf_seen(op->src[2], op, device);
            const ggml_metalium_leaf_form shown = ggml_metalium_leaf_form_of(root, &op, 1);
            const char * reason = seen.kind == ggml_metalium_leaf_kind::kv ? metalium_kv_update_refusal(op, seen.kv, limits)
                : shown.kind == ggml_metalium_leaf_kind::kv ? metalium_kv_root_refusal(shown.kv, root->type, limits)
                : "not a K/V write the device takes";
            return reason == nullptr || metalium_kv_quantized_root_refusal(root, reason);
        }
    }

    // A SET_ROWS into a KV root runs on the K/V writer; any other takes the row scatter's rules below.
    if(op->op == GGML_OP_SET_ROWS && op->src[2] != nullptr) {
        const ggml_metalium_leaf_form root = metalium_leaf_seen(op->src[2], op, device);
        if(root.kind == ggml_metalium_leaf_kind::kv) {
            const char * reason = metalium_kv_update_refusal(op, root.kv, metalium_kv_writer_limits_for(*ctx->device));
            return reason == nullptr || metalium_kv_reject(op, reason);
        }
    }

    for(int index = 0; index < GGML_MAX_SRC; ++index) {
        const ggml_tensor * source = op->src[index];
        if(source != nullptr &&
           !ggml_metalium_admits_block_float_use(op->op, index, source->type, admission)) {
            metalium_type_refusal(source->type, op->op,
                ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::block_float_operand));
            return false;
        }
    }

    // A weight held as its GGUF records (metalium_gguf_store) is read by the native op as MUL_MAT's src0 (one matrix) and by no
    // other op or view: over src1 a float tensor whole by row, into an F32 result; an expert stack as MUL_MAT_ID's src0, on a
    // build with the indexed sparse_matmul operand, its node's shapes as the sparse form's.
    for(int index = 0; index < GGML_MAX_SRC; ++index) {
        const ggml_tensor * root = op->src[index];
        while(root != nullptr && root->view_src != nullptr) {
            root = root->view_src;
        }
        if(root == nullptr || !metalium_gguf_store(root, *ctx->device)) {
            continue;
        }
        if(op->op == GGML_OP_MUL_MAT_ID) {
#ifdef GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES
            if(index != 0 || op->src[0] != root) {
                return false;
            }
            const char * reason = ggml_metalium_mul_mat_id_shape_refusal(op);
            return reason == nullptr || metalium_mul_mat_id_cpu(op, reason);
#else
            return false;
#endif
        }
        return op->op == GGML_OP_MUL_MAT && index == 0 && op->src[0] == root && root->ne[2] == 1 && op->type == GGML_TYPE_F32 &&
            (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16) &&
            src1->nb[0] == ggml_type_size(src1->type) && src1->nb[1] == src1->ne[0] * src1->nb[0];
    }

    // Keep nodes with a special lowering on the device instead of the CPU.
    if (ctx->lowerings && ctx->lowerings->hasLowering(op)) {
        const char * lowering = ctx->lowerings->loweringName(op);
        // the row gather holds the index vector in L1 next to its tile buffers; the table streams as it is stored (a SWIGLU-marked
        // F32 table as FLOAT32 tiles, a block-float table at its store)
        if(op->op == GGML_OP_GET_ROWS) {
            const uint64_t table_tile_bytes = ggml2tt_type_for_tensor(src0, ctx->device->arch()) == tt::tt_metal::DataType::FLOAT32
                ? GGML_METALIUM_TILE_BYTES_FLOAT32 : ggml_metalium_store_tile_bytes(ggml_metalium_tensor_store(src0));
            if(ggml_metalium_row_gather_l1_bytes(table_tile_bytes, src1->ne[0]) > metalium_l1_budget_bytes(*ctx->device)) {
                return metalium_gather_reject(op, "the index vector does not fit L1 next to the row gather's tile buffers");
            }
            // a window reads its leaf's plain tiles; a KV root or a recurrent store holds another layout
            if(src0->view_src != nullptr && metalium_leaf_seen(src0, op, device).kind != ggml_metalium_leaf_kind::plain) {
                return metalium_gather_reject(op, "a window of a KV cache or a recurrent store is not a plain table");
            }
        }
        return lowering != nullptr && metalium_lowering_shape_admitted(op, arch, admission);
    }

    // Internal data types are separate from the GGML data types; only what can be converted to and from matters here.
    const ggml_tensor * persistent_leaf = metalium_persistent_leaf(op);
    auto tensor_supported = [&](const struct ggml_tensor * tensor) {
        // A persistent leaf of this device, a node over its bytes and a view of it or the copy that materializes one carry the
        // leaf's float type past the stored-type rule: the caller placed it in this device's buffer whatever the architecture's type table says.
        const ggml_tensor * lineage = metalium_persistent_leaf(metalium_kv_lineage(tensor));
        if(tensor != nullptr &&
           ggml_metalium_kv_type_admitted(tensor->type,
               (lineage != nullptr && ggml_backend_metalium_device_supports_buft(device, lineage->buffer->buft)) ||
               (persistent_leaf != nullptr && (tensor == persistent_leaf || tensor->view_src == persistent_leaf)))) {
            return true;
        }
        if(tensor == NULL || !is_ggml_type_supported_by_metalium(tensor->type, arch)) {
            if(tensor != NULL && ggml_metalium_storage_refusal(tensor->type) != nullptr) {
                metalium_type_refusal(tensor->type, op->op, ggml_metalium_storage_refusal(tensor->type));
            }
            return false;
        }
        // A 16-bit float tensor outside the weight leaf and KV lineage roles runs where the float16_activation path admits it.
        if(!ggml_metalium_admits_stored_type(tensor->type, admission)) {
            metalium_type_refusal(tensor->type, op->op,
                ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::float16_activation));
            return false;
        }

        tt::tt_metal::DataType tt_type = ggml2tt_type(tensor->type, arch);
        switch(tt_type) {
            case tt::tt_metal::DataType::BFLOAT16:
            case tt::tt_metal::DataType::UINT16:
            case tt::tt_metal::DataType::FLOAT32:
            case tt::tt_metal::DataType::UINT32:
            case tt::tt_metal::DataType::INT32:
            case tt::tt_metal::DataType::BFLOAT8_B:
            case tt::tt_metal::DataType::BFLOAT4_B:
                return true;
            case tt::tt_metal::DataType::INVALID:
                GGML_ASSERT(false && "Unsupported data type");
                break;
            default:
                return false;
        }
        GGML_UNREACHABLE();
    };

    // An I64 leaf is held narrowed to the I32 index form (set_tensor), which SET_ROWS reads as its row ids; no op computes an
    // I64 result here. A reshape of the whole leaf is that storage under another shape (ggml_metalium_is_index_leaf_view); any
    // other view of one stays refused (its offsets count 8-byte elements the storage does not hold).
    if(ggml_metalium_is_index_leaf_view(op)) {
        return true;
    }
    const bool index_leaf = op->op == GGML_OP_NONE && op->type == GGML_TYPE_I64;
    if(!tensor_supported(op) && !index_leaf && !ggml_metalium_admits_float_weight_leaf(admission, op) &&
       !ggml_metalium_admits_expert_weight_leaf(admission, metalium_mul_mat_id_refusal(admission) == nullptr, op)) {
        return false;
    }
    // The grouped router's group mask (SET_ROWS of the kept groups' rows into a FILL, by shape) is decided alone, like the KV
    // write: admitted here, or refused by its switch or architecture with the reason line. Any other SET_ROWS keeps the path below.
    if(op->op == GGML_OP_SET_ROWS && ggml_metalium_group_mask_shape_refusal(op) == nullptr) {
        const char * refusal = ggml_metalium_group_mask_refusal(metalium_router_policy(*ctx->device), op);
        if(refusal == nullptr) {
            return tensor_supported(src0) && tensor_supported(src1) && tensor_supported(op->src[2]);
        }
        metalium_router_reject(op, refusal);
    }
    // NONE and ARANGE have no src0; ARANGE is admitted on its bounds alone.
    if(op->op == GGML_OP_NONE) {
        return true;
    }
    if(op->op == GGML_OP_ARANGE) {
        return ggml_metalium_arange_bounds_integral(op);
    }
    if(!tensor_supported(src0) &&
       !((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && ggml_metalium_admits_float_weight_leaf(admission, src0)) &&
       !(op->op == GGML_OP_MUL_MAT_ID && ggml_metalium_admits_expert_weight_leaf(admission, metalium_mul_mat_id_refusal(admission) == nullptr, src0))) {
        return op->op == GGML_OP_MUL_MAT_ID && !metalium_is_placement_probe(op)
            ? metalium_mul_mat_id_cpu(op, "its expert weight type has no device storage here") : false;
    }
    // A source view the realizer has no plan for is refused here; realize_ggml_view would abort at execute time. A KV cache
    // view is read through its device plan instead (metalium_realize_kv_view): one with no plan, or a head_dim window (rotated
    // by the in-place K-shift ROPE alone), is refused for every other op. A recurrent store view is planned over its rows
    // unfolded, as plain memory is. A view op (VIEW, RESHAPE, PERMUTE, TRANSPOSE) realizes nothing itself and is not checked:
    // the scheduler aborts on a node whose result is pre-allocated in a device buffer when this backend refuses it, so a view op
    // over a packed view of a device root must stay admitted; its compute consumer is checked below. A copy's destination is
    // written, never realized (ggml_backend_metalium_can_cpy judges it).
    const bool view_op = op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
                         op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE;
    for(int i = 0; !view_op && i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * src = op->src[i];
        if(src == nullptr) {
            continue;
        }
        const ggml_metalium_leaf_form held = metalium_leaf_seen(src, op, device);
        if(held.kind == ggml_metalium_leaf_kind::kv && (op->op != GGML_OP_ROPE || op->view_src == nullptr)) {
            if(const char * refusal = ggml_metalium_kv_reader_refusal(src, held.kv)) {
                return metalium_kv_reject(op, refusal);
            }
        }
        // An adopted KV root is read through its view plan alone. Any other read must be one the realizer takes from plain memory:
        // a store's views are planned over its rows unfolded, and a form no graph has adopted yet is this node's own prediction.
        if(held.kind == ggml_metalium_leaf_kind::kv && metalium_leaf_kind(metalium_persistent_leaf(src)) == ggml_metalium_leaf_kind::kv) {
            continue;
        }
        if((op->op == GGML_OP_CPY && i == 1) || (op->op == GGML_OP_SET_ROWS && i == 0 && metalium_set_rows_window(src).has_value())) {
            continue;
        }
        const MetaliumViewRealization realization = metalium_plan_view_realization(src);
        if(!ggml_metalium_admits_view_realization(realization)) {
            if(g_debug_flags.print_rejected_ops) {
                METALIUM_DIAG("Metalium view: cannot realize %s '%s' from '%s': %s\n",
                        ggml_op_name(op->op), op->name, src->name, metalium_view_realization_name(realization));
            }
            return false;
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ROUND:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_backend_metalium_can_norm(op, admission);
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CLAMP:
        case GGML_OP_ADD1:
        case GGML_OP_SQRT:
        case GGML_OP_SQR:
        case GGML_OP_PERMUTE:
        case GGML_OP_LOG:
        case GGML_OP_VIEW:
            return true;
        case GGML_OP_SUM:
            return metalium_admits(op, ggml_metalium_sum_refusal(op));
        case GGML_OP_SCALE: {
            // A state clear scales rows of a recurrent store in place; an in-place scale of part of any other persistent leaf goes
            // through the row scatter (metalium_view_write_takes).
            const std::optional<bool> store = metalium_rs_store_admission(op, src0, device);
            if(store.has_value() && !*store) {
                return false;
            }
            if(op->view_src != nullptr && metalium_leaf_seen(src0, op, device).kind == ggml_metalium_leaf_kind::kv) {
                return metalium_kv_reject(op, "a KV cache root is written only by its SET_ROWS or the K-shift's in-place RoPE");
            }
            if(!store.has_value() && metalium_persistent_leaf(op) != nullptr && metalium_inplace_view_root(op) == nullptr &&
               !metalium_admits(op, ggml_metalium_view_write_of(op).refusal)) {
                return false;
            }
            return ggml_metalium_admits_scale(op);
        }
        case GGML_OP_GROUP_NORM:
            return false;   // Disabled because the operator seems to be broken
        case GGML_OP_SUM_ROWS:
            return ggml_backend_metalium_can_sum_rows(op);
        case GGML_OP_ARGMAX:
            return ggml_metalium_admits_argmax(src0->type, op->type);
        case GGML_OP_ARGSORT: {
            const char * refusal = ggml_metalium_argsort_refusal(metalium_router_policy(*ctx->device), op);
            return refusal == nullptr || metalium_router_reject(op, refusal);
        }
        case GGML_OP_TOP_K: {
            const char * refusal = ggml_metalium_top_k_refusal(metalium_router_policy(*ctx->device), op);
            return refusal == nullptr || metalium_router_reject(op, refusal);
        }
        case GGML_OP_FILL: {
            if(ggml_metalium_fill_of_fresh_leaf(op)) {
                return metalium_admits(op, ggml_metalium_fresh_fill_refusal(g_sparse_indexer_switch, op));
            }
            const char * refusal = ggml_metalium_fill_refusal(metalium_router_policy(*ctx->device), op);
            return refusal == nullptr || metalium_router_reject(op, refusal);
        }
        case GGML_OP_TOP_K_MASK:
            for(int i = 1; i < 5; ++i) {
                if(op->src[i] != nullptr && !tensor_supported(op->src[i])) {
                    return false;
                }
            }
            return metalium_admits(op, ggml_metalium_top_k_mask_refusal(g_sparse_indexer_switch, op));
        case GGML_OP_LIGHTNING_INDEXER:
            return tensor_supported(src1) && tensor_supported(op->src[2]) && tensor_supported(op->src[3]) &&
                metalium_admits(op, ggml_metalium_lightning_indexer_refusal(g_sparse_indexer_switch, op));
        case GGML_OP_ADD_ID: {
            if(!tensor_supported(src1) || !tensor_supported(op->src[2]) || !ggml_metalium_admits_add_id(op, sizeof(float), UINT64_MAX)) {
                return false;
            }
            // The lowering's tiled working set against its share of one device's DRAM (compute-policy.hpp), the DRAM read from the
            // device; the FLOAT32 element bound covers the operands the F32 contract widens. The add_id path is asked last, so it is
            // marked only for a node that runs.
            const uint64_t dram_bytes = metalium_dram_bytes(*ctx->device);
            const uint64_t budget = (uint64_t) ((double) dram_bytes * g_add_id_max_dram_fraction);
            // over the share, a node whose bias folds into the expert-groups matmul stays (add-id-fold.hpp)
            if(!ggml_metalium_admits_add_id(op, sizeof(float), budget)) {
                const char * fold = ggml_metalium_add_id_fold_refusal(op, sizeof(float), dram_bytes, metalium_add_id_fold_switches(), admission,
                                                                      g_add_id_fold_max_dram_fraction);
                if(g_debug_flags.print_rejected_ops) {
                    if(fold == nullptr) {
                        metalium_log_once(fmt::format("ADD_ID [{}, {}, {}] over its DRAM share stays on the device: its "
                            "bias folds into the expert-groups matmul", op->ne[0], op->ne[1], op->ne[2]));
                    } else {
                        METALIUM_DIAG("Metalium ADD_ID: '%s' stays on the CPU: a %llu B working set at %lld tokens against a budget of "
                                "%llu B (%g of %llu B DRAM); its bias does not fold: %s\n",
                                op->name, (unsigned long long) ggml_metalium_add_id_working_set_bytes(op, sizeof(float)),
                                (long long) op->ne[2], (unsigned long long) budget, g_add_id_max_dram_fraction,
                                (unsigned long long) dram_bytes, fold);
                    }
                }
                if(fold != nullptr) {
                    return false;
                }
            }
            return metalium_admits(op, ggml_metalium_add_id_refusal(g_add_id_switch, admission));
        }
        case GGML_OP_MEAN:
            // ttnn::mean has no integer path; ggml defines MEAN on F32 rows only
            return src0->type == GGML_TYPE_F32;
        case GGML_OP_SSM_CONV: {
            // The chain's switch, then the predicate; the switch's refusal prints under GGML_METALIUM_PRINT_REJECTED_OPS.
            const char * refusal = ggml_metalium_ssm_conv_refusal(g_ssm_conv_switch);
            if(!tensor_supported(src1) || !ggml_metalium_admits_ssm_conv(refusal == nullptr, op)) {
                metalium_admits(op, refusal);
                return false;
            }
            return true;
        }
        case GGML_OP_GATED_DELTA_NET: {
            for(int i = 1; i < 6; i++) {
                if(!tensor_supported(op->src[i])) {
                    return false;
                }
            }
            // A model's state operand is a view of build_rs's gather of the recurrent store's rows; the op tests pass a plain tensor.
            // With the core on, a refusal (past the token bound, over a host-placed store, a multi-token per-key gate over the store)
            // is a placement the user should see once; the switch and the verdict print under GGML_METALIUM_PRINT_REJECTED_OPS.
            const ggml_tensor * gathered = op->src[5];
            while(gathered->view_src != nullptr) {
                gathered = gathered->view_src;
            }
            const bool state_is_store_gather = gathered->op == GGML_OP_GET_ROWS;
            const bool state_on_host_store =
                state_is_store_gather && metalium_rs_store_on_host(gathered->src[0], device);
            const char * reason = nullptr;
            const bool admitted = ggml_metalium_admits_gated_delta_net(g_gdn_switch, state_on_host_store, state_is_store_gather, op,
                                                                       &reason, static_cast<int64_t>(ctx->device->compute_with_storage_grid_size().x) *
                                                                           ctx->device->compute_with_storage_grid_size().y);
            if(!admitted && reason != nullptr && (g_debug_flags.print_rejected_ops || ggml_metalium_gdn_refusal(g_gdn_switch) == nullptr)) {
                metalium_log_once(fmt::format("GATED_DELTA_NET of {} tokens stays on the CPU: {}", op->src[2]->ne[2], reason));
            }
            // A node the fused step does not take keeps the composed one: one line per geometry and reason.
            if(admitted && ggml_metalium_gdn_fused_refusal(g_gdn_fused_switch, g_gdn_switch, admission) == nullptr) {
                const uint64_t l1_budget = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device),
                                                                                 metalium_l1_live_reserve(ctx->device.get()));
                const ggml_metalium_gdn_step_fused_plan plan = ggml_metalium_plan_gdn_step_fused(op, l1_budget, metalium_ssm_scan_fused_cores(*ctx->device), 1,
                    false, ggml_metalium_arch_switch_on(g_gdn_kda_step, ggml_metalium_arch_path::gdn_kda_step, admission));
                if(plan.refusal != nullptr) {
                    metalium_log_once(fmt::format(
                        "GATED_DELTA_NET over {} tokens x {} sequences ({} value heads x {}, {} snapshots) keeps the composed step: {}{}",
                        op->src[2]->ne[2], op->src[2]->ne[3], op->src[2]->ne[1], op->src[2]->ne[0], ggml_get_op_params_i32(op, 0),
                        plan.refusal, plan.l1_bytes > l1_budget ? fmt::format(" ({} B per core, {} B of L1)", plan.l1_bytes, l1_budget) : ""));
                }
            }
            return admitted;
        }
        case GGML_OP_SSM_SCAN: {
            for(int i = 0; i < 7; i++) {
                if(!tensor_supported(op->src[i])) {
                    return false;
                }
            }
            // A model's state operand is build_rs's reshape of the recurrent store: the op runs where the store lives (as its row fold,
            // or plain), never over the scheduler's copy of one in another device's buffer. The op tests pass a plain tensor.
            const bool state_on_host_store = metalium_rs_store_on_host(op->src[0], device);
            // The fused plan first, without marking (the lowering marks the path of the schedule it runs), at the L1 the lowering will
            // see: a node it takes is admitted past the composed lowering's limits (K > 1).
            const uint32_t l1_budget = ggml_metalium_l1_budget_above_tenants(metalium_l1_budget_bytes(*ctx->device),
                                                                             metalium_l1_live_reserve(ctx->device.get()));
            const ggml_metalium_ssm_scan_fused_plan plan = ggml_metalium_ssm_scan_fused_takes(g_ssm_scan_fused_switch,
                g_ssm_scan_fused_loop_switch, g_ssm_scan_switch, admission, op,
                metalium_leaf_seen(op->src[0], op, device).kind == ggml_metalium_leaf_kind::store
                    ? ggml_metalium_ssm_scan_state_form::store : ggml_metalium_ssm_scan_state_form::plain,
                l1_budget, metalium_ssm_scan_fused_cores(*ctx->device));
            const char * reason = nullptr;
            if(ggml_metalium_admits_ssm_scan(g_ssm_scan_switch, state_on_host_store, plan.refusal == nullptr, op, &reason)) {
                // A node the fused program does not take keeps the composed lowering: one line per geometry and reason.
                if(metalium_ssm_scan_fused_refusal(admission) == nullptr && plan.refusal != nullptr) {
                    metalium_log_once(fmt::format(
                        "SSM_SCAN over {} tokens x {} sequences ({} heads x {} x {}, {} snapshots) keeps the composed lowering: {}{}",
                        op->src[1]->ne[2], op->src[1]->ne[3], op->src[1]->ne[1], op->src[1]->ne[0], op->src[0]->ne[0],
                        ggml_get_op_params_i32(op, 0), plan.refusal,
                        plan.l1_bytes > l1_budget ? fmt::format(" ({} B per core, {} B of L1)", plan.l1_bytes, l1_budget) : ""));
                }
                return true;
            }
            // One line per geometry: llama_memory_recurrent and the scheduler ask per layer and per graph.
            if(reason != nullptr) {
                metalium_log_once(fmt::format(
                    "SSM_SCAN over {} tokens x {} sequences ({} heads x {} x {}, {} groups, {} snapshots) is not run on the device: {}",
                    op->src[1]->ne[2], op->src[1]->ne[3], op->src[1]->ne[1], op->src[1]->ne[0], op->src[0]->ne[0],
                    op->src[4]->ne[1], ggml_get_op_params_i32(op, 0), reason));
            }
            return false;
        }

        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP:
            return ggml_backend_metalium_can_cpy(op, device);

        case GGML_OP_SIN:
        case GGML_OP_COS:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return tensor_supported(src1) && numpy_broadcast_rule(src0, src1);

        case GGML_OP_MUL_MAT:
            return tensor_supported(src1) && ggml_backend_metalium_can_mul_mat(op, device, arch, admission);
        case GGML_OP_MUL_MAT_ID: {
            // The switch, the build and the verdict (compute-policy.hpp), then the node's contract and launch fit: any refusal but the
            // switch at 0 prints its reason once a node (metalium_mul_mat_id_cpu).
            const char * refusal = metalium_mul_mat_id_refusal(admission);
            // A probe selecting more experts per token than its src0 holds reads no stack: the loader files a weight of the expert
            // tensor that is not the stack (a per-expert vector [n_expert]) under the stack's op. It is stored where the stacks it
            // scales are, by the stored-type rule.
            if(metalium_is_placement_probe(op) && op->src[2]->ne[0] > src0->ne[2]) {
                return refusal == nullptr && tensor_supported(src0);
            }
            // A one-tile-wide expert folds its K into N (ggml_metalium_sparse_matmul_k_fold) where the mul_mat_id_k_fold verdict
            // admits it, and is held two tiles wide otherwise (ggml_metalium_expert_stack_geometry_for).
            const char * fold_refusal = metalium_mul_mat_id_fold_refusal(admission);
            // The stack's block-float storage runs the dense matmul's accumulation contract, so it takes that contract's admission (the
            // BF16 destination A/B mode refuses BFLOAT8_B weights) and prec values.
            const char * reason = !tensor_supported(src1) ? "b has no device storage"
                : !tensor_supported(op->src[2]) ? "its ids have no device storage"
                : refusal != nullptr ? refusal
                : ggml_metalium_mul_mat_id_shape_refusal(op) != nullptr ? ggml_metalium_mul_mat_id_shape_refusal(op)
                : metalium_mul_mat_id_groups_device_refusal(ctx->device.get(), op) != nullptr
                    ? metalium_mul_mat_id_groups_device_refusal(ctx->device.get(), op)
                : !ggml_metalium_admits_matmul_prec(ggml_metalium_matmul_requested_prec(op))
                    ? "its requested precision is neither the default nor F32"
                : ggml_metalium_matmul_weight_fp32_accumulated(admission,
                      metalium_block_float_dtype(ggml2tt_type(src0->type, arch)), src0) &&
                  !ggml_metalium_admits_bf8_matmul(ggml_metalium_bf8_matmul_accumulation_policy())
                    ? "its block-float stack needs the FP32 accumulation the BF16 destination A/B mode refuses"
                : metalium_mul_mat_id_launch_refusal(ctx, op);
            if(reason != nullptr) {
                return metalium_mul_mat_id_cpu(op, reason);
            }
            return ggml_metalium_admits_mul_mat_id(true, fold_refusal == nullptr, admission, op);
        }
        case GGML_OP_SET: {
            if(!tensor_supported(src1)) {
                return false;
            }
            const uint64_t l1_budget = metalium_l1_budget_bytes(*ctx->device);
            if(ggml_metalium_set_refusal(op, l1_budget, metalium_update_cache_tiles(op, ctx->device->arch())) == nullptr) {
                return true;
            }
            const auto * target = static_cast<const ggml_tensor_extra_metalium *>(src0->extra);
            if(ggml_get_op_params_i32(op, 4) != 0 && target != nullptr && (metalium_kv_state(src0) != nullptr || target->is_row_folded())) {
                return metalium_admits(op, "the in-place box write copies into the destination's device tensor, which a "
                                           "KV cache or a row-folded store does not hold");
            }
            // a float pair moves at BFLOAT16, or at FLOAT32 where a producer leaves one and the lowering widens the pair
            for(uint32_t element_bytes : {2u, 4u}) {
                const char * refusal = ggml_metalium_set_box_refusal(op, l1_budget, tt::tt_metal::hal::get_dram_alignment(),
                                                                     element_bytes, nullptr);
                if(refusal != nullptr) {
                    return metalium_admits(op, refusal);
                }
            }
            return true;
        }
        case GGML_OP_SOFT_MAX:
            return (src1 == nullptr || tensor_supported(src1)) && (op->src[2] == nullptr || tensor_supported(op->src[2])) &&
                ggml_metalium_admits_soft_max(op);
        case GGML_OP_GET_ROWS:
            return tensor_supported(src1) && ggml_backend_metalium_can_get_rows(op, device, arch, admission);
        case GGML_OP_CONCAT:
            return tensor_supported(src1) && ggml_backend_metalium_can_concat(op, admission);
        case GGML_OP_PAD:
            return ggml_metalium_admits_pad(op);
        case GGML_OP_REPEAT:
            return ggml_backend_metalium_can_repeat(op);
        case GGML_OP_OUT_PROD:
            return tensor_supported(src1) && ggml_backend_metalium_can_outer_product(op, arch, admission);
        case GGML_OP_DSV4_HC_PRE:
            return tensor_supported(src1) && ggml_metalium_admits_dsv4_hc(op);
        case GGML_OP_DSV4_HC_POST:
            return tensor_supported(src1) && tensor_supported(op->src[2]) && ggml_metalium_admits_dsv4_hc(op);
        case GGML_OP_GLU:
            return ((src1 && tensor_supported(src1)) || !src1) && ggml_backend_metalium_can_glu(op, admission);
        case GGML_OP_ROPE:
            return tensor_supported(src1) && ggml_backend_metalium_can_rope(op, device);
        case GGML_OP_FLASH_ATTN_EXT:
            return tensor_supported(src1) && tensor_supported(op->src[2]) && ggml_backend_metalium_can_flash_attn(op, device);
        case GGML_OP_SET_ROWS: {
            // I64 ids are held narrowed to the I32 index form (set_tensor); no other I64 tensor is stored.
            if(src1->type != GGML_TYPE_I64 && !tensor_supported(src1)) {
                return false;
            }
            if(!metalium_admits(op, ggml_metalium_set_rows_table_refusal(metalium_router_policy(*ctx->device), op))) {
                return false;
            }
            return metalium_admits(op, ggml_metalium_row_scatter_refusal(op));
        }
        case GGML_OP_RWKV_WKV7:
            if(ggml_metalium_precise_mode()) {
                return metalium_admits(op, "the precise mode keeps RWKV_WKV7 on the CPU (FLOAT32 operands overflow the decay)");
            }
            for(int i = 1; i < 7; i++) {
                if(!tensor_supported(op->src[i])) {
                    return false;
                }
            }
            {
                // The switch, then the kernels' shape rules and the store. A model's state operand is build_rs's gather of the recurrent
                // store's rows, the op tests pass a plain tensor. A shape or store refusal is logged once per geometry.
                if(!ggml_metalium_capability_on(g_wkv7_switch)) {
                    return metalium_admits(op, "the WKV7 recurrence is switched off (GGML_METALIUM_WKV7=0)");
                }
                const ggml_tensor * gathered = op->src[6];
                while(gathered->view_src != nullptr) {
                    gathered = gathered->view_src;
                }
                const bool state_on_host_store =
                    gathered->op == GGML_OP_GET_ROWS && metalium_rs_store_on_host(gathered->src[0], device);
                if(const char * refusal = ggml_metalium_wkv7_refusal(op, state_on_host_store)) {
                    metalium_log_once(fmt::format("RWKV_WKV7 of {} tokens x {} sequences stays on the CPU: {}",
                        op->src[2]->ne[2], op->src[6]->ne[1], refusal));
                    return false;
                }
                return true;
            }
        default:
            return false;
    }
}

bool ggml_backend_metalium_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name != ggml_backend_metalium_buffer_type_name) {
        return false;
    }
    ggml_backend_metalium_buffer_type_context * buft_ctx = (ggml_backend_metalium_buffer_type_context *)buft->context;
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    return buft_ctx->device == ctx->device;
}

// GGML_METALIUM_SYNC_SPIN: how a synchronize waits. -1 (the default on one host) busy-waits on an event recorded to
// the host (EventSynchronize, which rethrows a reader failure); N > 0 polls it up to N µs, then Finish; 0 (the default
// with more than one host or rank) parks in Finish. The reader thread lands earlier reads before it advances the event
// counter, so a completed event covers what Finish waits for; Finish's other work is inter-queue ownership (one queue
// here), the realtime profiler (Finish while it runs) and the multi-host barrier.
// GGML_METALIUM_SYNC_SPIN_VERIFY=1 Finishes after the event, reports one over 60 µs with its callers and the event
// waits' spread.
static void ggml_backend_metalium_synchronize(ggml_backend_t backend)
{
    // the default busy-wait only where Finish's multi-host barrier has nothing to do: one host, one rank
    static const int64_t spin_us = [] {
        namespace mh = tt::tt_metal::distributed::multihost;
        const bool one_host =
            !mh::DistributedContext::is_initialized() || *mh::DistributedContext::get_world_context()->size() <= 1;
        const int64_t us = ggml_metalium_env_int("GGML_METALIUM_SYNC_SPIN", one_host ? -1 : 0, -1, 1000000);
        metalium_log(GGML_LOG_LEVEL_INFO, "Metalium: synchronize waits by {}{}", us < 0 ? "busy-waiting on an event" :
                     us == 0 ? "Finish" : fmt::format("polling an event for up to {} µs, then Finish", us),
                     one_host ? "" : " (more than one host or rank)");
        return us;
    }();
    static const bool verify = ggml_metalium_env_flag("GGML_METALIUM_SYNC_SPIN_VERIFY");
    static const bool skip_idle = ggml_metalium_env_flag("GGML_METALIUM_SYNC_SKIP_IDLE", true);
    const metalium_host_span span(&metalium_host_ledger::sync);
    struct sync_entry {
        const metalium_host_ledger::clock::time_point start = metalium_host_ledger::clock::now();
        ~sync_entry() {
            if(!g_debug_flags.print_trace_stats) return;
            const auto now = metalium_host_ledger::clock::now();
            std::lock_guard<std::mutex> lock(g_metalium_host_ledger.mutex);
            if(g_metalium_host_ledger.syncs.size() < 64) {
                g_metalium_host_ledger.syncs.emplace_back(start - g_metalium_host_ledger.period_start, now - start);
            }
        }
    } sync_entry;
    const metalium_host_call_timer timed(metalium_host_times::sync);
    ggml_backend_metalium_context * ctx = (ggml_backend_metalium_context *)backend->context;
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    if(metalium_device_closed_locked("synchronize")) return;
    const uint64_t serial = g_metalium_queue_serial.load(std::memory_order_acquire);
    if(skip_idle && !verify && g_metalium_queue_drained.load(std::memory_order_acquire) == serial) {
        return;
    }
    // what this wait covers, recorded once it completed (not when it throws)
    struct drained_on_return {
        uint64_t serial;
        int exceptions = std::uncaught_exceptions();
        ~drained_on_return() {
            if(std::uncaught_exceptions() != exceptions) return;
            uint64_t before = g_metalium_queue_drained.load(std::memory_order_acquire);
            while(before < serial && !g_metalium_queue_drained.compare_exchange_weak(before, serial, std::memory_order_acq_rel)) {}
        }
    } drained{serial};
    auto & queue = ctx->device->get_mesh_device()->mesh_command_queue();
    if(spin_us == 0 || tt::tt_metal::experimental::IsProgramRealtimeProfilerActive()) {
        tt::tt_metal::distributed::Finish(queue);
        return;
    }
    const auto recorded = std::chrono::steady_clock::now();
    const tt::tt_metal::distributed::MeshEvent event = queue.enqueue_record_event_to_host();
    bool done = false;
    if(spin_us < 0) {
        tt::tt_metal::distributed::EventSynchronize(event);
        done = true;
    } else {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        while(!(done = tt::tt_metal::distributed::EventQuery(event)) && std::chrono::steady_clock::now() < until) {
            _mm_pause();
        }
    }
    if(!done) {
        tt::tt_metal::distributed::Finish(queue);
    } else if(verify) {
        const auto t0 = std::chrono::steady_clock::now();
        // record-to-completion times and Finishes over 60 µs (3x the idle p90) per 1000 calls; a slow Finish's callers
        static std::vector<int64_t> waits;
        static int slow = 0;
        waits.push_back(std::chrono::duration_cast<std::chrono::microseconds>(t0 - recorded).count());
        tt::tt_metal::distributed::Finish(queue);
        const auto waited = std::chrono::steady_clock::now() - t0;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(waited).count();
        if(us > 60) {
            ++slow;
            void * frames[8];
            const int n = backtrace(frames, 8);
            char ** names = backtrace_symbols(frames, n);
            std::string callers;
            for(int i = 1; i < n && names != nullptr; ++i) callers += std::string(i > 1 ? " < " : "") + names[i];
            free(names);
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium: synchronize after its event: Finish took {} µs: {}", us,
                         callers);
        }
        if(waits.size() == 1000) {
            std::sort(waits.begin(), waits.end());
            metalium_log(GGML_LOG_LEVEL_WARN,
                         "Metalium: synchronize event waits over 1000 calls: median {} µs, p90 {} µs, max {} µs; "
                         "{} Finish > 60 µs", waits[500], waits[900], waits.back(), slow);
            waits.clear();
            slow = 0;
        }
    }
}

static struct ggml_backend_i metalium_backend_i = {
    /* .get_name                = */ ggml_backend_metalium_name,
    /* .free                    = */ ggml_backend_metalium_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_metalium_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_metalium_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_metalium_graph_optimize,
};

static ggml_guid_t ggml_backend_metalium_guid(void) {
    static ggml_guid guid = { 0x91, 0x69, 0xd5, 0x5f, 0x24, 0xe7, 0x44, 0x00, 0xb4, 0x2a, 0x73, 0x23, 0x48, 0xb0, 0x4e, 0xe7 };
    return &guid;
}

static ggml_backend_t ggml_backend_metalium_init(ggml_backend_dev_t dev) {
    ggml_backend_metalium_device_context * dev_ctx = (ggml_backend_metalium_device_context *)dev->context;
    int device_id = dev_ctx->device_id;
    ttnn::IDevice* device = dev_ctx->device.get();
    GGML_ASSERT(device_id >= 0 && (size_t)device_id < tt::tt_metal::GetNumAvailableDevices());
    GGML_ASSERT(device != nullptr);

    ggml_backend_metalium_context * ctx = new ggml_backend_metalium_context;
    ctx->device = device;
    ctx->dev = dev;
    ctx->dev_ctx = dev_ctx;
    ctx->device_id = device_id;
    ctx->name = dev_ctx->name;
    if(dev_ctx->lowerings) {
        ctx->compiler = std::make_unique<MetaliumGraphCompiler>(*dev_ctx->lowerings);
    }
    ctx->runtime = new MetaliumBackendRuntime();
    ctx->runtime->mesh = device->get_mesh_device().get();
    ctx->runtime->anchor_serial = ggml_metalium_anchor_runtime_open();
    {
        std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
        g_metalium_runtimes.insert(ctx->runtime);
    }

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_metalium_guid(),
        /* .interface = */ metalium_backend_i,
        /* .device    = */ ctx->dev,
        /* .context   = */ ctx
    };
    return backend;
}

bool ggml_backend_is_metalium(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_metalium_guid());
}

static const char * ggml_backend_metaliium_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "Metalium";
}

static size_t ggml_backend_metalium_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_metalium_reg_context * ctx = (ggml_backend_metalium_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_metalium_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_metalium_reg_context * ctx = (ggml_backend_metalium_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// The extent one chip holds along the split axis of a weight named `name` of `ne` on `backend`'s mesh under GGML_METALIUM_TP,
// as its upload places it (a padded split's share, the bank padding), with no layer heads; -1 when it stays whole. The device
// tests read it (get_proc_address "ggml_backend_metalium_tp_chip_extent").
static int64_t ggml_backend_metalium_tp_chip_extent(ggml_backend_t backend, const char * name, const int64_t * ne)
{
    auto * ctx = static_cast<ggml_backend_metalium_context *>(backend->context);
    if(!g_tp_switch || ctx == nullptr || ctx->device == nullptr) {
        return -1;
    }
    const auto * mesh = dynamic_cast<const ttnn::MeshDevice *>(ctx->device);
    if(mesh == nullptr) {
        return -1;
    }
    const ggml_metalium_tp_upload upload = ggml_metalium_tp_upload_placement(name, ne, {mesh->shape()[0], mesh->shape()[1]},
                                                                            metalium_tp_policy(ctx->device));
    for(const ggml_metalium_axis_split & s : upload.state) {
        if(s.kind == ggml_metalium_axis_split_kind::split) {
            const int dim = 3 - s.dim;
            const int64_t chips = std::max(mesh->shape()[0], mesh->shape()[1]);
            return s.share > 0 ? s.share : ne[dim] / (chips / static_cast<int64_t>(s.replicas));
        }
    }
    return -1;
}

// Entry points by name (ggml_backend_reg_get_proc_address), for the device tests and sweeps: "ggml_backend_metalium_dram_sharded_counts"
// (void (*)(size_t[4])), "ggml_backend_metalium_l1_handoff_counts" (void (*)(size_t[4])), "ggml_backend_metalium_prefill_sdpa_counts"
// (void (*)(size_t[5])), "ggml_backend_metalium_matmul_plan_force" (void (*)(int family, int rank)) and
// "ggml_backend_metalium_matmul_plan_last" (size_t (*)(char *, size_t)); for the KV cache placement,
// "ggml_backend_dev_supports_kv_type" (bool (*)(ggml_backend_dev_t, ggml_type)): whether a KV cache of the type can live in
// the device's buffer.
static bool ggml_backend_metalium_dev_supports_kv_type(ggml_backend_dev_t dev, ggml_type type) {
    GGML_UNUSED(dev);
    return ggml_metalium_kv_type_admitted(type, /*device_resident=*/ true) || ttggml::kv_quant_type(type);
}

static void * ggml_backend_metalium_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (std::strcmp(name, "ggml_backend_dev_supports_kv_type") == 0) {
        return (void *) ggml_backend_metalium_dev_supports_kv_type;
    }
    if (std::strcmp(name, "ggml_backend_metalium_dram_sharded_counts") == 0) {
        return (void *) ggml_backend_metalium_dram_sharded_counts;
    }
    if (std::strcmp(name, "ggml_backend_metalium_tp_chip_extent") == 0) {
        return (void *) ggml_backend_metalium_tp_chip_extent;
    }
    if (std::strcmp(name, "ggml_backend_metalium_l1_handoff_counts") == 0) {
        return (void *) ggml_backend_metalium_l1_handoff_counts;
    }
    if (std::strcmp(name, "ggml_backend_metalium_prefill_sdpa_counts") == 0) {
        return (void *) ggml_backend_metalium_prefill_sdpa_counts;
    }
    if (std::strcmp(name, "ggml_backend_metalium_matmul_plan_force") == 0) {
        return (void *) ggml_backend_metalium_matmul_plan_force;
    }
    if (std::strcmp(name, "ggml_backend_metalium_matmul_plan_last") == 0) {
        return (void *) ggml_backend_metalium_matmul_plan_last;
    }
    return NULL;
}

static const ggml_backend_reg_i ggml_backend_metalium_reg_interface = {
    /* .get_name          = */ ggml_backend_metaliium_reg_get_name,
    /* .get_device_count  = */ ggml_backend_metalium_reg_get_device_count,
    /* .get_device        = */ ggml_backend_metalium_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_metalium_reg_get_proc_address,
};

static const char* ggml_backend_metalium_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_metalium_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    return ctx->description.c_str();
}

extern "C" bool ggml_backend_metalium_device_arch(ggml_backend_dev_t dev, enum ggml_backend_metalium_arch * arch) {
    if(dev == nullptr || arch == nullptr || ggml_backend_dev_backend_reg(dev) != ggml_backend_metalium_reg()) {
        return false;
    }
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    return ctx != nullptr && ctx->device != nullptr && public_metalium_arch(ctx->device->arch(), arch);
}

const ggml_metalium_admission & ggml_backend_metalium_device_admission(ggml_backend_device * dev) {
    GGML_ASSERT(dev != nullptr && ggml_backend_dev_backend_reg(dev) == ggml_backend_metalium_reg());
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    GGML_ASSERT(ctx != nullptr);
    return ctx->admission;
}

// One device's DRAM (every weight is uploaded whole to each device of a mesh). Free is the smaller of the DRAM the live buffers
// leave, which counts a buffer before its tensors upload, and the allocator's free bytes, less the runtime reserve: what
// alloc_buffer still grants.
static void ggml_backend_metalium_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    const tt::tt_metal::Statistics stats = ctx->device->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    const size_t dram = metalium_dram_bytes(*ctx->device);
    const size_t reserve = metalium_trace_bytes_bound(*ctx->device);
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    const size_t held = metalium_buffer_bytes_held_locked(ctx->device.get());
    const size_t left = std::min(dram > held ? dram - held : 0, (size_t) stats.total_free_bytes * ctx->device->num_dram_channels());
    *total = dram;
    *free = left > reserve ? left - reserve : 0;
}

static enum ggml_backend_dev_type ggml_backend_metalium_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static ggml_backend_t ggml_backend_metalium_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_t backend = ggml_backend_metalium_init(dev);
    GGML_ASSERT(backend != NULL);
    return backend;
}

static void ggml_backend_metalium_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_metalium_device_context * ctx = (ggml_backend_metalium_device_context *)dev->context;
    size_t free = 0;
    size_t total = 0;
    ggml_backend_metalium_get_memory(dev, &free, &total);
    *props = ggml_backend_dev_props {
        .name = ctx->name.c_str(),
        .description = ctx->description.c_str(),
        .memory_free = free,
        .memory_total = total,
        .type = ggml_backend_metalium_get_type(dev),
        .device_id = NULL, // TODO: Set this to a proper ID
        .caps = ggml_backend_dev_caps {
            .async = true,
            .host_buffer = false,
            .buffer_from_host_ptr = false,
            .events = false,
            // the loader only reads the mapping and set_tensor copies it into device memory (buffer_from_host_ptr is false, no host
            // pointer is aliased); true like the discrete cuda, vulkan and metal devices
            .mmap_support = true,
            .ordered_writes = ctx->ordered_writes,
        },
    };
}

static ggml_backend_buffer_type_t ggml_backend_metalium_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_metalium_buffer_type(dev);
}

static const ggml_backend_device_i ggml_backend_metalium_device_interface = {
    /* .get_name                = */ ggml_backend_metalium_device_get_name,
    /* .get_description         = */ ggml_backend_metalium_device_get_description,
    /* .get_memory              = */ ggml_backend_metalium_get_memory,
    /* .get_type                = */ ggml_backend_metalium_get_type,
    /* .get_props               = */ ggml_backend_metalium_device_get_props,
    /* .init_backend            = */ ggml_backend_metalium_device_init,
    /* .get_buffer_type         = */ ggml_backend_metalium_get_buffer_type,
    /* .get_host_buffer_type    = */ NULL,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_metalium_device_supports_op,
    /* .supports_buft           = */ ggml_backend_metalium_device_supports_buft,
    /* .offload_op              = */ NULL,
    /* .event_new               = */ NULL,
    /* .event_free              = */ NULL,
    /* .event_synchronize       = */ NULL,
};

static std::vector<std::unique_ptr<ggml_backend_device>> g_backend_device_holder;
static std::vector<std::unique_ptr<ggml_backend_metalium_device_context>> g_backend_device_context_holder;

// Never destroyed: a mesh device the exit handler could not close (the skipped close below) would otherwise be destroyed by
// the static teardown after tt-metal's exit handler tore the cluster down. A closed one leaves this vector at the close.
static std::vector<std::shared_ptr<ttnn::MeshDevice>> & g_metalium_open_devices = *new std::vector<std::shared_ptr<ttnn::MeshDevice>>;
// Set when the thread_local state of a thread that opened a device is destroyed: at that thread's exit, or in exit() before
// the atexit handlers (exit-close.hpp).
static std::atomic<bool> g_metalium_opening_thread_state_gone{false};
struct metalium_opening_thread_marker {
    void touch() {}
    ~metalium_opening_thread_marker() { g_metalium_opening_thread_state_gone = true; }
};
static thread_local metalium_opening_thread_marker metalium_opening_thread_state;
// The close, under the lifetime lock: every live runtime's traces and anchors go back while the device is open, then the
// device closes, then every teardown call skips it (g_metalium_devices_closed). Keyed on the open devices, not on the flag:
// a skipped exit sets the flag with the device open, and the test's close after it must still give the traces back. No
// GGML_METALIUM_DUMP_NODES (comma-separated node names) with GGML_METALIUM_DUMP_DIR: after each eager computation of such
// a node its values (logical order, as FLOAT32) go to <dir>/<name>.<n>.f32, n counting that name's computations.
void metalium_dump_node(const ggml_tensor * node)
{
    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        const char * v = getenv("GGML_METALIUM_DUMP_NODES");
        std::string list = v != nullptr ? v : "";
        for(size_t start = 0; start < list.size();) {
            const size_t comma = list.find(',', start);
            out.push_back(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            start = comma == std::string::npos ? list.size() : comma + 1;
        }
        return out;
    }();
    static std::map<std::string, int> counts;
    if(names.empty() || std::find(names.begin(), names.end(), std::string(node->name)) == names.end()) {
        return;
    }
    const auto * meta = static_cast<const ggml_tensor_extra_metalium *>(node->extra);
    if(meta == nullptr || (meta->tensor == nullptr && meta->l1_handoff == nullptr)) {
        return;
    }
    const ttnn::Tensor t = metalium_device_shard(*(meta->tensor != nullptr ? meta->tensor : meta->l1_handoff), {0, 0});
    std::vector<float> values;
    if(t.dtype() == tt::tt_metal::DataType::FLOAT32) {
        values = t.to_vector<float>();
    } else {
        const ttnn::Tensor wide = t.dtype() == tt::tt_metal::DataType::BFLOAT16 ? t : ttnn::typecast(t, tt::tt_metal::DataType::BFLOAT16);
        for(const bfloat16 & value : wide.to_vector<bfloat16>()) {
            values.push_back(static_cast<float>(value));
        }
    }
    const char * dir = getenv("GGML_METALIUM_DUMP_DIR");
    const std::string path = fmt::format("{}/{}.{}.f32", dir != nullptr ? dir : ".", node->name, counts[node->name]++);
    if(FILE * f = fopen(path.c_str(), "wb")) {
        fwrite(values.data(), sizeof(float), values.size(), f);
        fclose(f);
    }
}

// Finish first: an exit on a hung device must still exit.
static void metalium_close_devices_locked() {
    if (g_metalium_open_devices.empty()) return;
    // under GGML_METALIUM_PRINT_REJECTED_OPS: the paths each device marked only outside a node's dispatch, once
    for (const ggml_backend_metalium_device_context * ctx : g_metalium_device_contexts) {
        // always: an admitted path this build could not run, with its node-dispatch count (a pin change shows in gates)
        const std::string refused = ctx->admission.build_refused_report();
        if (!refused.empty()) {
            fprintf(stderr, "Metalium: census: paths refused by the build at node dispatch (%s): %s\n", ctx->admission.die_class.c_str(),
                    refused.c_str());
        }
        if (ctx->admission.print_taken) {
            const std::string names = ctx->admission.dropped_only();
            if (!names.empty()) {
                fprintf(stderr, "Metalium: warning: paths marked only outside a node's dispatch (census cannot see them): %s\n",
                        names.c_str());
            }
        }
    }
    for (MetaliumBackendRuntime * runtime : g_metalium_runtimes) {
        metalium_trace_release_all_locked(runtime->mesh, runtime);
        runtime->tp_select.clear();
        runtime->moe_zero_rows.clear();
        runtime->fill_constants.clear();
        runtime->norm_wide_pending.clear();
    }
    for (auto& dev : g_metalium_open_devices) {
        if (dev) {
            try {
                ttnn::close_device(*dev);
            }
            catch (...) {
                // We are at process teardown; nothing useful to do with an exception here.
            }
        }
    }
    g_metalium_open_devices.clear();
    g_metalium_devices_closed = true;
    ggml_metalium_process_exit_guard().disarm();
}

// The exit guard's bound on the whole close, and the part of it spent waiting for other threads to leave the device.
static constexpr int metalium_exit_guard_bound_ms = 30000;
static constexpr int metalium_exit_guard_wait_s = 10;

// The exit guard's close (process-exit-guard.hpp), on its closer thread. Waits a bounded time for the lifetime lock and for
// device calls on other threads to end, then closes either way: the process is exiting, and a mesh left open keeps its
// fabric routers running.
static void metalium_exit_guard_close(const ggml_metalium_exit_request & request) {
    static const char said[] = "Metalium: closing the mesh at the process exit, before the backend's teardown\n";
    const ssize_t written = write(STDERR_FILENO, said, sizeof(said) - 1);
    (void) written;
    g_metalium_process_exiting = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(metalium_exit_guard_wait_s);
    std::unique_lock<std::mutex> lifetime(g_metalium_device_lifetime_mutex, std::defer_lock);
    if (!request.lifetime_lock_held) {
        while (!lifetime.try_lock() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    while (g_metalium_device_calls.load() > request.own_device_calls && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    metalium_close_devices_locked();
}

// The test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): the close, with no teardown under way.
extern "C" void ggml_backend_metalium_close_devices(void);
extern "C" void ggml_backend_metalium_close_devices(void) {
    std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
    metalium_close_devices_locked();
}

// The process exit (std::atexit, registered at the open). It runs before tt-metal's own exit handler (handlers run last
// registered first): the traces go back and the mesh closes on an open cluster, then tt-metal tears the cluster down. A lock
// held by a teardown under way on another thread is not waited for: the close is skipped and said with write, the flag is
// set so the holder's next teardown calls skip the device, and the open mesh device is never destroyed
// (g_metalium_open_devices). A try_lock by the thread that owns the lock is undefined behaviour for std::mutex (POSIX
// returns EBUSY, which is the skip). A device call under way outside the lock (metalium_device_call) is a skip as well;
// a call that begins after the exit mark does nothing.
static void ggml_metalium_process_exit(int status) {
    g_metalium_process_exiting = true;
    std::unique_lock<std::mutex> lifetime(g_metalium_device_lifetime_mutex, std::try_to_lock);
    const bool lock_taken = lifetime.owns_lock();
    const int handler_signal = ggml_metalium_termination_signal_in_handler();
    const ggml_metalium_exit_close decision = ggml_metalium_exit_close_decision(lock_taken, g_metalium_device_calls.load() != 0,
        g_metalium_opening_thread_state_gone.load(), lock_taken && !g_metalium_runtimes.empty(), handler_signal != 0);
    if (decision != ggml_metalium_exit_close::close &&
        ggml_metalium_process_exit_guard().current() == ggml_metalium_exit_guard::state::armed) {
        ggml_metalium_exit_request request;
        request.status = decision == ggml_metalium_exit_close::end_now ? 128 + handler_signal : status;
        request.own_device_calls = t_metalium_device_calls;
        request.lifetime_lock_held = lock_taken;
        ggml_metalium_process_exit_guard().run(request);
        if (decision == ggml_metalium_exit_close::end_now) {
            _exit(request.status);
        }
        g_metalium_devices_closed = true;
        return;
    }
    const char * said = nullptr;
    switch (decision) {
        case ggml_metalium_exit_close::close:
            metalium_close_devices_locked();
            return;
        case ggml_metalium_exit_close::skip_teardown_holds:
            said = "Metalium: process exit while a teardown holds the device on another thread: the close is skipped, the device is left to tt-metal's exit\n";
            break;
        case ggml_metalium_exit_close::skip_device_call:
            said = "Metalium: process exit while a device call is under way: the close is skipped, the device is left to tt-metal's exit\n";
            break;
        case ggml_metalium_exit_close::skip_thread_state:
            said = "Metalium: process exit before the backend's teardown, after the opening thread's tt-metal state went: the close is skipped, the device is left to tt-metal's exit\n";
            break;
        case ggml_metalium_exit_close::end_now: {
            static const char ends[] = "Metalium: process exit from an interrupt handler before the backend's teardown: the process ends now, the idle device is not closed\n";
            const ssize_t written = write(STDERR_FILENO, ends, sizeof(ends) - 1);
            (void) written;
            _exit(128 + handler_signal);
        }
    }
    g_metalium_devices_closed = true;
    const ssize_t written = write(STDERR_FILENO, said, strlen(said));
    (void) written;
}

// The test hook (declared by tests/metalium/cpp/test-metalium-kv-cache.cpp): the exit handler run while a helper thread holds the
// lifetime lock, as a teardown under way would, or (device_call) is inside a device call: the close is skipped and said,
// the flag is set, the device stays open. Returns the flag. The exit mark is taken back so the process can go on (a test).
extern "C" bool ggml_backend_metalium_test_process_exit_held(bool device_call);
extern "C" bool ggml_backend_metalium_test_process_exit_held(bool device_call) {
    std::mutex gate;
    std::condition_variable turn;
    bool held = false, done = false;
    std::thread holder([&] {
        std::optional<std::lock_guard<std::mutex>> lifetime;
        std::optional<metalium_device_call> call;
        if (device_call) {
            call.emplace();
        } else {
            lifetime.emplace(g_metalium_device_lifetime_mutex);
        }
        { std::lock_guard<std::mutex> g(gate); held = true; }
        turn.notify_all();
        std::unique_lock<std::mutex> g(gate);
        turn.wait(g, [&] { return done; });
    });
    { std::unique_lock<std::mutex> g(gate); turn.wait(g, [&] { return held; }); }
    ggml_metalium_process_exit(0);
    g_metalium_process_exiting = false;
    { std::lock_guard<std::mutex> g(gate); done = true; }
    turn.notify_all();
    holder.join();
    return g_metalium_devices_closed;
}

// GGML_METALIUM_NO_DEVICE=1: register no device and touch nothing (the no-device tests).
static bool metalium_no_device_requested() {
    static const bool no_device = ggml_metalium_env_flag("GGML_METALIUM_NO_DEVICE");
    return no_device;
}

// Why this process cannot run the backend (runtime-probe.hpp), or null. Decided once, before tt-metal is touched, and said
// once. tt-metal itself reads only TT_METAL_RUNTIME_ROOT, so a root that the search found is given to it here.
static const char * metalium_runtime_refusal() {
    static std::string refusal;
    static std::once_flag once;
    std::call_once(once, [] {
        const char * env_root = ggml_metalium_env_string("TT_METAL_RUNTIME_ROOT");
        Dl_info library {};
        const bool located = dladdr(reinterpret_cast<void *>(&metalium_runtime_refusal), &library) != 0 &&
            library.dli_fname != nullptr;
        const ggml_metalium_runtime_root root = ggml_metalium_probe_runtime_root(env_root,
            located ? library.dli_fname : "", GGML_METALIUM_TT_METAL_INSTALL_RUNTIME_ROOT);
        // tt-metal's simulator and mock cluster need no device
        const bool silicon = ggml_metalium_env_string("TT_METAL_SIMULATOR") == nullptr &&
            ggml_metalium_env_string("TT_METAL_MOCK_CLUSTER_DESC_PATH") == nullptr;
        refusal = !root.refusal.empty() ? root.refusal : !silicon ? ""
            : ggml_metalium_probe_devices("/dev/tenstorrent", "/sys/class/tenstorrent", ggml_metalium_env_string("TT_VISIBLE_DEVICES"));
        if (!refusal.empty()) {
            metalium_log(GGML_LOG_LEVEL_WARN, "Metalium: backend not available: {}", refusal);
            return;
        }
        if (env_root == nullptr) {
            tt::tt_metal::SetRootDir(root.path);
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: TT_METAL_RUNTIME_ROOT is unset; tt-metal runtime root {} ({})", root.path, root.source);
        }
    });
    return refusal.empty() ? nullptr : refusal.c_str();
}

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metalium_reg()
{
    static ggml_backend_reg reg;
    static std::unique_ptr<ggml_backend_metalium_reg_context> ctx =
        std::make_unique<ggml_backend_metalium_reg_context>();
    static std::once_flag once;
    std::call_once(once, [&]() {
        if (metalium_no_device_requested() || metalium_runtime_refusal() != nullptr) {
            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .interface   = */ ggml_backend_metalium_reg_interface,
                /* .context     = */ ctx.get()
            };
            return;
        }
        // TTNN's tilize/untilize ops read the (trivial) tile spec out of ROW_MAJOR input tensors, which logs a deprecation warning
        // on every tensor upload. It is harmless, so quiet the LogMetal channel down to errors only.
        tt::LoggerRegistry::instance().get(tt::LogMetal)->set_level(spdlog::level::err);
#ifdef GGML_METALIUM_EMBED_KERNELS
        metalium_register_all_kernel();
#endif
        // Honor the debug flag by clearing the in-memory kernel cache so kernels are recompiled instead.
        if(g_debug_flags.disable_program_cache) {
            GGML_LOG_INFO("Disabling persistent kernel cache. Things will be slower\n");
            tt::tt_metal::experimental::ClearKernelCache();
        }
        // GGML_METALIUM_DEVICE_ID selects one device; GGML_METALIUM_MESH_SHAPE opens a mesh of devices.
        const size_t num_devices = 1;
        int device_id = 0;

        const int64_t device_id_setting = ggml_metalium_env_int("GGML_METALIUM_DEVICE_ID", -1, 0, INT32_MAX);
        const std::optional<ggml_metalium_mesh_shape> & mesh_request = metalium_mesh_shape_request();
        if(device_id_setting >= 0 && mesh_request) {
            GGML_ABORT("Both GGML_METALIUM_DEVICE_ID and GGML_METALIUM_MESH_SHAPE are set. Only one can be used at the same time");
        }
        if(device_id_setting >= 0) {
            device_id = static_cast<int>(device_id_setting);
        }

        ctx->devices.reserve(num_devices);
        ggml_backend_metalium_device_context * dev_ctx = new ggml_backend_metalium_device_context;
        std::shared_ptr<ttnn::MeshDevice> device;
        // Trace region size. 0 = tt-metal's dynamic mode: a capture's command buffer is a top-down DRAM buffer placed by
        // end_trace_capture and checked against the DRAM high water marks of its window and of every live trace, and the backend's
        // command buffer slot keeps it above them (metalium_trace_dispatch::seat_slot). A nonzero value carves a fixed region at
        // open, which would have to hold every retained trace's command buffer, a working set that differs by model. So when tracing
        // is on, use 0; else keep tt-metal's default. Read the runtime flag (a test may have flipped it on before open).
        const size_t trace_region_size = g_metalium_trace_enabled ? 0 : DEFAULT_TRACE_REGION_SIZE;
        // The kernel config ring (policy-recurrent.hpp): verdicts are per architecture, so the switch resolves before the open.
        const bool blackhole = tt::tt_metal::hal::get_arch() == tt::ARCH::BLACKHOLE;
        const size_t worker_l1_size = metalium_open_worker_l1_size(blackhole);
        if(!mesh_request) {
            device = ttnn::open_mesh_device(device_id, DEFAULT_L1_SMALL_SIZE, trace_region_size, 1, std::nullopt, worker_l1_size);
        }
        else {
            const ggml_metalium_mesh_shape & request = *mesh_request;
            const ttnn::MeshShape system_shape = ttnn::SystemMesh::instance().shape();   // a copy: SetFabricConfig rebuilds the system mesh
            if(system_shape.dims() != 2) {
                GGML_ABORT("GGML_METALIUM_MESH_SHAPE=%ux%u: the system mesh has %zu dims; only a 2D system mesh is supported", request.rows, request.cols, system_shape.dims());
            }
            const ggml_metalium_mesh_shape system_mesh = {system_shape[0], system_shape[1]};
            if(const char * refusal = ggml_metalium_mesh_shape_refusal(request, system_mesh)) {
                // a shape that fits only rotated has exactly one fix: the transposed request
                const bool rotated = ggml_metalium_mesh_shape_refusal({request.cols, request.rows}, system_mesh) == nullptr;
                const std::string hint = rotated ? fmt::format("use {}x{}", request.cols, request.rows)
                                                 : std::string("use a shape within it, or 1xN for a line of N chips");
                GGML_ABORT("GGML_METALIUM_MESH_SHAPE is %ux%u (rows x cols, tt-metal MeshShape(%u, %u)): %s; the system mesh is %ux%u (rows x cols); %s",
                    request.rows, request.cols, request.rows, request.cols, refusal, system_mesh.rows, system_mesh.cols, hint.c_str());
            }
            const ttnn::MeshShape mesh_shape(request.rows, request.cols);
            // Collectives need a fabric, set before the open. Each of ours runs over one mesh axis (1-D routing); a line whose end
            // chips are linked closes into a ring (FABRIC_1D_RING). GGML_METALIUM_FABRIC_RING: unset follows the wiring, 0 keeps a
            // closing line on FABRIC_1D, 1 refuses a line that does not close.
            tt::tt_fabric::FabricConfig fabric = tt::tt_fabric::FabricConfig::DISABLED;
            if(mesh_shape.mesh_size() > 1) {
                std::vector<int> system_chips, line_chips;
                for(const auto & chip : ttnn::SystemMesh::instance().get_mapped_devices(std::nullopt).device_ids) {
                    system_chips.push_back(chip.value());
                }
                for(const auto & chip : ttnn::SystemMesh::instance().get_mapped_devices(mesh_shape).device_ids) {
                    line_chips.push_back(chip.value());
                }
                const bool closes = (request.rows == 1 || request.cols == 1) &&
                    ggml_metalium_line_closes(system_mesh, system_chips, line_chips);
                const ggml_metalium_arch_switch ring = ggml_metalium_env_switch("GGML_METALIUM_FABRIC_RING");
                if(ring == ggml_metalium_arch_switch::on && !closes) {
                    GGML_ABORT("GGML_METALIUM_FABRIC_RING=1: the %ux%u mesh [chips: %s] does not close into a ring on the %ux%u system mesh",
                        request.rows, request.cols, fmt::format("{}", fmt::join(line_chips, ", ")).c_str(), system_mesh.rows, system_mesh.cols);
                }
                fabric = closes && ring != ggml_metalium_arch_switch::off ? tt::tt_fabric::FabricConfig::FABRIC_1D_RING
                                                                          : tt::tt_fabric::FabricConfig::FABRIC_1D;
                tt::tt_fabric::SetFabricConfig(fabric);
            }
            // tt-metal's cluster-aware dispatch config, as the single-chip open: ETH dispatch on N300/T3K, worker (column axis) on
            // Blackhole. ETH dispatch on Blackhole walks ethernet cores a harvested die lacks.
            device = ttnn::distributed::open_mesh_device(mesh_shape, DEFAULT_L1_SMALL_SIZE, trace_region_size, 2,
                ttnn::device::create_cluster_aware_dispatch_config(), std::nullopt, {}, worker_l1_size);
            if(device->shape() != mesh_shape) {
                const std::string opened = fmt::format("{}", fmt::join(device->shape().cbegin(), device->shape().cend(), "x"));
                GGML_ABORT("GGML_METALIUM_MESH_SHAPE: tt-metal opened a %s mesh, not %ux%u (rows x cols)", opened.c_str(), request.rows, request.cols);
            }
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: mesh {}x{} (rows x cols) of system mesh {}x{}", request.rows, request.cols, system_mesh.rows, system_mesh.cols);
            if(fabric != tt::tt_fabric::FabricConfig::DISABLED) {
                const auto describe = [](const metalium_mesh_axis & axis) {
                    return axis.chips < 2 ? std::string("1 chip")
                        : fmt::format("{} chips, {}, {} links", axis.chips, axis.wraps ? "ring wired" : "no closing link", axis.links);
                };
                const std::array<metalium_mesh_axis, 2> axes = metalium_mesh_axes(*device);
                metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: fabric {}; axis 0: {}; axis 1: {}",
                    fabric == tt::tt_fabric::FabricConfig::FABRIC_1D_RING ? "FABRIC_1D_RING" : "FABRIC_1D",
                    describe(axes[0]), describe(axes[1]));
            }
        }
        if(device->arch() == tt::ARCH::BLACKHOLE) {
            g_metalium_blackhole.store(true, std::memory_order_relaxed);
        }
        g_metalium_open_devices.push_back(device);
        metalium_opening_thread_state.touch();
        // after the open: registered after tt-metal's handler, run before it
#if defined(__GLIBC__)
        on_exit([](int status, void * arg) { (void) arg; ggml_metalium_process_exit(status); }, nullptr);
#else
        std::atexit([] { ggml_metalium_process_exit(0); });   // atexit does not see the exit status
#endif
        if(device->get_devices().size() > 1 &&
           !ggml_metalium_process_exit_guard().arm(metalium_exit_guard_close, metalium_exit_guard_bound_ms, _exit)) {
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: no exit guard for the {}-chip mesh (closer thread not started)", device->get_devices().size());
        }
        if(!g_debug_flags.disable_program_cache) {
            ttnn::enable_program_cache(*device);
        }
        {
            metalium_program_cache_state cache;
            const uint64_t dram = metalium_dram_bytes(*device);
            cache.bound.max_bytes = g_metalium_program_cache_max_bytes.value_or(dram / GGML_METALIUM_PROGRAM_CACHE_DRAM_SHARE);
            cache.dynamic_trace_region = trace_region_size == 0;
            std::lock_guard<std::mutex> lifetime(g_metalium_device_lifetime_mutex);
            g_metalium_program_caches[device.get()] = cache;
        }
        // Limit device support to the architectures TTNN supports.
        GGML_ASSERT(device->arch() == tt::ARCH::WORMHOLE_B0 || device->arch() == tt::ARCH::BLACKHOLE);
        dev_ctx->device = device;
        dev_ctx->device_id = device_id;
        dev_ctx->name = "METALIUM" + std::to_string(device_id);
        dev_ctx->admission = metalium_resolve_admission(*device);
        if(worker_l1_size != 0) {
            dev_ctx->kernel_config_ring = true;   // marked taken in each node's dispatch, where marks count
            metalium_log(GGML_LOG_LEVEL_DEBUG, "Metalium: worker L1 size {}: kernel config ring {} B", worker_l1_size, metalium_kernel_config_bytes(*device));
        }
        g_metalium_device_contexts.push_back(dev_ctx);
        if(!g_debug_flags.disable_graph_compiler) {
            dev_ctx->lowerings.emplace(&dev_ctx->admission, metalium_ssm_scan_fused_facts(*device, dev_ctx->admission),
                metalium_gdn_step_fused_facts(*device, dev_ctx->admission),
                [device = device.get()](const ggml_metalium_moe_ffn & site) {
                    return ggml_metalium_moe_compute_device_refusal(device, site);
                });
        }
        // chip ids in row-major mesh coordinate order; a mesh request leaves device_id unused
        const std::vector<int> chip_ids = device->get_device_ids();
        GGML_ASSERT((mesh_request || chip_ids[0] == device_id) && "the opened chip is not GGML_METALIUM_DEVICE_ID");
        std::string arch_str = tt::arch_to_str(device->arch());
        std::transform(arch_str.begin(), arch_str.end(), arch_str.begin(), ::toupper);
        if(chip_ids.size() == 1) {
            auto* real_device = device->get_devices()[0];
            auto grid = real_device->compute_with_storage_grid_size();
            dev_ctx->description = fmt::format("Tenstorrent {} [grid: {}x{}, id: {}]", arch_str, grid.x, grid.y, chip_ids[0]);
        }
        else {
            auto devshape = device->get_view().shape();
            std::string devshape_str;
            for(size_t i = 0; i < devshape.dims(); i++) {
                devshape_str += std::to_string(devshape[i]) + "x";
            }
            devshape_str.pop_back();
            dev_ctx->description = fmt::format("Tenstorrent {} {} mesh [ids: {}]", arch_str, devshape_str, fmt::join(chip_ids, ", "));
        }
        GGML_LOG_INFO("Metalium: %s\n", dev_ctx->description.c_str());
        dev_ctx->ordered_writes = ggml_metalium_writes_ordered(ggml_metalium_env_flag("GGML_METALIUM_ORDERED_WRITES"),
            device->shape().mesh_size(), device->num_hw_cqs(), getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr);
        if(dev_ctx->ordered_writes) {
            GGML_LOG_INFO("Metalium: tensor writes are ordered with the queue, the scheduler does not wait before them\n");
        }

        ggml_backend_dev_t dev = new ggml_backend_device {
            .iface = ggml_backend_metalium_device_interface,
            .reg = &reg,
            .context = dev_ctx
        };
        ctx->devices.push_back(dev);

        reg = ggml_backend_reg {
            /* .api_version = */ GGML_BACKEND_API_VERSION,
            /* .interface   = */ ggml_backend_metalium_reg_interface,
            /* .context     = */ ctx.get()
        };
    });
    return &reg;
}

#ifdef GGML_BACKEND_DL
// 0 makes the loader skip the module where the backend cannot run.
static int ggml_backend_metalium_score() {
    return metalium_no_device_requested() || metalium_runtime_refusal() == nullptr ? 1 : 0;
}

GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_metalium_score)
#endif
GGML_BACKEND_DL_IMPL(ggml_backend_metalium_reg)
