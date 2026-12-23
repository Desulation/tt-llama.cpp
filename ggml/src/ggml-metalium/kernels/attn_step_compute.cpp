// SPDX-License-Identifier: MIT AND Apache-2.0
// Adapted from the decode attention kernel of Lottolabs Inkling-2-Mini-TT (attn_sdpa.cpp, Apache-2.0). Changed: one group a core, any order
// of cells with a mask value and a distance each, the running maximum and the exponentials on the SFPU in FLOAT32, a fixed number of parts.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the attn_step program (attn_step.cpp), on the FP32 destination in full sync (8 tiles), rows 0 .. 2 the group's query heads. For
// each batch of the reader: scores s = scale q k^T + r w^T + mask; the running maximum M' = max(M, max s); p = e^(s - M'); the running
// weighted V and sum, times e^(M - M'), plus p V and p 1. Member 0 then merges the parts the writers sent: weights e^(M_p - max M), their
// sum of V over their sum, times sigmoid(gate).
// Named compile args: batch. Common runtime args: the scale (FP32 bits). Runtime args: the member.

namespace {

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_bias = 3, cb_mask = 4, cb_zero = 5, cb_ones = 6, cb_info = 7, cb_gate = 8, cb_maxima = 9,
                   cb_parts = 10, cb_done = 13, cb_s = 16, cb_max = 17, cb_rescale = 18, cb_p = 19, cb_acc = 20, cb_weights = 21, cb_out = 22;
constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
constexpr uint32_t dims = 4, acc_tiles = dims + 1;   // V's tiles across, and the sum

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst, uint32_t count = 1) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < count; ++i) {
        copy_tile(cb, tile + i, dst + i);
    }
}

// e^x of rows 0 .. 3
void exp_heads(uint32_t dst) { exp_tile<false, false, InputClamping::ClampToNegative, 2>(dst, VectorMode::R); }

// DEST first .. first + count - 1 as the next pages of cb
void pack_to(uint32_t cb, uint32_t first, uint32_t count) {
    cb_reserve_back(cb, count);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, count);
}

void scores(uint32_t n, bool bias, bool mask, uint32_t scale) {
    cb_wait_front(cb_k, dims * batch);
    cb_wait_front(cb_bias, batch);
    cb_wait_front(cb_mask, batch);
    reconfig_data_format(cb_k, cb_q);
    tile_regs_acquire();
    matmul_block_init(cb_q, cb_k, 1, n, 1, acc_tiles);
    for (uint32_t d = 0; d < dims; ++d) {
        matmul_block(cb_q, cb_k, d, d * batch, 0, 1, n, 1, acc_tiles);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        mul_unary_tile(i, scale);
    }
    if (bias) {
        matmul_block_init(cb_q, cb_bias, 1, n, 1, acc_tiles);
        matmul_block(cb_q, cb_bias, dims, 0, 0, 1, n, 1, acc_tiles);
    }
    if (mask) {
        reconfig_data_format(cb_zero, cb_mask);
        add_init(cb_zero, cb_mask, true);
        for (uint32_t i = 0; i < n; ++i) {
            add_tiles(cb_zero, cb_mask, 0, i, i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_s, 0, n);
    tile_regs_release();
    cb_pop_front(cb_k, dims * batch);
    cb_pop_front(cb_bias, batch);
    cb_pop_front(cb_mask, batch);
}

void maximum(uint32_t n, bool first) {
    cb_wait_front(cb_s, n);
    tile_regs_acquire();
    copy_from(cb_s, 0, 0, n);
    sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
    sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, n);
    if (!first) {
        cb_wait_front(cb_max, 1);
        copy_from(cb_max, 0, 1);
        copy_from(cb_max, 0, 2);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 2);
        exp_tile_init<false>();
        exp_heads(2);
        cb_pop_front(cb_max, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_max, 0, 1);
    if (!first) {
        pack_to(cb_rescale, 2, 1);
    }
    tile_regs_release();
}

void probabilities(uint32_t n) {
    cb_wait_front(cb_max, 1);
    tile_regs_acquire();
    copy_from(cb_s, 0, 0, n);
    copy_from(cb_max, 0, n);
    sfpu_sub_bcast_col_init();
    for (uint32_t i = 0; i < n; ++i) {
        sfpu_sub_bcast_col(i, n);
    }
    exp_tile_init<false>();
    for (uint32_t i = 0; i < n; ++i) {
        exp_heads(i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_p, 0, n);
    tile_regs_release();
    cb_pop_front(cb_s, n);
}

void accumulate(uint32_t n, bool first) {
    cb_wait_front(cb_p, n);
    cb_wait_front(cb_v, dims * batch);
    tile_regs_acquire();
    if (!first) {
        cb_wait_front(cb_acc, acc_tiles);
        cb_wait_front(cb_rescale, 1);
        copy_from(cb_acc, 0, 0, acc_tiles);
        copy_from(cb_rescale, 0, acc_tiles);
        sfpu_mul_bcast_col_init();
        for (uint32_t i = 0; i < acc_tiles; ++i) {
            sfpu_mul_bcast_col(i, acc_tiles);
        }
        cb_pop_front(cb_acc, acc_tiles);
        cb_pop_front(cb_rescale, 1);
    }
    reconfig_data_format(cb_v, cb_p);
    matmul_block_init(cb_p, cb_v, 0, dims, 1, n);
    for (uint32_t i = 0; i < n; ++i) {
        matmul_block(cb_p, cb_v, i, i * dims, 0, 0, dims, 1, n);
    }
    matmul_block_init(cb_p, cb_ones, 0, 1, 1, n);
    for (uint32_t i = 0; i < n; ++i) {
        matmul_block(cb_p, cb_ones, i, 0, dims, 0, 1, 1, n);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_acc, 0, acc_tiles);
    tile_regs_release();
    cb_pop_front(cb_p, n);
    cb_pop_front(cb_v, dims * batch);
}

// the part of a core without a live cell: it cannot win the maximum and adds nothing
void empty_part() {
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, -1e30f);
    for (uint32_t i = 0; i < acc_tiles; ++i) {
        fill_tile(1 + i, 0.0f);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_max, 0, 1);
    pack_to(cb_acc, 1, acc_tiles);
    tile_regs_release();
}

void merge() {
    constexpr uint32_t rows = 2;   // the parts' tile rows
    cb_wait_front(cb_maxima, rows);
    tile_regs_acquire();
    copy_from(cb_maxima, 0, 0, rows);
    copy_from(cb_maxima, 0, rows, rows);
    sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
    sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, rows);
    sfpu_sub_bcast_col_init();
    for (uint32_t i = 0; i < rows; ++i) {
        sfpu_sub_bcast_col(rows + i, 0);
    }
    exp_tile_init<false>();
    for (uint32_t i = 0; i < rows; ++i) {
        exp_heads(rows + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_weights, rows, rows);
    tile_regs_release();
    cb_pop_front(cb_maxima, rows);

    cb_wait_front(cb_weights, rows);
    cb_wait_front(cb_parts, rows * acc_tiles);
    cb_wait_front(cb_gate, dims);
    reconfig_data_format(cb_parts, cb_weights);
    tile_regs_acquire();
    matmul_block_init(cb_weights, cb_parts, 0, acc_tiles, 1, rows);
    for (uint32_t i = 0; i < rows; ++i) {
        matmul_block(cb_weights, cb_parts, i, i * acc_tiles, 0, 0, acc_tiles, 1, rows);
    }
    recip_tile_init();
    recip_tile(dims, VectorMode::R);
    sfpu_mul_bcast_col_init();
    for (uint32_t d = 0; d < dims; ++d) {
        sfpu_mul_bcast_col(d, dims);
    }
    for (uint32_t d = 0; d < dims; ++d) {
        copy_from(cb_gate, d, acc_tiles);
        sigmoid_tile_init();
        sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, 2>(acc_tiles);   // rows 0 .. 3
        mul_binary_tile_init();
        mul_binary_tile(d, acc_tiles, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_out, 0, dims);
    tile_regs_release();
    cb_pop_front(cb_weights, rows);
    cb_pop_front(cb_parts, rows * acc_tiles);
    cb_pop_front(cb_gate, dims);
}

}  // namespace

void kernel_main() {
    const uint32_t scale = get_common_arg_val<uint32_t>(0);
    const uint32_t member = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);
    cb_wait_front(cb_q, acc_tiles);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_ones, 1);
    bool first = true;
    while (true) {
        cb_wait_front(cb_info, 1);
        const uint32_t info = read_tile_value(cb_info, 0, 0);
        cb_pop_front(cb_info, 1);
        const uint32_t n = info & 0xFF;
        if (n == 0) {
            break;
        }
        scores(n, (info >> 8) & 1, (info >> 9) & 1, scale);
        maximum(n, first);
        probabilities(n);
        accumulate(n, first);
        first = false;
        // the buffers of n tiles wrap at batch
        for (uint32_t cb : {cb_s, cb_p}) {
            if (n < batch) {
                cb_reserve_back(cb, batch - n);
                cb_push_back(cb, batch - n);
                cb_wait_front(cb, batch - n);
                cb_pop_front(cb, batch - n);
            }
        }
    }
    if (first) {
        empty_part();
    }
    // the writer reads the part where it is (one set of pages, so at the buffers' starts)
    cb_reserve_back(cb_done, 1);
    cb_push_back(cb_done, 1);
    if (member == 0) {
        merge();
    }
    cb_pop_front(cb_q, acc_tiles);
    cb_pop_front(cb_zero, 1);
    cb_pop_front(cb_ones, 1);
}
