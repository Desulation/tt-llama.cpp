// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Compute of the qkvr_rows program (qkvr_rows.cpp), head_clip_compute.cpp over the core's units on the FP32 destination: the squares of
// x' = x [* scale] summed over the unit's tiles, the row sums to column 0, from them the factor (clip or RMS norm), times tau and
// the gain, packed to cb_factor; then each tile x' times the factor's column, packed once.
// Named compile args: cols, scaled (0 none, 1 one row for all rows of a unit, 2 a plane held for all units), norm, has_tau.
// Common runtime args (FP32 bits): eps, the threshold (the norm's 1 / D), the gain. Runtime args: the first unit, the units.

namespace {

constexpr uint32_t cb_x = 0, cb_s = 1, cb_factor = 2, cb_tau = 5, cb_out = 16;
uint32_t unpacked = cb_x, packed = cb_out;

void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (cb != unpacked) {
        reconfig_data_format_srca(unpacked, cb);
        unpacked = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

void pack_to(uint32_t cb) {
    if (cb != packed) {
        pack_reconfig_data_format(packed, cb);
        packed = cb;
    }
    pack_tile(0, cb);
}

// DEST dst = x'_j; dst + 1 is overwritten
template <uint32_t scaled>
void load_scaled(uint32_t j, uint32_t dst) {
    copy_from(cb_x, j, dst);
    if constexpr (scaled == 1) {
        copy_from(cb_s, j, dst + 1);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(dst, dst + 1);
    } else if constexpr (scaled == 2) {
        copy_from(cb_s, j, dst + 1);
        mul_binary_tile_init();
        mul_binary_tile(dst, dst + 1, dst);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t scaled = get_named_compile_time_arg_val("scaled");
    constexpr bool norm = get_named_compile_time_arg_val("norm") == 1;
    constexpr bool has_tau = get_named_compile_time_arg_val("has_tau") == 1;
    constexpr uint32_t one = 0x3f800000u;
    const uint32_t eps = get_common_arg_val<uint32_t>(0), threshold = get_common_arg_val<uint32_t>(1), gain = get_common_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_x, scaled != 0 ? cb_s : cb_x, cb_out);
    for (uint32_t u = 0; u < count; ++u) {
        cb_wait_front(cb_x, cols);
        if constexpr (scaled != 0) {
            cb_wait_front(cb_s, cols);
        }
        tile_regs_acquire();
        load_scaled<scaled>(0, 0);
        square_tile_init();
        square_tile(0);
        for (uint32_t j = 1; j < cols; ++j) {
            load_scaled<scaled>(j, 1);
            square_tile_init();
            square_tile(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        if constexpr (norm) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, threshold);
            add_unary_tile(0, eps);
            sqrt_tile_init();
            sqrt_tile(0);
            recip_tile_init();
            recip_tile(0);
        } else {
            sqrt_tile_init();
            sqrt_tile(0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps);
            recip_tile_init();
            recip_tile(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, threshold);
            unary_min_tile_init();
            unary_min_tile(0, one);
        }
        if constexpr (has_tau) {
            cb_wait_front(cb_tau, 1);
            copy_from(cb_tau, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            cb_pop_front(cb_tau, 1);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, gain);
        tile_regs_commit();
        cb_reserve_back(cb_factor, 1);
        tile_regs_wait();
        pack_to(cb_factor);
        tile_regs_release();
        cb_push_back(cb_factor, 1);
        cb_wait_front(cb_factor, 1);
        for (uint32_t j = 0; j < cols; ++j) {
            tile_regs_acquire();
            load_scaled<scaled>(j, 0);
            copy_from(cb_factor, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_to(cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_factor, 1);
        cb_pop_front(cb_x, cols);
        if constexpr (scaled == 1) {
            cb_pop_front(cb_s, cols);
        }
    }
    if constexpr (scaled == 2) {
        cb_pop_front(cb_s, cols);
    }
}
