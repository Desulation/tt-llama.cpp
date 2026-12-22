// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the short_conv_rows program (short_conv_rows.cpp): per output tile, in the reader's order, window k times tap k (row k
// of the column's taps tile, FPU row broadcast) and with per-token taps window k times tile k's column 0 (FPU column broadcast),
// all summed on the SFPU in the FP32 destination, the token itself (the last window) added, then the scale. Packed FLOAT32.
// Every product has its own DST tile: the FPU multiply adds its fidelity phases to what the tile holds.
// Named compile args: taps, dyn. Runtime args: columns, tile rows, scale (FP32 bits).

void kernel_main() {
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr bool dyn = get_named_compile_time_arg_val("dyn") == 1;
    constexpr uint32_t products = dyn ? 2 * taps : taps;
    static_assert(products <= 8);
    const uint32_t columns = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1), scale = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_windows = 0, cb_weight = 1, cb_dyn = 2, cb_out = 16;

    compute_kernel_hw_startup(cb_windows, cb_weight, cb_out);
    for (uint32_t u = 0; u < columns; ++u) {
        cb_wait_front(cb_weight, 1);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(cb_windows, taps);
            tile_regs_acquire();
            mul_bcast_rows_init(cb_windows, cb_weight);
            for (uint32_t k = 0; k < taps; ++k) {
                mul_tiles_bcast_rows(cb_windows, cb_weight, k, 0, k, k);
            }
            if constexpr (dyn) {
                cb_wait_front(cb_dyn, taps);
                mul_bcast_cols_init(cb_windows, cb_dyn);
                for (uint32_t k = 0; k < taps; ++k) {
                    mul_tiles_bcast_cols(cb_windows, cb_dyn, k, k, taps + k);
                }
            }
            add_binary_tile_init();
            for (uint32_t i = 1; i < products; ++i) {
                add_binary_tile(0, i, 0);
            }
            copy_init(cb_windows);
            copy_tile(cb_windows, taps - 1, 1);
            add_binary_tile_init();
            add_binary_tile(1, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale);
            tile_regs_commit();
            cb_pop_front(cb_windows, taps);
            if constexpr (dyn) {
                cb_pop_front(cb_dyn, taps);
            }
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_weight, 1);
    }
}
