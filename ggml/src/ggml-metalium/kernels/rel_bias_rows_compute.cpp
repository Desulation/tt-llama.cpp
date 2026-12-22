// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the rel_bias_rows program (rel_bias_rows.cpp) on the FP32 destination, per block of 32 tokens by 32 cells:
//   per token t: cb_prod = R_t W_t^T    R_t: rows heads, columns features and -sink; W_t: rows cells
//   per head h:  cb_out = (the writer's tile of head h, rows tokens) + the block's mask, on the SFPU: -inf stays -inf
// The products start from the matmul operand order (SrcOrder::Reverse) with both formats set explicitly, and SrcA is set
// explicitly before every copy (copy_init does not restore it after a product).
// Named compile args: H. Runtime args: T, n, first, last (the core's blocks, token-major).

namespace {

constexpr uint32_t cb_w = 0, cb_r = 1, cb_mask = 2, cb_prod = 3, cb_heads = 4, cb_out = 16;

inline void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_named_compile_time_arg_val("H");
    const uint32_t T = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2), last = get_arg_val<uint32_t>(3);
    if (first == last) {
        return;
    }
    const uint32_t nc = n / 32;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_r, cb_w, cb_prod);
    uint32_t held = ~0u;   // the token block whose r tiles are at the front
    for (uint32_t b = first; b < last; ++b) {
        const uint32_t tb = b / nc, left = T - tb * 32, tk = left < 32 ? left : 32;
        if (tb != held) {
            if (held != ~0u) {
                cb_pop_front(cb_r, 32);
            }
            cb_wait_front(cb_r, 32);
            held = tb;
        }

        reconfig_data_format<SrcOrder::Reverse>(cb_r, cb_w);
        pack_reconfig_data_format(cb_prod);
        matmul_init(cb_r, cb_w, 1);
        for (uint32_t t = 0; t < tk; ++t) {
            cb_wait_front(cb_w, 1);
            tile_regs_acquire();
            matmul_tiles(cb_r, cb_w, t, 0, 0);
            tile_regs_commit();
            cb_pop_front(cb_w, 1);
            cb_reserve_back(cb_prod, 1);
            tile_regs_wait();
            pack_tile(0, cb_prod);
            tile_regs_release();
            cb_push_back(cb_prod, 1);
        }
        mm_uninit(cb_r, cb_w);

        cb_wait_front(cb_heads, H);
        cb_wait_front(cb_mask, 1);
        pack_reconfig_data_format(cb_out);
        for (uint32_t h = 0; h < H; ++h) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_heads);
            load(cb_heads, h, 0);
            reconfig_data_format_srca(cb_mask);
            load(cb_mask, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_heads, H);
        cb_pop_front(cb_mask, 1);
    }
}
