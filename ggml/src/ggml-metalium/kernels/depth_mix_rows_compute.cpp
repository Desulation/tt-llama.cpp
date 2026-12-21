// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the depth_mix_rows program (depth_mix_rows.cpp) on the FP32 destination, per 32-token block. S_ic is state
// i's tile at column c (rows: tokens), Q_c the queries' (rows: queries).
//   pass 1, per state:  D_i = sum_c S_ic Q_c^T     D_i[t][j] = s_i[t].q_j
//                       G_i = sum_c S_ic S_ic^T    G_i[t][t] = |s_i[t]|^2
//   R_i = rsqrt((G_i o I) 1 / W + eps)            every column of row t holds r_i at t
//   Z_i = scale R_i o D_i, E_i = exp(Z_i), C_i = E_i / sum_i E_i o R_i   C_i[t][j] = p_ji r_i at t
//   per query group, Diag_ji = I o (C_i Sel_j)    diag(C_i[:, j]): Sel_j has ones in row j
//   pass 2, per column c and query j: out = sum_i Diag_ji S_ic
// The softmax subtracts no max, as depth_mix does: |z| <= |q_j| because a normed state has norm sqrt(W).
// Every product starts from the matmul operand order (SrcOrder::Reverse) with both formats set explicitly, and SrcA is set
// explicitly before every copy (copy_init does not restore it after a product).
// Named compile args: k, nq, wt, jg, batch, bf16_mask. Runtime args: scale, eps, 1 / W (FP32 bits), the block count.

namespace {

constexpr uint32_t cb_s32a = 0, cb_s16a = 1, cb_s32b = 2, cb_s16b = 3, cb_q = 4, cb_eye = 5, cb_ones = 6, cb_sel = 7,
                   cb_d = 8, cb_g = 9, cb_r = 10, cb_z = 11, cb_sinv = 12, cb_c = 13, cb_diag = 14, cb_out = 16;

inline void product(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}

inline void load(uint32_t cb, uint32_t dst, uint32_t tile = 0) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t k = get_named_compile_time_arg_val("k");
    constexpr uint32_t nq = get_named_compile_time_arg_val("nq");
    constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
    constexpr uint32_t jg = get_named_compile_time_arg_val("jg");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t bf16_mask = get_named_compile_time_arg_val("bf16_mask");
    constexpr uint32_t n16 = __builtin_popcount(bf16_mask), n32 = k - n16;
    const uint32_t scale = get_arg_val<uint32_t>(0), eps = get_arg_val<uint32_t>(1), inv_w = get_arg_val<uint32_t>(2);
    const uint32_t blocks = get_arg_val<uint32_t>(3);
    if (blocks == 0) {
        return;
    }
    auto is_bf16 = [](uint32_t i) { return ((bf16_mask >> i) & 1u) != 0; };

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_g, cb_ones, cb_out);
    cb_wait_front(cb_q, wt);
    cb_wait_front(cb_eye, 1);
    cb_wait_front(cb_ones, 1);

    for (uint32_t b = 0; b < blocks; ++b) {
        // pass 1 and the per-state R_i, Z_i
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t s = is_bf16(i) ? cb_s16a : cb_s32a;
            // D_i in DEST 0, G_i o I in DEST 1
            tile_regs_acquire();
            for (uint32_t c0 = 0; c0 < wt; c0 += batch) {
                cb_wait_front(s, batch);
                product(s, cb_q, 1);
                for (uint32_t c = 0; c < batch; ++c) {
                    matmul_tiles(s, cb_q, c, c0 + c, 0);
                }
                product(s, s, 1);
                for (uint32_t c = 0; c < batch; ++c) {
                    matmul_tiles(s, s, c, c, 1);
                }
                cb_pop_front(s, batch);
            }
            mm_uninit(s, s);
            load(cb_eye, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_d);
            pack_to(1, cb_g);
            tile_regs_release();

            // R_i in DEST 0, Z_i in DEST 1
            cb_wait_front(cb_d, 1);
            cb_wait_front(cb_g, 1);
            tile_regs_acquire();
            product(cb_g, cb_ones, 0);
            matmul_tiles(cb_g, cb_ones, 0, 0, 0);
            mm_uninit(cb_g, cb_ones);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_w);
            add_unary_tile(0, eps);
            rsqrt_tile_init();
            rsqrt_tile(0);
            load(cb_d, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 0, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, scale);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_r);
            pack_to(1, cb_z);
            tile_regs_release();
            cb_pop_front(cb_d, 1);
            cb_pop_front(cb_g, 1);
        }

        // 1 / sum_i exp(Z_i)
        cb_wait_front(cb_r, k);
        cb_wait_front(cb_z, k);
        tile_regs_acquire();
        load(cb_z, 0, 0);
        exp_tile_init();
        exp_tile(0);
        for (uint32_t i = 1; i < k; ++i) {
            load(cb_z, 1, i);
            exp_tile_init();
            exp_tile(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_sinv);
        tile_regs_release();

        // C_i = exp(Z_i) / sum o R_i
        cb_wait_front(cb_sinv, 1);
        for (uint32_t i = 0; i < k; ++i) {
            tile_regs_acquire();
            load(cb_z, 0, i);
            exp_tile_init();
            exp_tile(0);
            load(cb_sinv, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            load(cb_r, 1, i);
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_c);
            tile_regs_release();
        }
        cb_pop_front(cb_sinv, 1);
        cb_pop_front(cb_r, k);
        cb_pop_front(cb_z, k);
        cb_wait_front(cb_c, k);

        for (uint32_t g0 = 0; g0 < nq; g0 += jg) {
            const uint32_t gn = nq - g0 < jg ? nq - g0 : jg;
            // Diag_ji for the group's queries, tile jj * k + i
            for (uint32_t jj = 0; jj < gn; ++jj) {
                cb_wait_front(cb_sel, 1);
                for (uint32_t i = 0; i < k; ++i) {
                    tile_regs_acquire();
                    product(cb_c, cb_sel, 0);
                    matmul_tiles(cb_c, cb_sel, i, 0, 0);
                    mm_uninit(cb_c, cb_sel);
                    load(cb_eye, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, cb_diag);
                    tile_regs_release();
                }
                cb_pop_front(cb_sel, 1);
            }
            // a partial group fills the ring too: the next block's group is read by index from the ring's start
            if (gn < jg) {
                cb_reserve_back(cb_diag, (jg - gn) * k);
                cb_push_back(cb_diag, (jg - gn) * k);
            }
            cb_wait_front(cb_diag, jg * k);

            // pass 2
            for (uint32_t c = 0; c < wt; ++c) {
                if constexpr (n32 != 0) {
                    cb_wait_front(cb_s32b, n32);
                }
                if constexpr (n16 != 0) {
                    cb_wait_front(cb_s16b, n16);
                }
                for (uint32_t jj = 0; jj < gn; ++jj) {
                    tile_regs_acquire();
                    if constexpr (n32 != 0) {
                        product(cb_diag, cb_s32b, 0);
                        uint32_t r = 0;
                        for (uint32_t i = 0; i < k; ++i) {
                            if (!is_bf16(i)) {
                                matmul_tiles(cb_diag, cb_s32b, jj * k + i, r++, 0);
                            }
                        }
                        mm_uninit(cb_diag, cb_s32b);
                    }
                    if constexpr (n16 != 0) {
                        product(cb_diag, cb_s16b, 0);
                        uint32_t r = 0;
                        for (uint32_t i = 0; i < k; ++i) {
                            if (is_bf16(i)) {
                                matmul_tiles(cb_diag, cb_s16b, jj * k + i, r++, 0);
                            }
                        }
                        mm_uninit(cb_diag, cb_s16b);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, cb_out);
                    tile_regs_release();
                }
                if constexpr (n32 != 0) {
                    cb_pop_front(cb_s32b, n32);
                }
                if constexpr (n16 != 0) {
                    cb_pop_front(cb_s16b, n16);
                }
            }
            cb_pop_front(cb_diag, jg * k);
        }
        cb_pop_front(cb_c, k);
    }
}
