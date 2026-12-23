// SPDX-License-Identifier: MIT AND Apache-2.0
// The layout of the heads in rows and the convolution are adapted from the decode attention front of Lottolabs Inkling-2-Mini-TT (attn_front.cpp,
// Apache-2.0). Changed: the saved tokens come 3 values a channel and go back so, the norms are summed in the SFPU's lanes in FLOAT32, the
// scales of Q and R and the epsilons are applied here.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// Compute of the attn_inputs program (attn_inputs.cpp) for K/V head g, on the FP32 destination in full sync (8 tiles). A row of a tile holds 32
// values, only the rows named here carry any:
//   x, a lag, its taps, K and V   rows 0 .. 3 the head's 128 channels of k, rows 4 .. 7 of v
//   q and its scale               rows 4 j .. 4 j + 3 the head 3 g + j
//   r and its scale               row j the head 3 g + j, 16 values
// 1. the saved tokens, 3 values a channel side by side, times the 0/1 tiles of the writer: a tile a lag; the convolution; K's clip and V's norm.
// 2. q and r times their scales, their clips, tau.
// 3. the saved tokens moved on, back to 3 values a channel.
// Common runtime args (FP32 bits): the convolution's scale, the threshold of q and k, r's, the epsilons over them, V's epsilon.
// Named compile args: whole (dynamic taps and tau).

#ifdef TRISC_MATH
namespace ckernel::sfpu {
using sfpi::vFloat;

sfpi_inline vFloat ai_float(uint32_t bits) { return vFloat(Converter::as_float(bits)); }

// a vector holds 4 rows of 8 columns: each row's sum in its 8 lanes
sfpi_inline vFloat ai_row_sum(vFloat v) {
    v = v + sfpi::subvec_shflror1(v);
    vFloat t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    v = v + t;
    t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    return v + t;
}

// 4 rows' sums, each in its 8 lanes: the sum of all in every lane
sfpi_inline vFloat ai_rows_sum(vFloat v) {
    vFloat b = v, c = v, d = v, e = v, f = v, g = v, h = v;
    sfpi::subvec_transp(v, b, c, d, e, f, g, h);
    return (v + b) + (c + d);
}

// min(1, threshold / (sqrt(s) + eps)): eps matters only next to the threshold, where 1 / (1 + eps / sqrt(s)) is 1 - eps / threshold times the factor
sfpi_inline vFloat ai_clip(vFloat s, uint32_t threshold, uint32_t eps) {
    vFloat f = _calculate_sqrt_body_<false, true, false>(s);   // inf for a head of zeros
    f = f * ai_float(threshold);
    v_if (f >= 1.0f) { f = 1.0f; }
    v_else { f = f - f * f * ai_float(eps); }
    v_endif;
    return f;
}

// A head of 128 in the rows 4 slot .. 4 slot + 3 of the call's tile: its sum of squares
sfpi_inline vFloat ai_squares(int o) {
    vFloat a = sfpi::dst_reg[o];
    vFloat s = a * a;
    a = sfpi::dst_reg[o + 1];
    s = s + a * a;
    a = sfpi::dst_reg[o + 8];
    s = s + a * a;
    a = sfpi::dst_reg[o + 9];
    s = s + a * a;
    return ai_rows_sum(ai_row_sum(s));
}

sfpi_inline void ai_times(int o, vFloat f) {
    sfpi::dst_reg[o] = sfpi::dst_reg[o] * f;
    sfpi::dst_reg[o + 1] = sfpi::dst_reg[o + 1] * f;
    sfpi::dst_reg[o + 8] = sfpi::dst_reg[o + 8] * f;
    sfpi::dst_reg[o + 9] = sfpi::dst_reg[o + 9] * f;
}

// Tiles 0 .. 2 the saved tokens, the oldest first, 3 the token, 4 .. 7 the taps of lag 0 .. 3; the result in tile 4. The token is then rounded to
// BFLOAT16 as it is saved, ties to even: the packer and SFPSTOCHRND round them up.
template <bool DYN>
inline void ai_conv(const uint32_t * dyn, uint32_t scale) {
    for (int face = 0; face < 2; ++face) {
        for (int i = 0; i < 4; ++i) {
            const int o = face * 8 + i;
            const uint32_t * d = dyn + (i < 2 ? 0 : 4);   // rows 0 .. 3 k, 4 .. 7 v
            vFloat w = sfpi::dst_reg[7 * 32 + o];
            if constexpr (DYN) { w = w + ai_float(d[3]); }
            vFloat y = sfpi::dst_reg[o] * w;
            for (int lag = 2; lag >= 0; --lag) {
                w = sfpi::dst_reg[(4 + lag) * 32 + o];
                if constexpr (DYN) { w = w + ai_float(d[lag]); }
                const vFloat x = sfpi::dst_reg[(3 - lag) * 32 + o];
                y = y + x * w;
            }
            const vFloat x = sfpi::dst_reg[3 * 32 + o];
            y = y + x;
            sfpi::dst_reg[4 * 32 + o] = y * ai_float(scale);
            sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x);
            bits = bits + ((bits >> 16) & 1) + 0x7FFF;
            sfpi::dst_reg[3 * 32 + o] = sfpi::as<vFloat>((bits >> 16) << 16);
        }
    }
}

// The call's tile: the clip of K in rows 0 .. 3, the RMS norm of V in rows 4 .. 7
inline void ai_kv(uint32_t threshold, uint32_t eps, uint32_t eps_v) {
    ai_times(0, ai_clip(ai_squares(0), threshold, eps));
    vFloat s = ai_squares(2) * ai_float(0x3C000000);   // 1 / 128
    s = s + ai_float(eps_v);
    ai_times(2, _calculate_sqrt_body_<false, true, false>(s));
}

// The call's tile q, the next its scale
template <bool TAU>
inline void ai_q(uint32_t threshold, uint32_t eps, uint32_t tau) {
    for (int o = 0; o < 6; o += 2) {
        sfpi::dst_reg[o] = sfpi::dst_reg[o] * sfpi::dst_reg[32 + o];
        sfpi::dst_reg[o + 1] = sfpi::dst_reg[o + 1] * sfpi::dst_reg[33 + o];
        sfpi::dst_reg[o + 8] = sfpi::dst_reg[o + 8] * sfpi::dst_reg[40 + o];
        sfpi::dst_reg[o + 9] = sfpi::dst_reg[o + 9] * sfpi::dst_reg[41 + o];
        vFloat f = ai_clip(ai_squares(o), threshold, eps);
        if constexpr (TAU) { f = f * ai_float(tau); }
        ai_times(o, f);
    }
}

// The call's tile r, the next its scale: a head a row, 16 values in two vectors
template <bool TAU>
inline void ai_r(uint32_t threshold, uint32_t eps, uint32_t tau) {
    vFloat a = sfpi::dst_reg[0] * sfpi::dst_reg[32];
    vFloat b = sfpi::dst_reg[1] * sfpi::dst_reg[33];
    sfpi::dst_reg[0] = a;
    sfpi::dst_reg[1] = b;
    a = a * a;
    a = a + b * b;
    vFloat f = ai_clip(ai_row_sum(a), threshold, eps);
    if constexpr (TAU) { f = f * ai_float(tau); }
    sfpi::dst_reg[0] = sfpi::dst_reg[0] * f;
    sfpi::dst_reg[1] = sfpi::dst_reg[1] * f;
}
}  // namespace ckernel::sfpu
#endif

#define AI_SFPU(fn, idst, ...) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, idst, VectorMode::RC_custom, ##__VA_ARGS__)))

namespace {

constexpr uint32_t cb_x = 0, cb_saved = 1, cb_pick = 2, cb_taps = 3, cb_q = 4, cb_scale_q = 5, cb_r = 6, cb_scale_r = 7, cb_scalars = 8, cb_next = 11,
                   cb_kv = 16, cb_q_out = 17, cb_r_out = 18, cb_moved = 19;
constexpr uint32_t lags = 3, taps = 4;

void copy_from(uint32_t cb, uint32_t dst, uint32_t count = 1) {
    cb_wait_front(cb, count);
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < count; ++i) {
        copy_tile(cb, i, dst + i);
    }
}

// DEST first .. first + count - 1 as the next pages of cb
void pack_to(uint32_t cb, uint32_t first, uint32_t count) {
    cb_reserve_back(cb, count);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, count);
}

}  // namespace

void kernel_main() {
    constexpr bool whole = get_named_compile_time_arg_val("whole") == 1;
    const uint32_t conv_scale = get_common_arg_val<uint32_t>(0), threshold = get_common_arg_val<uint32_t>(1), threshold_r = get_common_arg_val<uint32_t>(2);
    const uint32_t eps = get_common_arg_val<uint32_t>(3), eps_r = get_common_arg_val<uint32_t>(4), eps_v = get_common_arg_val<uint32_t>(5);
    uint32_t dyn[8] = {}, tau = 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_saved, cb_pick, cb_kv);
    if constexpr (whole) {
        cb_wait_front(cb_scalars, 1);
        // the words read by each thread itself: read_tile_value for each would fill the mailbox
        const volatile uint32_t * words = reinterpret_cast<const volatile uint32_t *>(get_tile_address(cb_scalars, 0));
        tau = words[0];
        for (uint32_t i = 0; i < 8; ++i) {
            dyn[i] = words[1 + i];
        }
    }

    // q and r first: they wait for nothing the writer makes
    tile_regs_acquire();
    copy_from(cb_q, 0);
    copy_from(cb_scale_q, 1);
    copy_from(cb_r, 2);
    copy_from(cb_scale_r, 3);
    sqrt_tile_init();
    AI_SFPU(ai_q<whole>, 0, threshold, eps, tau);
    AI_SFPU(ai_r<whole>, 2, threshold_r, eps_r, tau);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_q_out, 0, 1);
    pack_to(cb_r_out, 2, 1);
    tile_regs_release();

    cb_wait_front(cb_saved, lags);
    cb_wait_front(cb_pick, lags * lags);
    tile_regs_acquire();
    reconfig_data_format(cb_pick, cb_saved);
    matmul_block_init(cb_saved, cb_pick, 0, lags, 1, lags);
    for (uint32_t t = 0; t < lags; ++t) {
        matmul_block(cb_saved, cb_pick, t, t * lags, 0, 0, lags, 1, lags);
    }
    copy_from(cb_x, lags);
    copy_from(cb_taps, taps, taps);
    sqrt_tile_init();
    AI_SFPU(ai_conv<whole>, 0, &dyn[0], conv_scale);
    AI_SFPU(ai_kv, taps, threshold, eps, eps_v);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_kv, taps, 1);
    pack_to(cb_next, 1, lags);   // the second and third saved token and x
    tile_regs_release();

    cb_wait_front(cb_next, lags);
    tile_regs_acquire();
    reconfig_data_format(cb_pick, cb_next);
    matmul_block_init(cb_next, cb_pick, 1, 1, 1, 1);
    for (uint32_t t = 0; t < lags; ++t) {
        for (uint32_t lag = 0; lag < lags; ++lag) {
            matmul_block(cb_next, cb_pick, lag, t * lags + lag, t, 1, 1, 1, 1);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_moved, 0, lags);
    tile_regs_release();

    for (uint32_t cb : {cb_x, cb_q, cb_scale_q, cb_r, cb_scale_r}) {
        cb_pop_front(cb, 1);
    }
    if constexpr (whole) {
        cb_pop_front(cb_scalars, 1);
    }
    cb_pop_front(cb_saved, lags);
    cb_pop_front(cb_next, lags);
    cb_pop_front(cb_taps, taps);
    cb_pop_front(cb_pick, lags * lags);
}
