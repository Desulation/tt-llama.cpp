// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the depth_mix_rows program (depth_mix_rows.cpp). Once: q's wt tiles (held; rows nq.. zeroed), the identity and
// ones tiles (FP32). Per block b of the core (b = m, m + n, ... below ceil(T / 32)), tile (b, c) being page b * wt + c:
//   pass 1: for each state i, its wt tiles in batches of `batch` into its dtype's pass-1 stream;
//   per query group: a Sel tile per query j of the group (FP32, ones in row j), then pass 2: for each tile column c, the
//   k tiles (b, c) into their dtype's pass-2 stream.
// In a partial last block rows T % 32 .. 31 of every state tile are zeroed before it is pushed: the products would carry
// a NaN there into the real tokens (0 x NaN).
// Named compile args: k, nq, wt, jg, batch, bf16_mask (bit i: state i is BFLOAT16), s32_bytes, s16_bytes, q_bytes.
// Compile args: the first state's accessor (every state is DRAM interleaved), then q's.
// Runtime args: q's address, T, m, n, the k states' addresses.

namespace {

constexpr uint32_t one_f32 = 0x3f800000u;
constexpr uint32_t f_bytes = 32 * 32 * 4;

// FP32 tile element (r, c): faces of 16 x 16, row-major within a face, faces in row-major order
inline uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

// rows `from` .. 31 of a tile whose face rows (16 elements) are row_bytes long
void zero_rows(uint32_t tile, uint32_t from, uint32_t row_bytes) {
    const uint32_t face = 16 * row_bytes;
    if (from < 16) {
        zero(tile + from * row_bytes, (16 - from) * row_bytes);
        zero(tile + face + from * row_bytes, (16 - from) * row_bytes);
        zero(tile + 2 * face, 2 * face);
    } else {
        zero(tile + 2 * face + (from - 16) * row_bytes, (32 - from) * row_bytes);
        zero(tile + 3 * face + (from - 16) * row_bytes, (32 - from) * row_bytes);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t k = get_named_compile_time_arg_val("k");
    constexpr uint32_t nq = get_named_compile_time_arg_val("nq");
    constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
    constexpr uint32_t jg = get_named_compile_time_arg_val("jg");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t bf16_mask = get_named_compile_time_arg_val("bf16_mask");
    constexpr uint32_t s32_bytes = get_named_compile_time_arg_val("s32_bytes");
    constexpr uint32_t s16_bytes = get_named_compile_time_arg_val("s16_bytes");
    constexpr uint32_t q_bytes = get_named_compile_time_arg_val("q_bytes");
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto q_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_s32a = 0, cb_s16a = 1, cb_s32b = 2, cb_s16b = 3, cb_q = 4, cb_eye = 5, cb_ones = 6, cb_sel = 7;
    constexpr uint32_t n16 = __builtin_popcount(bf16_mask), n32 = k - n16;

    const uint32_t T = get_arg_val<uint32_t>(1), m = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    const uint32_t nb = (T + 31) / 32, tail = T % 32;
    if (m >= nb) {
        return;
    }
    auto is_bf16 = [](uint32_t i) { return ((bf16_mask >> i) & 1u) != 0; };

    // q, held for the whole program, its padded rows zeroed
    {
        const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(0), q_bytes);
        cb_reserve_back(cb_q, wt);
        const uint32_t l1 = get_write_ptr(cb_q);
        for (uint32_t c = 0; c < wt; ++c) {
            noc_async_read_page(c, q, l1 + c * q_bytes);
        }
        noc_async_read_barrier();
        if constexpr (nq < 32) {
            for (uint32_t c = 0; c < wt; ++c) {
                zero_rows(l1 + c * q_bytes, nq, q_bytes / 64);
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_q, wt);
    }
    // the identity and ones tiles
    {
        cb_reserve_back(cb_eye, 1);
        cb_reserve_back(cb_ones, 1);
        const uint32_t eye_l1 = get_write_ptr(cb_eye), ones_l1 = get_write_ptr(cb_ones);
        zero(eye_l1, f_bytes);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* eye = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eye_l1);
        volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones_l1);
        for (uint32_t i = 0; i < 32; ++i) {
            eye[at(i, i)] = one_f32;
        }
        for (uint32_t i = 0; i < 32 * 32; ++i) {
            ones[i] = one_f32;
        }
        cb_push_back(cb_eye, 1);
        cb_push_back(cb_ones, 1);
    }

    for (uint32_t b = m; b < nb; b += n) {
        const uint32_t pad_from = b == nb - 1 ? tail : 0;   // rows pad_from .. 31 are past T (0: none)
        // pass 1: each state's tiles in batches
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t cb = is_bf16(i) ? cb_s16a : cb_s32a, bytes = is_bf16(i) ? s16_bytes : s32_bytes;
            const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(4 + i), bytes);
            for (uint32_t c0 = 0; c0 < wt; c0 += batch) {
                cb_reserve_back(cb, batch);
                const uint32_t l1 = get_write_ptr(cb);
                for (uint32_t c = 0; c < batch; ++c) {
                    noc_async_read_page(b * wt + c0 + c, s, l1 + c * bytes);
                }
                noc_async_read_barrier();
                if (pad_from != 0) {
                    for (uint32_t c = 0; c < batch; ++c) {
                        zero_rows(l1 + c * bytes, pad_from, bytes / 64);
                    }
                    noc_async_read_barrier();
                }
                cb_push_back(cb, batch);
            }
        }
        for (uint32_t g0 = 0; g0 < nq; g0 += jg) {
            const uint32_t gn = nq - g0 < jg ? nq - g0 : jg;
            for (uint32_t jj = 0; jj < gn; ++jj) {
                cb_reserve_back(cb_sel, 1);
                const uint32_t l1 = get_write_ptr(cb_sel);
                zero(l1, f_bytes);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
                for (uint32_t col = 0; col < 32; ++col) {
                    sel[at(g0 + jj, col)] = one_f32;
                }
                cb_push_back(cb_sel, 1);
            }
            // pass 2: per tile column, the k state tiles
            for (uint32_t c = 0; c < wt; ++c) {
                uint32_t l32 = 0, l16 = 0;
                if constexpr (n32 != 0) {
                    cb_reserve_back(cb_s32b, n32);
                    l32 = get_write_ptr(cb_s32b);
                }
                if constexpr (n16 != 0) {
                    cb_reserve_back(cb_s16b, n16);
                    l16 = get_write_ptr(cb_s16b);
                }
                uint32_t r32 = 0, r16 = 0;
                for (uint32_t i = 0; i < k; ++i) {
                    const uint32_t bytes = is_bf16(i) ? s16_bytes : s32_bytes;
                    const uint32_t l1 = is_bf16(i) ? l16 + r16++ * s16_bytes : l32 + r32++ * s32_bytes;
                    noc_async_read_page(b * wt + c, TensorAccessor(s_args, get_arg_val<uint32_t>(4 + i), bytes), l1);
                }
                noc_async_read_barrier();
                if (pad_from != 0) {
                    for (uint32_t r = 0; r < n32; ++r) {
                        zero_rows(l32 + r * s32_bytes, pad_from, s32_bytes / 64);
                    }
                    for (uint32_t r = 0; r < n16; ++r) {
                        zero_rows(l16 + r * s16_bytes, pad_from, s16_bytes / 64);
                    }
                    noc_async_read_barrier();
                }
                if constexpr (n32 != 0) {
                    cb_push_back(cb_s32b, n32);
                }
                if constexpr (n16 != 0) {
                    cb_push_back(cb_s16b, n16);
                }
            }
        }
    }
}
