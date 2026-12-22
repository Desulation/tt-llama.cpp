// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the short_conv_rows program (short_conv_rows.cpp). Per column u of 32 channels (u = m, m + n, ... below cols):
//   the column's K = taps - 1 saved tokens from the store, then its taps (tap k into row k of one tile);
//   per tile row r: window k = x shifted down by K - k tokens (from this tile, the one above it and, at r = 0, the saved tokens),
//   the last window x itself; with heads the per-token tap of lag K - k of the column's head into column 0 of tile k;
//   the tokens T - K .. T - 1 over the saved ones in the store.
// Rows past T of the last tile row are zeroed in every window and tap tile: a NaN there would reach the output (0 x NaN).
// The store's fold: element segment + K c + k is channel c's k-th oldest token, so a column is K whole rows of 32 FLOAT32 values, two
// 64 B face rows each. No other core reads or writes these rows.
// Named compile args: taps, heads, cols (C / 32). Compile args: the accessors of x, the weight, the store and dyn (x's without heads).
// Runtime args: the addresses of x, the weight, the store and dyn, T, segment, m, n.

namespace {

constexpr uint32_t face = 16;
constexpr uint32_t bf16_bytes = 2048, f32_bytes = 4096;
constexpr uint32_t block_bytes = 64;   // the DRAM read alignment and 16 FLOAT32 values

// element (r, c) of a 32 x 32 tile of four 16 x 16 faces
constexpr uint32_t at(uint32_t r, uint32_t c) { return ((r / face * 2 + c / face) * face + r % face) * face + c % face; }

inline volatile tt_l1_ptr uint16_t* half_words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1); }
inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }

// FLOAT32 bits to BFLOAT16, nearest even
inline uint16_t to_bf16(uint32_t v) { return (v + 0x7fffu + ((v >> 16) & 1u)) >> 16; }

// Copies n rows of the BFLOAT16 tile at src (from src_row) to the tile at dst (from dst_row), one read per face run.
void copy_rows(uint32_t dst, uint32_t dst_row, uint32_t src, uint32_t src_row, uint32_t n) {
    while (n > 0) {
        uint32_t run = face - dst_row % face;
        run = run < face - src_row % face ? run : face - src_row % face;
        run = run < n ? run : n;
        for (uint32_t c = 0; c < 2 * face; c += face) {
            noc_async_read(get_noc_addr(src + 2 * at(src_row, c)), dst + 2 * at(dst_row, c), run * face * 2);
        }
        n -= run;
        dst_row += run;
        src_row += run;
    }
}

// Zeroes rows [row, 32) of the BFLOAT16 tile at dst.
void zero_rows(uint32_t dst, uint32_t row) {
    static_assert(MEM_ZEROS_SIZE >= face * face * 2);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (row < 2 * face) {
        const uint32_t run = face - row % face;
        for (uint32_t c = 0; c < 2 * face; c += face) {
            noc_async_read(zeros, dst + 2 * at(row, c), run * face * 2);
        }
        row += run;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t taps = get_named_compile_time_arg_val("taps");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t K = taps - 1;
    constexpr uint32_t head_cols = heads != 0 ? cols / heads : cols, dyn_tiles = (taps * heads + 31) / 32;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto store_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto dyn_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), bf16_bytes);
    const auto weight = TensorAccessor(weight_args, get_arg_val<uint32_t>(1), bf16_bytes);
    const auto store = TensorAccessor(store_args, get_arg_val<uint32_t>(2), f32_bytes);
    const auto dyn = TensorAccessor(dyn_args, get_arg_val<uint32_t>(3), bf16_bytes);
    const uint32_t T = get_arg_val<uint32_t>(4), segment = get_arg_val<uint32_t>(5), m = get_arg_val<uint32_t>(6),
                   n = get_arg_val<uint32_t>(7);
    const uint32_t rows = (T + 31) / 32, valid = T - 32 * (rows - 1);   // tokens in the last tile row

    constexpr uint32_t cb_windows = 0, cb_weight = 1, cb_dyn = 2, cb_scratch = 3, cb_fold = 4;
    uint32_t above = get_write_ptr(cb_scratch), here = above + bf16_bytes;
    const uint32_t weight_l1 = here + bf16_bytes, dyn_l1 = weight_l1 + bf16_bytes;
    const uint32_t fold_l1 = (get_write_ptr(cb_fold) + block_bytes - 1) & ~(block_bytes - 1);   // DRAM reads land at the same offset mod 64
    volatile tt_l1_ptr uint32_t* const fold = words(fold_l1);

    // fold(half row i, its address in the store) over the column's K rows
    auto each_block = [&](uint32_t u, auto&& f) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t row = segment / 32 + K * u + k;
            for (uint32_t half = 0; half < 2; ++half) {
                f(fold_l1 + (2 * k + half) * block_bytes, store.get_noc_addr(row / 32, 4 * at(row % 32, half * face)));
            }
        }
    };

    for (uint32_t u = m; u < cols; u += n) {
        each_block(u, [](uint32_t l1, uint64_t noc) { noc_async_read(noc, l1, block_bytes); });
        noc_async_read_page(u, weight, weight_l1);
        noc_async_read_page(u, x, here);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* a = half_words(above);
        for (uint32_t i = 0; i < 32; ++i) {
            for (uint32_t k = 0; k < K; ++k) {
                a[at(32 - K + k, i)] = to_bf16(fold[K * i + k]);
            }
        }
        (void) a[at(31, 31)];   // the last store is in L1 before the NoC reads the tile

        cb_reserve_back(cb_weight, 1);
        volatile tt_l1_ptr uint16_t* w_out = half_words(get_write_ptr(cb_weight));
        volatile tt_l1_ptr uint16_t* w_in = half_words(weight_l1);
        for (uint32_t i = 0; i < 32; ++i) {
            for (uint32_t k = 0; k < taps; ++k) {
                w_out[at(k, i)] = w_in[at(i, k)];
            }
        }
        cb_push_back(cb_weight, 1);

        const uint32_t tap0 = taps * (u / head_cols);   // lag 0 of the column's head
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t live = r + 1 == rows ? valid : 32;
            if (r != 0) {
                noc_async_read_page(r * cols + u, x, here);
            }
            if constexpr (heads != 0) {
                noc_async_read_page(r * dyn_tiles + tap0 / 32, dyn, dyn_l1);
                if (tap0 % 32 + taps > 32) {
                    noc_async_read_page(r * dyn_tiles + tap0 / 32 + 1, dyn, dyn_l1 + bf16_bytes);
                }
            }
            cb_reserve_back(cb_windows, taps);
            noc_async_read_barrier();
            const uint32_t out = get_write_ptr(cb_windows);
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t shift = K - k;
                copy_rows(out + k * bf16_bytes, 0, above, 32 - shift, shift);
                copy_rows(out + k * bf16_bytes, shift, here, 0, 32 - shift);
            }
            noc_async_read(get_noc_addr(here), out + K * bf16_bytes, bf16_bytes);
            noc_async_read_barrier();
            if (live < 32) {
                for (uint32_t k = 0; k < taps; ++k) {
                    zero_rows(out + k * bf16_bytes, live);
                }
                noc_async_read_barrier();
            }
            cb_push_back(cb_windows, taps);

            if constexpr (heads != 0) {
                cb_reserve_back(cb_dyn, taps);
                for (uint32_t k = 0; k < taps; ++k) {
                    volatile tt_l1_ptr uint16_t* d_out = half_words(get_write_ptr(cb_dyn) + k * bf16_bytes);
                    const uint32_t c = tap0 % 32 + K - k;
                    volatile tt_l1_ptr uint16_t* d_in = half_words(dyn_l1 + c / 32 * bf16_bytes);
                    for (uint32_t t = 0; t < 32; ++t) {
                        d_out[at(t, 0)] = t < live ? d_in[at(t, c % 32)] : 0;
                    }
                }
                cb_push_back(cb_dyn, taps);
            }
            const uint32_t swap = above;
            above = here;
            here = swap;
        }

        // the last tile row is `above` now, the one before it `here`; the old saved tokens are read
        volatile tt_l1_ptr uint16_t* last = half_words(above);
        volatile tt_l1_ptr uint16_t* before = half_words(here);
        for (uint32_t k = 0; k < K; ++k) {
            const bool in_last = valid + k >= K;
            volatile tt_l1_ptr uint16_t* src = in_last ? last : before;
            const uint32_t row = in_last ? valid + k - K : 32 + valid + k - K;
            for (uint32_t i = 0; i < 32; ++i) {
                fold[K * i + k] = static_cast<uint32_t>(src[at(row, i)]) << 16;
            }
        }
        (void) fold[K * 32 - 1];
        each_block(u, [](uint32_t l1, uint64_t noc) { noc_async_write(l1, noc, block_bytes); });
        noc_async_write_barrier();   // the next column stages its rows in the same place
    }
}
