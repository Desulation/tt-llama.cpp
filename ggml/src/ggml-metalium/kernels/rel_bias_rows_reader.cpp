// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the rel_bias_rows program (rel_bias_rows.cpp). Once: w's rows into cb_rows as 32 BFLOAT16 each (the K values, 1 in
// column K, zeros), and the zero row after them (its column K also 1). Then per block b of the core's run [first, last),
// with tb = b / (n / 32), cb = b % (n / 32) and tk the tokens of the token block:
//   when tb is new: r's tiles of its tokens into cb_r, column K = -sinks[t][h], columns past K zeroed;
//   the block's mask tile into cb_mask, its rows past the tokens zeroed;
//   per token t: a cb_w tile, row c = the row of w for ids[t][32 cb + c], or the zero row where that is Pw or more.
// Named compile args: H, K, Pw, w_bf16, r_bf16, s_bf16, m_bf16. Compile args: the accessors of w, r, sinks, mask, ids.
// Runtime args: the addresses of w, r, sinks, ids and mask, the ids' page size, T, n, first, last.

namespace {

constexpr uint32_t bf16_tile = 2048, f32_tile = 4096;

// the element (r, c) of a tile: faces of 16 x 16, row-major within a face, faces in row-major order
inline uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

// BFLOAT16 of FLOAT32 bits, round to nearest even
inline uint16_t to_bf16(uint32_t f) { return static_cast<uint16_t>((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16); }

// FLOAT32 bits of element i of a tile
template <bool bf16>
inline uint32_t bits(uint32_t tile, uint32_t i) {
    if constexpr (bf16) {
        return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile)[i]) << 16;
    } else {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile)[i];
    }
}

void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

// rows `from` .. 31 of a tile whose face rows (16 elements) are row_bytes long
void zero_rows(uint32_t tile, uint32_t from, uint32_t row_bytes) {
    const uint32_t face = 16 * row_bytes;
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t row0 = (f >> 1) * 16, r = from > row0 ? from - row0 : 0;
        if (r < 16) {
            zero(tile + f * face + r * row_bytes, (16 - r) * row_bytes);
        }
    }
}

// 16 BFLOAT16 values
inline void copy_half(uint32_t dst, uint32_t src) {
    tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
    const uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3; d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_named_compile_time_arg_val("H");
    constexpr uint32_t K = get_named_compile_time_arg_val("K");
    constexpr uint32_t Pw = get_named_compile_time_arg_val("Pw");
    constexpr bool w_bf16 = get_named_compile_time_arg_val("w_bf16") == 1;
    constexpr bool r_bf16 = get_named_compile_time_arg_val("r_bf16") == 1;
    constexpr bool s_bf16 = get_named_compile_time_arg_val("s_bf16") == 1;
    constexpr bool m_bf16 = get_named_compile_time_arg_val("m_bf16") == 1;
    constexpr uint32_t w_bytes = w_bf16 ? bf16_tile : f32_tile, r_bytes = r_bf16 ? bf16_tile : f32_tile,
                       s_bytes = s_bf16 ? bf16_tile : f32_tile, m_bytes = m_bf16 ? bf16_tile : f32_tile;
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto r_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto i_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_w = 0, cb_r = 1, cb_mask = 2, cb_rows = 5, cb_wt = 6, cb_ids = 7, cb_sinks = 8;
    constexpr uint32_t w_pages = 8, wt_pages = 4;   // the pages of cb_w and cb_wt

    const uint32_t T = get_arg_val<uint32_t>(6), n = get_arg_val<uint32_t>(7);
    const uint32_t first = get_arg_val<uint32_t>(8), last = get_arg_val<uint32_t>(9);
    if (first == last) {
        return;
    }
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(0), w_bytes);
    const auto r = TensorAccessor(r_args, get_arg_val<uint32_t>(1), r_bytes);
    const auto sinks = TensorAccessor(s_args, get_arg_val<uint32_t>(2), s_bytes);
    // compiled without a page size (RuntimePageSizeAccessorArgs): it follows n
    const auto ids = TensorAccessor(i_args, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(5));
    const auto mask = TensorAccessor(m_args, get_arg_val<uint32_t>(4), m_bytes);

    const uint32_t rows = get_write_ptr(cb_rows), w_tiles = get_write_ptr(cb_wt);
    zero(rows, (Pw + 1) * 64);
    noc_async_read_barrier();
    for (uint32_t p0 = 0; p0 < Pw; p0 += 32 * wt_pages) {
        for (uint32_t i = 0; i < wt_pages && p0 + 32 * i < Pw; ++i) {
            noc_async_read_page(p0 / 32 + i, w, w_tiles + i * w_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t p = p0; p < p0 + 32 * wt_pages && p < Pw; ++p) {
            const uint32_t tile = w_tiles + (p - p0) / 32 * w_bytes;
            volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rows + p * 64);
            for (uint32_t k = 0; k < K; ++k) {
                row[k] = to_bf16(bits<w_bf16>(tile, at(p & 31, k)));
            }
        }
    }
    for (uint32_t p = 0; p <= Pw; ++p) {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rows + p * 64)[K] = 0x3F80;   // 1
    }
    // the right faces are the same for every pick unless K > 16: written once into every page
    if constexpr (K <= 16) {
        const uint32_t base = get_write_ptr(cb_w);
        for (uint32_t i = 0; i < w_pages; ++i) {
            for (uint32_t c = 0; c < 32; ++c) {
                copy_half(base + i * bf16_tile + at(c, 16) * 2, rows + Pw * 64 + 32);
            }
        }
    }

    const uint32_t nc = n / 32, ids_l1 = get_write_ptr(cb_ids), sinks_l1 = get_write_ptr(cb_sinks);
    uint32_t held = ~0u;   // the token block whose r tiles were pushed last
    for (uint32_t b = first; b < last; ++b) {
        const uint32_t tb = b / nc, cb = b % nc, t0 = tb * 32, tk = T - t0 < 32 ? T - t0 : 32;
        if (tb != held) {
            held = tb;
            cb_reserve_back(cb_r, 32);
            const uint32_t l1 = get_write_ptr(cb_r);
            for (uint32_t t = 0; t < tk; ++t) {
                noc_async_read_page(t0 + t, r, l1 + t * r_bytes);
            }
            noc_async_read_page(tb, sinks, sinks_l1);
            noc_async_read_barrier();
            for (uint32_t t = 0; t < tk; ++t) {
                const uint32_t tile = l1 + t * r_bytes;
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t neg = bits<s_bf16>(sinks_l1, at(t, h)) ^ 0x80000000u;
                    for (uint32_t k = K; k < 32; ++k) {
                        const uint32_t v = k == K ? neg : 0;
                        if constexpr (r_bf16) {
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile)[at(h, k)] = to_bf16(v);
                        } else {
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile)[at(h, k)] = v;
                        }
                    }
                }
            }
            cb_push_back(cb_r, 32);   // always the whole ring: the compute reads it by index from its start
        }

        cb_reserve_back(cb_mask, 1);
        const uint32_t mask_l1 = get_write_ptr(cb_mask);
        noc_async_read_page(b, mask, mask_l1);
        for (uint32_t t = 0; t < tk; ++t) {
            noc_async_read(ids.get_noc_addr(t0 + t, cb * 128), ids_l1 + t * 128, 128);
        }
        noc_async_read_barrier();
        if (tk < 32) {
            zero_rows(mask_l1, tk, m_bytes / 64);
            noc_async_read_barrier();
        }
        cb_push_back(cb_mask, 1);

        for (uint32_t t = 0; t < tk; ++t) {
            cb_reserve_back(cb_w, 1);
            const uint32_t tile = get_write_ptr(cb_w);
            const tt_l1_ptr uint32_t* pick = reinterpret_cast<const tt_l1_ptr uint32_t*>(ids_l1 + t * 128);
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t p = pick[c];
                const uint32_t src = rows + (p < Pw ? p : Pw) * 64, dst = tile + at(c, 0) * 2;
                copy_half(dst, src);
                if constexpr (K > 16) {
                    copy_half(dst + 512, src + 32);
                }
            }
            cb_push_back(cb_w, 1);
        }
    }
}
