// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the rel_bias_rows program (rel_bias_rows.cpp), per block b of the core's run [first, last): the products of its
// tokens (rows heads, columns cells) regrouped into a tile a head (rows tokens, columns cells) for the compute, which adds
// the mask; then head h's result to page h x (tiles of a head) + b. Rows past the tokens are zeros.
// Named compile args: H, o_bf16. Compile args: the output accessor. Runtime args: its address, T, n, first, last.

namespace {

// a face row (16 values) of `words` words
template <uint32_t words>
inline void copy_row(uint32_t dst, uint32_t src) {
    tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < words; i += 8) {
        const uint32_t a0 = s[i], a1 = s[i + 1], a2 = s[i + 2], a3 = s[i + 3], a4 = s[i + 4], a5 = s[i + 5], a6 = s[i + 6],
                       a7 = s[i + 7];
        d[i] = a0; d[i + 1] = a1; d[i + 2] = a2; d[i + 3] = a3; d[i + 4] = a4; d[i + 5] = a5; d[i + 6] = a6; d[i + 7] = a7;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_named_compile_time_arg_val("H");
    constexpr bool o_bf16 = get_named_compile_time_arg_val("o_bf16") == 1;
    constexpr uint32_t o_bytes = o_bf16 ? 2048 : 4096, face = o_bytes / 4, row = face / 16;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_prod = 3, cb_heads = 4, cb_out = 16;
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), o_bytes);
    const uint32_t T = get_arg_val<uint32_t>(1), nc = get_arg_val<uint32_t>(2) / 32;
    const uint32_t first = get_arg_val<uint32_t>(3), last = get_arg_val<uint32_t>(4);
    const uint32_t head_pages = (T + 31) / 32 * nc;

    // the offset of face row r of a tile's left half; its right half is a face further
    auto left = [](uint32_t r) { return (r >> 4) * 2 * face + (r & 15) * row; };

    for (uint32_t b = first; b < last; ++b) {
        const uint32_t tokens = T - b / nc * 32, tk = tokens < 32 ? tokens : 32;
        cb_reserve_back(cb_heads, H);
        const uint32_t heads = get_write_ptr(cb_heads);
        for (uint32_t t = 0; t < tk; ++t) {
            cb_wait_front(cb_prod, 1);
            invalidate_l1_cache();   // the packer wrote the tile
            const uint32_t prod = get_read_ptr(cb_prod), dst = heads + left(t);
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t s = prod + left(h), d = dst + h * o_bytes;
                copy_row<row / 4>(d, s);
                copy_row<row / 4>(d + face, s + face);
            }
            cb_pop_front(cb_prod, 1);
        }
        for (uint32_t t = tk; t < 32; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(heads + h * o_bytes + left(t));
                for (uint32_t i = 0; i < row / 4; ++i) {
                    d[i] = 0;
                    d[face / 4 + i] = 0;
                }
            }
        }
        cb_push_back(cb_heads, H);

        for (uint32_t h = 0; h < H; ++h) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(h * head_pages + b, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
