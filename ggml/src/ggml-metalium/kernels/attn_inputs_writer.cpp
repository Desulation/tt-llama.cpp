// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the attn_inputs program (attn_inputs.cpp) for K/V head g. First, over the other NoC than the reader: the head's saved tokens, 3 values a
// channel side by side in 12 rows of the store for each of k and v; its taps; the positions of the two rows; the 0/1 tiles that make a tile a lag
// of the saved tokens (pick t * 3 + lag has a one in row x, column c where value 32 t + x is channel c's value `lag`). Then the results, by face rows: the
// head's row of the K and of the V cache, the saved tokens moved on, rows 3 g .. 3 g + 2 of Q's four pages and of R's page. Core 7 also clears what no
// head fills of those pages.
// Compile args: the accessors. Common runtime args: the addresses of the store, k's and v's taps, the K and V cache, the two positions, Q and R; the
// caches' tile rows a head; the store rows where k's and v's tokens start. Runtime args: g.

namespace {

constexpr uint32_t line = 64;   // a DRAM read's alignment
constexpr uint32_t f32_tile = 4096, f32_face = 1024, f32_row = 64, bf16_tile = 2048, bf16_face = 512, bf16_row = 32;
constexpr uint32_t lags = 3, taps = 4;

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }
inline volatile tt_l1_ptr uint16_t* halves(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1); }

// the byte offset of row r in the left or right faces of a tile
template <uint32_t elem>
constexpr uint32_t row_at(uint32_t r, uint32_t right) { return ((r >> 4) * 2 + right) * 256 * elem + (r & 15) * 16 * elem; }

void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

}  // namespace

void kernel_main() {
    constexpr auto store_args = TensorAccessorArgs<0>();
    constexpr auto taps_k_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();
    constexpr auto taps_v_args = TensorAccessorArgs<taps_k_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<taps_v_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pos_k_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_v_args = TensorAccessorArgs<pos_k_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<pos_v_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto store = TensorAccessor(store_args, get_common_arg_val<uint32_t>(0), f32_tile);
    const auto taps_k = TensorAccessor(taps_k_args, get_common_arg_val<uint32_t>(1), 2048);
    const auto taps_v = TensorAccessor(taps_v_args, get_common_arg_val<uint32_t>(2), 2048);
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(3), bf16_tile);
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(4), bf16_tile);
    const auto pos_k = TensorAccessor(pos_k_args, get_common_arg_val<uint32_t>(5), line);
    const auto pos_v = TensorAccessor(pos_v_args, get_common_arg_val<uint32_t>(6), line);
    const auto q_out = TensorAccessor(q_args, get_common_arg_val<uint32_t>(7), bf16_tile);
    const auto r_out = TensorAccessor(r_args, get_common_arg_val<uint32_t>(8), bf16_tile);
    const uint32_t cache_rows = get_common_arg_val<uint32_t>(9);
    const uint32_t first_row[2] = {get_common_arg_val<uint32_t>(10), get_common_arg_val<uint32_t>(11)};
    const uint32_t g = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_saved = 1, cb_pick = 2, cb_taps = 3, cb_scratch = 10, cb_kv = 16, cb_q = 17, cb_r = 18, cb_moved = 19;
    const uint32_t saved_l1 = get_write_ptr(cb_saved), pick_l1 = get_write_ptr(cb_pick), taps_l1 = get_write_ptr(cb_taps);
    const uint32_t pos_l1 = get_write_ptr(cb_scratch), zeros_l1 = pos_l1 + 2 * line;

    // the place in the store of value row t of the 32 channels d of k (w 0) or v (w 1), and in the tiles of 3 values a channel
    auto store_row = [&](uint32_t w, uint32_t d, uint32_t t, uint32_t f) {
        const uint32_t row = first_row[w] + 12 * g + 3 * d + t;
        return store.get_noc_addr(row / 32, row_at<4>(row % 32, f));
    };
    auto tile_row = [](uint32_t w, uint32_t d, uint32_t t, uint32_t f) { return t * f32_tile + row_at<4>(4 * w + d, f); };

    zero(pick_l1, lags * lags * bf16_tile);
    zero(zeros_l1, bf16_face);
    noc_async_read_barrier();
    noc_async_read(pos_k.get_noc_addr(0), pos_l1, line);
    noc_async_read(pos_v.get_noc_addr(0), pos_l1 + line, line);
    for (uint32_t w = 0; w < 2; ++w) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t t = 0; t < lags; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(store_row(w, d, t, f), saved_l1 + tile_row(w, d, t, f), f32_row);
                }
            }
        }
    }
    for (uint32_t lag = 0; lag < taps; ++lag) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t from = (lag * 2 + f) * 256, to = taps_l1 + lag * f32_tile + f * f32_face;
            noc_async_read(taps_k.get_noc_addr(g, from), to, 256);
            noc_async_read(taps_v.get_noc_addr(g, from), to + 256, 256);
        }
    }
    for (uint32_t c = 0, i = 0; c < 32; ++c) {
        for (uint32_t lag = 0; lag < lags; ++lag, ++i) {
            halves(pick_l1 + ((i >> 5) * lags + lag) * bf16_tile + row_at<2>(i & 31, c >> 4))[c & 15] = 0x3F80;
        }
    }
    cb_push_back(cb_pick, lags * lags);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_saved, lags);
    cb_push_back(cb_taps, taps);
    const uint32_t at[2] = {words(pos_l1)[0], words(pos_l1 + line)[0]};

    cb_wait_front(cb_q, 1);
    cb_wait_front(cb_r, 1);
    const uint32_t q_l1 = get_read_ptr(cb_q), r_l1 = get_read_ptr(cb_r);
    for (uint32_t j = 0; j < 3; ++j) {
        const uint32_t h = 3 * g + j;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(q_l1 + row_at<2>(4 * j + d, f), q_out.get_noc_addr(d, row_at<2>(h, f)), bf16_row);
            }
        }
        noc_async_write(r_l1 + row_at<2>(j, 0), r_out.get_noc_addr(0, row_at<2>(h, 0)), bf16_row);
    }
    if (g == 7) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(zeros_l1, q_out.get_noc_addr(d, row_at<2>(24, f)), 8 * bf16_row);
            }
        }
        noc_async_write(zeros_l1, r_out.get_noc_addr(0, row_at<2>(24, 0)), 8 * bf16_row);
        noc_async_write(zeros_l1, r_out.get_noc_addr(0, row_at<2>(0, 1)), bf16_face);
        noc_async_write(zeros_l1, r_out.get_noc_addr(0, row_at<2>(16, 1)), bf16_face);
    }

    cb_wait_front(cb_kv, 1);
    const uint32_t kv_l1 = get_read_ptr(cb_kv);
    const uint32_t page_k = (g * cache_rows + at[0] / 32) * 4, page_v = (g * cache_rows + at[1] / 32) * 4;
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_write(kv_l1 + row_at<2>(d, f), k.get_noc_addr(page_k + d, row_at<2>(at[0] % 32, f)), bf16_row);
            noc_async_write(kv_l1 + row_at<2>(4 + d, f), v.get_noc_addr(page_v + d, row_at<2>(at[1] % 32, f)), bf16_row);
        }
    }

    cb_wait_front(cb_moved, lags);
    const uint32_t moved_l1 = get_read_ptr(cb_moved);
    for (uint32_t w = 0; w < 2; ++w) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t t = 0; t < lags; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(moved_l1 + tile_row(w, d, t, f), store_row(w, d, t, f), f32_row);
                }
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_q, 1);
    cb_pop_front(cb_r, 1);
    cb_pop_front(cb_kv, 1);
    cb_pop_front(cb_moved, lags);
}
