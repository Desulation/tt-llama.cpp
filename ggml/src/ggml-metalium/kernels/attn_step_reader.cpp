// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the attn_step program (attn_step.cpp) for core `member` of K/V head g's group. Once: rows 3 g .. 3 g + 2 of q and r as rows 0 .. 2
// of BFLOAT16 tiles. Then its blocks of 32 cells member, member + group, ..., without those whose cells are all masked, a batch at a time:
// K and V, w's rows by the cells' distances (zero past w's rows), the mask values in the heads' rows (-inf as -1e30), and a word for the
// compute kernel: the blocks | a bias << 8 | a mask << 9; 0 ends. The last `batches` batches are in flight while the compute kernel works.
// Named compile args: group, batch, batches, window, q_elem, r_elem, w_elem, mask_elem (bytes a value), ids_tiles. Compile args: the accessors.
// Common runtime args: the addresses of q, r, w, the distances, the mask, K and V; w's rows, the blocks in use, the blocks of the cache.
// Runtime args: g, member.

namespace {

constexpr uint32_t line = 64;   // a DRAM read's alignment
constexpr uint32_t bf16_tile = 2048, bf16_face = 512, bf16_row = 32;

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }
inline volatile tt_l1_ptr uint16_t* halves(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1); }

// BFLOAT16 of FLOAT32 bits, round to nearest even
inline uint32_t to_bf16(uint32_t f) { return (f + 0x7FFFu + ((f >> 16) & 1u)) >> 16; }

// 16 values as a BFLOAT16 face row
template <uint32_t elem>
inline void copy_row(uint32_t dst, uint32_t src) {
    if constexpr (elem == 2) {
        for (uint32_t i = 0; i < 8; ++i) {
            words(dst)[i] = words(src)[i];
        }
    } else {
        for (uint32_t i = 0; i < 8; ++i) {
            words(dst)[i] = to_bf16(words(src)[2 * i]) | (to_bf16(words(src)[2 * i + 1]) << 16);
        }
    }
}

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
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t batches = get_named_compile_time_arg_val("batches");
    constexpr uint32_t window = get_named_compile_time_arg_val("window");
    constexpr uint32_t q_elem = get_named_compile_time_arg_val("q_elem");
    constexpr uint32_t r_elem = get_named_compile_time_arg_val("r_elem");
    constexpr uint32_t w_elem = get_named_compile_time_arg_val("w_elem");
    constexpr uint32_t mask_elem = get_named_compile_time_arg_val("mask_elem");
    constexpr bool ids_tiles = get_named_compile_time_arg_val("ids_tiles") == 1;
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), 1024 * q_elem);
    const auto r = TensorAccessor(r_args, get_common_arg_val<uint32_t>(1), 1024 * r_elem);
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), 1024 * w_elem);
    const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(3), 4096);   // ROW_MAJOR: page 0 alone, whatever its size
    const auto mask = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(4), 1024 * mask_elem);
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(5), bf16_tile);
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(6), bf16_tile);
    const uint32_t w_rows = get_common_arg_val<uint32_t>(7);
    const uint32_t used = get_common_arg_val<uint32_t>(8), capacity = get_common_arg_val<uint32_t>(9);
    const uint32_t g = get_arg_val<uint32_t>(0), member = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_bias = 3, cb_mask = 4, cb_zero = 5, cb_ones = 6, cb_info = 7, cb_scratch = 11;
    constexpr uint32_t trid_meta = batches + 1, trid_w = batches + 2;   // 1 .. batches: a batch's K and V
    constexpr uint32_t w_tile = 1024 * w_elem;
    const uint32_t scratch = (get_write_ptr(cb_scratch) + line - 1) & ~(line - 1);
    const uint32_t meta_l1 = scratch;                          // a block: 32 distances, the mask values' two face rows, 64 B each
    const uint32_t w_l1 = meta_l1 + window * 256;              // two tiles a block of the batch
    const uint32_t rows_l1 = w_l1 + batch * 2 * w_tile;        // the lines around q's and r's face rows
    const uint32_t k_l1 = get_write_ptr(cb_k), v_l1 = get_write_ptr(cb_v), bias_l1 = get_write_ptr(cb_bias), mask_l1 = get_write_ptr(cb_mask);
    const uint32_t info_l1 = get_write_ptr(cb_info);

    reset_noc_trid_barrier_counter();

    // the distances and mask values of the core's blocks [first, first + window)
    uint32_t held = 0;   // blocks before the window's end
    auto read_window = [&](uint32_t first) {
        noc_async_read_set_trid(trid_meta);
        held = first;
        for (uint32_t i = 0; i < window; ++i) {
            const uint32_t b = member + (first + i) * group, dst = meta_l1 + i * 256;
            if (b >= used) {
                break;
            }
            if constexpr (ids_tiles) {
                noc_async_read(ids.get_noc_addr(b, 0), dst, 64);
                noc_async_read(ids.get_noc_addr(b, 1024), dst + 64, 64);
            } else {
                noc_async_read(ids.get_noc_addr(0, b * 128), dst, 128);
            }
            noc_async_read(mask.get_noc_addr(b, 0), dst + 128, 64);
            noc_async_read(mask.get_noc_addr(b, 256 * mask_elem), dst + 192, 64);
            ++held;
        }
    };
    read_window(0);

    noc_async_read_set_trid(0);
    auto line_of = [](uint32_t off) { return off & ~(line - 1); };
    for (uint32_t h = 0; h < 3; ++h) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(q.get_noc_addr(d, line_of(row_at<q_elem>(3 * g + h, f))), rows_l1 + (h * 8 + d * 2 + f) * line, line);
            }
        }
        noc_async_read(r.get_noc_addr(0, line_of(row_at<r_elem>(3 * g + h, 0))), rows_l1 + (24 + h) * line, line);
    }
    zero(get_write_ptr(cb_q), 5 * bf16_tile);
    zero(bias_l1, batch * batches * bf16_tile);
    zero(mask_l1, batch * batches * bf16_tile);
    zero(get_write_ptr(cb_zero), bf16_tile);
    zero(get_write_ptr(cb_ones), bf16_tile);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t q_l1 = get_write_ptr(cb_q);
    for (uint32_t h = 0; h < 3; ++h) {
        for (uint32_t i = 0; i < 8; ++i) {
            copy_row<q_elem>(q_l1 + (i / 2) * bf16_tile + row_at<2>(h, i & 1),
                             rows_l1 + (h * 8 + i) * line + (row_at<q_elem>(3 * g + h, i & 1) & (line - 1)));
        }
        copy_row<r_elem>(q_l1 + 4 * bf16_tile + row_at<2>(h, 0), rows_l1 + (24 + h) * line + (row_at<r_elem>(3 * g + h, 0) & (line - 1)));
    }
    for (uint32_t i = 0; i < 32; ++i) {
        halves(get_write_ptr(cb_ones) + row_at<2>(i, 0))[0] = 0x3F80;
    }
    cb_push_back(cb_q, 5);
    cb_push_back(cb_zero, 1);
    cb_push_back(cb_ones, 1);

    auto mask_bits = [&](uint32_t meta, uint32_t c) -> uint32_t {
        const uint32_t src = meta + 128 + (c >> 4) * 64;
        return mask_elem == 4 ? words(src)[c & 15] : static_cast<uint32_t>(halves(src)[c & 15]) << 16;
    };
    // -inf, or a value that stands for it (-1e30 in BFLOAT16 or FLOAT32)
    auto masked = [](uint32_t bits) { return bits >= 0xF1490000u; };

    uint32_t slot = 0, in_flight = 0;   // the next batch's place in the buffers, the batches read into those before it
    auto finish_oldest = [&]() {
        const uint32_t oldest = (slot + batches - in_flight) % batches;
        noc_async_read_barrier_with_trid(oldest + 1);
        cb_push_back(cb_k, 4 * batch);
        cb_push_back(cb_v, 4 * batch);
        cb_push_back(cb_bias, batch);
        cb_push_back(cb_mask, batch);
        cb_push_back(cb_info, 1);
        --in_flight;
    };

    uint32_t next = 0, first = 0;   // the core's next block, the first of the window
    noc_async_read_barrier_with_trid(trid_meta);
    while (true) {
        uint32_t blocks[batch], meta[batch], n = 0;
        bool any_mask = false;
        while (n < batch) {
            if (next == held) {
                if (member + next * group >= used || n > 0) {
                    break;   // a window's end also ends a batch: its distances are still in use
                }
                first = next;
                read_window(first);
                noc_async_read_barrier_with_trid(trid_meta);
            }
            const uint32_t at = meta_l1 + (next - first) * 256;
            bool live = false, some = false;
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t bits = mask_bits(at, c);
                live |= !masked(bits);
                some |= bits != 0;
            }
            if (live) {
                blocks[n] = member + next * group;
                meta[n++] = at;
                any_mask |= some;
            }
            ++next;
        }
        if (n == 0) {
            break;
        }

        // K as [4 value columns][batch], the order of a product over the values; V as [batch][4]
        cb_reserve_back(cb_k, 4 * batch * (in_flight + 1));
        cb_reserve_back(cb_v, 4 * batch * (in_flight + 1));
        cb_reserve_back(cb_bias, batch * (in_flight + 1));
        cb_reserve_back(cb_mask, batch * (in_flight + 1));
        cb_reserve_back(cb_info, in_flight + 1);
        noc_async_read_set_trid(slot + 1);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t page = (g * capacity + blocks[i]) * 4;
            for (uint32_t d = 0; d < 4; ++d) {
                noc_async_read_page(page + d, k, k_l1 + (slot * 4 * batch + d * batch + i) * bf16_tile);
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t page = (g * capacity + blocks[i]) * 4;
            for (uint32_t d = 0; d < 4; ++d) {
                noc_async_read_page(page + d, v, v_l1 + (slot * 4 * batch + i * 4 + d) * bf16_tile);
            }
        }

        // w's rows: neighbouring distances lie in one or two of its tiles, whose left faces are read whole; others row by row
        noc_async_read_set_trid(trid_w);
        bool any_bias = false;
        uint32_t w_page[batch];
        constexpr uint32_t scattered = ~0u;
        for (uint32_t i = 0; i < n; ++i) {
            volatile tt_l1_ptr uint32_t* distance = words(meta[i]);
            uint32_t low = ~0u, high = 0;
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t p = distance[c];
                if (p < w_rows) {
                    low = p < low ? p : low;
                    high = p > high ? p : high;
                }
            }
            w_page[i] = low / 32;
            if (low == ~0u) {
                continue;
            }
            any_bias = true;
            const uint32_t dst = w_l1 + i * 2 * w_tile;
            if (high / 32 - low / 32 < 2) {
                for (uint32_t j = low / 32; j <= high / 32; ++j) {
                    noc_async_read(w.get_noc_addr(j, 0), dst + (j - low / 32) * w_tile, w_tile / 4);
                    noc_async_read(w.get_noc_addr(j, w_tile / 2), dst + (j - low / 32) * w_tile + w_tile / 2, w_tile / 4);
                }
            } else {
                w_page[i] = scattered;
                for (uint32_t c = 0; c < 32; ++c) {
                    if (distance[c] < w_rows) {
                        noc_async_read(w.get_noc_addr(distance[c] / 32, line_of(row_at<w_elem>(distance[c] % 32, 0))), dst + c * line, line);
                    }
                }
            }
        }
        if (any_bias) {
            noc_async_read_barrier_with_trid(trid_w);
            for (uint32_t i = 0; i < n; ++i) {
                volatile tt_l1_ptr uint32_t* distance = words(meta[i]);
                const uint32_t src = w_l1 + i * 2 * w_tile, dst = bias_l1 + (slot * batch + i) * bf16_tile;
                for (uint32_t c = 0; c < 32; ++c) {
                    const uint32_t p = distance[c], out = dst + row_at<2>(c, 0);
                    if (p >= w_rows) {
                        for (uint32_t j = 0; j < 8; ++j) {
                            words(out)[j] = 0;
                        }
                    } else if (w_page[i] == scattered) {
                        copy_row<w_elem>(out, src + c * line + (row_at<w_elem>(p % 32, 0) & (line - 1)));
                    } else {
                        copy_row<w_elem>(out, src + (p / 32 - w_page[i]) * w_tile + row_at<w_elem>(p % 32, 0));
                    }
                }
            }
        }
        if (any_mask) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t dst = mask_l1 + (slot * batch + i) * bf16_tile;
                for (uint32_t c = 0; c < 32; ++c) {
                    const uint32_t bits = mask_bits(meta[i], c);
                    const uint16_t value = masked(bits) ? 0xF14A : static_cast<uint16_t>(to_bf16(bits));
                    for (uint32_t h = 0; h < 3; ++h) {
                        halves(dst + row_at<2>(h, c >> 4))[c & 15] = value;
                    }
                }
            }
        }
        words(info_l1 + slot * 64)[0] = n | (any_bias ? 1u << 8 : 0u) | (any_mask ? 1u << 9 : 0u);
        slot = (slot + 1) % batches;
        if (++in_flight == batches) {
            finish_oldest();
        }
    }
    while (in_flight > 0) {
        finish_oldest();
    }
    noc_async_read_set_trid(0);
    cb_reserve_back(cb_info, 1);
    words(info_l1 + slot * 64)[0] = 0;
    cb_push_back(cb_info, 1);
}
