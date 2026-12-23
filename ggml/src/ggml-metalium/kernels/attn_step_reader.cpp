// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the attn_step program (attn_step.cpp) for core `member` of K/V head g's group. Its blocks are the 32 cells of member, member + group,
// ... Few cores read what many need, a lot of small reads of one DRAM bank take longer than the K and V of a short chat:
//   - member 0 reads rows 3 g .. 3 g + 2 of q and r, makes them rows 0 .. 2 of BFLOAT16 tiles and broadcasts those to its group;
//   - the distances and mask values of a member's blocks, the same in all groups, come in windows: the member of group n % groups reads window n
//     and sends it to the other groups' (feed). A window for each group is held; each core tells the feeder when it is done with a window whose
//     place a later one takes.
// Then, without the blocks whose cells are all masked, a batch at a time:
// K (the writer reads V over the other NoC, told the blocks through cb_work), w's rows by the cells' distances (zero past w's rows), the mask values in the heads' rows (-inf as -1e30), and a word for the
// compute kernel: the blocks | a bias << 8 | a mask << 9; 0 ends. The last `batches` batches are in flight while the compute kernel works.
// Named compile args: group, groups, batch, batches, window, q_elem, r_elem, w_elem, mask_elem (bytes a value), ids_tiles, q_sem, meta_sem, free_sem.
// Compile args: the accessors. Common runtime args: the addresses of q, r, w, the distances, the mask and K; w's rows, the blocks in use, the
// blocks of the cache. Runtime args: g, member; three rectangles of the group's cores (x0, y0, x1, y1, the cores beside the sender, 0 for none);
// the coordinates of this member in each group.

namespace {

constexpr uint32_t line = 64;   // a DRAM read's alignment
constexpr uint32_t bf16_tile = 2048, bf16_face = 512, bf16_row = 32;

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }
inline volatile tt_l1_ptr uint16_t* halves(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1); }

// BFLOAT16 of FLOAT32 bits, round to nearest even
inline uint32_t to_bf16(uint32_t f) { return (f + 0x7FFFu + ((f >> 16) & 1u)) >> 16; }

// 16 values as a BFLOAT16 face row; there after the next barrier (a word loop takes longer than the NoC)
template <uint32_t elem>
inline void copy_row(uint32_t dst, uint32_t src) {
    if constexpr (elem == 2) {
        noc_async_read(get_noc_addr(src), dst, bf16_row);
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
    constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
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
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), 1024 * q_elem);
    const auto r = TensorAccessor(r_args, get_common_arg_val<uint32_t>(1), 1024 * r_elem);
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), 1024 * w_elem);
    const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(3), 4096);   // ROW_MAJOR: page 0 alone, whatever its size
    const auto mask = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(4), 1024 * mask_elem);
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(5), bf16_tile);
    const uint32_t w_rows = get_common_arg_val<uint32_t>(6);
    const uint32_t used = get_common_arg_val<uint32_t>(7), capacity = get_common_arg_val<uint32_t>(8);
    const uint32_t g = get_arg_val<uint32_t>(0), member = get_arg_val<uint32_t>(1);
    constexpr uint32_t rects_arg = 2, peers_arg = rects_arg + 3 * 5;
    const uint32_t q_sem = get_semaphore(get_named_compile_time_arg_val("q_sem"));
    auto meta_sem = [](uint32_t from) { return get_semaphore(get_named_compile_time_arg_val("meta_sem") + from); };   // the windows a group sent
    const uint32_t free_sem = get_semaphore(get_named_compile_time_arg_val("free_sem"));
    auto peer = [](uint32_t of, uint32_t l1) { return get_noc_addr(get_arg_val<uint32_t>(peers_arg + 2 * of), get_arg_val<uint32_t>(peers_arg + 2 * of + 1), l1); };

    constexpr uint32_t cb_q = 0, cb_k = 1, cb_bias = 3, cb_mask = 4, cb_zero = 5, cb_ones = 6, cb_info = 7, cb_scratch = 11, cb_work = 14;
    constexpr uint32_t trid_meta = batches + 1, trid_w = batches + 2;   // 1 .. batches: a batch's K and V
    constexpr uint32_t w_tile = 1024 * w_elem;
    const uint32_t scratch = (get_write_ptr(cb_scratch) + line - 1) & ~(line - 1);
    const uint32_t meta_l1 = scratch;                          // a window for each group; a block: 32 distances, the mask values' two face rows, 64 B each
    const uint32_t w_l1 = meta_l1 + groups * window * 256;         // two tiles a block of the batch
    const uint32_t rows_l1 = w_l1 + batch * 2 * w_tile;        // the lines around q's and r's face rows
    const uint32_t k_l1 = get_write_ptr(cb_k), bias_l1 = get_write_ptr(cb_bias), mask_l1 = get_write_ptr(cb_mask);
    const uint32_t info_l1 = get_write_ptr(cb_info);

    reset_noc_trid_barrier_counter();

    // windows of the core's blocks
    const uint32_t blocks_all = used > member ? (used - member + group - 1) / group : 0, windows = (blocks_all + window - 1) / window;
    auto blocks_of = [&](uint32_t n) { return blocks_all - n * window < window ? blocks_all - n * window : window; };
    auto window_l1 = [&](uint32_t n) { return meta_l1 + n % groups * window * 256; };
    auto read_window = [&](uint32_t n) {
        noc_async_read_set_trid(trid_meta);
        for (uint32_t i = 0; i < blocks_of(n); ++i) {
            const uint32_t b = member + (n * window + i) * group, dst = window_l1(n) + i * 256;
            if constexpr (ids_tiles) {
                noc_async_read(ids.get_noc_addr(b, 0), dst, 64);
                noc_async_read(ids.get_noc_addr(b, 1024), dst + 64, 64);
            } else {
                noc_async_read(ids.get_noc_addr(0, b * 128), dst, 128);
            }
            noc_async_read(mask.get_noc_addr(b, 0), dst + 128, 64);
            noc_async_read(mask.get_noc_addr(b, 256 * mask_elem), dst + 192, 64);
        }
        noc_async_read_set_trid(0);
    };
    auto send_window = [&](uint32_t n) {
        for (uint32_t p = 0; p < groups; ++p) {
            if (p != g) {
                noc_async_write(window_l1(n), peer(p, window_l1(n)), blocks_of(n) * 256);
            }
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < groups; ++p) {
            if (p != g) {
                noc_semaphore_inc(peer(p, meta_sem(g)), 1);
            }
        }
    };
    uint32_t feed = g, left = 0;   // the next window this core has to send, the windows it is done with
    // sends window `feed` once every core is done with the one in its place
    auto try_feed = [&]() {
        if (feed >= windows || (feed >= groups && left + groups <= feed)) {
            return;
        }
        invalidate_l1_cache();
        if (words(free_sem)[0] < feed / groups * (groups - 1)) {
            return;
        }
        read_window(feed);
        noc_async_read_barrier_with_trid(trid_meta);
        send_window(feed);
        feed += groups;
    };

    auto line_of = [](uint32_t off) { return off & ~(line - 1); };
    const uint32_t q_l1 = get_write_ptr(cb_q);
    if (feed < windows) {
        read_window(feed);
    }
    if (member == 0) {
        for (uint32_t h = 0; h < 3; ++h) {
            for (uint32_t d = 0; d < 4; ++d) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(q.get_noc_addr(d, line_of(row_at<q_elem>(3 * g + h, f))), rows_l1 + (h * 8 + d * 2 + f) * line, line);
                }
            }
            noc_async_read(r.get_noc_addr(0, line_of(row_at<r_elem>(3 * g + h, 0))), rows_l1 + (24 + h) * line, line);
        }
        zero(q_l1, 5 * bf16_tile);
    }
    zero(bias_l1, batch * batches * bf16_tile);
    zero(mask_l1, batch * batches * bf16_tile);
    zero(get_write_ptr(cb_zero), bf16_tile);
    zero(get_write_ptr(cb_ones), bf16_tile);
    if (feed < windows) {
        noc_async_read_barrier_with_trid(trid_meta);
        send_window(feed);
        feed += groups;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < 32; ++i) {
        halves(get_write_ptr(cb_ones) + row_at<2>(i, 0))[0] = 0x3F80;
    }
    cb_push_back(cb_zero, 1);
    cb_push_back(cb_ones, 1);
    if (member == 0) {
        for (uint32_t h = 0; h < 3; ++h) {
            for (uint32_t i = 0; i < 8; ++i) {
                copy_row<q_elem>(q_l1 + (i / 2) * bf16_tile + row_at<2>(h, i & 1),
                                 rows_l1 + (h * 8 + i) * line + (row_at<q_elem>(3 * g + h, i & 1) & (line - 1)));
            }
            copy_row<r_elem>(q_l1 + 4 * bf16_tile + row_at<2>(h, 0), rows_l1 + (24 + h) * line + (row_at<r_elem>(3 * g + h, 0) & (line - 1)));
        }
        noc_async_read_barrier();
        words(q_sem)[0] = 1;
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t at = rects_arg + 5 * i, cores = get_arg_val<uint32_t>(at + 4);
            if (cores != 0) {
                auto to = [&](uint32_t l1) {
                    return get_noc_multicast_addr(get_arg_val<uint32_t>(at), get_arg_val<uint32_t>(at + 1), get_arg_val<uint32_t>(at + 2),
                                                  get_arg_val<uint32_t>(at + 3), l1);
                };
                noc_async_write_multicast(q_l1, to(q_l1), 5 * bf16_tile, cores);
                noc_async_writes_flushed();
                noc_semaphore_set_multicast(q_sem, to(q_sem), cores);
            }
        }
        noc_async_write_barrier();
    } else {
        noc_semaphore_wait(words(q_sem), 1);
    }
    noc_semaphore_set(words(q_sem), 0);
    cb_push_back(cb_q, 5);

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
        cb_push_back(cb_bias, batch);
        cb_push_back(cb_mask, batch);
        cb_push_back(cb_info, 1);
        --in_flight;
    };

    auto enter_window = [&](uint32_t n) {
        const uint32_t from = n % groups;
        if (from == g) {
            while (feed <= n) {
                try_feed();
            }
            return;
        }
        invalidate_l1_cache();
        while (words(meta_sem(from))[0] < n / groups + 1) {
            try_feed();   // the other groups may wait for this core
            invalidate_l1_cache();
        }
    };
    auto leave_window = [&](uint32_t n) {
        left = n + 1;
        if (n + groups < windows && n % groups != g) {
            noc_semaphore_inc(peer(n % groups, free_sem), 1);
        }
        try_feed();
    };

    uint32_t next = 0, held = 0, current = 0;   // the core's next block, the end of the current window, the windows entered
    while (true) {
        uint32_t blocks[batch], meta[batch], n = 0;
        bool any_mask = false;
        while (n < batch) {
            if (next == held) {
                if (n > 0) {
                    break;   // a window's end also ends a batch: its distances are still in use
                }
                if (current > 0) {
                    leave_window(current - 1);
                }
                if (current == windows) {
                    break;
                }
                enter_window(current);
                held += blocks_of(current);
                ++current;
            }
            const uint32_t at = window_l1(current - 1) + (next - (current - 1) * window) * 256;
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

        cb_reserve_back(cb_work, 1);
        volatile tt_l1_ptr uint32_t* work = words(get_write_ptr(cb_work));
        work[0] = n;
        for (uint32_t i = 0; i < n; ++i) {
            work[1 + i] = (g * capacity + blocks[i]) * 4;
        }
        cb_push_back(cb_work, 1);

        // K as [4 value columns][batch], the order of a product over the values
        cb_reserve_back(cb_k, 4 * batch * (in_flight + 1));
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
                        zero(out, bf16_row);
                    } else if (w_page[i] == scattered) {
                        copy_row<w_elem>(out, src + c * line + (row_at<w_elem>(p % 32, 0) & (line - 1)));
                    } else {
                        copy_row<w_elem>(out, src + (p / 32 - w_page[i]) * w_tile + row_at<w_elem>(p % 32, 0));
                    }
                }
            }
            noc_async_read_barrier_with_trid(trid_w);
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
    cb_reserve_back(cb_work, 1);
    words(get_write_ptr(cb_work))[0] = 0;
    cb_push_back(cb_work, 1);
    while (in_flight > 0) {
        finish_oldest();
    }
    while (feed < windows) {
        try_feed();
    }
    noc_async_read_set_trid(0);
    for (uint32_t p = 0; p < groups; ++p) {
        noc_semaphore_set(words(meta_sem(p)), 0);
    }
    noc_semaphore_set(words(free_sem), 0);
    noc_async_atomic_barrier();
    cb_reserve_back(cb_info, 1);
    words(info_l1 + slot * 64)[0] = 0;
    cb_push_back(cb_info, 1);
}
