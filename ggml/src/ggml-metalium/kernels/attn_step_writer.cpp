// SPDX-License-Identifier: MIT AND Apache-2.0
// The parts' layout is adapted from the decode attention kernel of Lottolabs Inkling-2-Mini-TT (attn_sdpa.cpp, Apache-2.0), changed to a
// fixed number of parts with the sink in a free row.

#include <cstdint>

// Writer of the attn_step program (attn_step.cpp) for core `member` of K/V head g's group. It reads V of the blocks the reader names
// (cb_work: the blocks, their first pages; 0 ends), the last `batches` batches in flight. The core's part (a maximum, a sum and a weighted V for
// each of 3 heads) goes to the group's member 0: the maxima to a table, the values to rows 4 member .. 4 member + 2 of the parts' two tile rows.
// Member 0 meanwhile puts the sink (score t, sum 1, V 0) in the free row 3, passes the gate rows on and clears the output pages; then it
// waits for all parts, hands them to the compute kernel in member order and writes the three heads as row 0 of pages 4 h .. 4 h + 3.
// Named compile args: group, max_group, batch, batches, t_elem, gate_elem (bytes a value), parts_sem. Compile args: the accessors of t, the gate, the output and V.
// Common runtime args: their addresses. Runtime args: g, member, member 0's coordinates.

namespace {

constexpr uint32_t line = 64;   // a DRAM read's alignment
constexpr uint32_t f32_tile = 4096, f32_face = 1024, f32_row = 64;
constexpr uint32_t minus_big = 0xF149F2CA;   // -1e30

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }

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
    reset_noc_trid_barrier_counter();   // before any read or write
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t max_group = get_named_compile_time_arg_val("max_group");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t batches = get_named_compile_time_arg_val("batches");
    constexpr uint32_t t_elem = get_named_compile_time_arg_val("t_elem");
    constexpr uint32_t gate_elem = get_named_compile_time_arg_val("gate_elem");
    constexpr uint32_t gate_tile = 1024 * gate_elem, gate_row = 16 * gate_elem;
    constexpr auto t_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto t = TensorAccessor(t_args, get_common_arg_val<uint32_t>(0), 1024 * t_elem);
    const auto gate = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(1), gate_tile);
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2), gate_tile);
    constexpr uint32_t v_tile = 2048;   // BFLOAT16
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(3), v_tile);
    const uint32_t g = get_arg_val<uint32_t>(0), member = get_arg_val<uint32_t>(1);
    const uint32_t to_x = get_arg_val<uint32_t>(2), to_y = get_arg_val<uint32_t>(3);
    const uint32_t sem = get_semaphore(get_named_compile_time_arg_val("parts_sem"));

    constexpr uint32_t cb_v = 2, cb_work = 14, cb_gate = 8, cb_maxima = 9, cb_parts = 10, cb_scratch = 12, cb_done = 13, cb_max = 17, cb_acc = 20, cb_out = 22;
    constexpr uint32_t rows = max_group / 8, acc_tiles = 5;
    const uint32_t table_l1 = (get_write_ptr(cb_scratch) + line - 1) & ~(line - 1);   // the parts' maxima, 16 B each; one address on all cores
    const uint32_t gate_l1 = table_l1 + max_group * 16, t_l1 = gate_l1 + 24 * line, page_l1 = t_l1 + 2 * line;
    const uint32_t parts_l1 = get_write_ptr(cb_parts), maxima_l1 = get_write_ptr(cb_maxima);
    // row r of part p, tile column c
    auto part_row = [&](uint32_t p, uint32_t r, uint32_t c, uint32_t right) {
        const uint32_t row = 4 * p + r;
        return parts_l1 + (row / 32 * acc_tiles + c) * f32_tile + row_at<4>(row % 32, right);
    };

    if (member == 0) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(t.get_noc_addr(0, f * 256 * t_elem), t_l1 + f * line, line);
        }
        for (uint32_t i = 0; i < 24; ++i) {
            noc_async_read(gate.get_noc_addr(12 * g + i / 2, (i & 1) * 256 * gate_elem), gate_l1 + i * line, line);
        }
        zero(page_l1, gate_tile);
        cb_reserve_back(cb_maxima, rows);
        cb_reserve_back(cb_parts, rows * acc_tiles);
        cb_reserve_back(cb_gate, 4);
        for (uint32_t c = 0; c < acc_tiles; ++c) {
            for (uint32_t f = 0; f < 2; ++f) {
                zero(part_row(0, 3, c, f), f32_row);
                for (uint32_t p = group; p < max_group; ++p) {
                    zero(part_row(p, 0, c, f), 4 * f32_row);
                }
            }
        }
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t f = 0; f < 2; ++f) {
                for (uint32_t w = 0; w < 4 * 16; ++w) {
                    words(maxima_l1 + i * f32_tile + f * f32_face)[w] = minus_big;
                }
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        words(part_row(0, 3, 4, 0))[0] = 0x3F800000;
        const uint32_t gate_out = get_write_ptr(cb_gate);
        for (uint32_t h = 0; h < 3; ++h) {
            const uint32_t q = 3 * g + h, src = t_l1 + (q >> 4) * line;
            words(maxima_l1 + row_at<4>(h, 0))[3] = t_elem == 4
                ? words(src)[q & 15] : static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src)[q & 15]) << 16;
            for (uint32_t i = 0; i < 8; ++i) {
                volatile tt_l1_ptr uint32_t* from = words(gate_l1 + (h * 8 + i) * line);
                volatile tt_l1_ptr uint32_t* to = words(gate_out + (i / 2) * gate_tile + row_at<gate_elem>(h, i & 1));
                for (uint32_t w = 0; w < gate_row / 4; ++w) {
                    to[w] = from[w];
                }
            }
        }
        cb_push_back(cb_gate, 4);
        for (uint32_t i = 0; i < 12; ++i) {
            noc_async_write_page(12 * g + i, out, page_l1);
        }
    }

    const uint32_t v_l1 = get_write_ptr(cb_v);
    uint32_t slot = 0, in_flight = 0;   // the next batch's place in cb_v, the batches read into those before it
    auto finish_oldest = [&]() {
        noc_async_read_barrier_with_trid((slot + batches - in_flight) % batches + 1);
        cb_push_back(cb_v, 4 * batch);
        --in_flight;
    };
    while (true) {
        cb_wait_front(cb_work, 1);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* work = words(get_read_ptr(cb_work));
        const uint32_t n = work[0];
        if (n == 0) {
            break;
        }
        cb_reserve_back(cb_v, 4 * batch * (in_flight + 1));
        noc_async_read_set_trid(slot + 1);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t d = 0; d < 4; ++d) {
                noc_async_read_page(work[1 + i] + d, v, v_l1 + (slot * 4 * batch + i * 4 + d) * v_tile);
            }
        }
        cb_pop_front(cb_work, 1);
        slot = (slot + 1) % batches;
        if (++in_flight == batches) {
            finish_oldest();
        }
    }
    cb_pop_front(cb_work, 1);
    while (in_flight > 0) {
        finish_oldest();
    }
    noc_async_read_set_trid(0);

    cb_wait_front(cb_done, 1);
    invalidate_l1_cache();
    // the table's entry is laid out in this core's own table first, at the same place
    const uint32_t entry = table_l1 + member * 16;
    for (uint32_t h = 0; h < 3; ++h) {
        words(entry)[h] = words(get_read_ptr(cb_max) + row_at<4>(h, 0))[0];
    }
    if (member != 0) {
        noc_async_write(entry, get_noc_addr(to_x, to_y, entry), 16);
    }
    for (uint32_t c = 0; c < acc_tiles; ++c) {
        for (uint32_t f = 0; f < (c + 1 < acc_tiles ? 2u : 1u); ++f) {
            // row 3 as well, which the product reads with weight 0; member 0 has the sink there
            noc_async_write(get_read_ptr(cb_acc) + c * f32_tile + f * f32_face, get_noc_addr(to_x, to_y, part_row(member, 0, c, f)),
                            (member == 0 ? 3 : 4) * f32_row);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(to_x, to_y, sem), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_done, 1);
    if (member != 0) {
        return;
    }

    volatile tt_l1_ptr uint32_t* arrived = words(sem);
    noc_semaphore_wait(arrived, group);
    noc_semaphore_set(arrived, 0);
    invalidate_l1_cache();
    for (uint32_t p = 0; p < group; ++p) {
        const uint32_t col = 4 * p;
        for (uint32_t h = 0; h < 3; ++h) {
            words(maxima_l1 + col / 32 * f32_tile + row_at<4>(h, (col >> 4) & 1))[(col & 15) + h] = words(table_l1 + p * 16)[h];
        }
    }
    cb_push_back(cb_maxima, rows);
    cb_push_back(cb_parts, rows * acc_tiles);
    cb_wait_front(cb_out, 4);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t h = 0; h < 3; ++h) {
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_write(src + (i / 2) * gate_tile + row_at<gate_elem>(h, i & 1), out.get_noc_addr(12 * g + h * 4 + i / 2, (i & 1) * 256 * gate_elem),
                            gate_row);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4);
}
