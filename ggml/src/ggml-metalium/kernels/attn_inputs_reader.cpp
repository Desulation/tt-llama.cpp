// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the attn_inputs program (attn_inputs.cpp) for K/V head g: the token's raw k and v (128 channels each), q and r of the query heads
// 3 g .. 3 g + 2 with their scales, laid in rows as attn_inputs_compute.cpp says; in a whole-context layer the head's dynamic taps and tau as FP32
// words. The rows a tile does not use are left as they are: nothing reads them.
// Named compile args: x_elem, q_elem, r_elem, scale_q_elem, scale_r_elem, dyn_elem, tau_elem (bytes a value), whole.
// Compile args: the accessors. Common runtime args: the addresses of k, v, q, r, scale_q, scale_r, the dynamic taps of k and v, tau. Runtime args: g.

namespace {

constexpr uint32_t line = 64;   // a DRAM read's alignment

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }
inline volatile tt_l1_ptr uint16_t* halves(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1); }

// the byte offset of row r in the left or right faces of a tile
template <uint32_t elem>
constexpr uint32_t row_at(uint32_t r, uint32_t right) { return ((r >> 4) * 2 + right) * 256 * elem + (r & 15) * 16 * elem; }

// value i of a line as FP32 bits
template <uint32_t elem>
inline uint32_t value(uint32_t src, uint32_t i) {
    if constexpr (elem == 4) {
        return words(src)[i];
    } else {
        return static_cast<uint32_t>(halves(src)[i]) << 16;
    }
}

// Face rows (16 values) read into lines of their own, then copied to their places in L1: their places differ from the pages' offsets modulo a line.
struct rows_t {
    uint32_t scratch, count = 0;
    uint32_t from[72], to[72];

    template <uint32_t elem, typename Accessor>
    void read(const Accessor& a, uint32_t page, uint32_t offset, uint32_t dst) {
        const uint32_t l1 = scratch + count * line;
        noc_async_read(a.get_noc_addr(page, offset & ~(line - 1)), l1, line);
        from[count] = l1 + (offset & (line - 1));
        to[count++] = dst;
    }
    template <uint32_t elem>
    void copy(uint32_t first, uint32_t last) const {
        noc_async_read_one_packet_set_state(get_noc_addr(from[first]), 16 * elem);
        for (uint32_t i = first; i < last; ++i) {
            noc_async_read_one_packet_with_state(from[i], to[i]);
        }
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t x_elem = get_named_compile_time_arg_val("x_elem"), q_elem = get_named_compile_time_arg_val("q_elem");
    constexpr uint32_t r_elem = get_named_compile_time_arg_val("r_elem"), dyn_elem = get_named_compile_time_arg_val("dyn_elem");
    constexpr uint32_t scale_q_elem = get_named_compile_time_arg_val("scale_q_elem"), scale_r_elem = get_named_compile_time_arg_val("scale_r_elem");
    constexpr uint32_t tau_elem = get_named_compile_time_arg_val("tau_elem");
    constexpr bool whole = get_named_compile_time_arg_val("whole") == 1;
    constexpr auto k_args = TensorAccessorArgs<0>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto scale_q_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto scale_r_args = TensorAccessorArgs<scale_q_args.next_compile_time_args_offset()>();
    constexpr auto dyn_k_args = TensorAccessorArgs<scale_r_args.next_compile_time_args_offset()>();
    constexpr auto dyn_v_args = TensorAccessorArgs<dyn_k_args.next_compile_time_args_offset()>();
    constexpr auto tau_args = TensorAccessorArgs<dyn_v_args.next_compile_time_args_offset()>();
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(0), 1024 * x_elem);
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(1), 1024 * x_elem);
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(2), 1024 * q_elem);
    const auto r = TensorAccessor(r_args, get_common_arg_val<uint32_t>(3), 1024 * r_elem);
    const auto scale_q = TensorAccessor(scale_q_args, get_common_arg_val<uint32_t>(4), 1024 * scale_q_elem);
    const auto scale_r = TensorAccessor(scale_r_args, get_common_arg_val<uint32_t>(5), 1024 * scale_r_elem);
    const auto dyn_k = TensorAccessor(dyn_k_args, get_common_arg_val<uint32_t>(6), 1024 * dyn_elem);
    const auto dyn_v = TensorAccessor(dyn_v_args, get_common_arg_val<uint32_t>(7), 1024 * dyn_elem);
    const auto tau = TensorAccessor(tau_args, get_common_arg_val<uint32_t>(8), 1024 * tau_elem);
    const uint32_t g = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_q = 4, cb_scale_q = 5, cb_r = 6, cb_scale_r = 7, cb_scalars = 8, cb_scratch = 9;

    rows_t rows{get_write_ptr(cb_scratch)};
    const uint32_t x_l1 = get_write_ptr(cb_x), q_l1 = get_write_ptr(cb_q), scale_q_l1 = get_write_ptr(cb_scale_q);
    const uint32_t r_l1 = get_write_ptr(cb_r), scale_r_l1 = get_write_ptr(cb_scale_r), scalars_l1 = get_write_ptr(cb_scalars);
    const uint32_t dyn_l1 = rows.scratch + 70 * line;   // past the 70 face rows

    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t f = 0; f < 2; ++f) {
            rows.read<x_elem>(k, 4 * g + d, row_at<x_elem>(0, f), x_l1 + row_at<x_elem>(d, f));
            rows.read<x_elem>(v, 4 * g + d, row_at<x_elem>(0, f), x_l1 + row_at<x_elem>(4 + d, f));
        }
    }
    const uint32_t x_rows = rows.count;
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                rows.read<q_elem>(q, 4 * (3 * g + j) + d, row_at<q_elem>(0, f), q_l1 + row_at<q_elem>(4 * j + d, f));
            }
        }
    }
    const uint32_t q_rows = rows.count;
    for (uint32_t j = 0; j < 3; ++j) {
        const uint32_t h = 3 * g + j;
        rows.read<r_elem>(r, h / 2, row_at<r_elem>(0, h & 1), r_l1 + row_at<r_elem>(j, 0));
    }
    const uint32_t r_rows = rows.count;
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                rows.read<scale_q_elem>(scale_q, d, row_at<scale_q_elem>(3 * g + j, f), scale_q_l1 + row_at<scale_q_elem>(4 * j + d, f));
            }
        }
    }
    const uint32_t scale_q_rows = rows.count;
    for (uint32_t j = 0; j < 3; ++j) {
        rows.read<scale_r_elem>(scale_r, 0, row_at<scale_r_elem>(3 * g + j, 0), scale_r_l1 + row_at<scale_r_elem>(j, 0));
    }
    if constexpr (whole) {
        const uint32_t face = (g >> 2) * 256 * dyn_elem;   // the head's 4 taps are values 4 g .. 4 g + 3
        noc_async_read(dyn_k.get_noc_addr(0, face), dyn_l1, line);
        noc_async_read(dyn_v.get_noc_addr(0, face), dyn_l1 + line, line);
        noc_async_read(tau.get_noc_addr(0, 0), dyn_l1 + 2 * line, line);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    rows.copy<q_elem>(x_rows, q_rows);
    rows.copy<r_elem>(q_rows, r_rows);
    rows.copy<scale_q_elem>(r_rows, scale_q_rows);
    rows.copy<scale_r_elem>(scale_q_rows, rows.count);
    rows.copy<x_elem>(0, x_rows);
    if constexpr (whole) {
        words(scalars_l1)[0] = value<tau_elem>(dyn_l1 + 2 * line, 0);
        for (uint32_t i = 0; i < 4; ++i) {
            words(scalars_l1)[1 + i] = value<dyn_elem>(dyn_l1, (4 * g & 15) + i);
            words(scalars_l1)[5 + i] = value<dyn_elem>(dyn_l1 + line, (4 * g & 15) + i);
        }
        cb_push_back(cb_scalars, 1);
    }
    noc_async_read_barrier();
    for (uint32_t cb : {cb_q, cb_scale_q, cb_r, cb_scale_r, cb_x}) {
        cb_push_back(cb, 1);
    }
}
