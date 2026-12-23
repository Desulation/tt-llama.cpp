// SPDX-License-Identifier: MIT

#include <cstdint>

// Reader of the qkvr_rows program (qkvr_rows.cpp). For each unit of the core's run (qkvr_rows.hpp) its x tiles, its scale and its tau:
//   D a multiple of 32: head h, tile row r. The x tiles as they are, the rows past T zeroed; the scale's row h in row 0 of its
//     tiles; tau of the 32 tokens down column 0.
//   D = 16: token t. Each head's 16 values as row h of a zeroed tile; the scale's [H, D] plane, once for all units; tau[t] in
//     every row of column 0.
// What lies outside the values is zeroed: it enters the row sums, and a NaN there would reach the output (0 x NaN).
// Named compile args: H, D, scaled, has_tau, x_elem, s_elem, t_elem (bytes a value). Compile args: the accessors of x, the scale and tau.
// Common runtime args: their addresses, T. Runtime args: the first unit, the units.

namespace {

constexpr uint32_t block = 64;   // a DRAM read's alignment

// element (r, c) of a tile: faces of 16 x 16
constexpr uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

inline volatile tt_l1_ptr uint32_t* words(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }

inline void copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    for (uint32_t w = 0; w < bytes / 4; ++w) {
        words(dst)[w] = words(src)[w];
    }
}

void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, dst + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

// FLOAT32 bits of value i
template <uint32_t elem>
inline uint32_t bits(uint32_t l1, uint32_t i) {
    if constexpr (elem == 4) {
        return words(l1)[i];
    } else {
        return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1)[i]) << 16;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_named_compile_time_arg_val("H");
    constexpr uint32_t D = get_named_compile_time_arg_val("D");
    constexpr bool scaled = get_named_compile_time_arg_val("scaled") == 1;
    constexpr bool has_tau = get_named_compile_time_arg_val("has_tau") == 1;
    constexpr uint32_t x_elem = get_named_compile_time_arg_val("x_elem");
    constexpr uint32_t s_elem = get_named_compile_time_arg_val("s_elem");
    constexpr uint32_t t_elem = get_named_compile_time_arg_val("t_elem");
    constexpr bool head_major = D % 32 == 0;
    constexpr uint32_t cols = head_major ? D / 32 : 1, row_tiles = (H * D + 31) / 32;
    constexpr uint32_t x_bytes = 1024 * x_elem, s_bytes = 1024 * s_elem, t_bytes = 1024 * t_elem;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), x_bytes);
    const auto scale = TensorAccessor(s_args, get_common_arg_val<uint32_t>(1), s_bytes);
    const auto tau = TensorAccessor(t_args, get_common_arg_val<uint32_t>(2), t_bytes);
    const uint32_t T = get_common_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
    const uint32_t tile_rows = (T + 31) / 32;

    constexpr uint32_t cb_x = 0, cb_s = 1, cb_scratch = 3, cb_tau = 5;
    const uint32_t s_l1 = (get_write_ptr(cb_scratch) + block - 1) & ~(block - 1);
    const uint32_t tau_l1 = s_l1 + cols * s_bytes, rows_l1 = tau_l1 + 2 * block;

    if constexpr (scaled) {
        for (uint32_t j = 0; j < cols; ++j) {
            noc_async_read_page(j, scale, s_l1 + j * s_bytes);
        }
        if constexpr (!head_major) {
            cb_reserve_back(cb_s, 1);
            zero(get_write_ptr(cb_s), s_bytes);
        }
        noc_async_read_barrier();
        if constexpr (!head_major) {
            for (uint32_t h = 0; h < H; ++h) {
                copy(get_write_ptr(cb_s) + at(h, 0) * s_elem, s_l1 + at(h, 0) * s_elem, 16 * s_elem);
            }
            cb_push_back(cb_s, 1);
        }
    }

    uint32_t tau_page = ~0u;   // whose row 0 is staged
    // tau of the tokens [t0, t0 + 32) (step 1) or of t0 (step 0) down column 0, zeros past T
    auto push_tau = [&](uint32_t t0, uint32_t step) {
        if constexpr (has_tau) {
            if (t0 / 32 != tau_page) {
                tau_page = t0 / 32;
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(tau.get_noc_addr(tau_page, f * 256 * t_elem), tau_l1 + f * block, block);
                }
                noc_async_read_barrier();
            }
            cb_reserve_back(cb_tau, 1);
            volatile tt_l1_ptr uint32_t* out = words(get_write_ptr(cb_tau));
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t t = t0 + r * step, c = t % 32;
                out[at(r, 0)] = t < T ? bits<t_elem>(tau_l1 + (c >> 4) * block, c & 15) : 0;
            }
            cb_push_back(cb_tau, 1);
        }
    };

    for (uint32_t u = first; u < first + count; ++u) {
        cb_reserve_back(cb_x, cols);
        const uint32_t out = get_write_ptr(cb_x);
        if constexpr (head_major) {
            const uint32_t h = u / tile_rows, r = u % tile_rows;
            for (uint32_t j = 0; j < cols; ++j) {
                noc_async_read_page(r * row_tiles + h * cols + j, x, out + j * x_bytes);
            }
            noc_async_read_barrier();
            if (T - r * 32 < 32) {
                const uint32_t live = T - r * 32;
                for (uint32_t f = 0; f < 4 * cols; ++f) {
                    const uint32_t row0 = ((f >> 1) & 1) * 16, from = live > row0 ? live - row0 : 0;
                    if (from < 16) {
                        zero(out + (f * 256 + from * 16) * x_elem, (16 - from) * 16 * x_elem);
                    }
                }
                noc_async_read_barrier();
            }
            if constexpr (scaled) {
                cb_reserve_back(cb_s, cols);
                for (uint32_t j = 0; j < cols; ++j) {
                    for (uint32_t c = 0; c < 32; c += 16) {
                        copy(get_write_ptr(cb_s) + j * s_bytes + at(0, c) * s_elem, s_l1 + j * s_bytes + at(h, c) * s_elem, 16 * s_elem);
                    }
                }
                cb_push_back(cb_s, cols);
            }
            push_tau(r * 32, 1);
        } else {
            // the 64 B block around each head's face row
            auto value = [&](uint32_t h) { return at(u % 32, h * D % 32) * x_elem; };
            zero(out, x_bytes);
            for (uint32_t h = 0; h < H; ++h) {
                noc_async_read(x.get_noc_addr(u / 32 * row_tiles + h * D / 32, value(h) & ~(block - 1)), rows_l1 + h * block, block);
            }
            noc_async_read_barrier();
            for (uint32_t h = 0; h < H; ++h) {
                copy(out + at(h, 0) * x_elem, rows_l1 + h * block + (value(h) & (block - 1)), 16 * x_elem);
            }
            push_tau(u, 0);
        }
        cb_push_back(cb_x, cols);
    }
}
