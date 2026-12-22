// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the short_conv_rows program (short_conv_rows.cpp): per column u of the core (u = m, m + n, ... below cols), per tile
// row r, the compute's tile to page r * cols + u.
// Named compile args: cols. Compile args: the output's accessor. Runtime args: its address, tile rows, m, n.

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t tile_bytes = 4096;   // FLOAT32
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t rows = get_arg_val<uint32_t>(1), m = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = m; u < cols; u += n) {
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(r * cols + u, out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
