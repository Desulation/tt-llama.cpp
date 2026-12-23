// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the qkvr_rows program (qkvr_rows.cpp): the tiles of unit u of the core's run to pages u cols .. u cols + cols - 1.
// Named compile args: cols. Compile args: the output's accessor. Common runtime args: its address. Runtime args: the first unit, the units.

void kernel_main() {
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t tile_bytes = 2048;   // BFLOAT16
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < first + count; ++u) {
        cb_wait_front(cb_out, cols);
        for (uint32_t j = 0; j < cols; ++j) {
            noc_async_write_page(u * cols + j, out, get_read_ptr(cb_out) + j * tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, cols);
    }
    noc_async_write_barrier();
}
