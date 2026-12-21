// SPDX-License-Identifier: MIT

#include <cstdint>

// Writer of the depth_mix_rows program (depth_mix_rows.cpp): per block b of the core, per query group, per tile column c,
// per query j of the group, the compute's tile to page b * wt + c of output j.
// Named compile args: nq, wt, jg, o_bytes. Compile args: the first output's accessor (every output has its layout).
// Runtime args: T, m, n, the nq outputs' addresses.

void kernel_main() {
    constexpr uint32_t nq = get_named_compile_time_arg_val("nq");
    constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
    constexpr uint32_t jg = get_named_compile_time_arg_val("jg");
    constexpr uint32_t o_bytes = get_named_compile_time_arg_val("o_bytes");
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = 16;
    const uint32_t T = get_arg_val<uint32_t>(0), m = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    const uint32_t nb = (T + 31) / 32;

    for (uint32_t b = m; b < nb; b += n) {
        for (uint32_t g0 = 0; g0 < nq; g0 += jg) {
            const uint32_t gn = nq - g0 < jg ? nq - g0 : jg;
            for (uint32_t c = 0; c < wt; ++c) {
                for (uint32_t jj = 0; jj < gn; ++jj) {
                    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3 + g0 + jj), o_bytes);
                    cb_wait_front(cb_out, 1);
                    noc_async_write_page(b * wt + c, out, get_read_ptr(cb_out));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 1);
                }
            }
        }
    }
    noc_async_write_barrier();
}
