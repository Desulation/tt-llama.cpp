// SPDX-License-Identifier: MIT

#pragma once

// Where each GGUF record of a MoE layer's expert stacks sits in the packed weights ttnn::experimental::moe_compute reads
// (prepare_w2_gguf_tensor_for_moe_compute, prepare_w0_w1_gguf_tensor_for_moe_compute): bank by bank, expert by expert, a
// slice holding the bank's N tiles, each its K groups in order. A give-back reads the map the other way. The numbers come
// from tt-metal's own layout (expert_rows_host::GgufRecordLayout, shard_layouts). Pure C++: the no-device test builds it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

struct ggml_metalium_moe_records_layout {
    std::vector<std::array<uint32_t, 2>> shards;   // per bank: first N tile (gate/up: column), N tiles held (gate/up: 2 a column)
    uint32_t experts       = 0;
    uint32_t k_groups      = 0;   // records an N tile
    uint32_t record_bytes  = 0;
    uint32_t record_stride = 0;
    uint32_t slice_bytes   = 0;   // an expert's bytes in a bank
    bool gate_up           = false;   // local tile n is the gate (n even) or the up (n odd) of column first + n / 2
};

// f(size_t packed_byte, uint32_t expert, bool up, uint32_t n_tile, uint32_t group) for every record.
template <typename F>
void ggml_metalium_moe_records_each(const ggml_metalium_moe_records_layout & layout, F && f)
{
    for (size_t bank = 0; bank < layout.shards.size(); ++bank) {
        const auto [first, tiles] = layout.shards[bank];
        for (uint32_t expert = 0; expert < layout.experts; ++expert) {
            const size_t slice = (bank * layout.experts + expert) * layout.slice_bytes;
            for (uint32_t n = 0; n < tiles; ++n) {
                const bool up = layout.gate_up && n % 2 != 0;
                const uint32_t n_tile = first + (layout.gate_up ? n / 2 : n);
                for (uint32_t group = 0; group < layout.k_groups; ++group) {
                    f(slice + (size_t(n) * layout.k_groups + group) * layout.record_stride, expert, up, n_tile, group);
                }
            }
        }
    }
}

// The index of a record in a from_gguf tensor of `n_tiles` N tiles, whose pages hold `records_per_page` K groups of one N tile.
inline size_t ggml_metalium_moe_source_record(uint32_t n_tiles, uint32_t records_per_page, uint32_t n_tile, uint32_t group)
{
    return (size_t(group / records_per_page) * n_tiles + n_tile) * records_per_page + group % records_per_page;
}

// The tokens of the next try of a call that did not build: half of them in whole 32s, or nullopt at 32 or fewer.
inline std::optional<uint32_t> ggml_metalium_moe_smaller_call(uint32_t tokens)
{
    if (tokens <= 32) {
        return std::nullopt;
    }
    return std::max<uint32_t>(32, tokens / 2 / 32 * 32);
}
