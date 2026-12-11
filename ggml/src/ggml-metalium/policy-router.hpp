// SPDX-License-Identifier: MIT

#pragma once

#include "policy-ops.hpp"

#include <algorithm>
#include <cstdlib>

// ---------------------------------------------------------------------------------------------------------------
// Expert selection: the k-of-E pick of the MoE router (an ARGSORT read only through k-column prefix views, or TOP_K)
// and the full-order ARGSORT. ARGSORT and the one-column gather take no architecture; the other router-family members
// read the router_family path when GGML_METALIUM_ROUTER_WORMHOLE is unset (=1 / =0 is the A/B).
//
// Kernel bounds restated from tt-metal (ggml-metalium.cpp static_asserts the topk constants against the header it
// links): topk multi_core_min_width and min_dim_per_core; the topk select_program_factory (multi-core: power-of-two
// padded width in [8192, 65535), k <= 64, a core configuration from find_topk_core_config; BFLOAT16 or BFLOAT8_B rows);
// verify_single_core_cost; SORT_WT_THRESHOLD; GATHER_WT_THRESHOLD.
constexpr int64_t ggml_metalium_tile_side = 32;
constexpr int64_t ggml_metalium_topk_multi_core_min_width = 8192;
constexpr int64_t ggml_metalium_topk_min_width = 64;
constexpr int64_t ggml_metalium_topk_multi_core_max_k = 64;
// Workaround for a defect of tt-metal's topk multi-core factory, not a kernel bound: it returns the right ids for a row
// set of one tile row and wrong ids past it (the per-row merge across the local cores goes wrong once values span more
// than one core's chunk). The plan keeps the split to row sets known to work.
constexpr int64_t ggml_metalium_topk_multi_core_max_tile_rows = 1;
constexpr int64_t ggml_metalium_topk_uint16_index_limit = 65535;
// ttnn::topk's wide-row route (topk_large_indices): rows up to 2^19, k up to 2048 rounded to 16; at k <= 64 it takes the
// rows the multi-core program cannot (not a power of two, or past the UINT16 index limit) from a 4096-wide padded row.
constexpr int64_t ggml_metalium_topk_large_rows_max_width = int64_t{1} << 19;
constexpr int64_t ggml_metalium_topk_large_rows_max_k = 2048;
constexpr int64_t ggml_metalium_topk_large_rows_min_padded_width = 4096;
constexpr int64_t ggml_metalium_sort_single_core_tiles = 64;
constexpr int64_t ggml_metalium_sort_max_padded_width = int64_t{1} << 20;
constexpr int64_t ggml_metalium_gather_single_core_tiles = ggml_metalium_gather_single_pass_rows / ggml_metalium_tile_side;
constexpr int64_t ggml_metalium_bf16_tile_bytes = ggml_metalium_tile_side * ggml_metalium_tile_side * 2;
constexpr int64_t ggml_metalium_uint32_tile_bytes = ggml_metalium_tile_side * ggml_metalium_tile_side * 4;

// GGML_METALIUM_TOPK_IDS: off (default) sorts every row in full with ttnn::sort; 1 runs the pick through ttnn::topk
// where the graph reads only a prefix of the order, and for TOP_K; multicore also pads the row to the multi-core
// factory's width so one row is split over cores.
enum class ggml_metalium_topk_ids_mode {
    off,
    single_core,
    multi_core,
};

inline std::optional<ggml_metalium_topk_ids_mode> ggml_metalium_parse_topk_ids(std::string_view value)
{
    if (value == "multicore") {
        return ggml_metalium_topk_ids_mode::multi_core;
    }
    if (const std::optional<bool> on = ggml_metalium_parse_flag(value)) {
        return *on ? ggml_metalium_topk_ids_mode::single_core : ggml_metalium_topk_ids_mode::off;
    }
    return std::nullopt;
}

struct ggml_metalium_device_geometry {
    int64_t grid_x;
    int64_t grid_y;
    int64_t l1_bytes;
    int64_t dram_bytes;
    // ttnn::topk's wide-row route (Blackhole): the k largest of a BF16 row up to 2^19 wide, k up to 2048
    bool topk_large_rows = false;
};

constexpr ggml_metalium_device_geometry ggml_metalium_blackhole_p150_geometry{13, 10, 1572864, int64_t{32} << 30};
constexpr ggml_metalium_device_geometry ggml_metalium_wormhole_n150_geometry{8, 8, 1499136, int64_t{12} << 30};

using ggml_metalium_router_switch = ggml_metalium_arch_switch;

inline const char * ggml_metalium_router_arch_refusal(ggml_metalium_router_switch switch_setting, const ggml_metalium_admission & admission)
{
    if (ggml_metalium_arch_switch_on(switch_setting, ggml_metalium_arch_path::router_family, admission)) {
        return nullptr;
    }
    return switch_setting == ggml_metalium_arch_switch::off
        ? "TOP_K, FILL and the grouped router nodes are switched off (GGML_METALIUM_ROUTER_WORMHOLE=0)"
        : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::router_family);
}

// The router family's admission inputs, built from the device and switches for every supports_op query and lowering,
// and by hand in tests: the resolution of GGML_METALIUM_ROUTER_WORMHOLE (arch_refusal: nullptr admits the gated
// members), the calibration switches, the plans' geometry and the device state the grouped nodes resolve
// GGML_METALIUM_MOE_GROUPS against.
struct ggml_metalium_router_policy {
    const char * arch_refusal = nullptr;
    ggml_metalium_topk_ids_mode topk_ids = ggml_metalium_topk_ids_mode::off;
    ggml_metalium_arch_switch moe_groups = ggml_metalium_arch_switch::off;
    ggml_metalium_device_geometry geometry{};
    const ggml_metalium_admission * admission = nullptr;
};

inline int64_t ggml_metalium_tiles_of(int64_t elements)
{
    return (elements + ggml_metalium_tile_side - 1) / ggml_metalium_tile_side;
}

inline int64_t ggml_metalium_next_power_of_two(int64_t value)
{
    int64_t power = 1;
    while (power < value) {
        power *= 2;
    }
    return power;
}

inline int64_t ggml_metalium_sort_order_bytes(int64_t padded_width, int64_t row_tiles)
{
    return row_tiles * ggml_metalium_tile_side * padded_width * (4 * 4 + 2 * 4);
}

inline int64_t ggml_metalium_row_tiles(const ggml_tensor * tensor)
{
    return tensor->ne[3] * tensor->ne[2] * ggml_metalium_tiles_of(tensor->ne[1]);
}

// The topk multi-core factory's core search (find_topk_core_config over the full compute grid): the grid less one
// column and two rows, the row split in powers of two from width / largest_power_of_two(max_cores) tiles up to half the
// row, one local core per split plus one final core, buffers inside L1, a rectangle of exactly that many cores. The
// local core count, 0 when none exists (the single-core factory then runs).
inline int64_t ggml_metalium_topk_multi_core_local_cores(
    int64_t padded_width, int64_t k, const ggml_metalium_device_geometry & geometry)
{
    const int64_t max_x = geometry.grid_x - 1;
    const int64_t max_y = geometry.grid_y - 2;
    if (max_x < 1 || max_y < 1 || padded_width < ggml_metalium_topk_multi_core_min_width ||
        padded_width >= ggml_metalium_topk_uint16_index_limit || k > ggml_metalium_topk_multi_core_max_k ||
        ggml_metalium_next_power_of_two(padded_width) != padded_width) {
        return 0;
    }
    const int64_t max_cores = max_x * max_y;
    int64_t largest_power = 1;
    while (largest_power * 2 <= max_cores) {
        largest_power *= 2;
    }
    const int64_t tile_pair = ggml_metalium_bf16_tile_bytes + ggml_metalium_bf16_tile_bytes; // BF16 value + UINT16 index tile
    for (int64_t split = padded_width / ggml_metalium_tile_side / largest_power * ggml_metalium_tile_side;
         split > 0 && split <= padded_width / 2; split *= 2) {
        const int64_t cores = padded_width / split;
        if (padded_width % split != 0 || cores > max_cores || cores < 2 || split < ggml_metalium_topk_min_width ||
            2 * cores * tile_pair + split / ggml_metalium_tile_side * tile_pair * cores >= geometry.l1_bytes * cores) {
            continue;
        }
        for (int64_t y = max_y; y > 0; y--) {
            if (cores % y == 0 && cores / y <= max_x) {
                return cores;
            }
        }
    }
    return 0;
}

inline bool ggml_metalium_topk_single_core_fits(int64_t padded_width, int64_t k, int64_t l1_bytes)
{
    const int64_t k_tiles = ggml_metalium_tiles_of(k);
    const int64_t index_tile = padded_width <= ggml_metalium_topk_uint16_index_limit
        ? ggml_metalium_bf16_tile_bytes : ggml_metalium_uint32_tile_bytes;
    return (8 + 3 * k_tiles) * (ggml_metalium_bf16_tile_bytes + index_tile) < l1_bytes;
}

enum class ggml_metalium_selection_kernel {
    none,
    topk_single_core,
    topk_multi_core,
    topk_large_rows,
    topk_chunked,
    sort_single_core,
    sort_cross_core,
};

struct ggml_metalium_selection_plan {
    ggml_metalium_selection_kernel kernel = ggml_metalium_selection_kernel::none;
    int64_t padded_width = 0;      // the last dim the device op sees
    int64_t cores = 0;             // the tile rows spread over the grid (single-core programs), local + final (multi-core),
                                   // the whole grid (the cross-core sort)
    int64_t chunk = 0;             // topk_chunked: the columns of one chunk (padded_width is a whole number of them)
    const char * reason = nullptr; // why kernel == none
};

// topk_chunked: a wide row's k <= 64 largest, exactly in the row's own dtype: chunks of this many columns through the
// multi-core topk with each column's row-wide id as its label, then one topk over the chunks' picks.
constexpr int64_t ggml_metalium_topk_chunk_columns = 16384;
constexpr int64_t ggml_metalium_topk_chunked_max_rows = 64;   // chunk rows (row tiles x chunks) one call takes

// The selection plan for a row set of `width` columns and `row_tiles` tile rows. k > 0: the graph reads only the first
// k of the order (prefix views of an ARGSORT, TOP_K); k == 0: the full order. f32_operand: the operand is FLOAT32 on
// the device and ttnn::topk does not take FLOAT32, so only ttnn::sort runs it; any other computed row takes ttnn::topk.
//
// ttnn::topk takes any width and any k <= width inside the single-core L1 formula. The multi-core factory takes the row
// when the padded width is a power of two at or past multi_core_min_width, under the UINT16 index limit, k <= 64 and a
// core rectangle exists; `multicore` pads the row to that width for at most ggml_metalium_topk_multi_core_max_tile_rows
// tile rows. Where ttnn::topk cannot run, ttnn::sort's descending order gives the k ids (the row padded with -inf to a
// power of two >= 64); past SORT_WT_THRESHOLD tiles the sort runs one row over several cores, up to the widest padded
// row, if the padded row set fits the device's DRAM share (ggml_metalium_sort_order_bytes). ttnn::sort (full order):
// width >= 2, single-core program (<= SORT_WT_THRESHOLD tiles), padded row set inside the slice-back bound
// (GGML_METALIUM_ARGSORT_MAX_TILES).
inline ggml_metalium_selection_plan ggml_metalium_selection_plan_for(
    int64_t width,
    int64_t k,
    int64_t row_tiles,
    bool f32_operand,
    ggml_metalium_topk_ids_mode mode,
    const ggml_metalium_device_geometry & geometry,
    bool chunked_ok = false)
{
    ggml_metalium_selection_plan plan;
    if (width < 1 || row_tiles < 1 || k < 0 || k > width) {
        plan.reason = "an empty row set, or more picks than the row holds";
        return plan;
    }
    // TOP_K over a row the multi-core topk cannot take whole (not a power of two, or past the UINT16 index limit): chunks
    // it can, in the row's own dtype (FLOAT32 included), so the k ids are exact
    if (chunked_ok && k > 0 && k <= ggml_metalium_topk_multi_core_max_k && geometry.topk_large_rows) {
        const int64_t row_padded = ggml_metalium_tiles_of(width) * ggml_metalium_tile_side;
        const int64_t chunks = (width + ggml_metalium_topk_chunk_columns - 1) / ggml_metalium_topk_chunk_columns;
        const bool multi_core_shape = ggml_metalium_next_power_of_two(row_padded) == row_padded &&
            row_padded < ggml_metalium_topk_uint16_index_limit;
        if (!multi_core_shape && row_padded > ggml_metalium_topk_chunk_columns &&
            row_tiles * chunks <= ggml_metalium_topk_chunked_max_rows) {
            plan.kernel = ggml_metalium_selection_kernel::topk_chunked;
            plan.chunk = ggml_metalium_topk_chunk_columns;
            plan.padded_width = chunks * ggml_metalium_topk_chunk_columns;
            plan.cores = geometry.grid_x * geometry.grid_y;
            return plan;
        }
    }
    const int64_t grid_cores = geometry.grid_x * geometry.grid_y;
    const char * topk_refusal = nullptr;
    if (k > 0 && mode != ggml_metalium_topk_ids_mode::off && !f32_operand) {
        int64_t padded = std::max(ggml_metalium_tiles_of(width) * ggml_metalium_tile_side, ggml_metalium_topk_min_width);
        int64_t local_cores = 0;
        if (mode == ggml_metalium_topk_ids_mode::multi_core) {
            const int64_t multi = std::max(ggml_metalium_next_power_of_two(padded), ggml_metalium_topk_multi_core_min_width);
            local_cores = ggml_metalium_topk_multi_core_local_cores(multi, k, geometry);
            if (local_cores > 0 && row_tiles <= ggml_metalium_topk_multi_core_max_tile_rows) {
                padded = multi;
            } else {
                // more tile rows than the factory merges right: the single-core program spreads them over the grid
                local_cores = 0;
            }
        }
        if (k % ggml_metalium_tile_side != 0 && row_tiles * ggml_metalium_tiles_of(k) > GGML_METALIUM_ARGSORT_MAX_TILES) {
            topk_refusal = "the k-column slice of the ids is past the calibrated 2048-tile bound of the index slice back through ROW_MAJOR";
        } else if (local_cores == 0 && !ggml_metalium_topk_single_core_fits(padded, k, geometry.l1_bytes)) {
            topk_refusal = "the topk single-core program's circular buffers for this k do not fit one core's L1";
        } else {
            plan.kernel = local_cores > 0 ? ggml_metalium_selection_kernel::topk_multi_core
                                          : ggml_metalium_selection_kernel::topk_single_core;
            plan.padded_width = padded;
            plan.cores = local_cores > 0 ? local_cores + 1 : std::min(row_tiles, grid_cores);
            return plan;
        }
    }
    // The k largest of a computed row the programs above do not take, through ttnn::topk's wide-row route where it takes them
    if (k > 0 && !f32_operand && geometry.topk_large_rows && width <= ggml_metalium_topk_large_rows_max_width &&
        k <= ggml_metalium_topk_large_rows_max_k && width >= (k + 15) / 16 * 16) {
        const int64_t row_padded = ggml_metalium_tiles_of(width) * ggml_metalium_tile_side;
        const bool multi_core_shape = ggml_metalium_next_power_of_two(row_padded) == row_padded &&
            row_padded < ggml_metalium_topk_uint16_index_limit && k <= ggml_metalium_topk_multi_core_max_k;
        if (k > ggml_metalium_topk_multi_core_max_k ||
            (!multi_core_shape && row_padded >= ggml_metalium_topk_large_rows_min_padded_width)) {
            plan.kernel = ggml_metalium_selection_kernel::topk_large_rows;
            plan.padded_width = row_padded;
            plan.cores = grid_cores;
            return plan;
        }
    }
    const int64_t padded = std::max(ggml_metalium_next_power_of_two(width), ggml_metalium_topk_min_width);
    const bool single_core_sort = padded / ggml_metalium_tile_side <= ggml_metalium_sort_single_core_tiles;
    // A k-prefix of a computed row past the single-core sort and inside the topk index limit (an indexer's pool row)
    // takes ttnn::topk where its single-core program fits, whatever the switch; the alternative is the cross-core sort.
    if (k > 0 && !single_core_sort && !f32_operand && width < ggml_metalium_topk_uint16_index_limit) {
        const int64_t row_padded = std::max(ggml_metalium_tiles_of(width) * ggml_metalium_tile_side, ggml_metalium_topk_min_width);
        if ((k % ggml_metalium_tile_side == 0 || row_tiles * ggml_metalium_tiles_of(k) <= GGML_METALIUM_ARGSORT_MAX_TILES) &&
            ggml_metalium_topk_single_core_fits(row_padded, k, geometry.l1_bytes)) {
            plan.kernel = ggml_metalium_selection_kernel::topk_single_core;
            plan.padded_width = row_padded;
            plan.cores = std::min(row_tiles, grid_cores);
            return plan;
        }
    }
    if (k > 0) {
        // the k ids from the order of the row the lowering padded
        if (k % ggml_metalium_tile_side != 0 && row_tiles * ggml_metalium_tiles_of(k) > GGML_METALIUM_ARGSORT_MAX_TILES) {
            plan.reason = topk_refusal != nullptr ? topk_refusal
                : "the k-column slice of the order is past the calibrated 2048-tile bound of the index slice back through ROW_MAJOR";
            return plan;
        }
        if (padded > ggml_metalium_sort_max_padded_width) {
            plan.reason = "the padded row is past the widest row the cross-core sort programs ran (2^20)";
            return plan;
        }
        if (ggml_metalium_sort_order_bytes(padded, row_tiles) > geometry.dram_bytes / ggml_metalium_node_dram_share) {
            plan.reason = "the sort's working set for the padded row set is past its share of the device's DRAM (1/8)";
            return plan;
        }
        plan.kernel = single_core_sort ? ggml_metalium_selection_kernel::sort_single_core : ggml_metalium_selection_kernel::sort_cross_core;
        plan.padded_width = padded;
        plan.cores = single_core_sort ? std::min(row_tiles, grid_cores) : grid_cores;
        return plan;
    }
    // the full order
    if (width < 2) {
        plan.reason = "a 1-wide row is the sort composite's untested early exit";
        return plan;
    }
    if (!single_core_sort) {
        plan.reason = "the padded row is past the single-core sort program (SORT_WT_THRESHOLD 64 tiles); the cross-core sort is uncalibrated for the full order";
        return plan;
    }
    if (row_tiles * (padded / ggml_metalium_tile_side) > GGML_METALIUM_ARGSORT_MAX_TILES) {
        plan.reason = "the padded row set is past the calibrated 2048-tile bound of the sort's index slice back through ROW_MAJOR";
        return plan;
    }
    plan.kernel = ggml_metalium_selection_kernel::sort_single_core;
    plan.padded_width = padded;
    plan.cores = std::min(row_tiles, grid_cores);
    return plan;
}

inline bool ggml_metalium_is_row_prefix_view(const ggml_tensor * view, const ggml_tensor * storage)
{
    if (view == nullptr || storage == nullptr || view->op != GGML_OP_VIEW || view->view_src != storage ||
        view->view_offs != 0 || view->type != storage->type || view->ne[0] < 1 || view->ne[0] > storage->ne[0] ||
        view->nb[0] != storage->nb[0]) {
        return false;
    }
    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        if (view->ne[dim] != storage->ne[dim] || view->nb[dim] != storage->nb[dim]) {
            return false;
        }
    }
    return true;
}

inline int64_t ggml_metalium_argsort_prefix_columns(ggml_cgraph * graph, const ggml_tensor * argsort)
{
    if (graph == nullptr || argsort == nullptr || argsort->op != GGML_OP_ARGSORT ||
        (argsort->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    int64_t columns = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == argsort) {
            continue;
        }
        if (node->view_src == argsort) {
            if (!ggml_metalium_is_row_prefix_view(node, argsort)) {
                return 0;
            }
            columns = std::max(columns, node->ne[0]);
            continue;
        }
        for (int source = 0; source < GGML_MAX_SRC; ++source) {
            if (node->src[source] == argsort) {
                return 0;
            }
        }
    }
    return columns;
}

// ttnn::gather's TILE programs: SingleRowSingleCore holds one whole table row, an index tile and an output tile per
// core and spreads the index tile rows over the grid; above GATHER_WT_THRESHOLD tiles of table row or index the factory
// selects SingleRowMultiCore, which streams the table row through each core and splits the index tiles over the grid.
// The multi-core program runs rows up to ggml_metalium_gather_multi_core_max_rows (the widest vocabulary row tested).
enum class ggml_metalium_gather_program {
    none,
    single_core,
    multi_core,
};

constexpr int64_t ggml_metalium_gather_multi_core_max_rows = int64_t(1) << 19;

struct ggml_metalium_gather_plan {
    ggml_metalium_gather_program program = ggml_metalium_gather_program::none;
    const char * reason = nullptr;
};

inline ggml_metalium_gather_plan ggml_metalium_gather_plan_for(
    int64_t source_rows, int64_t picks, const ggml_metalium_device_geometry & geometry)
{
    ggml_metalium_gather_plan plan;
    if (source_rows < 1 || picks < 1) {
        plan.reason = "an empty table or an empty index";
        return plan;
    }
    const int64_t source_tiles = ggml_metalium_tiles_of(source_rows);
    const int64_t index_and_output = ggml_metalium_uint32_tile_bytes + ggml_metalium_bf16_tile_bytes;
    if (source_tiles <= ggml_metalium_gather_single_core_tiles &&
        ggml_metalium_tiles_of(picks) <= ggml_metalium_gather_single_core_tiles) {
        if (source_tiles * ggml_metalium_bf16_tile_bytes + index_and_output >= geometry.l1_bytes) {
            plan.reason = "one table row plus an index and an output tile do not fit one core's L1";
            return plan;
        }
        plan.program = ggml_metalium_gather_program::single_core;
        return plan;
    }
    if (source_rows > ggml_metalium_gather_multi_core_max_rows || picks > ggml_metalium_gather_multi_core_max_rows) {
        plan.reason = "the table row or the index is past the widest row ttnn::gather's multi-core program ran (2^19)";
        return plan;
    }
    plan.program = ggml_metalium_gather_program::multi_core;
    return plan;
}

inline const char * ggml_metalium_batched_gather_refusal(
    const ggml_metalium_router_policy & policy, const ggml_tensor * source, const ggml_tensor * index)
{
    if (source == nullptr || index == nullptr || source->ne[0] != 1) {
        return "not a one-column batched gather";
    }
    // The one-column router gather runs on every architecture, so the policy's arch_refusal is not read here.
    if (index->type != GGML_TYPE_I32) {
        return "the batched gather takes I32 ids";
    }
    if (index->ne[1] != source->ne[2] || index->ne[2] != source->ne[3] || index->ne[3] != 1) {
        return "the batched gather takes one id row per (ne2, ne3) plane";
    }
    if (index->ne[0] > source->ne[1]) {
        return "more picks than the table holds rows";
    }
    return ggml_metalium_gather_plan_for(source->ne[1], index->ne[0], policy.geometry).reason;
}

// ---------------------------------------------------------------------------------------------------------------
// The grouped router (build_moe_ffn, n_expert_groups > 1): group scores are the one-column gather summed per group, the
// kept groups are gathered from the multi-column table and written into a FILL(-inf) of it with SET_ROWS, and the final
// k-of-E pick runs over the masked row. The nodes lower to ttnn::tosa::gather, ttnn::moreh_full and ttnn::scatter, all
// the moe_groups path (GGML_METALIUM_MOE_GROUPS).

inline const char * ggml_metalium_moe_groups_refusal(const ggml_metalium_router_policy & policy)
{
    static const ggml_metalium_admission no_device = ggml_metalium_admission_all("none", ggml_metalium_admission_verdict::uncalibrated);
    const char * reason = nullptr;
    return ggml_metalium_arch_switch_admits(policy.moe_groups, ggml_metalium_arch_path::moe_groups,
        policy.admission != nullptr ? *policy.admission : no_device,
        "the grouped router nodes are switched off (GGML_METALIUM_MOE_GROUPS=0)", &reason) ? nullptr : reason;
}

// FILL: ggml_fill(a, c) is a's shape holding c. The operand carries the shape only and is never read, so the lowering
// writes the constant into a fresh tensor of the result's spec (BFLOAT16 or FLOAT32).
//
// The operand's structure decides who owns the writes into the result: ggml's in-place SET_ROWS writes the table's
// memory wherever the scheduler runs it, so the backend that computes a FILL owns every SET_ROWS into it. The device's
// in-place writer is the group mask below, which writes the FILL of a computed row set (build_moe_ffn:
// ggml_fill(selection_groups, -inf)). A FILL over a storage leaf is another builder's table (the DSA top-k mask, logits
// and bias tables) and keeps the CPU with the write into it; so does a FILL of one row per plane (the sampler's
// logit-bias table), since the group mask writes whole rows. These rules decide alone whether a FILL is this
// lowering's; the architecture, type and moe_groups switch rules apply after, so the path is marked only for a FILL
// that runs.
inline const char * ggml_metalium_fill_refusal(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_FILL || tensor->src[0] == nullptr) {
        return "not a FILL";
    }
    const ggml_tensor * operand = tensor->src[0];
    const ggml_tensor * storage = operand->view_src != nullptr ? operand->view_src : operand;
    if (storage->op == GGML_OP_NONE) {
        return "a FILL over a storage leaf keeps the CPU: the in-place SET_ROWS into a FILL writes the FILL's memory on whichever backend the scheduler runs it, and the device's only such writer is the group mask into the FILL of a computed row set";
    }
    if (tensor->ne[1] == 1) {
        return "a FILL of one row per plane keeps the CPU: a SET_ROWS writes it element by element through a reshape view, an in-place write the CPU runs, and the group mask writes whole rows of the FILL itself";
    }
    if (policy.arch_refusal != nullptr) {
        return policy.arch_refusal;
    }
    if (tensor->type != GGML_TYPE_F32) {
        return "FILL is lowered for F32";
    }
    if (ggml_nelements(tensor) == 0) {
        return "an empty FILL has no device tensor";
    }
    return ggml_metalium_moe_groups_refusal(policy);
}

// Where an untagged SET_ROWS may run, from its table (nullptr = this device's row scatter may take it). The result is a
// view of the table, so the write belongs to the backend that holds the table: a FILL this device refuses keeps the
// CPU, and so does every SET_ROWS into it.
inline const char * ggml_metalium_set_rows_table_refusal(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_SET_ROWS || tensor->src[2] == nullptr) {
        return "not a SET_ROWS node";
    }
    const ggml_tensor * table = tensor->src[2]->view_src != nullptr ? tensor->src[2]->view_src : tensor->src[2];
    if (table->op == GGML_OP_FILL && ggml_metalium_fill_refusal(policy, table) != nullptr) {
        return "the table is a FILL that keeps the CPU (ggml_metalium_fill_refusal): the in-place write stays with it";
    }
    return nullptr;
}

// SET_ROWS as the group mask: rows b[:, j, t2, t3] written into a[:, c[j, t2, t3], t2, t3] (src[0] = b, src[1] = c,
// src[2] = a; the result is a view of a), as ttnn::scatter along the row axis with the index expanded over the columns
// on the device (ttnn::tosa_scatter round-trips its index through the host, which trace capture refuses). scatter.cpp
// refuses a 32-bit TILE index longer than 256 along the scatter axis, which bounds the rows written per plane. The
// table must be the node that computed it (the router's FILL): the scattered copy is stored on the table's own record,
// which every view reads; a storage leaf or a view would keep the CPU write.
//
// The shape rules alone decide whether a SET_ROWS is a group mask at all: a node they refuse (the KV-cache row write,
// every SET_ROWS into a storage leaf) keeps its architecture's path without a router reason. A refusal here holds only
// while the table stays off the device, since the scheduler runs a refused in-place write into a device table anyway.
constexpr int64_t ggml_metalium_scatter_index_rows_limit = 256;

inline const char * ggml_metalium_group_mask_shape_refusal(const ggml_tensor * tensor)
{
    const ggml_tensor * rows = tensor != nullptr ? tensor->src[0] : nullptr;
    const ggml_tensor * ids = tensor != nullptr ? tensor->src[1] : nullptr;
    const ggml_tensor * table = tensor != nullptr ? tensor->src[2] : nullptr;
    if (tensor == nullptr || tensor->op != GGML_OP_SET_ROWS || rows == nullptr || ids == nullptr || table == nullptr) {
        return "not a SET_ROWS";
    }
    if (table->op == GGML_OP_NONE || table->view_src != nullptr) {
        return "the row scatter writes into the node that computed its table (the router's FILL); a storage leaf or a view keeps ggml's in-place write on the CPU";
    }
    if (tensor->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_F32 || table->type != GGML_TYPE_F32) {
        return "the row scatter takes F32 rows and an F32 table";
    }
    if (ids->type != GGML_TYPE_I32) {
        return "the row scatter takes I32 ids";
    }
    if (rows->ne[0] != table->ne[0] || rows->ne[2] != table->ne[2] || rows->ne[3] != table->ne[3] ||
        ids->ne[0] != rows->ne[1] || ids->ne[1] != rows->ne[2] || ids->ne[2] != rows->ne[3] || ids->ne[3] != 1) {
        return "the row scatter takes one id row per (ne2, ne3) plane, as many ids as rows written";
    }
    if (rows->ne[1] > table->ne[1]) {
        return "more rows written than the table holds";
    }
    if (ids->ne[0] > ggml_metalium_scatter_index_rows_limit) {
        return "more than 256 rows written per plane: ttnn::scatter refuses a longer 32-bit TILE index along the scatter axis";
    }
    return nullptr;
}

inline const char * ggml_metalium_group_mask_refusal(
        const ggml_metalium_router_policy & policy,
        const ggml_tensor * tensor)
{
    if (const char * shape = ggml_metalium_group_mask_shape_refusal(tensor)) {
        return shape;
    }
    if (policy.arch_refusal != nullptr) {
        return policy.arch_refusal;
    }
    if (const char * groups = ggml_metalium_moe_groups_refusal(policy)) {
        return groups;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------------------
// The top-k sparse attention indexer (GGML_METALIUM_SPARSE_INDEXER, a capability: 0 keeps it on the CPU): the lightning
// indexer's scores, the top-k mask over their picks and the FILLs of fresh leaves the chain takes its constant rows
// from. Each node's shape rules decide, the switch last.

inline const char * ggml_metalium_sparse_indexer_switch_refusal(ggml_metalium_arch_switch switch_setting)
{
    return ggml_metalium_capability_on(switch_setting) ? nullptr
        : "the sparse attention indexer is switched off (GGML_METALIUM_SPARSE_INDEXER=0)";
}

constexpr uint64_t ggml_metalium_sparse_indexer_working_bytes = 256ull << 20;

// A FILL over a fresh leaf: not in place, over a bare tensor (op NONE, no view, no graph input or output flag) that
// only carries the shape. Every in-place writer of such a FILL writes a table of one-element rows ([1, n, ..]), so a
// FILL whose rows hold more than one element is read only.
inline bool ggml_metalium_fill_of_fresh_leaf(const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_FILL || tensor->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * operand = tensor->src[0];
    return tensor->view_src == nullptr && operand->op == GGML_OP_NONE && operand->view_src == nullptr &&
        (operand->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0;
}

inline const char * ggml_metalium_fresh_fill_refusal(ggml_metalium_arch_switch switch_setting, const ggml_tensor * tensor)
{
    if (!ggml_metalium_fill_of_fresh_leaf(tensor)) {
        return "not a FILL over a fresh leaf";
    }
    if (tensor->ne[0] < 2) {
        return "a FILL of one-element rows keeps the CPU: llama writes such a table in place by a SET_ROWS of single cells";
    }
    if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16) {
        return "FILL is lowered for F32 and F16";
    }
    if (ggml_nelements(tensor) == 0) {
        return "an empty FILL has no device tensor";
    }
    return ggml_metalium_sparse_indexer_switch_refusal(switch_setting);
}

inline bool ggml_metalium_fill_constant_exact(float c, ggml_type type)
{
    if (std::isnan(c)) {
        return false;
    }
    if (std::isinf(c)) {
        return true;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &c, sizeof(bits));
    return (bits & 0xFFFFu) == 0 && (type != GGML_TYPE_F16 || ggml_fp16_to_fp32(ggml_fp32_to_fp16(c)) == c);
}

// TOP_K_MASK: res[c, i] = mask[c, i % m] for the cells of row i's live picks and its extra cells, -inf elsewhere. The
// lowering counts every row's kept cells (picks scattered into a pick row times their scores' liveness, plus the extra
// cells) and a cell with a positive count takes the mask's value. The device holds an F16 or F32 mask as BFLOAT16, so
// the mask must be a FILL of a constant both dtypes hold. Cell and pick ids ride FLOAT32, exact below 2^24.
inline const char * ggml_metalium_top_k_mask_refusal(ggml_metalium_arch_switch switch_setting, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_TOP_K_MASK || tensor->src[0] == nullptr || tensor->src[1] == nullptr) {
        return "not a TOP_K_MASK";
    }
    const ggml_tensor * mask = tensor->src[0];
    const ggml_tensor * top_k = tensor->src[1];
    const ggml_tensor * score = tensor->src[2];
    const ggml_tensor * blocks = tensor->src[3];
    const ggml_tensor * extra = tensor->src[4];
    if (mask->op != GGML_OP_FILL || !ggml_metalium_fill_constant_exact(ggml_get_op_params_f32(mask, 0), mask->type)) {
        return "the mask is not a FILL of a constant BFLOAT16 holds: the device would round its values";
    }
    if (top_k->type != GGML_TYPE_I32 || (blocks != nullptr && blocks->type != GGML_TYPE_I32) ||
        (extra != nullptr && extra->type != GGML_TYPE_I32) || (score != nullptr && score->type != GGML_TYPE_F32)) {
        return "the top-k mask takes I32 picks, blocks and extra cells and F32 scores";
    }
    const int64_t n_kv = tensor->ne[0];
    const int64_t n_pick = blocks != nullptr ? blocks->ne[1] : score != nullptr ? score->ne[0] : n_kv;
    const int64_t n_cells = blocks != nullptr ? n_pick * blocks->ne[0] : n_pick;
    if (n_kv >= (int64_t(1) << 24) || n_pick >= (int64_t(1) << 24)) {
        return "cell or pick ids past 2^24 are not exact in the lowering's FLOAT32 ids";
    }
    const uint64_t rows = (uint64_t) ggml_nrows(tensor);
    const uint64_t widest = (uint64_t) std::max({n_kv + 1, n_pick + 1, n_cells});
    if (rows * widest * sizeof(float) > ggml_metalium_sparse_indexer_working_bytes) {
        return "the top-k mask's rows past the lowering's working bound";
    }
    return ggml_metalium_sparse_indexer_switch_refusal(switch_setting);
}

// LIGHTNING_INDEXER: res[t, i] = sum_h relu(q[:, h, i] . k[:, 0, t]) * w[h, i] + mask[t, i] per stream: one matmul of
// every head's queries against the keys, the ReLU, the head weights as a column scale, a sum over the heads and the
// mask add. The keys are a float type (a block-quantized K's device store is not its exact dequantization), the head
// size a tile multiple, and every token's head scores must fit the working bound.
inline const char * ggml_metalium_lightning_indexer_refusal(ggml_metalium_arch_switch switch_setting, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_LIGHTNING_INDEXER || tensor->src[0] == nullptr ||
        tensor->src[1] == nullptr || tensor->src[2] == nullptr || tensor->src[3] == nullptr) {
        return "not a LIGHTNING_INDEXER";
    }
    const ggml_tensor * q = tensor->src[0];
    const ggml_tensor * k = tensor->src[1];
    const ggml_tensor * mask = tensor->src[3];
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16) {
        return "the keys are not a float type: a block-quantized K's device store is not its exact dequantization";
    }
    if (q->ne[0] % 32 != 0) {
        return "the indexer head size is not a tile multiple";
    }
    if (mask->ne[3] != 1 && mask->ne[3] != q->ne[3]) {
        return "the mask is neither one for every stream nor one per stream";
    }
    const uint64_t scores = (uint64_t) q->ne[1] * q->ne[2] * q->ne[3] * k->ne[2];
    if (scores * sizeof(float) > ggml_metalium_sparse_indexer_working_bytes) {
        return "the head scores of every token past the lowering's working bound";
    }
    return ggml_metalium_sparse_indexer_switch_refusal(switch_setting);
}

// GET_ROWS with a multi-column source [W, R, T2, T3] and one index row per (T2, T3) plane, index [g, T2, T3, 1]:
// ttnn::tosa::gather over the [planes, R, W] table with the index expanded over W on the device. W == 1 is the
// one-column form (ggml_metalium_batched_gather_refusal); W > 1 is the grouped router's kept-group gather. A one-plane
// table read by a stored index vector (inp_out_ids) is the generic path's; this form takes several planes or a view
// index, within the single-core gather bound (60 tiles of table rows and of picks).
inline const char * ggml_metalium_grouped_gather_refusal(
    const ggml_metalium_router_policy & policy, const ggml_tensor * source, const ggml_tensor * index)
{
    if (source == nullptr || index == nullptr || source->ne[0] < 2) {
        return "not a multi-column batched gather";
    }
    if (source->ne[2] == 1 && source->ne[3] == 1 && !ggml_metalium_is_view(index)) {
        return "a one-plane table read by a stored index vector takes the generic gather";
    }
    if (policy.arch_refusal != nullptr) {
        return policy.arch_refusal;
    }
    if (index->type != GGML_TYPE_I32) {
        return "the batched gather takes I32 ids";
    }
    if (index->ne[1] != source->ne[2] || index->ne[2] != source->ne[3] || index->ne[3] != 1) {
        return "the batched gather takes one id row per (ne2, ne3) plane";
    }
    // tosa::gather's picks are independent of the table rows: a pick may repeat a row (a relative-position bias gathers
    // n_kv picks from a table of 2 * extent + 1 distances).
    if (index->ne[0] < 1) {
        return "an empty index";
    }
    const ggml_metalium_gather_plan plan = ggml_metalium_gather_plan_for(source->ne[1], index->ne[0], policy.geometry);
    if (plan.reason != nullptr) {
        return plan.reason;
    }
    if (plan.program != ggml_metalium_gather_program::single_core) {
        return "the grouped gather (ttnn::tosa::gather) runs inside GATHER_WT_THRESHOLD (60 tiles) of table row and index";
    }
    return ggml_metalium_moe_groups_refusal(policy);
}

// GET_ROWS of an F32 multi-column table [W, R, T2, T3] by one id row per plane [n, T2, T3, 1] past the single-core bound of
// the grouped gather (a relative-position bias: n_kv picks of 2 * extent + 1 rows per token): ttnn::gather along the
// last axis of the [planes, W, R] transpose with the ids repeated over W, transposed back. The multi-core program's row
// bound applies to the table rows and the picks; the repeated ids (W * n words a plane) are made a slice of planes at a
// time within ggml_metalium_wide_gather_max_repeated_ids (ggml_metalium_wide_gather_planes_per_slice).
constexpr int64_t ggml_metalium_wide_gather_max_repeated_ids = int64_t(1) << 28;   // 1 GiB of UINT32 ids

// The planes a wide gather call takes: all of them where their repeated ids fit the bound, else the most that do (one
// plane always fits: the refusal holds one plane's ids within the bound).
inline int64_t ggml_metalium_wide_gather_planes_per_slice(int64_t width, int64_t picks, int64_t planes)
{
    return std::clamp<int64_t>(ggml_metalium_wide_gather_max_repeated_ids / (width * picks), 1, planes);
}

inline const char * ggml_metalium_wide_gather_refusal(
    const ggml_metalium_router_policy & policy, const ggml_tensor * source, const ggml_tensor * index)
{
    // GGML_METALIUM_WIDE_GATHER=1 runs it; unset or 0 keeps it off (uncalibrated, no op test past the bounds that select it)
    static const bool on = [] {
        const char * v = std::getenv("GGML_METALIUM_WIDE_GATHER");
        return v != nullptr && v[0] == '1';
    }();
    if (!on) {
        return "the wide gather is off (GGML_METALIUM_WIDE_GATHER=1 runs it; uncalibrated)";
    }
    if (source == nullptr || index == nullptr || source->ne[0] < 2 || source->type != GGML_TYPE_F32) {
        return "not an F32 multi-column gather";
    }
    if (policy.arch_refusal != nullptr) {
        return policy.arch_refusal;
    }
    if (index->type != GGML_TYPE_I32) {
        return "the wide gather takes I32 ids";
    }
    if (index->ne[1] != source->ne[2] || index->ne[2] != source->ne[3] || index->ne[3] != 1 || index->ne[0] < 1) {
        return "the wide gather takes one id row per (ne2, ne3) plane";
    }
    if (source->ne[1] > ggml_metalium_gather_multi_core_max_rows || index->ne[0] > ggml_metalium_gather_multi_core_max_rows) {
        return "the table row or the index is past the widest row ttnn::gather's multi-core program ran (2^19)";
    }
    if (source->ne[0] * index->ne[0] > ggml_metalium_wide_gather_max_repeated_ids) {
        return "one plane's ids repeated over the table width pass 1 GiB";
    }
    return nullptr;
}

inline const char * ggml_metalium_argsort_refusal(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor)
{
    if (tensor == nullptr || tensor->op != GGML_OP_ARGSORT || tensor->src[0] == nullptr) {
        return "not an ARGSORT";
    }
    // ARGSORT runs on every architecture, so the policy's arch_refusal is not read here.
    if (tensor->type != GGML_TYPE_I32 || tensor->src[0]->type != GGML_TYPE_F32) {
        return "ARGSORT is defined for an F32 row and an I32 order";
    }
    int32_t order = 0;
    std::memcpy(&order, tensor->op_params, sizeof(order));
    if (order != GGML_SORT_ORDER_ASC && order != GGML_SORT_ORDER_DESC) {
        return "unknown sort order";
    }
    return ggml_metalium_selection_plan_for(
        tensor->ne[0], 0, ggml_metalium_row_tiles(tensor), false, ggml_metalium_topk_ids_mode::off, policy.geometry).reason;
}

inline bool ggml_metalium_admits_argsort(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor)
{
    return ggml_metalium_argsort_refusal(policy, tensor) == nullptr;
}

// TOP_K admission: the k largest of an F32 row as I32 ids, order unspecified. A row FLOAT32 on the device
// (`f32_operand`) takes the sorted order's first k columns; any other row takes ttnn::topk when the switch is on, the
// sort otherwise. A row past the single-core sort program (a vocabulary or KV-cache row) is the top_k_wide path, with
// its own verdict. nullptr when admitted.
inline const char * ggml_metalium_top_k_refusal(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor, bool f32_operand)
{
    if (tensor == nullptr || tensor->op != GGML_OP_TOP_K || tensor->src[0] == nullptr) {
        return "not a TOP_K";
    }
    if (policy.arch_refusal != nullptr) {
        return policy.arch_refusal;
    }
    if (tensor->type != GGML_TYPE_I32 || tensor->src[0]->type != GGML_TYPE_F32) {
        return "TOP_K is defined for an F32 row and I32 ids";
    }
    const ggml_metalium_selection_plan plan = ggml_metalium_selection_plan_for(
        tensor->src[0]->ne[0], tensor->ne[0], ggml_metalium_row_tiles(tensor->src[0]), f32_operand, policy.topk_ids, policy.geometry,
        /*chunked_ok*/ true);
    if (plan.kernel != ggml_metalium_selection_kernel::sort_cross_core) {
        return plan.reason;
    }
    static const ggml_metalium_admission no_device = ggml_metalium_admission_all("none", ggml_metalium_admission_verdict::uncalibrated);
    const ggml_metalium_admission & admission = policy.admission != nullptr ? *policy.admission : no_device;
    return ggml_metalium_arch_admits(admission, ggml_metalium_arch_path::top_k_wide)
        ? nullptr : ggml_metalium_arch_evidence(admission, ggml_metalium_arch_path::top_k_wide);
}

inline const char * ggml_metalium_top_k_refusal(const ggml_metalium_router_policy & policy, const ggml_tensor * tensor)
{
    const bool leaf = tensor != nullptr && tensor->src[0] != nullptr && ggml_metalium_swiglu_f32_storage_leaf(tensor->src[0]);
    return ggml_metalium_top_k_refusal(policy, tensor, leaf);
}

inline bool ggml_metalium_admits_index_op(const ggml_metalium_router_policy & policy, const ggml_tensor * node)
{
    if (node == nullptr || node->src[0] == nullptr) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_ARGMAX:
            return ggml_metalium_admits_argmax(node->src[0]->type, node->type);
        case GGML_OP_TOP_K:
            return ggml_metalium_top_k_refusal(policy, node) == nullptr;
        case GGML_OP_CPY:
            return node->type == GGML_TYPE_I32 && ggml_metalium_admits_int_cast(node->src[0]->type, node->type);
        default:
            return ggml_metalium_admits_argsort(policy, node);
    }
}

// An index op whose operand is an F32 storage leaf (directly or through views) keeps that leaf FLOAT32 on the device:
// the F32 -> BF16 upload would merge distinct values into one code (ties) and round a value across an integer, which
// the cast then truncates to the next one. The mark is the leaf's, so every consumer reads FLOAT32.
inline bool ggml_metalium_index_op_keeps_f32_leaf(
    const ggml_metalium_router_policy & policy,
    const ggml_tensor * node)
{
    return ggml_metalium_admits_index_op(policy, node) && ggml_metalium_swiglu_f32_storage_leaf(node->src[0]);
}

inline bool ggml_metalium_index_op_orders_f32(const ggml_metalium_router_policy & policy, ggml_cgraph * graph, const ggml_tensor * node)
{
    switch (node->op) {
        case GGML_OP_ARGSORT: {
            const int64_t prefix = policy.topk_ids != ggml_metalium_topk_ids_mode::off
                ? ggml_metalium_argsort_prefix_columns(graph, node) : 0;
            return ggml_metalium_selection_plan_for(node->ne[0], prefix, ggml_metalium_row_tiles(node), /*f32_operand*/ true,
                policy.topk_ids, policy.geometry).kernel != ggml_metalium_selection_kernel::none;
        }
        case GGML_OP_TOP_K:
            return ggml_metalium_top_k_refusal(policy, node, /*f32_operand*/ true) == nullptr;
        default:
            return true;
    }
}
