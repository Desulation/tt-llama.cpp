// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ggml.h"
#include "gguf-rows-plan.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// Native GGUF matmul for decode on Blackhole: y = x @ W^T for one row block of x (32 rows), W in its GGUF bytes. The
// records (gguf-pack.hpp: the GGUF blocks repacked, same size) are decoded on the SFPU tile by tile and fed from DEST
// to the matmul (kernels/gguf_linear_compute.cpp). W's (N tile, group of K tiles) items are split evenly over the
// grid, so an N tile can be cut between up to 8 neighbouring cores; the core holding its first groups adds the others'
// fp32 partials. Each core's items sit in the DRAM bank nearest it. One collector core reads the activation and
// multicasts it to the grid in chunks (kernels/gguf_linear_writer.cpp).
namespace ttggml {

struct gguf_segment {
    uint32_t n;       // N tile
    uint32_t k0, k1;  // groups [k0, k1)
    // 0 = whole N tile; 1 = later groups of it, the core's first N tile (fp32 partial sent to slot `slot` of core
    // `partner`, which finishes it); 2 = its first groups, the core's last N tile (fp32 partial kept); 3 = finish that
    // N tile: own partial and the `parts` partials of the cores after it (no K work)
    uint32_t role;
    uint32_t partner = 0;
    uint32_t slot = 0;
    uint32_t parts = 0;
};

// Where a weight's records sit for the op: a function of the type, the shape and the device's grid and DRAM banks
// only, so every weight of one type and shape on one device has the same plan.
struct gguf_linear_plan {
    ggml_type type;
    uint32_t n, k;
    std::vector<tt::tt_metal::CoreCoord> cores;       // logical: row-major, an expert stack's by bank
    std::vector<uint32_t> bank, offset, items;        // per core: its DRAM bank, its region's offset there, its groups
    std::vector<std::vector<gguf_segment>> segments;  // per core, in compute order
    std::vector<tt::tt_metal::CoreCoord> adjacent;    // per DRAM bank: its nearest worker (logical)
    uint32_t banks;
    uint32_t page;  // bytes per bank: its cores' regions one after another
    // gguf_linear_rows: rows_nl N tiles per core in passes of rows_npass (0: one decoded N tile does not fit L1);
    // whether the K split is possible (no core over four N tiles)
    uint32_t rows_nl, rows_npass, rows_passes;
    bool rows_split;
    tt::tt_metal::CoreCoord grid;  // the device's compute grid
    bool collector_light = false;  // the dense op's collector takes a lighter share (gguf_collector_share)
    bool prep_split = false;  // writer scale preparation split with the reader, alternate groups (gguf_prep_split)
    uint64_t placement;  // hash of the cores, banks, offsets, items and segments: keys the programs built from the plan
};

// The decoder takes the type and shape: N % 32 == 0, K % (32 G) == 0 (gguf-pack.hpp).
bool gguf_linear_supports(ggml_type type, int64_t n, int64_t k);

// L1 bytes per core the decode op's circular buffers take at most for a weight of this type and K (the whole row block
// of the activation among them), or gguf_linear_experts' at per_call groups a call: the op runs where they fit the
// device's L1 budget. rows: the activation rows of a dense call (up to 16: half-height activation tiles).
uint64_t gguf_linear_l1_bytes(ggml_type type, int64_t k, uint32_t per_call = 0, uint32_t rows = 32);

// stack: the placement of an expert stack (experts > 1).
// glu_pairs: a fused gate_up stack placed for the GLU epilogue (gguf_linear_glu_pairs): each gate tile beside its up tile.
// collector_share: the dense op's activation collector takes a lighter share where the writer prepares the scale
// blocks (path gguf_collector_share). prep_split: where the writer prepares the scale blocks, the reader prepares every
// other group's itself (path gguf_prep_split).
gguf_linear_plan gguf_linear_make_plan(tt::tt_metal::distributed::MeshDevice * device, ggml_type type, int64_t n,
                                       int64_t k, bool stack = false, bool glu_pairs = false, bool collector_share = false,
                                       bool prep_split = false);

// Device bytes of a weight's (or a stack of experts') records and level table as gguf_linear_upload places them.
size_t gguf_linear_device_bytes(tt::tt_metal::distributed::MeshDevice * device, ggml_type type, int64_t n, int64_t k,
                                int64_t experts = 1, bool collector_share = false);

struct gguf_linear_weight {
    std::shared_ptr<const gguf_linear_plan> plan;
    // UINT32 [1, 1, experts * banks, page / 4], DRAM interleaved: row e * banks + bank, a core's region at its offset
    ttnn::Tensor records;
    std::optional<ttnn::Tensor> table;  // codebook formats: the level table, one copy per bank
    uint32_t experts = 1;
    // the K of the weight's rows when the records zero-pad it to whole decoder groups (plan->k is the padded K); 0: plan->k
    uint32_t k_held = 0;
};

// L1 bytes per core the circular buffers of gguf_linear (rows <= 32) or gguf_linear_rows take for x of `rows` rows
// over this weight: what must be free below the live L1 buffers when the op runs.
uint64_t gguf_linear_call_l1_bytes(const gguf_linear_weight & w, uint32_t rows);


// blocks: the weight's GGUF bytes, n rows of k elements; experts > 1: that many such weights one after another (a
// MUL_MAT_ID stack), each placed as one weight, expert e's regions after expert e - 1's.
gguf_linear_weight gguf_linear_upload(tt::tt_metal::distributed::MeshDevice * device, ggml_type type,
                                      const void * blocks, int64_t n, int64_t k, int64_t experts = 1,
                                      bool collector_share = false, bool prep_split = false);

// One chip's blocks each (n, k and experts its shard's), in mesh row-major order, or one for every chip. The records
// are packed on up to `threads` host threads; label names the weight in GGML_METALIUM_GGUF_UPLOAD_HASH's lines.
gguf_linear_weight gguf_linear_upload(tt::tt_metal::distributed::MeshDevice * device, ggml_type type,
                                      const std::vector<const void *> & shards, int64_t n, int64_t k,
                                      int64_t experts = 1, const char * label = nullptr, unsigned threads = 1,
                                      bool collector_share = false, bool prep_split = false);

// gguf_linear_upload of the same shape again, written in place into w's records (a captured trace keeps reading them).
void gguf_linear_write(const gguf_linear_weight & w, const std::vector<const void *> & shards, int64_t n, int64_t k,
                       int64_t experts, const char * label = nullptr, unsigned threads = 1);

// gguf_linear_upload's inverse on one chip: `words`, that chip's records as read back (experts * banks rows of page / 4
// words), to the GGUF bytes of its experts weights of n rows of k (plan->k) elements each.
std::vector<uint8_t> gguf_linear_unplace(const gguf_linear_plan & plan, uint32_t experts, const std::vector<uint32_t> & words);

// Where the records of one expert sit in its plan.banks * plan.page bytes of `records`: every (N tile, K group) once.
struct gguf_record_at {
    size_t byte;
    uint32_t n, group;
};
std::vector<gguf_record_at> gguf_linear_record_map(const gguf_linear_plan & plan);
size_t gguf_linear_record_bytes(ggml_type type);

// A weight's records from the words read back from them, on one chip; formats without a level table.
gguf_linear_weight gguf_linear_upload_words(tt::tt_metal::distributed::MeshDevice * device,
                                            std::shared_ptr<const gguf_linear_plan> plan, uint32_t experts,
                                            std::vector<uint32_t> words);

// x: [1, 1, M, K] with M <= 32, BFLOAT16 TILE on the device; returns [1, 1, M, N] BFLOAT16 TILE, DRAM interleaved.
ttnn::Tensor gguf_linear(const ttnn::Tensor & x, const gguf_linear_weight & w);

// gguf_linear plus addend (x's shape [1, 1, M, N], BFLOAT16 TILE, DRAM interleaved; a decoder's residual stream at one
// token): the finishing core of each output tile adds the addend's tile to the fp32 accumulator before it rounds the
// result to bf16 (one rounding where a separate add rounds twice). Needs 2 KB more L1 a core than gguf_linear.
ttnn::Tensor gguf_linear(const ttnn::Tensor & x, const gguf_linear_weight & w, const ttnn::Tensor & addend);

// One call of an expert-groups plan (the sparse matmul's indexed form): group g of the call multiplies its 32-row block
// of x by expert sticks[call][g]'s weight into output row block g, a group whose stick is 0xFFFF neither computed nor
// written. x: [1, per_call, M, K] BFLOAT16 TILE (M <= 32 rows a group, each group in its own tile row), or [1, 1, M, K]
// for one row block every group reads; sticks: UINT16 ROW_MAJOR rows of per_call (any leading shape); returns
// [1, per_call, M, N] BFLOAT16 TILE, DRAM interleaved. Every core takes its items of each group's expert in turn, from
// where the stack's placement put them. Where every group's row block and partials fit `l1_budget` (bytes a core's
// circular buffers may take) they stay in L1 for the call and each core runs its segments for every group in turn;
// otherwise two groups at a time (gguf_linear_l1_bytes at per_call).
ttnn::Tensor gguf_linear_experts(const ttnn::Tensor & x, const ttnn::Tensor & sticks, uint32_t call,
                                 const gguf_linear_weight & w, uint64_t l1_budget = 0);

// One token's k slots (sticks: one UINT16 row of k experts, none 0xFFFF): x [1, 1, M, K] BFLOAT16 TILE with M = 1
// (every slot reads the row) or M = k (slot q reads row q); returns [1, 1, k, N] BFLOAT16 TILE, row q the product with
// expert sticks[q]. Where they fit `l1_budget` the slots run side by side as one weight of k N, split over the grid as
// the decode op splits one weight (each core reading its slots' experts through runs of their placement), every slot
// computing x's M rows in one tile row and writing only its own into the result; otherwise one call of
// gguf_linear_experts.
ttnn::Tensor gguf_linear_experts_token(const ttnn::Tensor & x, const ttnn::Tensor & sticks,
                                       const gguf_linear_weight & w, uint64_t l1_budget);

// The GLU epilogue of a fused gate_up weight: N = 2 n with n a whole number of tiles, rows [0, n) the gate and [n, 2 n)
// the up projection. Each output tile pair is accumulated in fp32, act(gate) * up is computed in fp32 on the SFPU and
// rounded to BF16 once, and only the [.., n] product is written. The activations follow ggml_glu_op: GEGLU (tanh form),
// GEGLU_ERF, SWIGLU.
enum class gguf_glu : uint32_t { none = 0, gelu_tanh = 1, gelu_erf = 2, silu = 3 };

// Whether a weight of N rows takes the GLU epilogue: two halves of whole tiles.
bool gguf_linear_glu_supports(int64_t n);

// Whether gguf_linear_upload places a stack labelled `label` (a tensor name) gate tile beside up tile: a fused gate_up expert
// stack ("*ffn_gate_up_exps.weight") unless GGML_METALIUM_GGUF_GLU=0.
bool gguf_linear_glu_pairs(const char * label, int64_t n, int64_t experts);

// gguf_linear_experts_token with the GLU epilogue: x and sticks as there, returns [1, 1, k, N / 2] BFLOAT16 TILE. The slots
// run side by side (each output tile pair's gate and up K tiles one item range of the split); nullopt where they do not
// fit `l1_budget` or a core would read too many runs, and the caller runs the plain op and the GLU.
std::optional<ttnn::Tensor> gguf_linear_experts_token_glu(const ttnn::Tensor & x, const ttnn::Tensor & sticks,
                                                          const gguf_linear_weight & w, gguf_glu act, uint64_t l1_budget);

// gguf_linear with the GLU epilogue for one row: x [1, 1, 1, K]; returns [1, 1, 1, N / 2] BFLOAT16 TILE. nullopt as above.
std::optional<ttnn::Tensor> gguf_linear_glu(const ttnn::Tensor & x, const gguf_linear_weight & w, gguf_glu act,
                                            uint64_t l1_budget);

// Prefill: x [1, 1, M, K], BFLOAT16 TILE on the device; returns [1, 1, M, N] BFLOAT16 TILE, DRAM interleaved. Each
// weight tile is decoded once for all row blocks; up to 256 rows (512 for codebook formats) the K split keeps every
// core busy. Above, the K-blocked form: each core's N tiles over a range of the rows, K in blocks that fit L1, fp32
// partials summed in L1, the activation streamed once.
// form: the test's choice of the K-blocked form (true) or the N-pass form (false); unset: the default (K-blocked where the
// N-pass form has no plan or K is 256 tiles or more).
// senders: the K-blocked form's activation senders (gguf_linear_rows_senders): 0 = one collector, all of K.
ttnn::Tensor gguf_linear_rows(const ttnn::Tensor & x, const gguf_linear_weight & w,
                              std::optional<bool> form = std::nullopt, uint32_t senders = 0);

// The senders gguf_linear_rows takes for `want` (the gguf_rows_kpair path): 0 where the K-blocked form does not run or
// want is 0; want 2 or 4: K-paired with that many where its plan fits; want 1: 4 when that leaves each core as many N
// tiles as 2 do and no sender computes, else 2. why: set to the reason when the K-blocked form runs but no K-paired plan
// fits.
uint32_t gguf_linear_rows_senders(const ttnn::Tensor & x, const gguf_linear_weight & w, uint32_t want,
                                  std::optional<bool> form = std::nullopt, std::string * why = nullptr);

}  // namespace ttggml
