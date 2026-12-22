// SPDX-License-Identifier: MIT

#pragma once

// The DRAM side of the trace intermediate reservation (compute-policy.hpp, "Trace intermediate reservation"): what
// a capture pass allocated and freed, read off tt-metal's allocator events, and the placeholders that keep those
// ranges for the trace's life.

#include "compute-policy.hpp"

#include <tt-metalium/graph_tracking.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tt::tt_metal {
class Buffer;
namespace distributed {
class MeshDevice;
class MeshBuffer;
}  // namespace distributed
}  // namespace tt::tt_metal

// Every DRAM buffer allocated and freed while the log is pushed on tt-metal's graph tracker (a capture pass's node
// loop, whose freed ranges the reservation keeps, or an eager pass's, whose freed sum bounds the capture's plan; the
// tracker is per thread). Not a capture processor: ttnn keeps its normal tensor bookkeeping. push and pop are
// idempotent and the destructor pops, so the tracker never keeps a pointer to a dead log. A buffer freed inside a
// release scope (the activation-release schedule unbinding an output a capture pass holds for its replays) leaves
// `live` without becoming a hazard. count_release counts the `live` buffers a capture pass holds as the release is
// made. A buffer allocated before the pass is no take of the capture. The log also counts the device programs the pass
// enqueues: the unit of the command-buffer estimate (ggml_metalium_trace_command_bytes_estimate).
struct metalium_capture_allocation_log final : tt::tt_metal::IGraphProcessor {
    struct live_buffer : ggml_metalium_dram_range { uint64_t id; };   ///< a footprint and its allocation's event id
    std::unordered_map<const tt::tt_metal::Buffer*, live_buffer> live;   ///< allocated in the pass, still allocated
    std::vector<ggml_metalium_dram_range> freed;   ///< allocated in the pass and freed in it: what a replay writes into free DRAM
    std::vector<ggml_metalium_dram_range> unwound; ///< of `freed`: freed while an exception was in flight (the failing op's own allocations, live at the fault)
    std::vector<ggml_metalium_dram_range> freed_before;   ///< allocated before the pass, freed in it (the results the pass replaced)
    uint64_t released_bytes = 0;                   ///< per bank: the buffers of `live` count_release counted, each once while it is allocated
    std::unordered_set<const tt::tt_metal::Buffer*> released_buffers;   ///< of them, the ones still allocated
    // tt-metal's DRAM high water mark of the pass: the highest end, per bank, of every DRAM buffer allocated or freed while
    // the log is pushed (this thread's events only).
    uint64_t high_water_mark = 0;
    uint32_t releasing = 0;                        ///< depth of the release scope (release_scope)
    uint64_t programs = 0;                         ///< device programs enqueued while pushed (track_program)
    // Every DRAM allocation and free in order, with footprint, side and whether the free ran inside a release scope: the
    // sequence the reservation's prediction replays (ggml_metalium_trace_predict_reserve). An allocation and its free share
    // an id; a buffer allocated before the pass is freed under an id of its own.
    std::vector<ggml_metalium_trace_alloc_event> events;
    uint64_t next_event_id = 0;
    uint32_t node = UINT32_MAX;                    ///< the node the dispatch runs (its node loop sets it; UINT32_MAX outside it)
    bool pushed = false;
    // GGML_METALIUM_TRACE_ALLOC_BACKTRACE=1 (debugging aid): the call stack of each live DRAM allocation, printed with the
    // buffers a capture leaves alive that its state does not own.
    std::unordered_map<const tt::tt_metal::Buffer*, std::vector<void*>> backtraces;

    void release_scope(bool enter) { if (enter) releasing++; else if (releasing > 0) releasing--; }
    void count_release(const tt::tt_metal::Buffer* buffer);   ///< a buffer a release unbinds that a capture pass holds (looked up, not read)

    ~metalium_capture_allocation_log() override { pop(); }
    bool is_capture_processor() const override { return false; }
    void track_allocate(const tt::tt_metal::Buffer* buffer) override;
    void track_deallocate(tt::tt_metal::Buffer* buffer) override;
    void track_program(tt::tt_metal::Program* /*program*/, const tt::tt_metal::IDevice* /*device*/) override { programs++; }

    void push();   ///< onto the calling thread's tracker, cleared
    void pop();
};

// The reservation of one capture: the placeholders kept for the trace's life and what they cost.
struct metalium_trace_reservation {
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> plugs;   ///< kept: each holds a hazardous range
    uint64_t reserved_bytes = 0;   ///< device-wide (per bank x banks) DRAM the kept plugs take
    uint64_t hazard_bytes = 0;     ///< device-wide bytes the capture freed and a replay writes (merged: a range freed twice counts once)
    size_t requests = 0;           ///< placeholders allocated: the kept runs (`plugs.size()`) and the decoys released once the plan ran
    std::string failure;           ///< empty when every hazardous range is reserved
};

// Reserve `hazards` (per-bank ranges the capture pass allocated and freed) on `mesh`: the plan of
// ggml_metalium_trace_plan_reserve over the free DRAM, each request checked against its block. A request that lands
// elsewhere or is refused ends the reservation with `failure` set and nothing kept.
metalium_trace_reservation metalium_trace_reserve(
    tt::tt_metal::distributed::MeshDevice * mesh, const std::vector<ggml_metalium_dram_range> & hazards);

// The free DRAM blocks per bank, ascending: the complement of every DRAM buffer currently allocated (including retained
// traces' command buffers, which are allocated top-down in the dynamic trace mode).
std::vector<ggml_metalium_dram_range> metalium_dram_free_blocks(tt::tt_metal::distributed::MeshDevice * mesh);

// A placeholder of `bytes_per_bank` in every DRAM bank, bottom-up (or top-down), where the allocator puts it. Throws
// the allocator's refusal.
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> metalium_dram_plug(
    tt::tt_metal::distributed::MeshDevice * mesh, uint64_t bytes_per_bank, uint32_t banks, bool bottom_up = true);

// The command buffer slot of one capture: the placeholder P and the fences over every free block above it, held from
// before begin_trace_capture until the close. Released by assigning an empty slot.
struct metalium_trace_slot {
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> placeholder;   ///< P; freed by the hook for the command buffer
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> fences;
    ggml_metalium_dram_range range{0, 0};   ///< P per bank; empty when no slot is held
    std::string failure;                    ///< why the placement was given up; empty when placed
};

// Place `seat` on `mesh`: P top-down, then every fence top-down, highest first, each checked to land where the seat put
// it. A landing elsewhere or a refusal releases everything placed and sets `failure`.
metalium_trace_slot metalium_trace_slot_place(
    tt::tt_metal::distributed::MeshDevice * mesh, const ggml_metalium_trace_slot_seat & seat, uint32_t banks);

// The hand-back inside end_trace_capture. tt-metal allocates the command buffer after it stops tracking the window's
// DRAM marks and asks the thread's graph hook before the allocator places a buffer. This runs from the backend's hook
// while a scope holds it, before the guard judges the allocation. It acts on the first DRAM allocation it sees (the
// command buffer) and frees the slot when ggml_metalium_trace_slot_hand_back_for says so against `mark`.
class metalium_trace_slot_hook {
public:
    metalium_trace_slot_hook(tt::tt_metal::distributed::MeshDevice * mesh, metalium_trace_slot & slot, uint64_t mark)
        : mesh_(mesh), slot_(slot), mark_(mark) {}

    void hook_allocate(const tt::tt_metal::Buffer * buffer);

    const tt::tt_metal::Buffer * command = nullptr;   ///< the command buffer, once seen: its address is read after the close
    uint64_t command_bytes = 0;                       ///< S, per bank
    ggml_metalium_trace_slot_hand_back decision;

private:
    tt::tt_metal::distributed::MeshDevice * mesh_;
    metalium_trace_slot & slot_;
    uint64_t mark_;
};

// GGML_METALIUM_TRACE_RESERVE_DEBUG=1: every allocator event the log sees, the plan's inputs and every placeholder's
// landing, in the log.
bool metalium_trace_reserve_debug();
// GGML_METALIUM_TRACE_ALLOC_BACKTRACE=1: keep each capture-pass DRAM allocation's call stack; print one.
bool metalium_trace_alloc_backtrace();
void metalium_print_backtrace(const std::vector<void*> & frames);

// The allocation guard. Inside a scope on this thread, a DRAM or TRACE request the allocator would refuse throws the
// allocator's own message under GGML_METALIUM_ALLOC_GUARD_PREFIX while a captured trace other than the scope's
// `exclude` is retained on its mesh, so a recovery evicts for it and no TT_FATAL is printed (guarded_oom). With nothing
// retained the allocator is asked and prints (passthrough); a partial readback the tile pages serve is still served
// from them. On by default; GGML_METALIUM_ALLOC_GUARD=0 turns it off.
struct metalium_allocation_guard_counters {
    std::atomic<uint64_t> guarded_oom{0};
    std::atomic<uint64_t> passthrough{0};
    std::atomic<uint64_t> unarmed{0};   ///< outermost scopes, the guard on, in which the thread's graph hook slot was taken
};
extern metalium_allocation_guard_counters g_metalium_allocation_guard;

// Whether a captured trace other than `exclude` is retained on `device`: what a recovery can evict.
bool metalium_trace_retained_on(const tt::tt_metal::IDevice * device, const void * exclude);

// An armed scope on this thread (RAII). The first scope that needs the thread's one graph hook (for the guard or for
// `slot`) installs it and removes it at its end; the outermost sets `exclude`, the state of the graph in flight.
class metalium_allocation_guard_scope {
public:
    explicit metalium_allocation_guard_scope(const void * exclude = nullptr, metalium_trace_slot_hook * slot = nullptr);
    ~metalium_allocation_guard_scope();
    metalium_allocation_guard_scope(const metalium_allocation_guard_scope &) = delete;
    metalium_allocation_guard_scope & operator=(const metalium_allocation_guard_scope &) = delete;

    bool hooked() const;

private:
    metalium_trace_slot_hook * slot_;
    bool installed_ = false;
};

// The DRAM and TRACE bytes a bank has been asked for since the process began, as the hooks saw them, and this thread's hook window (0: no hook).
// Only a difference within one window means anything, and it misses what another thread allocates outside every scope.
ggml_metalium_dram_asked metalium_allocation_guard_dram_asked();

// Test hook: the next `count` DRAM requests of at most `max_per_bank` B per bank judged on this thread are refused
// whatever the free list holds.
void metalium_allocation_guard_refuse(size_t count, uint64_t max_per_bank);
