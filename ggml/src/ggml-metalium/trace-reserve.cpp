// SPDX-License-Identifier: MIT

#include "trace-reserve.hpp"
#include "metalium-log.hpp"

#include "impl/buffers/buffer_impl.hpp"

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/hal_types.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <cstdlib>
#include <execinfo.h>
#include <exception>
#include <stdexcept>
#include <string_view>

using tt::tt_metal::Buffer;
using tt::tt_metal::BufferType;
using tt::tt_metal::distributed::DeviceLocalBufferConfig;
using tt::tt_metal::distributed::MeshBuffer;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::ReplicatedBufferConfig;

bool metalium_trace_reserve_debug() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_TRACE_RESERVE_DEBUG");
    return on;
}

// The block the DRAM bank manager holds for a buffer in every bank: aligned_size_per_bank is the same expression
// the bank manager sizes its allocation with.
static ggml_metalium_dram_range metalium_dram_footprint(const Buffer * buffer) {
    const uint64_t begin = buffer->address();
    return {begin, begin + buffer->aligned_size_per_bank()};
}

std::vector<ggml_metalium_dram_range> metalium_dram_free_blocks(MeshDevice * mesh) {
    const tt::tt_metal::Allocator & allocator = *mesh->allocator();
    const uint64_t base = allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::DRAM);
    const uint64_t end = base + allocator.get_bank_size(BufferType::DRAM);
    std::vector<ggml_metalium_dram_range> allocated;
    for (const Buffer * buffer : allocator.get_allocated_buffers()) {
        if (buffer->buffer_type() == BufferType::DRAM && buffer->is_allocated()) {
            allocated.push_back(metalium_dram_footprint(buffer));
        }
    }
    if (metalium_trace_reserve_debug()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] DRAM base={:#x} end={:#x}", base, end);
        for (const ggml_metalium_dram_range & a : allocated) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   allocated {:#x}-{:#x} ({})", a.begin, a.end, a.size());
    }
    return ggml_metalium_dram_free_ranges(std::move(allocated), base, end);
}

void metalium_capture_allocation_log::track_allocate(const Buffer * buffer) {
    if (metalium_trace_reserve_debug()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] alloc type={} addr={:#x} per_bank={} size={} page={} bottom_up={} ptr={} node={}",
            static_cast<int>(buffer->buffer_type()), buffer->address(), buffer->aligned_size_per_bank(), buffer->size(), buffer->page_size(), buffer->impl().bottom_up(), static_cast<const void *>(buffer),
            node == UINT32_MAX ? -1 : static_cast<int64_t>(node));
    }
    if (buffer->buffer_type() == BufferType::DRAM) {
        const ggml_metalium_dram_range footprint = metalium_dram_footprint(buffer);
        live[buffer] = {footprint, next_event_id};
        high_water_mark = std::max(high_water_mark, footprint.end);
        events.push_back({/*allocate*/ true, next_event_id++, footprint, buffer->impl().bottom_up(), /*held*/ false, node});
        if (metalium_trace_alloc_backtrace()) {
            std::vector<void*> frames(48);
            frames.resize(static_cast<size_t>(::backtrace(frames.data(), static_cast<int>(frames.size()))));
            backtraces[buffer] = std::move(frames);
        }
    }
}

bool metalium_trace_alloc_backtrace() {
    static const bool on = ggml_metalium_env_flag("GGML_METALIUM_TRACE_ALLOC_BACKTRACE");
    return on;
}

void metalium_print_backtrace(const std::vector<void*> & frames) {
    char ** names = ::backtrace_symbols(frames.data(), static_cast<int>(frames.size()));
    for (size_t i = 0; i < frames.size(); i++) {
        metalium_log(GGML_LOG_LEVEL_DEBUG, "[trace-unowned]     #{} {}", i, names != nullptr ? names[i] : "?");
    }
    std::free(names);
}

void metalium_capture_allocation_log::track_deallocate(Buffer * buffer) {
    if (buffer->buffer_type() != BufferType::DRAM) {
        return;
    }
    // tt-metal's deletion mark: every DRAM free, the buffers allocated before the pass and those freed in a release
    // scope included (the block the bank manager gives back is the footprint, FreeListOpt::get_allocation_size).
    high_water_mark = std::max(high_water_mark, metalium_dram_footprint(buffer).end);
    auto it = live.find(buffer);
    if (metalium_trace_reserve_debug()) {
        metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] free{} addr={:#x} per_bank={} size={} ptr={} scope={} node={}", it == live.end() ? "-before" : "",
            buffer->address(), buffer->aligned_size_per_bank(), buffer->size(), static_cast<const void *>(buffer), releasing,
            node == UINT32_MAX ? -1 : static_cast<int64_t>(node));
    }
    released_buffers.erase(buffer);
    backtraces.erase(buffer);
    events.push_back({/*allocate*/ false, it != live.end() ? it->second.id : next_event_id++, metalium_dram_footprint(buffer),
                      /*bottom_up*/ true, /*held*/ releasing != 0, node});
    if (it == live.end()) {
        freed_before.push_back(metalium_dram_footprint(buffer));
        return;
    }
    if (releasing == 0) {
        freed.push_back(it->second);
        if (std::uncaught_exceptions() > 0) {
            unwound.push_back(it->second);
        }
    }
    live.erase(it);
}

void metalium_capture_allocation_log::count_release(const Buffer * buffer) {
    const auto it = live.find(buffer);
    if (it != live.end() && released_buffers.insert(buffer).second) {
        released_bytes += it->second.size();
    }
}

void metalium_capture_allocation_log::push() {
    if (pushed) {
        return;
    }
    live.clear();
    freed.clear();
    unwound.clear();
    freed_before.clear();
    released_bytes = 0;
    released_buffers.clear();
    backtraces.clear();
    releasing = 0;
    high_water_mark = 0;
    programs = 0;
    events.clear();
    next_event_id = 0;
    node = UINT32_MAX;
    tt::tt_metal::GraphTracker::instance().push_processor(std::shared_ptr<tt::tt_metal::IGraphProcessor>(this, [](auto *) {}));
    pushed = true;
}

void metalium_capture_allocation_log::pop() {
    if (!pushed) {
        return;
    }
    tt::tt_metal::GraphTracker::instance().pop_processor();
    pushed = false;
}

// A placeholder of `bytes_per_bank` in every DRAM bank. The bank manager spreads a buffer's pages over the banks and
// takes one footprint in each, so `banks` pages of `bytes_per_bank / pages_per_bank` occupy exactly that; the page is
// the largest power of two dividing the footprint, at most 1 GiB (a free block's size is a multiple of the allocator
// alignment, itself a power of two).
std::shared_ptr<MeshBuffer> metalium_dram_plug(MeshDevice * mesh, uint64_t bytes_per_bank, uint32_t banks, bool bottom_up) {
    uint64_t page = bytes_per_bank & (~bytes_per_bank + 1);
    page = std::min<uint64_t>(page, uint64_t(1) << 30);
    const DeviceLocalBufferConfig local{
        .page_size = page,
        .buffer_type = BufferType::DRAM,
        .sharding_args = {},
        .bottom_up = bottom_up,
    };
    const ReplicatedBufferConfig global{.size = bytes_per_bank * banks};
    return MeshBuffer::create(global, local, mesh);
}

metalium_trace_reservation metalium_trace_reserve(MeshDevice * mesh, const std::vector<ggml_metalium_dram_range> & freed) {
    metalium_trace_reservation result;
    // A range freed, allocated over again and freed again in the pass is one hazard.
    const std::vector<ggml_metalium_dram_range> hazards = ggml_metalium_dram_ranges_merge(freed);
    if (hazards.empty()) {
        return result;
    }
    struct placed {
        ggml_metalium_dram_range range;
        std::shared_ptr<MeshBuffer> plug;
    };
    std::vector<placed> placeholders;
    uint32_t banks = 0;
    try {
        banks = mesh->allocator()->get_num_banks(BufferType::DRAM);
        result.hazard_bytes = ggml_metalium_dram_ranges_bytes(hazards) * banks;
        if (metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] plan: banks={}", banks);
            for (const ggml_metalium_dram_range & h : hazards) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   hazard    {:#x}-{:#x} ({})", h.begin, h.end, h.size());
        }
        std::vector<ggml_metalium_dram_range> free = metalium_dram_free_blocks(mesh);
        if (metalium_trace_reserve_debug()) {
            for (const ggml_metalium_dram_range & f : free) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   free      {:#x}-{:#x} ({})", f.begin, f.end, f.size());
        }
        const ggml_metalium_trace_reserve_plan plan = ggml_metalium_trace_plan_reserve(free, hazards);
        if (metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   plan floor={} top={:#x} whole={} split={}", plan.floor, plan.top, plan.whole.size(), plan.split.size());
        }
        // The blocks the plan requests whole and has not filled yet: the only right landings of a whole request. A
        // free block the plan did not request (above the highest hazardous block, or too small for every request
        // made above it) is never a landing site under the lowest-address first fit; a request that lands in one
        // means another policy, and the reservation ends.
        std::vector<ggml_metalium_dram_range> pending;
        for (const ggml_metalium_trace_plug & request : plan.whole) {
            pending.push_back(request.block);
        }
        for (const ggml_metalium_trace_plug & request : plan.whole) {
            std::shared_ptr<MeshBuffer> plug = metalium_dram_plug(mesh, request.bytes, banks);
            const ggml_metalium_dram_range landed{plug->address(), plug->address() + request.bytes};
            result.requests++;
            if (metalium_trace_reserve_debug()) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   whole request {} for block {:#x} landed {:#x}", request.bytes, request.block.begin, landed.begin);
            auto block = std::find(pending.begin(), pending.end(), landed);
            if (block == pending.end()) {
                result.failure = fmt::format("a placeholder of {} bytes per bank landed at {:#x}, not in a free block of that size the plan requested (meant for {:#x})",
                    request.bytes, landed.begin, request.block.begin);
                return result;
            }
            pending.erase(block);
            placeholders.push_back({landed, std::move(plug)});
        }
        const ggml_metalium_dram_range * block = nullptr;
        for (const ggml_metalium_trace_split & request : plan.split) {
            if (block == nullptr || !(*block == request.block)) {
                auto whole = std::find_if(placeholders.begin(), placeholders.end(), [&](const placed & p) { return p.range == request.block; });
                if (whole == placeholders.end()) {
                    result.failure = fmt::format("no whole placeholder to split at {:#x}", request.block.begin);
                    return result;
                }
                placeholders.erase(whole);   // its block is free again: the lowest-address block each of its requests fits
                block = &request.block;
            }
            std::shared_ptr<MeshBuffer> plug = metalium_dram_plug(mesh, request.range.size(), banks);
            const ggml_metalium_dram_range landed{plug->address(), plug->address() + request.range.size()};
            result.requests++;
            if (metalium_trace_reserve_debug()) {
                metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   split request {} ({}) for block {:#x} at {:#x} landed {:#x}",
                    request.range.size(), request.keep ? "run" : "gap", request.block.begin, request.range.begin, landed.begin);
            }
            if (landed.begin != request.range.begin) {
                result.failure = fmt::format("the placeholder of {} bytes per bank for the {} at {:#x} landed at {:#x} (block {:#x})",
                    request.range.size(), request.keep ? "hazardous run" : "gap", request.range.begin, landed.begin, request.block.begin);
                return result;
            }
            placeholders.push_back({landed, std::move(plug)});
        }
    } catch (const std::exception & e) {
        std::string_view line(e.what());
        result.failure = std::string(line.substr(0, line.find('\n')));
        return result;
    }
    for (placed & p : placeholders) {
        const bool keep = std::any_of(hazards.begin(), hazards.end(), [&](const ggml_metalium_dram_range & h) { return p.range.intersects(h); });
        if (metalium_trace_reserve_debug()) metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve]   placeholder {:#x}-{:#x} ({}) {}", p.range.begin, p.range.end, p.range.size(), keep ? "kept" : "decoy");
        if (!keep) {
            continue;   // a decoy: released with `placeholders`
        }
        result.reserved_bytes += p.range.size() * banks;
        result.plugs.push_back(std::move(p.plug));
    }
    return result;
}

metalium_trace_slot metalium_trace_slot_place(MeshDevice * mesh, const ggml_metalium_trace_slot_seat & seat, uint32_t banks) {
    metalium_trace_slot slot;
    const auto place = [&](const ggml_metalium_dram_range & meant, const char * what) {
        std::shared_ptr<MeshBuffer> plug = metalium_dram_plug(mesh, meant.size(), banks, /*bottom_up*/ false);
        if (plug->address() != meant.begin) {
            slot.failure = fmt::format("the {} of {} bytes per bank landed at {:#x}, not at {:#x}", what, meant.size(), plug->address(), meant.begin);
        }
        return plug;
    };
    try {
        slot.placeholder = place(seat.slot, "slot");
        for (const ggml_metalium_dram_range & fence : seat.fences) {
            if (!slot.failure.empty()) {
                break;
            }
            slot.fences.push_back(place(fence, "fence"));
        }
    } catch (const std::exception & e) {
        std::string_view line(e.what());
        slot.failure = std::string(line.substr(0, line.find('\n')));
    }
    if (!slot.failure.empty()) {
        return { {}, {}, {0, 0}, std::move(slot.failure) };
    }
    slot.range = seat.slot;
    return slot;
}

void metalium_trace_slot_hook::hook_allocate(const Buffer * buffer) {
    if (command != nullptr || buffer->buffer_type() != BufferType::DRAM) {
        return;
    }
    command = buffer;
    command_bytes = buffer->aligned_size_per_bank();
    try {
        decision = ggml_metalium_trace_slot_hand_back_for(metalium_dram_free_blocks(mesh_), slot_.range, command_bytes, mark_);
        if (decision.release) {
            slot_.placeholder.reset();
        }
        if (metalium_trace_reserve_debug()) {
            metalium_log(GGML_LOG_LEVEL_INFO, "[trace-reserve] hand-back: slot {:#x}-{:#x}, command buffer {} B a bank, mark {:#x}: {} (landing {:#x})",
                slot_.range.begin, slot_.range.end, command_bytes, mark_, decision.release ? "the slot is freed" : "the slot stays",
                decision.landing);
        }
    } catch (const std::exception &) {
        decision = {};   // the slot stays: tt-metal places the buffer as without it
    }
}

metalium_allocation_guard_counters g_metalium_allocation_guard;

namespace {

const bool g_metalium_allocation_guard_on = ggml_metalium_env_flag("GGML_METALIUM_ALLOC_GUARD", true);

// The guard on this thread: the scope depth, whether the backend's graph hook holds the thread's slot and whether a
// scope of the outermost one found it taken, the state of the graph in flight, the command buffer slot's hand-back of a
// capture's close, the test hook's forced refusals, and the bound: a lower bound on one DRAM allocator's largest free
// block, so a request it holds is judged without a statistics read. A read sets it, a request let through lowers it by
// its need (placing n takes at most n from the largest block), a free leaves it (no block shrinks). It goes at the
// hook's install, a TRACE request, another allocator's, a refusal, and a request judged on another thread since (the
// epoch); an allocation on another thread outside every scope is not seen (as the capture window's foreign=). A refusal
// is always a read's.
struct metalium_allocation_guard_thread {
    uint32_t depth = 0;
    bool hooked = false;
    bool unarmed = false;
    const void * exclude = nullptr;
    metalium_trace_slot_hook * slot = nullptr;
    size_t refuse = 0;
    uint64_t refuse_max_per_bank = 0;
    const tt::tt_metal::Allocator * bound_allocator = nullptr;   ///< null: no bound
    uint64_t bound = 0;
    uint64_t bound_epoch = 0;   ///< the epoch after this thread's last judged request
    uint64_t window = 0;        ///< the number of the hook's install, 0 without one
};
thread_local metalium_allocation_guard_thread t_metalium_allocation_guard;

// DRAM and TRACE bytes per bank the hooks saw asked for, and how often a hook was installed.
std::atomic<uint64_t> g_metalium_dram_asked{0};
std::atomic<uint64_t> g_metalium_hook_installs{0};

// DRAM and TRACE requests judged on every thread.
std::atomic<uint64_t> g_metalium_allocation_guard_epoch{0};

// The guard's judgement of `buffer` before the allocator places it.
void metalium_allocation_guard_check(const Buffer * buffer) {
    const BufferType type = buffer->buffer_type();
    if (type != BufferType::DRAM && type != BufferType::TRACE) {
        return;
    }
    metalium_allocation_guard_thread & guard = t_metalium_allocation_guard;
    const tt::tt_metal::Allocator * allocator = buffer->allocator();
    const uint64_t per_bank = buffer->aligned_size_per_bank();
    const uint64_t need = ggml_metalium_alloc_guard_need(per_bank, buffer->alignment());
    const bool forced = guard.refuse != 0 && type == BufferType::DRAM && per_bank <= guard.refuse_max_per_bank;
    const uint64_t epoch = g_metalium_allocation_guard_epoch.fetch_add(1, std::memory_order_relaxed);
    const bool bounded = !forced && type == BufferType::DRAM && allocator == guard.bound_allocator && epoch == guard.bound_epoch;
    const auto keep = [&](uint64_t largest) {
        guard.bound_allocator = allocator;
        guard.bound = largest - need;
        guard.bound_epoch = epoch + 1;
    };
    guard.bound_allocator = nullptr;
    if (bounded && need <= guard.bound) {
        keep(guard.bound);
        return;
    }
    const tt::tt_metal::Statistics stats = allocator->get_statistics(type);
    if (need <= stats.largest_free_block_bytes) {
        if (!forced) {
            if (type == BufferType::DRAM) {
                keep(stats.largest_free_block_bytes);
            }
            return;
        }
        guard.refuse--;
    }
    if (!metalium_trace_retained_on(buffer->device(), guard.exclude)) {
        g_metalium_allocation_guard.passthrough++;
        return;
    }
    g_metalium_allocation_guard.guarded_oom++;
    throw std::runtime_error(ggml_metalium_alloc_guard_text(buffer->aligned_size(), type == BufferType::TRACE ? "TRACE" : "DRAM",
        buffer->num_cores().value_or(allocator->get_num_banks(type)), per_bank, allocator->get_bank_size(type), stats.total_allocated_bytes,
        stats.total_free_bytes, stats.largest_free_block_bytes));
}

// The backend's graph hook: the slot's hand-back, then the guard's judgement, of every allocation; it answers false
// everywhere, so tt-metal proceeds as without it.
class metalium_backend_graph_hook final : public tt::tt_metal::IGraphHooks {
public:
    bool hook_allocate(const Buffer * buffer) override {
        if (buffer->buffer_type() == BufferType::DRAM || buffer->buffer_type() == BufferType::TRACE) {
            g_metalium_dram_asked.fetch_add(ggml_metalium_alloc_guard_need(buffer->aligned_size_per_bank(), buffer->alignment()), std::memory_order_relaxed);
        }
        if (t_metalium_allocation_guard.slot != nullptr) {
            t_metalium_allocation_guard.slot->hook_allocate(buffer);
        }
        if (g_metalium_allocation_guard_on) {
            metalium_allocation_guard_check(buffer);
        }
        return false;
    }
    bool hook_deallocate(Buffer * /*buffer*/) override { return false; }
    bool hook_program(tt::tt_metal::Program * /*program*/) override { return false; }
    bool hook_write_to_device(const Buffer * /*buffer*/) override { return false; }
    bool hook_read_from_device(Buffer * /*buffer*/) override { return false; }
    bool hook_read_from_device(const MeshBuffer * /*mesh_buffer*/) override { return false; }
    bool hook_write_to_device(const MeshBuffer * /*mesh_buffer*/) override { return false; }
};

}  // namespace

metalium_allocation_guard_scope::metalium_allocation_guard_scope(const void * exclude, metalium_trace_slot_hook * slot) : slot_(slot) {
    metalium_allocation_guard_thread & guard = t_metalium_allocation_guard;
    if (guard.depth++ == 0) {
        guard.exclude = exclude;
        guard.unarmed = false;
    }
    if (slot != nullptr) {
        guard.slot = slot;
    }
    if (guard.hooked || (!g_metalium_allocation_guard_on && slot == nullptr)) {
        return;
    }
    static const std::shared_ptr<metalium_backend_graph_hook> hook = std::make_shared<metalium_backend_graph_hook>();
    installed_ = guard.hooked = tt::tt_metal::GraphTracker::instance().add_hook(hook);
    guard.window = installed_ ? ++g_metalium_hook_installs : 0;
    guard.bound_allocator = nullptr;
    if (!installed_ && g_metalium_allocation_guard_on && !guard.unarmed) {
        guard.unarmed = true;
        g_metalium_allocation_guard.unarmed++;
    }
}

metalium_allocation_guard_scope::~metalium_allocation_guard_scope() {
    metalium_allocation_guard_thread & guard = t_metalium_allocation_guard;
    if (slot_ != nullptr) {
        guard.slot = nullptr;
    }
    if (installed_) {
        tt::tt_metal::GraphTracker::instance().clear_hook();   // also empties its set of hooked buffers, to which this hook adds none
        guard.hooked = false;
        guard.window = 0;
    }
    if (--guard.depth == 0) {
        guard.exclude = nullptr;
    }
}

bool metalium_allocation_guard_scope::hooked() const {
    return t_metalium_allocation_guard.hooked;
}

ggml_metalium_dram_asked metalium_allocation_guard_dram_asked() {
    return {t_metalium_allocation_guard.window, g_metalium_dram_asked.load(std::memory_order_relaxed)};
}

void metalium_allocation_guard_refuse(size_t count, uint64_t max_per_bank) {
    t_metalium_allocation_guard.refuse = count;
    t_metalium_allocation_guard.refuse_max_per_bank = max_per_bank;
}
