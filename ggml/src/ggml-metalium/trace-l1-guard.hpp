// SPDX-License-Identifier: MIT

#pragma once

// Whether a retained trace may replay over the L1 buffers live now. tt-metal checks a program's circular buffers against
// the lowest live L1 buffer when the program is enqueued, eagerly or under capture, and not when a trace replays. A
// buffer placed in L1 after the capture, below the lowest one live then (the GlobalSemaphores a collective's first call
// creates, an L1 result), can lie in the circular buffer range of a program the trace holds, and a replay overwrites it.
// A trace is current while the lowest live L1 address is at or above the one at its capture; else it is given back and
// captured again over the current L1. GGML_METALIUM_TRACE_L1_GUARD=0 replays without the check.
//
// With GGML_METALIUM_TRACE_KEEP_ACROSS_PROMPTS=1 a trace can outlive the L1 results its replays write: they are freed when
// another graph needs the L1. The trace still writes those addresses, and those of its temporaries, so the rule is strict: a
// trace is freed and kept only if L1 was empty when its capture began, and a freed trace replays only over an empty L1.

#include <cstddef>
#include <cstdint>
#include <optional>

// `at_capture` and `now`: the lowest occupied compute L1 address per bank, none when no L1 buffer is live.
inline bool ggml_metalium_trace_l1_current(std::optional<uint64_t> at_capture, std::optional<uint64_t> now)
{
    if (!now.has_value()) {
        return true;
    }
    return at_capture.has_value() && *now >= *at_capture;
}

// What a captured trace keeps in L1.
struct ggml_metalium_trace_l1_holdings {
    bool   empty_at_capture = false;   // nothing was live in L1 when the capture began
    size_t held             = 0;       // L1 results the capture released, kept only for their addresses
    size_t held_shared      = 0;       // of those, with another owner
    size_t bound            = 0;       // L1 results bound to nodes, readback rows and pinned inputs
};

// What to do with a captured trace when another graph needs the L1 it keeps. give_back: the key captures again without a new
// eager pass.
enum class ggml_metalium_trace_l1_release { nothing, evict, free_and_keep, give_back };

inline ggml_metalium_trace_l1_release ggml_metalium_trace_l1_release_for(bool keep_across_prompts, const ggml_metalium_trace_l1_holdings & h)
{
    if (h.held + h.bound == 0) {
        return ggml_metalium_trace_l1_release::nothing;
    }
    if (!keep_across_prompts) {
        return ggml_metalium_trace_l1_release::evict;
    }
    return h.empty_at_capture && h.held_shared == 0 && h.bound == 0 ? ggml_metalium_trace_l1_release::free_and_keep
                                                                    : ggml_metalium_trace_l1_release::give_back;
}

// `freed`: the trace's L1 results were freed. `guard`: GGML_METALIUM_TRACE_L1_GUARD, which a freed trace does not heed.
inline bool ggml_metalium_trace_l1_replays(bool freed, bool guard, std::optional<uint64_t> at_capture, std::optional<uint64_t> now)
{
    if (freed) {
        return !now.has_value();
    }
    return !guard || ggml_metalium_trace_l1_current(at_capture, now);
}

// Whether a capture that loaded an uncached program counts toward the key's retries: not when no eager pass of the key ran
// since its trace was given back, where a missing program is expected.
inline bool ggml_metalium_trace_miss_counts(bool own_eager_pass)
{
    return own_eager_pass;
}
