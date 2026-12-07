#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "Macros.h"

namespace tensorplay {
namespace cuda {
namespace memhist {

// One Python frame captured alongside an allocation.  Collection happens in
// the binding layer, which owns the interpreter; this module only stores and
// deduplicates the plain data.
struct Frame {
    std::string file;
    std::string func;
    int32_t line = 0;
};

// Actions recorded in the allocator trace.  The spelling of each value is
// part of the stored snapshot format.
enum class Action {
    Alloc,
    FreeRequested,
    FreeCompleted,
    SegmentAlloc,
    SegmentFree,
    SegmentMap,
    SegmentUnmap,
    Oom,
    Snapshot,
    Annotate,
};

const char* action_name(Action action);

// One allocator event.  ``stack`` is an interned frame-chain id (0 when no
// context was captured for the event).
struct TraceEntry {
    Action action = Action::Alloc;
    uint64_t seq = 0;
    void* addr = nullptr;
    size_t size = 0;
    int64_t stream = 0;
    uint64_t device_free = 0;  // OOM only
    uint64_t pool_id = 0;
    int device = -1;
    bool cuda = true;
    double time_us = 0.0;
    uint32_t stack = 0;
    std::string user_metadata;
};

// Recording configuration.  ``enabled`` is false until the binding turns it
// on; the hot path then pays one acquire-load per allocation.
struct Settings {
    bool enabled = false;
    bool record_all = true;      // keep the full alloc/free history
    bool context_state = false;  // stacks for live allocations
    bool context_alloc = false;  // stacks for alloc events
    bool context_free = false;   // stacks for free events
    bool cpp_stacks = false;
    bool compile_context = false;
    bool global_annotations = false;
    bool record_cuda = true;
    bool record_pinned_host = false;
    size_t max_entries = static_cast<size_t>(-1);
    std::vector<std::string> skip_actions;
};

// Replaces the whole configuration.  ``clear`` drops any recorded events and
// per-block context first.
TENSORPLAY_API void configure(const Settings& settings, bool clear);

// Current configuration, copied under the recorder lock.
TENSORPLAY_API Settings settings();

// Cheap gate for call sites that would otherwise build arguments.
TENSORPLAY_API bool enabled();

// True while any ``context_*`` flag asks for stack capture.  The binding
// entry hook checks this before walking the interpreter frames.
TENSORPLAY_API bool context_enabled();

// Per-thread metadata stamped onto every event the thread produces.
TENSORPLAY_API void set_thread_metadata(const std::string& metadata);
TENSORPLAY_API std::string thread_metadata();

// Stashes the calling operation's Python frames.  The binding entry hook
// calls this while the interpreter lock is held; the allocator later consumes
// the frames from a thread that does not hold it.
TENSORPLAY_API void set_pending_stack(std::vector<Frame>&& frames);

// Interns the thread's pending frames and returns the chain id, or 0 when
// context capture is off or no frames were stashed.
TENSORPLAY_API uint32_t capture_stack();

// Resolves an interned chain id, outermost frame first.
TENSORPLAY_API std::vector<Frame> frames(uint32_t id);

// Event recorders.  Callers capture stacks themselves (outside any allocator
// lock) and pass the interned id; none of these re-enter the interpreter.
TENSORPLAY_API void record_alloc(void* addr, size_t size, int device,
                                 int64_t stream, uint64_t pool_id,
                                 uint32_t stack);
TENSORPLAY_API void record_free_requested(void* addr, size_t size, int device,
                                          int64_t stream, uint64_t pool_id,
                                          uint32_t stack);
TENSORPLAY_API void record_free_completed(void* addr, size_t size, int device,
                                          int64_t stream, uint64_t pool_id,
                                          uint32_t stack);
TENSORPLAY_API void record_segment_alloc(void* addr, size_t size, int device,
                                         int64_t stream, uint64_t pool_id,
                                         uint32_t stack);
TENSORPLAY_API void record_segment_free(void* addr, size_t size, int device,
                                        uint64_t pool_id);
TENSORPLAY_API void record_segment_map(void* addr, size_t size, int device,
                                       int64_t stream, uint64_t pool_id,
                                       uint32_t stack);
TENSORPLAY_API void record_segment_unmap(void* addr, size_t size, int device,
                                         int64_t stream, uint64_t pool_id);
TENSORPLAY_API void record_oom(size_t requested, size_t device_free,
                               int device);
TENSORPLAY_API void record_snapshot();
TENSORPLAY_API void record_annotate(void* addr, size_t size, int device,
                                    int64_t stream, uint64_t pool_id,
                                    const std::string& metadata,
                                    uint32_t stack);

// Copies the recorded events (cuda and host separately), oldest first.
TENSORPLAY_API std::vector<TraceEntry> trace(bool cuda);

// Drops recorded events while keeping the configuration and the call sites
// referenced by live slices.
TENSORPLAY_API void clear();

} // namespace memhist
} // namespace cuda
} // namespace tensorplay