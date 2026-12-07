#include "MemoryHistory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <unordered_map>

namespace tensorplay {
namespace cuda {
namespace memhist {
namespace {

using Clock = std::chrono::steady_clock;

struct Recorder {
    std::mutex mutex;
    Settings settings;
    std::deque<TraceEntry> events;
    uint64_t next_seq = 0;

    // Interned frame chains.  ``frame_index`` keys on the exact tuple so a
    // recurring call site resolves to one frame record; ``chain_index`` keys on
    // the sequence of frame ids so a recurring stack resolves to one chain.
    // Live slices hold chain ids, so both stores outlive event history.
    std::vector<Frame> frame_store;
    std::unordered_map<std::string, uint32_t> frame_index;
    std::vector<std::vector<uint32_t>> chains;
    std::unordered_map<std::string, uint32_t> chain_index;

    Clock::time_point epoch = Clock::now();
};

Recorder& recorder() {
    static auto* instance = new Recorder();
    return *instance;
}

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_context{false};

thread_local std::string t_metadata;
thread_local std::vector<Frame> t_pending_frames;

uint32_t intern_locked(Recorder& rec, std::vector<Frame>& frames) {
    if (frames.empty()) return 0;
    std::vector<uint32_t> ids;
    ids.reserve(frames.size());
    for (auto& frame : frames) {
        std::string key = frame.file;
        key += ":";
        key += std::to_string(frame.line);
        key += " (";
        key += frame.func;
        key += ")";
        auto it = rec.frame_index.find(key);
        uint32_t id;
        if (it != rec.frame_index.end()) {
            id = it->second;
        } else {
            id = static_cast<uint32_t>(rec.frame_store.size());
            rec.frame_store.push_back(frame);
            rec.frame_index.emplace(std::move(key), id);
        }
        ids.push_back(id);
    }
    std::string chain_key(reinterpret_cast<const char*>(ids.data()),
                          ids.size() * sizeof(uint32_t));
    auto cached = rec.chain_index.find(chain_key);
    if (cached != rec.chain_index.end()) return cached->second;
    const uint32_t chain = static_cast<uint32_t>(rec.chains.size()) + 1;
    rec.chains.push_back(std::move(ids));
    rec.chain_index.emplace(std::move(chain_key), chain);
    return chain;
}

bool skipped(const Settings& settings, Action action) {
    for (const auto& name : settings.skip_actions) {
        if (name == action_name(action)) return true;
    }
    return false;
}

void append(Recorder& rec, TraceEntry entry) {
    entry.seq = rec.next_seq++;
    entry.time_us =
        std::chrono::duration<double, std::micro>(Clock::now() - rec.epoch)
            .count();
    // An annotate event carries its own string; every other event is stamped
    // with the thread's current metadata label.
    if (entry.action != Action::Annotate) entry.user_metadata = t_metadata;
    rec.events.push_back(std::move(entry));
    if (rec.settings.max_entries != static_cast<size_t>(-1) &&
        rec.events.size() > rec.settings.max_entries) {
        rec.events.pop_front();
    }
}

void record(Action action, void* addr, size_t size, int device, int64_t stream,
            uint64_t pool_id, uint64_t device_free, uint32_t stack,
            const std::string& metadata = std::string()) {
    if (!g_enabled.load(std::memory_order_acquire)) return;
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    if (!rec.settings.enabled) return;
    // ``state`` mode keeps context for live allocations but no event history.
    if (!rec.settings.record_all) return;
    if (skipped(rec.settings, action)) return;
    TraceEntry entry;
    entry.action = action;
    entry.addr = addr;
    entry.size = size;
    entry.device = device;
    entry.stream = stream;
    entry.pool_id = pool_id;
    entry.device_free = device_free;
    entry.stack = stack;
    entry.cuda = action == Action::SegmentAlloc || action == Action::SegmentFree ||
                         action == Action::Snapshot || action == Action::Oom
                     ? true
                     : device >= 0;
    if (action == Action::Annotate) entry.user_metadata = metadata;
    append(rec, std::move(entry));
}

} // namespace

const char* action_name(Action action) {
    switch (action) {
        case Action::Alloc: return "alloc";
        case Action::FreeRequested: return "free_requested";
        case Action::FreeCompleted: return "free_completed";
        case Action::SegmentAlloc: return "segment_alloc";
        case Action::SegmentFree: return "segment_free";
        case Action::SegmentMap: return "segment_map";
        case Action::SegmentUnmap: return "segment_unmap";
        case Action::Oom: return "oom";
        case Action::Snapshot: return "snapshot";
        case Action::Annotate: return "annotate";
    }
    return "unknown";
}

void configure(const Settings& settings, bool clear_history) {
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    rec.settings = settings;
    if (!settings.enabled) g_enabled.store(false, std::memory_order_release);
    if (clear_history) {
        rec.events.clear();
        rec.next_seq = 0;
        rec.epoch = Clock::now();
    }
    g_enabled.store(settings.enabled, std::memory_order_release);
    g_context.store(settings.enabled && (settings.context_state ||
                                         settings.context_alloc ||
                                         settings.context_free),
                    std::memory_order_release);
}

Settings settings() {
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    return rec.settings;
}

bool enabled() { return g_enabled.load(std::memory_order_acquire); }

bool context_enabled() { return g_context.load(std::memory_order_acquire); }

void set_thread_metadata(const std::string& metadata) {
    t_metadata = metadata;
}

std::string thread_metadata() { return t_metadata; }

void set_pending_stack(std::vector<Frame>&& frames) {
    if (!g_context.load(std::memory_order_acquire)) return;
    t_pending_frames = std::move(frames);
}

uint32_t capture_stack() {
    if (!g_context.load(std::memory_order_acquire)) return 0;
    if (t_pending_frames.empty()) return 0;
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    if (!rec.settings.enabled) return 0;
    std::vector<Frame> frames = t_pending_frames;
    return intern_locked(rec, frames);
}

std::vector<Frame> frames(uint32_t id) {
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    std::vector<Frame> out;
    if (id == 0 || id > rec.chains.size()) return out;
    const auto& chain = rec.chains[id - 1];
    out.reserve(chain.size());
    for (uint32_t frame_id : chain) {
        if (frame_id < rec.frame_store.size()) out.push_back(rec.frame_store[frame_id]);
    }
    return out;
}

void record_alloc(void* addr, size_t size, int device, int64_t stream,
                  uint64_t pool_id, uint32_t stack) {
    record(Action::Alloc, addr, size, device, stream, pool_id, 0, stack);
}

void record_free_requested(void* addr, size_t size, int device, int64_t stream,
                           uint64_t pool_id, uint32_t stack) {
    record(Action::FreeRequested, addr, size, device, stream, pool_id, 0, stack);
}

void record_free_completed(void* addr, size_t size, int device, int64_t stream,
                           uint64_t pool_id, uint32_t stack) {
    record(Action::FreeCompleted, addr, size, device, stream, pool_id, 0, stack);
}

void record_segment_alloc(void* addr, size_t size, int device, int64_t stream,
                          uint64_t pool_id, uint32_t stack) {
    record(Action::SegmentAlloc, addr, size, device, stream, pool_id, 0, stack);
}

void record_segment_free(void* addr, size_t size, int device, uint64_t pool_id) {
    record(Action::SegmentFree, addr, size, device, 0, pool_id, 0, 0);
}

void record_segment_map(void* addr, size_t size, int device, int64_t stream,
                        uint64_t pool_id, uint32_t stack) {
    record(Action::SegmentMap, addr, size, device, stream, pool_id, 0, stack);
}

void record_segment_unmap(void* addr, size_t size, int device, int64_t stream,
                          uint64_t pool_id) {
    record(Action::SegmentUnmap, addr, size, device, stream, pool_id, 0, 0);
}

void record_oom(size_t requested, size_t device_free, int device) {
    record(Action::Oom, nullptr, requested, device, 0, 0, device_free, 0);
}

void record_snapshot() {
    record(Action::Snapshot, nullptr, 0, -1, 0, 0, 0, 0);
}

void record_annotate(void* addr, size_t size, int device, int64_t stream,
                     uint64_t pool_id, const std::string& metadata,
                     uint32_t stack) {
    record(Action::Annotate, addr, size, device, stream, pool_id, 0, stack,
           metadata);
}

std::vector<TraceEntry> trace(bool cuda) {
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    std::vector<TraceEntry> out;
    out.reserve(rec.events.size());
    for (const auto& entry : rec.events) {
        if (entry.cuda == cuda) out.push_back(entry);
    }
    return out;
}

void clear() {
    Recorder& rec = recorder();
    std::lock_guard<std::mutex> lock(rec.mutex);
    // The interned frame and chain stores are kept: live slices still refer to
    // their allocation site by chain id, and clearing the events must not make
    // those ids resolve to a different call site.
    rec.events.clear();
    rec.next_seq = 0;
    rec.epoch = Clock::now();
}

} // namespace memhist
} // namespace cuda
} // namespace tensorplay