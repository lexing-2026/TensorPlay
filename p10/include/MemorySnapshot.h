#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "Macros.h"

namespace tensorplay {
namespace cuda {

// One interpreted frame attributed to an allocation.  ``file``/``func`` are
// the resolved source spelling; ``line`` is zero when the runtime could not
// report it.
struct MemoryFrame {
    std::string file;
    std::string func;
    int32_t line = 0;
};

// One slice of a device memory segment.  A segment is one backing allocation;
// it may be split into several slices that are handed out independently.
// ``allocated`` marks a slice owned by a live tensor, ``active`` a slice that
// is free but still fenced by a recorded stream event, and the remaining
// slices are cached and reusable immediately.
struct MemoryBlockSnapshot {
    void* address = nullptr;
    size_t size = 0;            // rounded slice size in bytes
    size_t requested_size = 0;  // bytes the caller asked for (live slices)
    bool allocated = false;
    bool active = false;
    // Call site of the allocation, outermost frame first.  Empty unless
    // history context capture was requested before the block went live.
    std::vector<MemoryFrame> frames;
};

// One device memory segment together with the address-ordered slices that make
// it up.  ``allocated_size``/``active_size``/``requested_size`` are sums over
// those slices, so a fresh segment reports zeros until a slice is handed out.
struct MemorySegmentSnapshot {
    int device = -1;
    void* address = nullptr;
    size_t total_size = 0;
    size_t allocated_size = 0;  // live slice bytes
    size_t active_size = 0;     // live + event-pending slice bytes
    size_t requested_size = 0;  // live slice requested bytes
    int64_t stream = 0;         // stream whose cache first carved the segment
    bool is_large = false;
    uint64_t pool_id = 0;       // non-zero for graph-private memory pools
    bool is_expandable = false;
    std::vector<MemoryBlockSnapshot> blocks;
};

// Segment/slice layout of the allocator for ``device``, or for every device
// when ``device`` is negative.
P10_API std::vector<MemorySegmentSnapshot> memory_snapshot(int device = -1);

// Call site recorded for the live allocation starting at ``address``, or an
// empty list when the address is not a recorded live allocation or context
// capture was off.
P10_API std::vector<MemoryFrame> memory_allocation_frames(void* address);

// Records an annotation event for the live allocation starting at ``address``.
// Does nothing when the address is not a live allocation or history recording
// is off.
P10_API void annotate_allocation(void* address, const std::string& metadata);

// Resets historical accumulated allocation/free/retry/OOM counters for ``device``.
P10_API void reset_accumulated_memory_stats(int device = 0);

// Configures a per-process memory cap as a fraction of total GPU memory in [0, 1].
P10_API void set_per_process_memory_fraction(double fraction, int device = -1);
P10_API double get_per_process_memory_fraction(int device = -1);

// Updates runtime allocator settings (comma-separated key:value options).
P10_API void set_allocator_settings(const std::string& env);

} // namespace cuda
} // namespace tensorplay