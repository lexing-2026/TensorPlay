#pragma once

#include "Macros.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace tensorplay {
namespace vulkan {

//
// Device memory accounting for the Vulkan backend.  The figures follow the
// host allocator's public surface so callers can treat them uniformly:
//
//   allocated  bytes held by allocations currently in use;
//   reserved   bytes of device-memory blocks the allocator holds, including
//              the slack of partially used blocks and parked resources;
//   cached     bytes parked in the reuse pools (a subset of `reserved` that
//              is neither in use nor returned to the driver).
//
// A negative device index selects the current device.  Only adapter 0 is
// addressable until a per-device context registry exists.
P10_API uint64_t memory_allocated(int64_t device);
P10_API uint64_t memory_reserved(int64_t device);
P10_API uint64_t memory_cached(int64_t device);
P10_API uint64_t max_memory_allocated(int64_t device);
P10_API uint64_t max_memory_reserved(int64_t device);
P10_API uint64_t max_memory_cached(int64_t device);

P10_API void reset_peak_memory_stats(int64_t device);
P10_API void reset_accumulated_memory_stats(int64_t device);

// Drops every resource parked for reuse on the calling thread's context after
// its queue drains.  Memory in use is untouched.
P10_API void empty_cache();

// Flat statistics map using the same key layout as the host allocator.
P10_API std::unordered_map<std::string, uint64_t> memory_stats(int64_t device);

} // namespace vulkan
} // namespace tensorplay