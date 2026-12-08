#ifdef USE_VULKAN

#include "VulkanMemory.h"

#include "backend/vulkan/api/Context.h"
#include "backend/vulkan/api/MemoryStats.h"

#include "Exception.h"

#include <string>

namespace tensorplay {
namespace vulkan {

namespace {

int64_t resolve_device(int64_t device) {
  if (device < 0) {
    return 0;
  }
  if (device != 0) {
    TP_THROW(
        RuntimeError,
        "Vulkan backend exposes a single adapter; device index " +
            std::to_string(device) + " is out of range");
  }
  return 0;
}

api::Context* require_context() {
  api::Context* context = api::context();
  TP_CHECK(context, "Vulkan is not available");
  return context;
}

api::MemoryTracker* tracker_for(int64_t device) {
  resolve_device(device);
  api::MemoryTracker* tracker =
      require_context()->adapter_ptr()->vma().memory_tracker();
  TP_CHECK(tracker, "Vulkan memory statistics are unavailable");
  return tracker;
}

} // namespace

uint64_t memory_allocated(int64_t device) {
  return tracker_for(device)->snapshot().allocated.current;
}

uint64_t memory_reserved(int64_t device) {
  return tracker_for(device)->snapshot().reserved.current;
}

uint64_t memory_cached(int64_t device) {
  return tracker_for(device)->snapshot().cached.current;
}

uint64_t max_memory_allocated(int64_t device) {
  return tracker_for(device)->snapshot().allocated.peak;
}

uint64_t max_memory_reserved(int64_t device) {
  return tracker_for(device)->snapshot().reserved.peak;
}

uint64_t max_memory_cached(int64_t device) {
  return tracker_for(device)->snapshot().cached.peak;
}

void reset_peak_memory_stats(int64_t device) {
  tracker_for(device)->reset_peak_stats();
}

void reset_accumulated_memory_stats(int64_t device) {
  tracker_for(device)->reset_accumulated_stats();
}

void empty_cache() {
  // Before the first Vulkan tensor nothing can be cached, so calling this
  // ahead of initialization is a no-op rather than an error.
  api::Context* context = api::context();
  if (context == nullptr) {
    return;
  }
  context->empty_device_cache();
}

std::unordered_map<std::string, uint64_t> memory_stats(int64_t device) {
  const api::MemoryStatsSnapshot stats = tracker_for(device)->snapshot();
  std::unordered_map<std::string, uint64_t> out;

  // Scalar summary, using the names callers already read for the host
  // allocator's statistics.
  out["allocated"] = stats.allocated.current;
  out["reserved"] = stats.reserved.current;
  out["cached"] = stats.cached.current;
  out["max_allocated"] = stats.allocated.peak;
  out["max_reserved"] = stats.reserved.peak;
  out["max_cached"] = stats.cached.peak;
  out["allocation_bytes"] = stats.allocation_bytes;
  out["allocation_count"] = stats.allocation_count;
  out["peak_allocation_count"] = stats.peak_allocation_count;
  out["num_allocation"] = stats.num_allocation;
  out["num_free"] = stats.num_free;
  out["num_cache_hits"] = stats.num_cache_hits;
  out["num_cache_misses"] = stats.num_cache_misses;
  out["bytes_reused"] = stats.bytes_reused;
  out["num_empty_cache"] = stats.num_empty_cache;
  out["bytes_released_by_empty_cache"] =
      stats.bytes_released_by_empty_cache;

  // Grouped byte counters in the "<group>.<field>" layout used by the host
  // allocator, so tooling that parses those keys keeps working.
  const auto emit = [&out](
                        const char* group,
                        const api::MemoryCounter& counter) {
    out[std::string(group) + ".current"] = counter.current;
    out[std::string(group) + ".peak"] = counter.peak;
    out[std::string(group) + ".allocated"] = counter.total;
    out[std::string(group) + ".freed"] = counter.freed;
  };
  emit("allocated_bytes.all", stats.allocated);
  emit("reserved_bytes.all", stats.reserved);
  emit("cached_bytes.all", stats.cached);

  // Fragmentation proxy: bytes held by blocks but not in any live or parked
  // allocation.  This is the part `empty_cache` can only reclaim once every
  // allocation in those blocks is gone.
  const uint64_t inactive =
      (stats.reserved.current > stats.allocation_bytes)
          ? (stats.reserved.current - stats.allocation_bytes)
          : 0;
  out["inactive_split_bytes"] = inactive;

  return out;
}

} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */