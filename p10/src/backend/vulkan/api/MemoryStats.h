#pragma once

#ifdef USE_VULKAN

#include "Allocator.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace tensorplay {
namespace vulkan {
namespace api {

//
// A running byte total with its high-water mark and lifetime counters.  Every
// figure is updated while the owning tracker holds its lock, so readers see a
// coherent snapshot rather than a sum of individually sampled fields.
//
struct MemoryCounter final {
  uint64_t current{0};
  uint64_t peak{0};
  // Cumulative bytes that entered the counter, and bytes that left it.
  uint64_t total{0};
  uint64_t freed{0};

  void grow(uint64_t bytes) {
    current += bytes;
    total += bytes;
    if (current > peak) {
      peak = current;
    }
  }

  void shrink(uint64_t bytes) {
    current -= (bytes < current) ? bytes : current;
    freed += bytes;
  }

  void reset_peak() {
    peak = current;
  }

  void reset_accumulated() {
    total = 0;
    freed = 0;
  }
};

//
// One coherent view of the allocator at a point in time.
//
// `reserved` counts device-memory blocks obtained from the driver, which is
// the memory the process actually holds even when it is not handed to any
// tensor.  `allocated` counts allocations currently in use, excluding the
// resources parked for reuse, and `cached` counts exactly those parked bytes.
// `allocation_bytes` is their sum: every VMA allocation currently alive.
//
struct MemoryStatsSnapshot final {
  MemoryCounter allocated;
  MemoryCounter reserved;
  MemoryCounter cached;
  uint64_t allocation_bytes{0};
  uint64_t allocation_count{0};
  uint64_t peak_allocation_count{0};
  uint64_t num_allocation{0};
  uint64_t num_free{0};
  uint64_t num_cache_hits{0};
  uint64_t num_cache_misses{0};
  uint64_t bytes_reused{0};
  uint64_t num_empty_cache{0};
  uint64_t bytes_released_by_empty_cache{0};
};

//
// Tracks every VMA allocation made through one allocator.  Resources report
// their creation and destruction here, and the context reports resources
// moving in and out of its reuse pools.  The counts are therefore independent
// of how the backend chooses to cache: recycling changes `cached`, never
// `allocated`.
//
// The tracker is addressed through the VmaAllocator handle because that is the
// only allocator identity a VulkanBuffer or VulkanImage carries.  Allocation
// is not on the per-element hot path, so the registry lookup is cheap enough
// not to complicate the resource types with a back-pointer.
//
class MemoryTracker final {
 public:
  MemoryTracker() = default;

  MemoryTracker(const MemoryTracker&) = delete;
  MemoryTracker& operator=(const MemoryTracker&) = delete;

  // A device-memory block was obtained from / returned to the driver.
  void block_created(uint64_t bytes);
  void block_destroyed(uint64_t bytes);

  // A VMA allocation was created / destroyed.  A fresh allocation starts in
  // use; parking it for reuse moves its bytes from `allocated` to `cached`.
  void allocation_created(uint64_t bytes);
  void allocation_destroyed(uint64_t bytes);

  // Reuse-pool transitions of an allocation that stays in `allocation_bytes`.
  void cache_inserted(uint64_t bytes);
  void cache_taken(uint64_t bytes);
  void cache_dropped(uint64_t bytes);

  // A lookup that did / did not find a compatible parked resource.
  void cache_hit(uint64_t bytes);
  void cache_miss();

  // A release that destroyed every cached resource.
  void emptied(uint64_t bytes);

  MemoryStatsSnapshot snapshot() const;
  void reset_peak_stats();
  void reset_accumulated_stats();

  // Registry keyed by the VMA allocator that owns the tracker.  The tracker
  // outlives the allocator's teardown so the block-free callbacks issued while
  // vmaDestroyAllocator runs still resolve.
  static void register_allocator(VmaAllocator allocator, MemoryTracker* tracker);
  static void unregister_allocator(VmaAllocator allocator);
  static MemoryTracker* find(VmaAllocator allocator);

  // Convenience entry points for code that only holds an allocator handle.
  static void report_allocation_created(VmaAllocator allocator, uint64_t bytes);
  static void report_allocation_destroyed(VmaAllocator allocator, uint64_t bytes);
  static void report_cache_inserted(VmaAllocator allocator, uint64_t bytes);
  static void report_cache_taken(VmaAllocator allocator, uint64_t bytes);
  static void report_cache_dropped(VmaAllocator allocator, uint64_t bytes);
  static void report_cache_hit(VmaAllocator allocator, uint64_t bytes);
  static void report_cache_miss(VmaAllocator allocator);

 private:
  // Recomputes `allocated.current` from the live allocation bytes minus the
  // bytes parked in a reuse pool.  Callers hold `mutex_`.
  void refresh_allocated_locked(bool record_peak);

  mutable std::mutex mutex_;
  MemoryCounter allocated_;
  MemoryCounter reserved_;
  MemoryCounter cached_;
  // Last live value written by refresh_allocated_locked, used to keep the
  // cumulative counters of `allocated_` in step with the live gauge.
  uint64_t live_bytes_{0};
  uint64_t allocation_bytes_{0};
  uint64_t allocation_count_{0};
  uint64_t peak_allocation_count_{0};
  uint64_t num_allocation_{0};
  uint64_t num_free_{0};
  uint64_t num_cache_hits_{0};
  uint64_t num_cache_misses_{0};
  uint64_t bytes_reused_{0};
  uint64_t num_empty_cache_{0};
  uint64_t bytes_released_by_empty_cache_{0};
};

} // namespace api
} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */