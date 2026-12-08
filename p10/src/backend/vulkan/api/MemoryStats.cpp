#ifdef USE_VULKAN

#include "MemoryStats.h"

namespace tensorplay {
namespace vulkan {
namespace api {

namespace {

// The registry itself is process-wide; the trackers it points at belong to
// one allocator each and are destroyed by that allocator's owner.
std::mutex g_tracker_registry_mutex;
std::unordered_map<VmaAllocator, MemoryTracker*> g_trackers;

} // namespace

void MemoryTracker::register_allocator(
    VmaAllocator allocator,
    MemoryTracker* tracker) {
  if (allocator == VK_NULL_HANDLE || tracker == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_tracker_registry_mutex);
  g_trackers[allocator] = tracker;
}

void MemoryTracker::unregister_allocator(VmaAllocator allocator) {
  std::lock_guard<std::mutex> lock(g_tracker_registry_mutex);
  g_trackers.erase(allocator);
}

MemoryTracker* MemoryTracker::find(VmaAllocator allocator) {
  if (allocator == VK_NULL_HANDLE) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(g_tracker_registry_mutex);
  const auto it = g_trackers.find(allocator);
  return (it == g_trackers.end()) ? nullptr : it->second;
}

void MemoryTracker::report_allocation_created(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->allocation_created(bytes);
  }
}

void MemoryTracker::report_allocation_destroyed(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->allocation_destroyed(bytes);
  }
}

void MemoryTracker::report_cache_inserted(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->cache_inserted(bytes);
  }
}

void MemoryTracker::report_cache_taken(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->cache_taken(bytes);
  }
}

void MemoryTracker::report_cache_dropped(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->cache_dropped(bytes);
  }
}

void MemoryTracker::report_cache_hit(
    VmaAllocator allocator,
    uint64_t bytes) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->cache_hit(bytes);
  }
}

void MemoryTracker::report_cache_miss(VmaAllocator allocator) {
  if (MemoryTracker* tracker = find(allocator)) {
    tracker->cache_miss();
  }
}

void MemoryTracker::refresh_allocated_locked(bool record_peak) {
  const uint64_t live =
      (allocation_bytes_ >= cached_.current)
          ? (allocation_bytes_ - cached_.current)
          : 0;
  // Keep the cumulative counters consistent with the live gauge: every byte
  // that enters live use is counted once, and every byte that leaves it
  // (parked for reuse or destroyed) is counted once.  This keeps
  // `current == total - freed` across all transitions.
  if (live >= live_bytes_) {
    allocated_.total += live - live_bytes_;
  } else {
    allocated_.freed += live_bytes_ - live;
  }
  live_bytes_ = live;
  allocated_.current = live;
  if (record_peak && live > allocated_.peak) {
    allocated_.peak = live;
  }
}

void MemoryTracker::block_created(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  reserved_.grow(bytes);
}

void MemoryTracker::block_destroyed(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  reserved_.shrink(bytes);
}

void MemoryTracker::allocation_created(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  allocation_bytes_ += bytes;
  ++allocation_count_;
  if (allocation_count_ > peak_allocation_count_) {
    peak_allocation_count_ = allocation_count_;
  }
  ++num_allocation_;
  // A new allocation enters use immediately; parking it later moves the same
  // bytes to `cached`.  The cumulative counters follow the live gauge in
  // refresh_allocated_locked.
  refresh_allocated_locked(true);
}

void MemoryTracker::allocation_destroyed(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  allocation_bytes_ -= (bytes < allocation_bytes_) ? bytes : allocation_bytes_;
  if (allocation_count_ > 0) {
    --allocation_count_;
  }
  ++num_free_;
  refresh_allocated_locked(false);
}

void MemoryTracker::cache_inserted(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  cached_.grow(bytes);
  refresh_allocated_locked(false);
}

void MemoryTracker::cache_taken(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  cached_.current -= (bytes < cached_.current) ? bytes : cached_.current;
  // Taking a resource out of the cache puts its bytes back in use, which is
  // the only cache transition that can raise the live peak.
  refresh_allocated_locked(true);
}

void MemoryTracker::cache_dropped(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  cached_.shrink(bytes);
  refresh_allocated_locked(false);
}

void MemoryTracker::cache_hit(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++num_cache_hits_;
  bytes_reused_ += bytes;
}

void MemoryTracker::cache_miss() {
  std::lock_guard<std::mutex> lock(mutex_);
  ++num_cache_misses_;
}

void MemoryTracker::emptied(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++num_empty_cache_;
  bytes_released_by_empty_cache_ += bytes;
}

MemoryStatsSnapshot MemoryTracker::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  MemoryStatsSnapshot out;
  out.allocated = allocated_;
  out.reserved = reserved_;
  out.cached = cached_;
  out.allocation_bytes = allocation_bytes_;
  out.allocation_count = allocation_count_;
  out.peak_allocation_count = peak_allocation_count_;
  out.num_allocation = num_allocation_;
  out.num_free = num_free_;
  out.num_cache_hits = num_cache_hits_;
  out.num_cache_misses = num_cache_misses_;
  out.bytes_reused = bytes_reused_;
  out.num_empty_cache = num_empty_cache_;
  out.bytes_released_by_empty_cache = bytes_released_by_empty_cache_;
  return out;
}

void MemoryTracker::reset_peak_stats() {
  std::lock_guard<std::mutex> lock(mutex_);
  allocated_.reset_peak();
  reserved_.reset_peak();
  cached_.reset_peak();
  peak_allocation_count_ = allocation_count_;
}

void MemoryTracker::reset_accumulated_stats() {
  std::lock_guard<std::mutex> lock(mutex_);
  allocated_.reset_accumulated();
  reserved_.reset_accumulated();
  cached_.reset_accumulated();
  num_allocation_ = 0;
  num_free_ = 0;
  num_cache_hits_ = 0;
  num_cache_misses_ = 0;
  bytes_reused_ = 0;
  num_empty_cache_ = 0;
  bytes_released_by_empty_cache_ = 0;
}

} // namespace api
} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */