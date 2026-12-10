#pragma once

#include <cstdint>

#include "Macros.h"
#include "backend/mps/MPSStream.h"

#ifdef __OBJC__
#include <Metal/Metal.h>

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <stack>
#include <unordered_map>
#endif

namespace tensorplay {
namespace mps {

#ifdef __OBJC__

// Completion marker recorded on an MPS stream. Instances belong to the event
// pool; acquire one through it rather than constructing directly, so the ID
// and the object stay in step.
class P10_API MPSEvent {
 public:
  MPSEvent(uint32_t id, MPSStream* stream, bool enable_timing);
  ~MPSEvent();

  // Records the event on its stream.
  void record(bool needs_lock, bool sync_event = false);
  // Makes all future work submitted to the stream wait for this event.
  bool wait(bool needs_lock, bool sync_event = false);
  // Schedules a notification callback for the event.
  bool notify(bool needs_lock, MTLSharedEventNotificationBlock block);
  // Whether the work captured by the event has completed.
  bool query() const;
  // Blocks until the work captured by the event has completed.
  bool synchronize();
  // Re-arms a pooled instance for a new stream and timing mode.
  void reset(MPSStream* stream, bool enable_timing);
  uint32_t id() const {
    return m_id;
  }
  // Host timestamp captured when the event's notification fired.
  uint64_t completion_time() const {
    return m_completion_time;
  }
  // Waits for the notification thread to publish the completion timestamp.
  void wait_for_cpu_sync();

 private:
  uint32_t m_id;
  // Records the host time at which the event completed.
  bool m_enable_timing;
  uint64_t m_signal_counter = 0;
  MPSStream* m_stream = nullptr;
  MTLSharedEvent_t m_event = nullptr;
  MTLSharedEventListener* m_listener = nullptr;
  // Syncs the notification thread with the caller of synchronize().
  std::mutex m_cpu_sync_mutex{};
  std::condition_variable m_cpu_sync_cv{};
  bool m_cpu_sync_completed = false;
  uint64_t m_completion_time = 0;

  void record_locked(bool sync_event);
  bool wait_locked(bool sync_event);
  bool notify_locked(MTLSharedEventNotificationBlock block);
  void notify_cpu_sync();
  static uint64_t get_time() {
    return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
  }
};

typedef std::unique_ptr<MPSEvent, std::function<void(MPSEvent*)>> MPSEventPtr;

// Recycles event objects, so creating an event for every profiled op does not
// grow the shared-event count without bound.
class P10_API MPSEventPool {
 public:
  explicit MPSEventPool(MPSStream* default_stream);
  ~MPSEventPool();

  MPSEventPtr acquire_event(bool enable_timing, MPSStream* stream);
  void empty_cache();

  // ID-based entry points used by the Python bindings: the pool keeps the
  // object alive until release_event() returns it.
  uint32_t acquire_event(bool enable_timing);
  void release_event(uint32_t event_id);

  void record_event(uint32_t event_id, bool sync_event);
  void wait_for_event(uint32_t event_id, bool sync_event);
  void synchronize_event(uint32_t event_id);
  bool query_event(uint32_t event_id);
  // Elapsed milliseconds between two recorded events.
  double elapsed_time(uint32_t start_event_id, uint32_t end_event_id);

 private:
  MPSStream* m_default_stream = nullptr;
  std::recursive_mutex m_mutex;
  std::stack<std::unique_ptr<MPSEvent>> m_pool{};
  std::unordered_map<uint32_t, MPSEventPtr> m_in_use_events{};
  uint64_t m_event_counter = 0;
  std::function<void(MPSEvent*)> m_default_deleter;

  MPSEvent* event_in_use(uint32_t event_id, bool locked = true);
};

// Owns the process-wide event pool.
P10_API std::shared_ptr<MPSEventPool> get_mps_event_pool();

#endif // __OBJC__

// ID-based event handles. Declared for every translation unit so the Python
// bindings can call them from plain C++; the definitions live in the
// Objective-C++ source that owns the pool.
P10_API uint32_t acquire_event(bool enable_timing);
P10_API void release_event(uint32_t event_id);
P10_API void record_event(uint32_t event_id, bool sync_event = false);
P10_API void wait_for_event(uint32_t event_id, bool sync_event = false);
P10_API void synchronize_event(uint32_t event_id);
P10_API bool query_event(uint32_t event_id);
P10_API double elapsed_time_of_events(uint32_t start_event_id,
                                      uint32_t end_event_id);

} // namespace mps
} // namespace tensorplay
