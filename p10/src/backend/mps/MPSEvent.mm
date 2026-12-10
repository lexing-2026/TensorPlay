#include "backend/mps/MPSEvent.h"

#include <ctime>

#include "Exception.h"

namespace tensorplay {
namespace mps {

MPSEvent::MPSEvent(uint32_t id, MPSStream* stream, bool enable_timing)
    : m_id(id),
      m_enable_timing(enable_timing),
      m_stream(stream),
      m_event([stream->device() newSharedEvent]) {}

MPSEvent::~MPSEvent() {
  if (m_event) {
    [m_event release];
    m_event = nil;
  }
  if (m_listener) {
    [m_listener release];
    m_listener = nil;
  }
}

void MPSEvent::record_locked(bool sync_event) {
  // Active encoders must end before encoding a signal.
  m_stream->endKernelCoalescing();
  ++m_signal_counter;
  if (m_enable_timing) {
    notify_locked(^(id<MTLSharedEvent>, uint64_t) {
      m_completion_time = get_time();
      notify_cpu_sync();
    });
  }
  id<MTLCommandBuffer> command_buffer = m_stream->commandBuffer();
  [command_buffer encodeSignalEvent:m_event value:m_signal_counter];
  if (sync_event) {
    m_stream->synchronize(SyncType::COMMIT);
  }
}

bool MPSEvent::wait_locked(bool sync_event) {
  // Nothing to wait for when the event was never recorded, or already ran.
  if (m_event.signaledValue >= m_signal_counter) {
    return false;
  }
  m_stream->endKernelCoalescing();
  id<MTLCommandBuffer> command_buffer = m_stream->commandBuffer();
  [command_buffer encodeWaitForEvent:m_event value:m_signal_counter];
  if (sync_event) {
    m_stream->synchronize(SyncType::COMMIT);
  }
  return true;
}

bool MPSEvent::notify_locked(MTLSharedEventNotificationBlock block) {
  if (m_event.signaledValue >= m_signal_counter) {
    return false;
  }
  if (!m_listener) {
    m_listener = [[MTLSharedEventListener alloc] init];
  }
  [m_event notifyListener:m_listener atValue:m_signal_counter block:block];
  return true;
}

void MPSEvent::record(bool needs_lock, bool sync_event) {
  if (!needs_lock) {
    record_locked(sync_event);
    return;
  }
  dispatch_sync(m_stream->queue(), ^() {
    @autoreleasepool {
      record_locked(sync_event);
    }
  });
}

bool MPSEvent::wait(bool needs_lock, bool sync_event) {
  __block bool waited = false;
  if (!needs_lock) {
    return wait_locked(sync_event);
  }
  dispatch_sync(m_stream->queue(), ^() {
    @autoreleasepool {
      waited = wait_locked(sync_event);
    }
  });
  return waited;
}

bool MPSEvent::notify(bool needs_lock, MTLSharedEventNotificationBlock block) {
  if (!needs_lock) {
    return notify_locked(block);
  }
  __block bool scheduled = false;
  dispatch_sync(m_stream->queue(), ^() {
    @autoreleasepool {
      scheduled = notify_locked(block);
    }
  });
  return scheduled;
}

void MPSEvent::notify_cpu_sync() {
  std::lock_guard<std::mutex> lock(m_cpu_sync_mutex);
  m_cpu_sync_completed = true;
  m_cpu_sync_cv.notify_one();
}

void MPSEvent::wait_for_cpu_sync() {
  std::unique_lock<std::mutex> lock(m_cpu_sync_mutex);
  m_cpu_sync_cv.wait(lock, [&] { return m_cpu_sync_completed; });
  m_cpu_sync_completed = false;
}

bool MPSEvent::synchronize() {
  bool scheduled = notify_locked(^(id<MTLSharedEvent>, uint64_t) {
    m_completion_time = get_time();
    notify_cpu_sync();
  });
  if (scheduled) {
    wait_for_cpu_sync();
    return true;
  }
  return false;
}

bool MPSEvent::query() const {
  // False before the first record, and while recorded work is still in flight.
  return m_signal_counter && (m_event.signaledValue >= m_signal_counter);
}

void MPSEvent::reset(MPSStream* stream, bool enable_timing) {
  if (stream != m_stream) {
    m_signal_counter = 0;
    m_event.signaledValue = 0;
    m_stream = stream;
  }
  m_completion_time = 0;
  m_enable_timing = enable_timing;
  m_cpu_sync_completed = false;
}

MPSEventPool::MPSEventPool(MPSStream* default_stream)
    : m_default_stream(default_stream) {
  // The deleter returns an event to the free list instead of destroying it.
  m_default_deleter = [&](MPSEvent* event) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    m_pool.push(std::unique_ptr<MPSEvent>(event));
  };
}

MPSEventPool::~MPSEventPool() {
  empty_cache();
}

MPSEventPtr MPSEventPool::acquire_event(bool enable_timing, MPSStream* stream) {
  if (!stream) {
    stream = m_default_stream;
  }
  {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_pool.empty()) {
      auto event = m_pool.top().release();
      m_pool.pop();
      event->reset(stream, enable_timing);
      return MPSEventPtr(event, m_default_deleter);
    }
  }
  auto new_event =
      std::make_unique<MPSEvent>(++m_event_counter, stream, enable_timing);
  return MPSEventPtr(new_event.release(), m_default_deleter);
}

void MPSEventPool::empty_cache() {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  while (!m_pool.empty()) {
    m_pool.pop();
  }
}

uint32_t MPSEventPool::acquire_event(bool enable_timing) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  MPSEventPtr event = acquire_event(enable_timing, nullptr);
  if (!event) {
    TP_THROW(RuntimeError, "MPS event pool returned no event");
  }
  const uint32_t event_id = event->id();
  m_in_use_events.emplace(event_id, std::move(event));
  return event_id;
}

void MPSEventPool::release_event(uint32_t event_id) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (m_in_use_events.count(event_id) == 0) {
    TP_THROW(ValueError, "Invalid MPS event id: ", event_id);
  }
  m_in_use_events.erase(event_id);
}

void MPSEventPool::record_event(uint32_t event_id, bool sync_event) {
  event_in_use(event_id)->record(/*needs_lock=*/true, sync_event);
}

void MPSEventPool::wait_for_event(uint32_t event_id, bool sync_event) {
  event_in_use(event_id)->wait(/*needs_lock=*/true, sync_event);
}

void MPSEventPool::synchronize_event(uint32_t event_id) {
  event_in_use(event_id)->synchronize();
}

bool MPSEventPool::query_event(uint32_t event_id) {
  return event_in_use(event_id)->query();
}

double MPSEventPool::elapsed_time(uint32_t start_event_id,
                                  uint32_t end_event_id) {
  // Notification callbacks run on their own thread, so the queue has to be
  // drained before their timestamps can be read.
  dispatch_sync(m_default_stream->queue(), ^() {
    m_default_stream->synchronize(SyncType::COMMIT_AND_WAIT);
  });
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  MPSEvent* start_event = event_in_use(start_event_id, /*locked=*/false);
  MPSEvent* end_event = event_in_use(end_event_id, /*locked=*/false);
  end_event->wait_for_cpu_sync();
  const uint64_t start_time = start_event->completion_time();
  const uint64_t end_time = end_event->completion_time();
  if (start_time == 0 || end_time == 0) {
    TP_THROW(RuntimeError,
             "MPS events were not created with enable_timing=True");
  }
  if (end_time <= start_time) {
    TP_THROW(RuntimeError, "MPS end event ", end_event_id,
             " was not recorded after start event ", start_event_id);
  }
  return static_cast<double>(end_time - start_time) * 1e-6;
}

MPSEvent* MPSEventPool::event_in_use(uint32_t event_id, bool locked) {
  if (locked) {
    m_mutex.lock();
  }
  if (m_in_use_events.count(event_id) == 0) {
    if (locked) {
      m_mutex.unlock();
    }
    TP_THROW(ValueError, "Invalid MPS event id: ", event_id);
  }
  MPSEvent* event = m_in_use_events[event_id].get();
  if (locked) {
    m_mutex.unlock();
  }
  return event;
}

std::shared_ptr<MPSEventPool> get_mps_event_pool() {
  static std::shared_ptr<MPSEventPool> pool =
      std::make_shared<MPSEventPool>(getDefaultMPSStream());
  return pool;
}

uint32_t acquire_event(bool enable_timing) {
  return get_mps_event_pool()->acquire_event(enable_timing);
}

void release_event(uint32_t event_id) {
  get_mps_event_pool()->release_event(event_id);
}

void record_event(uint32_t event_id, bool sync_event) {
  get_mps_event_pool()->record_event(event_id, sync_event);
}

void wait_for_event(uint32_t event_id, bool sync_event) {
  get_mps_event_pool()->wait_for_event(event_id, sync_event);
}

void synchronize_event(uint32_t event_id) {
  get_mps_event_pool()->synchronize_event(event_id);
}

bool query_event(uint32_t event_id) {
  return get_mps_event_pool()->query_event(event_id);
}

double elapsed_time_of_events(uint32_t start_event_id,
                              uint32_t end_event_id) {
  return get_mps_event_pool()->elapsed_time(start_event_id, end_event_id);
}

} // namespace mps
} // namespace tensorplay
