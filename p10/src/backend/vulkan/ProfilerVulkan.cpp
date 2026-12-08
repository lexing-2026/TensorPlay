#ifdef USE_VULKAN

// GPU-timeline support for the native profiler on the in-tree Vulkan device.
//
// Vulkan exposes timing through timestamp queries: vkCmdWriteTimestamp records
// the GPU clock when the command executes.  An operation is bracketed by two
// such queries recorded into the same per-thread command stream that carries
// its compute, so the pair measures the GPU time the operation occupied between
// the two markers regardless of when the host submitted the batch.  Nothing is
// read back on the dispatch path; the tick values are harvested when the
// recording context flushes to idle (see Context::harvest_profile_timestamps)
// and turned into milliseconds at session stop by the profiler's resolve pass.
//
// This registers the backend's DeviceTimerHooks with the profiler.  With no
// session running the hot path is untouched: the profiler never arms a pair, so
// this file is not reached.

#include "Profiler.h"

#include "backend/vulkan/api/Adapter.h"
#include "backend/vulkan/api/Context.h"
#include "backend/vulkan/api/vk_api.h"

#include <cstdint>
#include <memory>

namespace tensorplay {
namespace vulkan {

namespace {

// A tick the GPU clock cannot reach (2^64 nanoseconds is ~584 years of a 1 ns
// counter), so it marks a slot whose value has not been harvested yet.
constexpr uint64_t kTickUnset = ~uint64_t{0};

// One recorded GPU timestamp: its tick value, and the context whose queue it
// was recorded on (kept so stop-time resolution can drive that context to idle
// before reading).
struct ProfileEvent final {
  api::Context* ctx;
  std::shared_ptr<uint64_t> ticks;
};

// Drives a recorded context to idle so any outstanding submission that carries
// the timestamp runs, then reports whether the tick has landed in the sink.
bool populate(ProfileEvent* event) {
  if (event == nullptr || event->ctx == nullptr) {
    return false;
  }
  if (*event->ticks != kTickUnset) {
    return true;  // already harvested by an earlier flush
  }
  event->ctx->flush();
  return *event->ticks != kTickUnset;
}

class VulkanTimerHooks final : public prof::DeviceTimerHooks {
 public:
  int current_device() const override {
    // The backend currently serves the default adapter as device 0.
    return 0;
  }

  void* record(int /*device*/) const override {
    try {
      api::Context* ctx = api::context();
      if (ctx == nullptr) {
        return nullptr;  // no device brought up: no timestamp to record
      }
      auto ticks = std::make_shared<uint64_t>(kTickUnset);
      if (!ctx->write_timestamp(ticks)) {
        return nullptr;  // this device cannot timestamp
      }
      return new ProfileEvent{ctx, std::move(ticks)};
    } catch (...) {
      // Profiling must never turn a valid operation into a failure.
      return nullptr;
    }
  }

  bool elapsed_ms(void* start, void* end, float* ms) const override {
    try {
      auto* s = static_cast<ProfileEvent*>(start);
      auto* e = static_cast<ProfileEvent*>(end);
      if (ms == nullptr || s == nullptr || e == nullptr) {
        return false;
      }
      if (!populate(s) || !populate(e)) {
        return false;
      }
      const api::Adapter* adapter = e->ctx->adapter_ptr();
      if (adapter == nullptr) {
        return false;
      }
      const float period = adapter->timestamp_period();  // nanoseconds per tick
      if (!(period > 0.0f)) {
        return false;
      }
      // Only the low timestamp_valid_bits of each value are defined.
      const uint32_t valid = e->ctx->timestamp_valid_bits();
      const uint64_t mask =
          (valid >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << valid) - 1u);
      const uint64_t begin = *s->ticks & mask;
      const uint64_t finish = *e->ticks & mask;
      if (finish < begin) {
        // A wrapped or sub-resolution counter cannot express a duration.
        return false;
      }
      *ms = static_cast<float>(
          static_cast<double>(finish - begin) * static_cast<double>(period) /
          1e6);
      return true;
    } catch (...) {
      return false;
    }
  }

  void release(void* event) const override {
    delete static_cast<ProfileEvent*>(event);
  }
};

// Registers the hooks before any profiling session can run.  The object is
// leaked deliberately: it must outlive every session for the process lifetime.
[[maybe_unused]] const bool g_vulkan_timer_registered = [] {
  prof::register_vulkan_timer_hooks(new VulkanTimerHooks());
  return true;
}();

} // namespace

} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */
