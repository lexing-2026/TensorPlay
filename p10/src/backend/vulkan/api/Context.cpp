#ifdef USE_VULKAN

#include "Context.h"
#include "Exception.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>

#ifndef VULKAN_DESCRIPTOR_POOL_SIZE
#define VULKAN_DESCRIPTOR_POOL_SIZE 8192u
#endif

// Combined byte budget of the staging / parameter buffer recycle pools.
// Steady-state inference re-requests the same few sizes every batch, so a
// small budget captures virtually all reuse; larger transfers simply
// allocate fresh and are destroyed at flush.
constexpr size_t kHostVisiblePoolByteBudget = 256u * 1024u * 1024u;
// Byte budget of the device-resource reuse pools.  Tensors of a shape that
// recurs every step reuse their backing buffer/image across synchronization
// points instead of re-allocating it; the budget keeps that working set
// bounded.  A value of zero disables cross-flush reuse, leaving only the
// per-batch clearlist.  Overridable with TP_VULKAN_CACHE_BUDGET_MB.
constexpr size_t kDevicePoolDefaultByteBudget = 512u * 1024u * 1024u;
// The reuse pools always keep their newest entry, even when that entry alone
// exceeds the byte budget.  A single tensor can be larger than the whole
// budget, and it is exactly that shape whose driver allocation is the most
// expensive to repeat on every step; dropping it would leave the pool unable
// to help with the largest working set it exists for.  The resident total is
// then bounded by the budget plus the largest shape that was just retired.  A
// zero budget still disables cross-flush reuse entirely.
constexpr size_t pool_entry_floor(const size_t budget) {
  return budget == 0u ? 0u : 1u;
}
// The descriptor pool is finite, so recycling cannot wait for the byte
// budget alone: long device-side chains (e.g. backward passes) accumulate
// many small tensor resources whose descriptor sets would exhaust the pool
// long before the host-visible bytes reach the budget above.
constexpr size_t kMaxPendingResourceCount = 1024u;
// Reused tensor buffers may be a few KB larger than the request due to
// allocator alignment; accepting a modest slack keeps hits high while
// avoiding the waste of rebinding a much larger allocation.
constexpr VkDeviceSize kReusableBufferSlack = 512u * 1024u;

namespace tensorplay {
namespace vulkan {
namespace api {

namespace {

size_t device_pool_byte_budget() {
  static const size_t budget = []() -> size_t {
    const char* spec = std::getenv("TP_VULKAN_CACHE_BUDGET_MB");
    if (spec == nullptr || *spec == '\0') {
      return kDevicePoolDefaultByteBudget;
    }
    char* end = nullptr;
    const unsigned long long megabytes = std::strtoull(spec, &end, 10);
    if (end == spec || *end != '\0') {
      return kDevicePoolDefaultByteBudget;
    }
    return static_cast<size_t>(megabytes) * 1024u * 1024u;
  }();
  return budget;
}

} // namespace

Context::Context(size_t adapter_i, const ContextConfig& config)
    : config_(config),
      // Important handles
      adapter_p_(runtime()->get_adapter_p(adapter_i)),
      device_(adapter_p_->device_handle()),
      queue_(adapter_p_->request_queue()),
      // Resource pools
      command_pool_(device_, queue_.family_index, config_.cmdPoolConfig),
      descriptor_pool_(device_, config_.descriptorPoolConfig),
      fences_(device_),
      querypool_(device_, config_.queryPoolConfig),
      profile_mutex_{},
      pending_profile_queries_{},
      // Command buffer submission
      cmd_mutex_{},
      cmd_(VK_NULL_HANDLE, 0u),
      submit_count_{0u},
      // Memory Management
      buffer_clearlist_mutex_{},
      buffers_to_clear_{},
      image_clearlist_mutex_{},
      images_to_clear_{},
      buffer_pool_{},
      image_pool_{},
      buffer_pool_bytes_{0u},
      image_pool_bytes_{0u} {}

Context::~Context() {
  try {
    flush();
    // Drop every parked resource while the allocator still reports on it, so
    // shutting one thread's context down does not leave its cached bytes in
    // the process-wide accounting.
    empty_device_cache();
    // Let the device know the context is done with the queue
    adapter_p_->return_queue(queue_);
  } catch (...) {
  }
}

DescriptorSet Context::get_descriptor_set(
    const ShaderInfo& shader_descriptor,
    const utils::uvec3& local_workgroup_size) {
  VkDescriptorSetLayout shader_layout =
      shader_layout_cache().retrieve(shader_descriptor.kernel_layout);

  VkPipelineLayout pipeline_layout =
      pipeline_layout_cache().retrieve(shader_layout);

  VkPipeline pipeline = pipeline_cache().retrieve(
      {pipeline_layout_cache().retrieve(shader_layout),
       shader_cache().retrieve(shader_descriptor),
       local_workgroup_size});

  cmd_.bind_pipeline(pipeline, pipeline_layout, local_workgroup_size);

  return descriptor_pool().get_descriptor_set(
      shader_layout, shader_descriptor.kernel_layout);
}

void Context::register_shader_dispatch(
    const DescriptorSet& descriptors,
    PipelineBarrier& pipeline_barrier,
    const ShaderInfo& shader_descriptor,
    const utils::uvec3& global_workgroup_size) {
  // Adjust the global workgroup size based on the output tile size
  const utils::uvec3 effective_global_wg = {
      utils::div_up(
          global_workgroup_size[0u],
          shader_descriptor.out_tile_size[0u]),
      utils::div_up(
          global_workgroup_size[1u],
          shader_descriptor.out_tile_size[1u]),
      utils::div_up(
          global_workgroup_size[2u],
          shader_descriptor.out_tile_size[2u]),
  };

  cmd_.bind_descriptors(descriptors.get_bind_handle());
  cmd_.insert_barrier(pipeline_barrier);

  cmd_.dispatch(effective_global_wg);
}

void Context::submit_cmd_to_gpu(VkFence fence_handle, const bool final_use) {
  if (cmd_) {
    cmd_.end();
    adapter_p_->submit_cmd(
        queue_, cmd_.get_submit_handle(final_use), fence_handle);

    submit_count_ = 0u;
  }
  recycle_pending_resources();
}

bool Context::write_timestamp(std::shared_ptr<uint64_t> ticks) {
  if (adapter_p_ == nullptr || !adapter_p_->has_timestamps()) {
    return false;
  }
  // Reserve the query slot under the command-buffer lock so the woken query
  // and its pool slot are recorded into the same pending buffer, then hand the
  // slot and its destination to the harvest list.  The profile list has its
  // own lock; taking it inside the command-buffer lock keeps a concurrent
  // flush from observing a slot before the timestamp command was recorded.
  std::lock_guard<std::mutex> cmd_lock(cmd_mutex_);
  set_cmd();
  auto slot = querypool_.get_new_query();
  cmd_.write_timestamp(slot.first, slot.second);
  {
    std::lock_guard<std::mutex> profile_lock(profile_mutex_);
    pending_profile_queries_.push_back({slot.first, slot.second, std::move(ticks)});
  }
  return true;
}

void Context::harvest_profile_timestamps() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  if (pending_profile_queries_.empty()) {
    return;
  }
  // The caller reached here only with the queue idle, so every handed-out
  // query belongs to a completed submission and its tick is readable now.
  for (ProfileQuery& query : pending_profile_queries_) {
    uint64_t tick = 0u;
    const VkResult result = vkGetQueryPoolResults(
        device_,
        query.pool,
        query.index,
        1u,
        sizeof(tick),
        &tick,
        sizeof(tick),
        VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS && query.ticks) {
      *query.ticks = tick;
    }
  }
  pending_profile_queries_.clear();
  // All slots are consumed, so the whole pool recycles for the next batch of
  // timestamps instead of growing for the rest of the session.
  querypool_.reset();
}

void Context::recycle_pending_resources() {
  size_t pending_bytes = 0u;
  size_t pending_count = 0u;
  {
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    pending_count += staging_pending_.size();
    for (const VulkanBuffer& buffer : staging_pending_) {
      pending_bytes += static_cast<size_t>(buffer.mem_size());
    }
  }
  {
    std::lock_guard<std::mutex> lock(buffer_clearlist_mutex_);
    pending_count += buffers_to_clear_.size();
    for (const Parked<VulkanBuffer>& parked : buffers_to_clear_) {
      pending_bytes += static_cast<size_t>(parked.resource.mem_size());
    }
  }
  {
    std::lock_guard<std::mutex> lock(image_clearlist_mutex_);
    pending_count += images_to_clear_.size();
    for (const Parked<VulkanImage>& parked : images_to_clear_) {
      pending_bytes += static_cast<size_t>(parked.resource.mem_size());
    }
  }
  if (pending_bytes <= kHostVisiblePoolByteBudget &&
      pending_count <= kMaxPendingResourceCount) {
    return;
  }

  // Pending staging buffers and cleared tensor resources were referenced by
  // recorded command buffers, so wait for the queue to drain before
  // promoting, destroying, or recycling them. This bounds device memory when
  // callers never synchronize explicitly (e.g. a long chain of device-side
  // ops without any .cpu()/item() reads).
  VK_CHECK(vkQueueWaitIdle(queue()));

  {
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    staging_pool_.insert(
        staging_pool_.end(),
        std::make_move_iterator(staging_pending_.begin()),
        std::make_move_iterator(staging_pending_.end()));
    staging_pending_.clear();
    size_t pooled_bytes = 0u;
    for (const VulkanBuffer& buffer : staging_pool_) {
      pooled_bytes += static_cast<size_t>(buffer.mem_size());
    }
    while (!staging_pool_.empty() &&
           pooled_bytes > kHostVisiblePoolByteBudget) {
      const uint64_t bytes = static_cast<uint64_t>(staging_pool_.back().mem_size());
      pooled_bytes -= static_cast<size_t>(bytes);
      if (bytes != 0u) {
        MemoryTracker::report_cache_dropped(
            staging_pool_.back().vma_allocator(), bytes);
      }
      staging_pool_.pop_back();
    }
  }

  // The queue is idle, so retired tensor resources can move into the
  // persistent pools now instead of waiting for an explicit flush.
  recycle_device_caches();

  command_pool_.flush();
  descriptor_pool_.flush();
  if (cmd_) {
    cmd_.invalidate();
  }
}

bool Context::acquire_reusable_buffer(
    VkDeviceSize size,
    VulkanBuffer& buffer,
    LastAccess& last_access) {
  std::lock_guard<std::mutex> lock(buffer_clearlist_mutex_);
  // Search newest-first so the most recently released resource is reused
  // (LIFO).  This keeps the working set small and bounds reserved device
  // memory to the live shapes instead of accumulating stale entries.
  for (auto it = buffers_to_clear_.rbegin(); it != buffers_to_clear_.rend();
       ++it) {
    if (!it->resource.owns_memory()) {
      continue;
    }
    const VkDeviceSize candidate_size = it->resource.mem_size();
    if (candidate_size >= size &&
        candidate_size <= size + kReusableBufferSlack) {
      buffer = std::move(it->resource);
      // The access recorded against the previous owner is handed over with
      // the resource: its command may still be pending, and the barrier the
      // new owner inserts is derived from it.
      last_access = it->last_access;
      buffers_to_clear_.erase(std::next(it).base());
      const uint64_t bytes = static_cast<uint64_t>(candidate_size);
      MemoryTracker::report_cache_taken(buffer.vma_allocator(), bytes);
      MemoryTracker::report_cache_hit(buffer.vma_allocator(), bytes);
      return true;
    }
  }
  // Then the persistent pool, which survives flushes.
  for (auto it = buffer_pool_.rbegin(); it != buffer_pool_.rend(); ++it) {
    if (!it->resource.owns_memory()) {
      continue;
    }
    const VkDeviceSize candidate_size = it->resource.mem_size();
    if (candidate_size >= size &&
        candidate_size <= size + kReusableBufferSlack) {
      buffer = std::move(it->resource);
      last_access = it->last_access;
      buffer_pool_bytes_ -= static_cast<size_t>(candidate_size);
      buffer_pool_.erase(std::next(it).base());
      const uint64_t bytes = static_cast<uint64_t>(candidate_size);
      MemoryTracker::report_cache_taken(buffer.vma_allocator(), bytes);
      MemoryTracker::report_cache_hit(buffer.vma_allocator(), bytes);
      return true;
    }
  }
  MemoryTracker::report_cache_miss(adapter_p_->vma().handle());
  return false;
}

bool Context::acquire_reusable_image(
    const utils::uvec3& extents,
    VkFormat format,
    VulkanImage& image,
    LastAccess& last_access) {
  std::lock_guard<std::mutex> lock(image_clearlist_mutex_);
  // Newest-first reuse (LIFO), same as buffers: keeps the working set small.
  for (auto it = images_to_clear_.rbegin(); it != images_to_clear_.rend();
       ++it) {
    if (!it->resource.owns_memory()) {
      continue;
    }
    const VkExtent3D e = it->resource.extents();
    if (e.width == extents[0u] && e.height == extents[1u] &&
        e.depth == extents[2u] && it->resource.format() == format) {
      image = std::move(it->resource);
      last_access = it->last_access;
      const uint64_t bytes =
          static_cast<uint64_t>(image.mem_size());
      images_to_clear_.erase(std::next(it).base());
      MemoryTracker::report_cache_taken(image.vma_allocator(), bytes);
      MemoryTracker::report_cache_hit(image.vma_allocator(), bytes);
      return true;
    }
  }
  // Then the persistent pool, which survives flushes.
  for (auto it = image_pool_.rbegin(); it != image_pool_.rend(); ++it) {
    if (!it->resource.owns_memory()) {
      continue;
    }
    const VkExtent3D e = it->resource.extents();
    if (e.width == extents[0u] && e.height == extents[1u] &&
        e.depth == extents[2u] && it->resource.format() == format) {
      image = std::move(it->resource);
      last_access = it->last_access;
      const uint64_t bytes =
          static_cast<uint64_t>(image.mem_size());
      image_pool_bytes_ -= static_cast<size_t>(bytes);
      image_pool_.erase(std::next(it).base());
      MemoryTracker::report_cache_taken(image.vma_allocator(), bytes);
      MemoryTracker::report_cache_hit(image.vma_allocator(), bytes);
      return true;
    }
  }
  MemoryTracker::report_cache_miss(adapter_p_->vma().handle());
  return false;
}

void Context::trim_buffer_pool_locked(
    std::vector<Parked<VulkanBuffer>>& pool,
    size_t& pooled_bytes,
    size_t budget) {
  // Drop oldest-first: the newest shapes are the ones the next step is most
  // likely to ask for again, and the newest entry always survives.
  while (pool.size() > pool_entry_floor(budget) && pooled_bytes > budget) {
    const uint64_t bytes =
        (pool.front().resource.has_memory() &&
         pool.front().resource.owns_memory())
        ? static_cast<uint64_t>(pool.front().resource.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_dropped(
          pool.front().resource.vma_allocator(), bytes);
    }
    pooled_bytes -= (bytes < pooled_bytes)
        ? static_cast<size_t>(bytes)
        : pooled_bytes;
    pool.erase(pool.begin());
  }
}

void Context::trim_image_pool_locked(
    std::vector<Parked<VulkanImage>>& pool,
    size_t& pooled_bytes,
    size_t budget) {
  // Same policy as the buffer pool: oldest entries go first and the newest
  // entry survives the budget on its own.
  while (pool.size() > pool_entry_floor(budget) && pooled_bytes > budget) {
    const uint64_t bytes =
        (pool.front().resource.has_memory() &&
         pool.front().resource.owns_memory())
        ? static_cast<uint64_t>(pool.front().resource.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_dropped(
          pool.front().resource.vma_allocator(), bytes);
    }
    pooled_bytes -= (bytes < pooled_bytes)
        ? static_cast<size_t>(bytes)
        : pooled_bytes;
    pool.erase(pool.begin());
  }
}

void Context::recycle_device_caches() {
  // The queue is idle, so retired resources are safe to keep for later
  // tensors.  Promotion records no cache transition: the resources already
  // counted as cached when their owner parked them.
  const size_t budget = device_pool_byte_budget();
  {
    std::lock_guard<std::mutex> lock(buffer_clearlist_mutex_);
    for (Parked<VulkanBuffer>& parked : buffers_to_clear_) {
      buffer_pool_bytes_ +=
          (parked.resource.has_memory() && parked.resource.owns_memory())
          ? static_cast<size_t>(parked.resource.mem_size())
          : 0u;
      buffer_pool_.push_back(std::move(parked));
    }
    buffers_to_clear_.clear();
    trim_buffer_pool_locked(buffer_pool_, buffer_pool_bytes_, budget);
  }
  {
    std::lock_guard<std::mutex> lock(image_clearlist_mutex_);
    for (Parked<VulkanImage>& parked : images_to_clear_) {
      image_pool_bytes_ +=
          (parked.resource.has_memory() && parked.resource.owns_memory())
          ? static_cast<size_t>(parked.resource.mem_size())
          : 0u;
      image_pool_.push_back(std::move(parked));
    }
    images_to_clear_.clear();
    trim_image_pool_locked(image_pool_, image_pool_bytes_, budget);
  }
}

size_t Context::release_device_caches() {
  size_t released = 0u;
  {
    std::lock_guard<std::mutex> lock(buffer_clearlist_mutex_);
    const auto drop = [&released](std::vector<Parked<VulkanBuffer>>& list) {
      for (Parked<VulkanBuffer>& parked : list) {
        if (!parked.resource.has_memory() ||
            !parked.resource.owns_memory()) {
          continue;
        }
        const uint64_t bytes =
            static_cast<uint64_t>(parked.resource.mem_size());
        if (bytes != 0u) {
          MemoryTracker::report_cache_dropped(
              parked.resource.vma_allocator(), bytes);
          released += static_cast<size_t>(bytes);
        }
      }
      list.clear();
    };
    drop(buffers_to_clear_);
    drop(buffer_pool_);
    buffer_pool_bytes_ = 0u;
  }
  {
    std::lock_guard<std::mutex> lock(image_clearlist_mutex_);
    const auto drop = [&released](std::vector<Parked<VulkanImage>>& list) {
      for (Parked<VulkanImage>& parked : list) {
        if (!parked.resource.has_memory() ||
            !parked.resource.owns_memory()) {
          continue;
        }
        const uint64_t bytes =
            static_cast<uint64_t>(parked.resource.mem_size());
        if (bytes != 0u) {
          MemoryTracker::report_cache_dropped(
              parked.resource.vma_allocator(), bytes);
          released += static_cast<size_t>(bytes);
        }
      }
      list.clear();
    };
    drop(images_to_clear_);
    drop(image_pool_);
    image_pool_bytes_ = 0u;
  }
  return released;
}

void Context::empty_device_cache() {
  // Everything parked may still be referenced by recorded work; drain first.
  submit_cmd_to_gpu();
  VK_CHECK(vkQueueWaitIdle(queue()));
  // Promotes the clearlists into the pools so a single release covers both.
  recycle_synced_state();

  size_t released = release_device_caches();

  {
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    const auto drop = [&released](std::vector<VulkanBuffer>& list) {
      for (VulkanBuffer& buffer : list) {
        if (!buffer.has_memory()) {
          continue;
        }
        const uint64_t bytes = static_cast<uint64_t>(buffer.mem_size());
        if (bytes != 0u) {
          MemoryTracker::report_cache_dropped(buffer.vma_allocator(), bytes);
          released += static_cast<size_t>(bytes);
        }
      }
      list.clear();
    };
    drop(staging_pending_);
    drop(staging_pool_);
  }
  {
    std::lock_guard<std::mutex> lock(params_pool_mutex_);
    const auto drop = [&released](std::vector<VulkanBuffer>& list) {
      for (VulkanBuffer& buffer : list) {
        if (!buffer.has_memory()) {
          continue;
        }
        const uint64_t bytes = static_cast<uint64_t>(buffer.mem_size());
        if (bytes != 0u) {
          MemoryTracker::report_cache_dropped(buffer.vma_allocator(), bytes);
          released += static_cast<size_t>(bytes);
        }
      }
      list.clear();
    };
    drop(params_pending_);
    drop(params_pool_);
  }

  if (MemoryTracker* tracker = adapter_p_->vma().memory_tracker()) {
    tracker->emptied(released);
  }
}

void Context::flush() {
  // Submit any pending recorded work before waiting on the queue.  Fence
  // managed paths call flush while holding the dispatch lock, so this must
  // not re-lock; synchronize-style callers tolerate the same relaxed
  // ordering because the queue wait follows the submit attempt.
  submit_cmd_to_gpu();

  VK_CHECK(vkQueueWaitIdle(queue()));

  recycle_synced_state();
}

/*
 * One queue completes its submissions in the order it received them, so a
 * fence that has just signalled covers every batch this context recorded
 * before it.  A path that synced through such a fence has nothing left to
 * wait for, and waiting on the queue again costs as much as the transfer it
 * follows.  Work that was recorded but never submitted falls outside that
 * fence, so it stays parked for flush() to submit and recycle.
 */
void Context::retire_synced_work() {
  if (cmd_) {
    return;
  }
  recycle_synced_state();
}

/*
 * Hands back everything a drained queue leaves behind: the command and
 * descriptor pools recycle what they handed out, retired tensor resources are
 * released, and dead host-visible buffers return to the staging and parameter
 * pools.  No submission may still be in flight here, as resetting a pool
 * whose command buffer or descriptor sets a pending batch reads is undefined.
 */
void Context::recycle_synced_state() {
  command_pool_.flush();
  descriptor_pool_.flush();
  // If there is an existing command buffer, invalidate it
  if (cmd_) {
    cmd_.invalidate();
  }

  // Move retired tensor resources into the persistent pools (the queue is
  // idle here, so any recorded use has completed) and enforce their budget.
  recycle_device_caches();

  // Promote dead host-visible buffers into the reuse pools, then enforce the
  // byte budget by destroying the oldest entries.
  {
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    staging_pool_.insert(
        staging_pool_.end(),
        std::make_move_iterator(staging_pending_.begin()),
        std::make_move_iterator(staging_pending_.end()));
    staging_pending_.clear();
    size_t pooled_bytes = 0u;
    for (const VulkanBuffer& buffer : staging_pool_) {
      pooled_bytes += static_cast<size_t>(buffer.mem_size());
    }
    while (!staging_pool_.empty() &&
           pooled_bytes > kHostVisiblePoolByteBudget) {
      const uint64_t bytes =
          static_cast<uint64_t>(staging_pool_.back().mem_size());
      pooled_bytes -= static_cast<size_t>(bytes);
      if (bytes != 0u) {
        MemoryTracker::report_cache_dropped(
            staging_pool_.back().vma_allocator(), bytes);
      }
      staging_pool_.pop_back();
    }
  }
  {
    std::lock_guard<std::mutex> lock(params_pool_mutex_);
    params_pool_.insert(
        params_pool_.end(),
        std::make_move_iterator(params_pending_.begin()),
        std::make_move_iterator(params_pending_.end()));
    params_pending_.clear();
    size_t pooled_bytes = 0u;
    for (const VulkanBuffer& buffer : params_pool_) {
      pooled_bytes += static_cast<size_t>(buffer.mem_size());
    }
    while (!params_pool_.empty() &&
           pooled_bytes > kHostVisiblePoolByteBudget) {
      const uint64_t bytes =
          static_cast<uint64_t>(params_pool_.back().mem_size());
      pooled_bytes -= static_cast<size_t>(bytes);
      if (bytes != 0u) {
        MemoryTracker::report_cache_dropped(
            params_pool_.back().vma_allocator(), bytes);
      }
      params_pool_.pop_back();
    }
  }

  // The queue is idle, so every recorded GPU timestamp has resolved; hand the
  // tick values back to their sinks and recycle the query pool.
  harvest_profile_timestamps();
}

bool available() {
  return context();
}

namespace {

// Shared construction recipe for every per-thread context.  Returns null
// when the runtime is unavailable (no device / failed initialization).
Context* make_default_context() {
  try {
    if (!try_runtime()) {
      return nullptr;
    }

    const uint32_t submit_frequency = 16u;

    const CommandPoolConfig cmd_config{
        32u, // cmdPoolInitialSize
        8u, // cmdPoolBatchSize
    };

    const DescriptorPoolConfig descriptor_pool_config{
        VULKAN_DESCRIPTOR_POOL_SIZE, // descriptorPoolMaxSets
        VULKAN_DESCRIPTOR_POOL_SIZE, // descriptorUniformBufferCount
        VULKAN_DESCRIPTOR_POOL_SIZE, // descriptorStorageBufferCount
        VULKAN_DESCRIPTOR_POOL_SIZE, // descriptorCombinedSamplerCount
        VULKAN_DESCRIPTOR_POOL_SIZE, // descriptorStorageImageCount
        32u, // descriptorPileSizes
    };

    const QueryPoolConfig query_pool_config{
        32u, // queryPoolInitialSize
        16u, // queryPoolBatchSize
    };

    const ContextConfig config{
        submit_frequency, // cmdSubmitFrequency
        cmd_config, // cmdPoolConfig
        descriptor_pool_config, // descriptorPoolConfig
        query_pool_config, // queryPoolConfig
    };

    return new Context(runtime()->default_adapter_i(), config);
  } catch (...) {
  }

  return nullptr;
}

class ContextRegistry final {
 public:
  ContextRegistry() {
    // Construct the Runtime before this registry so static destruction keeps
    // the adapter/device alive while registered contexts are released.
    (void)try_runtime();
  }

  Context* create() {
    std::lock_guard<std::mutex> lock(mutex_);
    contexts_.emplace_back(make_default_context());
    return contexts_.back().get();
  }

  ~ContextRegistry() {
    // Worker threads must have joined before process teardown.  Each Context
    // flushes its queue and returns it before the Runtime is destroyed.
    contexts_.clear();
  }

 private:
  std::mutex mutex_;
  std::vector<std::unique_ptr<Context>> contexts_;
};

ContextRegistry& context_registry() {
  static ContextRegistry registry;
  return registry;
}

} // namespace

Context* context() {
  // One context per thread: each context owns a command stream bound to a
  // queue handed out from the adapter's least-used pool, so concurrent
  // recording threads submit to distinct queues and their command buffers
  // execute in parallel on devices with multiple compute queues.  All
  // cross-context state (pipeline / shader caches, the shader registry, the
  // VMA allocator) lives on the shared Adapter and is mutex-protected or
  // read-only after initialization.  Tensor payloads are context-independent
  // resources; handing a tensor between threads is safe once the producer's
  // stream has been synchronized externally (standard multi-queue usage).
  //
  // The registry owns contexts so their destruction is ordered before the
  // Runtime static.  A thread-local pointer selects one command stream per
  // thread without giving thread-exit destructors access to a dead adapter.
  static thread_local Context* const context = context_registry().create();
  return context;
}

//
// UniformParamsBuffer
//

namespace {

void memcpy_to_buffer(const VulkanBuffer& src, VulkanBuffer& dst) {
  MemoryMap dst_mapping(dst, MemoryAccessType::WRITE);

  MemoryMap src_mapping(src, MemoryAccessType::READ);
  src_mapping.invalidate();

  void* dst_ptr = dst_mapping.template data<void>();
  void* src_ptr = src_mapping.template data<void>();

  memcpy(dst_ptr, src_ptr, src.mem_size());
}

} // namespace

UniformParamsBuffer::UniformParamsBuffer(const UniformParamsBuffer& other)
    : context_p_(other.context_p_), vulkan_buffer_{} {
  if (other.vulkan_buffer_) {
    vulkan_buffer_ = context_p_->adapter_ptr()->vma().create_uniform_buffer(
        other.vulkan_buffer_.mem_size());

    memcpy_to_buffer(other.vulkan_buffer_, vulkan_buffer_);
  }
}

UniformParamsBuffer& UniformParamsBuffer::operator=(
    const UniformParamsBuffer& other) {
  if (&other != this) {
    context_p_ = other.context_p_;

    // Move vulkan_buffer_ to another VulkanBuffer for cleanup
    if (vulkan_buffer_) {
      VulkanBuffer temp_buffer(std::move(vulkan_buffer_));
      context_p_->release_params_buffer(temp_buffer);
    }
    // vulkan_buffer_ should now be empty

    if (other.vulkan_buffer_) {
      vulkan_buffer_ = context_p_->adapter_ptr()->vma().create_uniform_buffer(
          other.vulkan_buffer_.mem_size());

      memcpy_to_buffer(other.vulkan_buffer_, vulkan_buffer_);
    }
  }

  return *this;
}

} // namespace api
} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */
