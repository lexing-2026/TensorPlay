#pragma once

#ifdef USE_VULKAN

#include "Adapter.h"
#include "Command.h"
#include "Descriptor.h"
#include "Pipeline.h"
#include "QueryPool.h"
#include "Resource.h"
#include "Runtime.h"
#include "Shader.h"
#include "Types.h"
#include "Utils.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace tensorplay {
namespace vulkan {
namespace api {

struct ContextConfig final {
  uint32_t cmdSubmitFrequency;
  CommandPoolConfig cmdPoolConfig;
  DescriptorPoolConfig descriptorPoolConfig;
  QueryPoolConfig queryPoolConfig;
};

//
// Vulkan Context holds onto all relevant Vulkan state as it pertains to our
// use of Vulkan.  A Context is associated with one, and only one, Adapter as
// a precursor to multi-GPU support.  All Vulkan tensors are associated with a
// Context to make tensor <-> device affinity explicit. The context is
// currently a global object, but technically it does not need to be if we
// were to make it explicit to the user.
//

class Context final {
 public:
  explicit Context(size_t adapter_i, const ContextConfig&);

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  Context(Context&&) = delete;
  Context& operator=(Context&&) = delete;

  ~Context();

 private:
  // Config
  ContextConfig config_;
  // Important handles
  Adapter* adapter_p_;
  VkDevice device_;
  Adapter::Queue queue_;
  // Resource Pools
  CommandPool command_pool_;
  DescriptorPool descriptor_pool_;
  FencePool fences_;
  QueryPool querypool_;
  // Profiler timestamps awaiting harvest (see write_timestamp).  Each entry
  // names the query slot handed out for one recorded timestamp and the shared
  // destination its tick is written to once the carrying submission completes.
  // Guarded by profile_mutex_.
  struct ProfileQuery final {
    VkQueryPool pool;
    uint32_t index;
    std::shared_ptr<uint64_t> ticks;
  };
  std::mutex profile_mutex_;
  std::vector<ProfileQuery> pending_profile_queries_;
  // Reads every pending timestamp back into its destination and recycles the
  // query pool.  Only legal with the queue idle (see recycle_synced_state).
  void harvest_profile_timestamps();
  // Command buffers submission
  std::mutex cmd_mutex_;
  CommandBuffer cmd_;
  uint32_t submit_count_;
  // Memory Management.  A retired tensor resource keeps the access it was
  // last recorded against: that access can still be pending on the GPU when
  // the resource is handed to its next owner, which must therefore barrier
  // against it.  Entries are parked with the context whose queue recorded
  // that access, so promotion and reuse wait on the queue that actually
  // referenced the resource rather than on the queue that allocated it.
  template <typename Resource>
  struct Parked final {
    Resource resource;
    LastAccess last_access;
  };

  std::mutex buffer_clearlist_mutex_;
  std::vector<Parked<VulkanBuffer>> buffers_to_clear_;
  std::mutex image_clearlist_mutex_;
  std::vector<Parked<VulkanImage>> images_to_clear_;
  // Device-resource reuse pools.  The clearlists above only bridge one
  // submission batch; once the queue drains, their entries move here and stay
  // available to later tensors of the same shape.  Reusing across a
  // synchronization point is safe because the recorded access travels with
  // the resource and the next owner barriers against it, exactly as it does
  // for an entry taken from the clearlist.  Both pools share the byte budget
  // enforced at flush time; entries are dropped oldest-first so the working
  // set of recent shapes survives.
  std::vector<Parked<VulkanBuffer>> buffer_pool_;
  std::vector<Parked<VulkanImage>> image_pool_;
  size_t buffer_pool_bytes_{0};
  size_t image_pool_bytes_{0};
  // Promotes retired resources into the persistent pools and trims them to
  // their byte budget.  Only legal with the queue idle.
  void recycle_device_caches();
  // Destroys every cached resource and returns the bytes it released.  Only
  // legal with the queue idle.
  size_t release_device_caches();
  // Drops cached entries of one pool until it fits its budget.  Callers hold
  // the matching pool mutex.
  static void trim_buffer_pool_locked(
      std::vector<Parked<VulkanBuffer>>& pool,
      size_t& pooled_bytes,
      size_t budget);
  static void trim_image_pool_locked(
      std::vector<Parked<VulkanImage>>& pool,
      size_t& pooled_bytes,
      size_t budget);
  // Host-visible buffer pools.  Staging and uniform-parameter buffers are
  // recycled across ops instead of being re-allocated per record.  A dead
  // buffer first lands in the pending list (its last recorded use may still
  // be in flight); flush() drains the pending lists into the pools once the
  // queue is idle, so an acquired buffer is never reused while the GPU may
  // still read it.  Pools are capped; entries beyond the budget are
  // destroyed at flush time.
  std::mutex staging_pool_mutex_;
  std::vector<VulkanBuffer> staging_pool_;
  std::vector<VulkanBuffer> staging_pending_;
  std::mutex params_pool_mutex_;
  std::vector<VulkanBuffer> params_pool_;
  std::vector<VulkanBuffer> params_pending_;

 public:
  // Adapter access

  inline Adapter* adapter_ptr() {
    return adapter_p_;
  }

  inline VkDevice device() {
    return device_;
  }

  inline VkQueue queue() {
    return queue_.handle;
  }

  // Device Caches

  inline ShaderLayoutCache& shader_layout_cache() {
    return adapter_ptr()->shader_layout_cache();
  }

  inline ShaderCache& shader_cache() {
    return adapter_ptr()->shader_cache();
  }

  inline PipelineLayoutCache& pipeline_layout_cache() {
    return adapter_ptr()->pipeline_layout_cache();
  }

  inline ComputePipelineCache& pipeline_cache() {
    return adapter_ptr()->compute_pipeline_cache();
  }

  // Resource Pools

  inline DescriptorPool& descriptor_pool() {
    return descriptor_pool_;
  }

  inline FencePool& fences() {
    return fences_;
  }

  // GPU timestamp queries: results are host-readable once the submission
  // they were recorded in completes.
  inline QueryPool& querypool() {
    return querypool_;
  }

  // Valid low bits of a GPU timestamp on this context's queue family.  The
  // value vkGetQueryPoolResults hands back is only meaningful in these bits on
  // drivers that advertise fewer than 64.
  inline uint32_t timestamp_valid_bits() const {
    return queue_.timestamp_valid_bits;
  }

  // Records a GPU timestamp into the pending command buffer for the profiler.
  // The tick value is written into `ticks` once the submission that carries
  // the timestamp completes: flush() runs the queue to idle and harvests every
  // outstanding timestamp, so the caller reads a plain tick count without ever
  // touching the query pool.  `ticks` is a shared_ptr so the destination stays
  // alive even if the caller releases its own reference before the GPU runs.
  // Returns false when the device cannot timestamp.
  bool write_timestamp(std::shared_ptr<uint64_t> ticks);

  // Memory Management
  void register_buffer_cleanup(
      VulkanBuffer& buffer,
      const LastAccess last_access) {
    // Only resources that own their allocation are reusable and counted:
    // a view borrows memory whose lifetime another storage controls.
    const uint64_t bytes = (buffer.has_memory() && buffer.owns_memory())
        ? static_cast<uint64_t>(buffer.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_inserted(buffer.vma_allocator(), bytes);
    }
    std::lock_guard<std::mutex> bufferlist_lock(buffer_clearlist_mutex_);
    buffers_to_clear_.emplace_back(
        Parked<VulkanBuffer>{std::move(buffer), last_access});
  }

  void register_image_cleanup(
      VulkanImage& image,
      const LastAccess last_access) {
    // See register_buffer_cleanup: views are never counted or reused.
    const uint64_t bytes = (image.has_memory() && image.owns_memory())
        ? static_cast<uint64_t>(image.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_inserted(image.vma_allocator(), bytes);
    }
    std::lock_guard<std::mutex> imagelist_lock(image_clearlist_mutex_);
    images_to_clear_.emplace_back(
        Parked<VulkanImage>{std::move(image), last_access});
  }

  // Reuse pool for cleared tensor storage.  A vTensorStorage that dies parks
  // its image/buffer in the clearlist above together with the access it was
  // last recorded against; acquiring looks for a compatible resource (byte
  // size / image extents+format) and hands both halves back, so the new owner
  // keeps inserting the dependencies the retired owner's pending writes
  // imply.  This avoids a fresh device allocation (and its associated driver
  // cost) on the hot out-of-place op path.  Returns false when no compatible
  // resource is available; the caller allocates new.
  bool acquire_reusable_buffer(
      VkDeviceSize size,
      VulkanBuffer& buffer,
      LastAccess& last_access);
  bool acquire_reusable_image(
      const utils::uvec3& extents,
      VkFormat format,
      VulkanImage& image,
      LastAccess& last_access);

  // Host-visible buffer recycling.  `release_*` parks a dead buffer in the
  // pending list; flush() promotes pending buffers to the pools after the
  // queue is idle.  `acquire_*` returns a pooled buffer whose allocation is
  // exactly the requested size — call sites pass the pooled buffer onward
  // with byte-exact size invariants (copy ranges, staging sizes), so a
  // larger allocation would silently break them — or an empty handle when no
  // entry matches (the caller then allocates fresh).
  void release_staging_buffer(VulkanBuffer& buffer) {
    const uint64_t bytes = buffer.has_memory()
        ? static_cast<uint64_t>(buffer.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_inserted(buffer.vma_allocator(), bytes);
    }
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    staging_pending_.emplace_back(std::move(buffer));
  }

  void release_params_buffer(VulkanBuffer& buffer) {
    const uint64_t bytes = buffer.has_memory()
        ? static_cast<uint64_t>(buffer.mem_size())
        : 0u;
    if (bytes != 0u) {
      MemoryTracker::report_cache_inserted(buffer.vma_allocator(), bytes);
    }
    std::lock_guard<std::mutex> lock(params_pool_mutex_);
    params_pending_.emplace_back(std::move(buffer));
  }

  VulkanBuffer acquire_staging_buffer(const VkDeviceSize size) {
    std::lock_guard<std::mutex> lock(staging_pool_mutex_);
    for (auto it = staging_pool_.begin(); it != staging_pool_.end(); ++it) {
      if (it->mem_size() == size) {
        const uint64_t bytes = static_cast<uint64_t>(size);
        MemoryTracker::report_cache_taken(it->vma_allocator(), bytes);
        MemoryTracker::report_cache_hit(it->vma_allocator(), bytes);
        VulkanBuffer buffer(std::move(*it));
        staging_pool_.erase(it);
        return buffer;
      }
    }
    MemoryTracker::report_cache_miss(adapter_p_->vma().handle());
    return VulkanBuffer{};
  }

  VulkanBuffer acquire_params_buffer(const VkDeviceSize size) {
    std::lock_guard<std::mutex> lock(params_pool_mutex_);
    for (auto it = params_pool_.begin(); it != params_pool_.end(); ++it) {
      if (it->mem_size() >= size) {
        const uint64_t bytes = static_cast<uint64_t>(it->mem_size());
        MemoryTracker::report_cache_taken(it->vma_allocator(), bytes);
        MemoryTracker::report_cache_hit(it->vma_allocator(), bytes);
        VulkanBuffer buffer(std::move(*it));
        params_pool_.erase(it);
        return buffer;
      }
    }
    MemoryTracker::report_cache_miss(adapter_p_->vma().handle());
    return VulkanBuffer{};
  }

  // GPU RPC

  inline std::unique_lock<std::mutex> dispatch_lock() {
    return std::unique_lock<std::mutex>(cmd_mutex_);
  }

  inline void set_cmd(bool reusable = false) {
    if (!cmd_) {
      cmd_ = command_pool_.get_new_cmd(reusable);
      cmd_.begin();
    }
  }

  DescriptorSet get_descriptor_set(const ShaderInfo&, const utils::uvec3&);

  void register_shader_dispatch(
      const DescriptorSet&,
      PipelineBarrier&,
      const ShaderInfo&,
      const utils::uvec3&);

  template <class S, class D>
  bool submit_copy(
      PipelineBarrier&,
      const S&,
      const D&,
      const api::utils::uvec3&,
      const api::utils::uvec3&,
      const api::utils::uvec3&,
      VkFence fence_handle);

  template <typename... Arguments>
  bool submit_compute_job(
      const ShaderInfo&,
      PipelineBarrier&,
      const utils::uvec3&,
      const utils::uvec3&,
      VkFence fence_handle,
      Arguments&&...);

  void submit_cmd_to_gpu(
      VkFence fence_handle = VK_NULL_HANDLE,
      const bool final_use = false);

  void flush();

  // Recycles what a signalled fence has just completed, without waiting on the
  // queue a second time.  Callers use it while holding the dispatch lock,
  // right after the fence of a batch that included everything they recorded.
  void retire_synced_work();

  // Recycles command buffers, descriptor sets and host-visible buffers.  Every
  // submission must have completed, as resetting a pool a pending batch still
  // reads is undefined.
  void recycle_synced_state();

  // Destroys every resource parked for reuse, after the queue reaches idle.
  // Allocations in use are untouched.  This is the explicit cache release a
  // caller uses to give memory back to the driver.
  void empty_device_cache();

  // Promotes over-budget pending staging buffers and clears retired tensor
  // resources after the queue drains; called from submit_cmd_to_gpu so
  // asynchronous-only workloads stay bounded.
  void recycle_pending_resources();
};

namespace detail {

inline void arg_is_empty(bool& any_is_empty, const VulkanBuffer& buffer) {
  // operator bool evaluates to false when no memory is associated
  any_is_empty = any_is_empty || !buffer;
}

inline void arg_is_empty(bool& any_is_empty, const VulkanImage& image) {
  // operator bool evaluates to false when no memory is associated
  any_is_empty = any_is_empty || !image;
}

// Reports whether any buffer or image argument in a variadic list is empty.
template <typename... Arguments>
inline bool any_arg_is_empty(Arguments&&... arguments) {
  bool any_is_empty = false;
  VK_UNUSED const int _[]{
      0,
      (arg_is_empty(any_is_empty, std::forward<Arguments>(arguments)), 0)...,
  };

  return any_is_empty;
}

inline void bind(
    DescriptorSet& descriptor_set,
    const size_t idx,
    const VulkanBuffer& buffer) {
  descriptor_set.bind_buffer(idx, buffer);
}

inline void bind(
    DescriptorSet& descriptor_set,
    const size_t idx,
    const VulkanImage& image) {
  descriptor_set.bind_image(idx, image);
}

template <size_t... Indices, typename... Arguments>
inline void bind(
    DescriptorSet& descriptor_set,
    const std::index_sequence<Indices...>&,
    Arguments&&... arguments) {
  VK_UNUSED const int _[]{
      0,
      (bind(descriptor_set, Indices, std::forward<Arguments>(arguments)), 0)...,
  };
}

} // namespace detail

template <class S, class D>
inline void record_copy(
    CommandBuffer&,
    const S&,
    const D&,
    const api::utils::uvec3&,
    const api::utils::uvec3&,
    const api::utils::uvec3&) = delete;

template <>
inline void record_copy<VulkanBuffer, VulkanBuffer>(
    CommandBuffer& cmd,
    const VulkanBuffer& source,
    const VulkanBuffer& destination,
    const api::utils::uvec3& copy_range,
    const api::utils::uvec3& src_offset,
    const api::utils::uvec3& dst_offset) {
  cmd.copy_buffer_to_buffer(
      source, destination, copy_range, src_offset, dst_offset);
}

template <>
inline void record_copy<VulkanImage, VulkanImage>(
    CommandBuffer& cmd,
    const VulkanImage& source,
    const VulkanImage& destination,
    const api::utils::uvec3& copy_range,
    const api::utils::uvec3& src_offset,
    const api::utils::uvec3& dst_offset) {
  cmd.copy_texture_to_texture(
      source, destination, copy_range, src_offset, dst_offset);
}

template <>
inline void record_copy<VulkanImage, VulkanBuffer>(
    CommandBuffer& cmd,
    const VulkanImage& source,
    const VulkanBuffer& destination,
    const api::utils::uvec3& copy_range,
    const api::utils::uvec3& src_offset,
    const api::utils::uvec3& dst_offset) {
  cmd.copy_texture_to_buffer(
      source, destination, copy_range, src_offset, dst_offset);
}

template <>
inline void record_copy<VulkanBuffer, VulkanImage>(
    CommandBuffer& cmd,
    const VulkanBuffer& source,
    const VulkanImage& destination,
    const api::utils::uvec3& copy_range,
    const api::utils::uvec3& src_offset,
    const api::utils::uvec3& dst_offset) {
  cmd.copy_buffer_to_texture(
      source, destination, copy_range, src_offset, dst_offset);
}

//
// Records a GPU data copy into the current command buffer.  If the number of
// submit_*_job calls exceeds the configured frequency, or if a fence is
// provided, the command buffer is submitted to the GPU for execution.
// Returns true when the call resulted in a queue submission.
//
template <class S, class D>
inline bool Context::submit_copy(
    PipelineBarrier& pipeline_barrier,
    const S& source,
    const D& destination,
    const api::utils::uvec3& copy_range,
    const api::utils::uvec3& src_offset,
    const api::utils::uvec3& dst_offset,
    VkFence fence_handle) {
  // Exit early when an argument has no memory attached.  With a fence
  // present, the pending command buffer must still be submitted so the
  // fence gets signaled.
  if (!source || !destination) {
    if (fence_handle != VK_NULL_HANDLE && submit_count_ > 0) {
      submit_cmd_to_gpu(fence_handle);
      return true;
    }
    return false;
  }

  // Serialize recording to the shared command buffer.  The lock is left
  // unlocked when a fence is passed, since the caller then manages the
  // lock externally around a flush.
  std::unique_lock<std::mutex> cmd_lock;
  if (fence_handle == VK_NULL_HANDLE) {
    cmd_lock = std::unique_lock<std::mutex>(cmd_mutex_);
  }

  set_cmd();

  cmd_.insert_barrier(pipeline_barrier);

  record_copy(cmd_, source, destination, copy_range, src_offset, dst_offset);

  submit_count_++;
  if (fence_handle != VK_NULL_HANDLE ||
      submit_count_ >= config_.cmdSubmitFrequency) {
    submit_cmd_to_gpu(fence_handle);
    return true;
  }
  return false;
}

//
// Records a compute shader dispatch into the current command buffer.  If the
// number of submit_*_job calls exceeds the configured frequency, or if a
// fence is provided, the command buffer is submitted to the GPU for
// execution.  Returns true when the call resulted in a queue submission.
//
template <typename... Arguments>
inline bool Context::submit_compute_job(
    const ShaderInfo& shader,
    PipelineBarrier& pipeline_barrier,
    const utils::uvec3& global_work_group,
    const utils::uvec3& local_work_group_size,
    VkFence fence_handle,
    Arguments&&... arguments) {
  // Exit early when an argument has no memory attached.  With a fence
  // present, the pending command buffer must still be submitted so the
  // fence gets signaled.
  if (detail::any_arg_is_empty(arguments...)) {
    if (fence_handle != VK_NULL_HANDLE && submit_count_ > 0) {
      submit_cmd_to_gpu(fence_handle);
      return true;
    }
    return false;
  }

  // Serialize recording to the shared command buffer.  The lock is left
  // unlocked when a fence is passed, since the caller then manages the
  // lock externally around a flush.
  std::unique_lock<std::mutex> cmd_lock;
  if (fence_handle == VK_NULL_HANDLE) {
    cmd_lock = std::unique_lock<std::mutex>(cmd_mutex_);
  }

  set_cmd();

  // Factor out template-parameter-independent code to limit code bloat.
  DescriptorSet descriptor_set =
      get_descriptor_set(shader, local_work_group_size);

  detail::bind(
      descriptor_set,
      std::index_sequence_for<Arguments...>{},
      std::forward<Arguments>(arguments)...);

  register_shader_dispatch(
      descriptor_set, pipeline_barrier, shader, global_work_group);

  submit_count_++;
  if (fence_handle != VK_NULL_HANDLE ||
      submit_count_ >= config_.cmdSubmitFrequency) {
    submit_cmd_to_gpu(fence_handle);
    return true;
  }

  return false;
}

//
// Host-side staging helpers.  Both wrap buffers allocated host-visible so
// CPU code can memcpy into / out of them.
//

class StorageBuffer final {
 private:
  Context* context_p_;
  DType dtype_;
  size_t numel_;
  size_t nbytes_;
  VulkanBuffer vulkan_buffer_;

 public:
  StorageBuffer(
      Context* context_p,
      const DType dtype,
      const size_t numel)
      : context_p_(context_p),
        dtype_(dtype),
        numel_(numel),
        nbytes_(numel_ * tensorplay::elementSize(dtype_)),
        // Round the allocation up to the allocator alignment quantum so the
        // backing size reported by VMA equals the requested size.  The reuse
        // pools match sizes exactly, and without rounding a large staging
        // buffer is never recycled (its aligned backing size is a few bytes
        // larger than the request) and gets re-allocated on every readback.
        vulkan_buffer_(context_p_->acquire_staging_buffer(
            (nbytes_ + 255u) & ~size_t(255u))) {
    if (!vulkan_buffer_) {
      vulkan_buffer_ = context_p_->adapter_ptr()->vma().create_staging_buffer(
          (nbytes_ + 255u) & ~size_t(255u));
    }
  }

  StorageBuffer(const StorageBuffer&) = delete;
  StorageBuffer& operator=(const StorageBuffer&) = delete;

  StorageBuffer(StorageBuffer&&) = default;
  StorageBuffer& operator=(StorageBuffer&&) = default;

  ~StorageBuffer() {
    if (vulkan_buffer_) {
      // Return the buffer for reuse at flush time (device idle) instead of
      // tearing the allocation down; steady-state requests hit the pool.
      context_p_->release_staging_buffer(vulkan_buffer_);
    }
  }

  inline DType dtype() {
    return dtype_;
  }

  inline VulkanBuffer& buffer() {
    return vulkan_buffer_;
  }

  inline size_t numel() {
    return numel_;
  }

  inline size_t nbytes() {
    return nbytes_;
  }
};

class UniformParamsBuffer final {
 private:
  Context* context_p_;
  size_t nbytes_;
  VulkanBuffer vulkan_buffer_;

 public:
  UniformParamsBuffer() : context_p_{nullptr}, vulkan_buffer_{} {}

  template <class Block>
  UniformParamsBuffer(Context* context_p, const Block& block)
      : context_p_(context_p),
        nbytes_(sizeof(block)),
        vulkan_buffer_(context_p_->acquire_params_buffer(sizeof(block))) {
    if (!vulkan_buffer_) {
      vulkan_buffer_ = context_p_->adapter_ptr()->vma().create_params_buffer(
          block);
    } else {
      // Pooled buffer: overwrite the mapped payload with the new block.
      MemoryMap mapping(vulkan_buffer_, MemoryAccessType::WRITE);
      Block* data_ptr = mapping.template data<Block>();
      *data_ptr = block;
    }
  }

  UniformParamsBuffer(const UniformParamsBuffer&);
  UniformParamsBuffer& operator=(const UniformParamsBuffer&);

  UniformParamsBuffer(UniformParamsBuffer&&) = default;
  UniformParamsBuffer& operator=(UniformParamsBuffer&&) = default;

  ~UniformParamsBuffer() {
    if (vulkan_buffer_) {
      // Return the buffer for reuse at flush time instead of tearing the
      // allocation down; steady-state requests hit the pool.
      context_p_->release_params_buffer(vulkan_buffer_);
    }
  }

  VulkanBuffer& buffer() {
    return vulkan_buffer_;
  }

  template <class Block>
  void update(const Block& block) {
    if (sizeof(block) != nbytes_) {
      VK_THROW(
          "Attempted to update UniformParamsBuffer with data of different size");
    }
    // Fill the uniform buffer with data in block
    {
      MemoryMap mapping(vulkan_buffer_, MemoryAccessType::WRITE);
      Block* data_ptr = mapping.template data<Block>();

      *data_ptr = block;
    }
  }
};

bool available();

// The global context is retrieved using this function, where it is declared as
// a static local variable.
Context* context();

} // namespace api
} // namespace vulkan
} // namespace tensorplay

#endif /* USE_VULKAN */
