#pragma once

#include "Allocator.h"
#include "Macros.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace tensorplay {
namespace cuda {

#ifdef USE_CUDA

struct PluggableAllocationMetadata {
    size_t size = 0;
    int device = -1;
    cudaStream_t stream = nullptr;
};

// User-supplied CUDA memory allocator backed by external alloc/free functions
// (for example loaded dynamically from a shared library via ctypes).
class P10_API CUDAPluggableAllocator
    : public std::enable_shared_from_this<CUDAPluggableAllocator> {
public:
    using AllocFn = std::function<void*(size_t, int, cudaStream_t)>;
    using FreeFn = std::function<void(void*, size_t, int, cudaStream_t)>;
    using InitFn = std::function<void(int)>;
    using ResetFn = std::function<void()>;
    using MemoryFractionFn = std::function<void(double, int)>;
    using BaseAllocFn = std::function<void*(void*, size_t*)>;
    using RecordStreamFn = std::function<void(void*, cudaStream_t)>;
    using BeginPoolFn = std::function<void(int, uint64_t)>;
    using EndPoolFn = std::function<void(int, uint64_t)>;
    using ReleasePoolFn = std::function<void(int, uint64_t)>;

    CUDAPluggableAllocator(AllocFn alloc_fn, FreeFn free_fn);

    static std::shared_ptr<CUDAPluggableAllocator> createFromPointers(
        uintptr_t alloc_fn_ptr, uintptr_t free_fn_ptr);

    void set_init_fn(InitFn fn);
    void set_reset_fn(ResetFn fn);
    void set_memory_fraction_fn(MemoryFractionFn fn);
    void set_base_alloc_fn(BaseAllocFn fn);
    void set_record_stream_fn(RecordStreamFn fn);
    void set_begin_allocate_to_pool_fn(BeginPoolFn fn);
    void set_end_allocate_to_pool_fn(EndPoolFn fn);
    void set_release_pool_fn(ReleasePoolFn fn);

    void init(int device_count);
    bool initialized() const;
    void setMemoryFraction(double fraction, int device);
    void* getBaseAllocation(void* ptr, size_t* size);
    void recordStream(void* ptr, cudaStream_t stream);
    void beginAllocateToPool(int device, uint64_t pool_id);
    void endAllocateToPool(int device, uint64_t pool_id);
    void releasePool(int device, uint64_t pool_id);
    void emptyCache();

    DataPtr allocate(size_t nbytes, int device, cudaStream_t stream);
    void freePtr(void* ptr) noexcept;

private:
    AllocFn alloc_fn_;
    FreeFn free_fn_;
    InitFn init_fn_;
    ResetFn reset_fn_;
    MemoryFractionFn memory_fraction_fn_;
    BaseAllocFn base_alloc_fn_;
    RecordStreamFn record_stream_fn_;
    BeginPoolFn begin_pool_fn_;
    EndPoolFn end_pool_fn_;
    ReleasePoolFn release_pool_fn_;

    mutable std::mutex mutex_;
    std::unordered_map<void*, PluggableAllocationMetadata> metadata_;
    std::atomic<bool> initialized_{false};
};

// Swaps the process-wide CUDA allocator to a user-provided pluggable allocator.
// Throws RuntimeError if any allocation has already occurred on the current
// allocator.
P10_API void changeCurrentCUDAAllocator(
    std::shared_ptr<CUDAPluggableAllocator> allocator);

// Returns the active global pluggable allocator, or nullptr when using the
// built-in caching allocator.
P10_API std::shared_ptr<CUDAPluggableAllocator> getCurrentCUDAPluggableAllocator();

// Returns "pluggable" when a custom global allocator is active, else "native".
P10_API std::string getCUDAAllocatorBackend();

// Private memory pool lifecycle and thread-local routing APIs.
P10_API uint64_t createOrIncrefPool(
    int device,
    uint64_t pool_id,
    std::shared_ptr<CUDAPluggableAllocator> allocator = nullptr,
    bool use_on_oom = false,
    bool no_split = false);
P10_API int getPoolUseCount(int device, uint64_t pool_id);
P10_API void setPoolUseOnOOM(int device, uint64_t pool_id, bool use_on_oom);
P10_API void setPoolNoSplit(int device, uint64_t pool_id);
P10_API void beginAllocateCurrentThreadToPool(int device, uint64_t pool_id);
P10_API void endAllocateCurrentThreadToPool(int device, uint64_t pool_id);
P10_API void releaseMemPool(int device, uint64_t pool_id);
P10_API void emptyPoolCache(int device, uint64_t pool_id);

// RAII handle representing a private pool inside the CUDA caching allocator,
// optionally backed by a per-pool CUDAPluggableAllocator.
class P10_API CUDAMemPool {
public:
    explicit CUDAMemPool(
        std::shared_ptr<CUDAPluggableAllocator> allocator = nullptr,
        bool is_user_created = true,
        bool use_on_oom = false,
        bool no_split = false,
        int device = -1);
    CUDAMemPool(const CUDAMemPool&) = delete;
    CUDAMemPool& operator=(const CUDAMemPool&) = delete;
    ~CUDAMemPool();

    std::pair<uint64_t, int> id() const { return {pool_id_, device_}; }
    uint64_t pool_id() const { return pool_id_; }
    int device() const { return device_; }
    int use_count() const;
    std::shared_ptr<CUDAPluggableAllocator> allocator() const {
        return allocator_;
    }

private:
    bool is_user_created_ = true;
    uint64_t pool_id_ = 0;
    int device_ = 0;
    std::shared_ptr<CUDAPluggableAllocator> allocator_;
};

#endif  // USE_CUDA

}  // namespace cuda
}  // namespace tensorplay
