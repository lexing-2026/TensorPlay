#include "Allocator.h"
#include "Exception.h"
#include "PrivateUse1Hooks.h"
#include "Profiler.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef USE_CUDA
#include "CUDARuntime.h"
#include <cuda_runtime.h>
#endif

#ifdef USE_VULKAN
#include "VulkanRuntime.h"
#endif

#ifdef USE_MPS
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"
#endif

#ifdef _WIN32
#include <malloc.h>
#endif

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tensorplay {

namespace {

constexpr size_t kCPUAlignment = 64;
constexpr size_t kCPUPageSize = 4096;
constexpr size_t kAllocThresholdTHP = static_cast<size_t>(2) * 1024 * 1024;

#if defined(__linux__) && !defined(__ANDROID__)
bool is_thp_alloc_enabled() {
    static bool value = [] {
        const char* env = std::getenv("THP_MEM_ALLOC_ENABLE");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return value;
}

bool is_thp_alloc(size_t nbytes) {
    return is_thp_alloc_enabled() && nbytes >= kAllocThresholdTHP;
}

size_t compute_cpu_alignment(size_t nbytes) {
    static const long pagesize = sysconf(_SC_PAGESIZE);
    const size_t thp_alignment =
        pagesize > 0 ? static_cast<size_t>(pagesize) : kCPUPageSize;
    return is_thp_alloc(nbytes) ? thp_alignment : kCPUAlignment;
}
#else
constexpr size_t compute_cpu_alignment(size_t /*nbytes*/) {
    return kCPUAlignment;
}

constexpr bool is_thp_alloc(size_t /*nbytes*/) {
    return false;
}
#endif

void* alloc_cpu(size_t nbytes) {
    if (nbytes == 0) {
        return nullptr;
    }
    if (static_cast<ptrdiff_t>(nbytes) < 0) {
        TP_THROW(RuntimeError,
                 "DefaultCPUAllocator: negative allocation size requested: " +
                     std::to_string(nbytes));
    }

    void* data = nullptr;
#ifdef _WIN32
    data = _aligned_malloc(nbytes, kCPUAlignment);
    if (!data) {
        TP_THROW(RuntimeError,
                 "DefaultCPUAllocator: not enough memory: tried to allocate " +
                     std::to_string(nbytes) + " bytes.");
    }
#else
    const int err = posix_memalign(&data, compute_cpu_alignment(nbytes), nbytes);
    if (err != 0 || !data) {
        TP_THROW(RuntimeError,
                 "DefaultCPUAllocator: can't allocate memory: tried to allocate " +
                     std::to_string(nbytes) + " bytes (errno " +
                     std::to_string(err) + ").");
    }
#if defined(__linux__) && !defined(__ANDROID__)
    if (is_thp_alloc(nbytes)) {
        (void)madvise(data, nbytes, MADV_HUGEPAGE);
    }
#endif
#endif
    return data;
}

void free_cpu(void* data) {
    if (!data) return;
#ifdef _WIN32
    _aligned_free(data);
#else
    free(data);
#endif
}

// Tracks exact byte counts for active CPU allocations only while memory
// profiling is enabled. On the common path (profiling off, zero tracked
// entries), allocate/free avoid mutex acquisition and map lookups completely.
class ProfiledCPUMemoryTracker {
    std::mutex mutex_;
    std::unordered_map<void*, size_t> size_table_;
    std::atomic<size_t> tracked_count_{0};

public:
    static ProfiledCPUMemoryTracker& instance() {
        static ProfiledCPUMemoryTracker* tracker = new ProfiledCPUMemoryTracker();
        return *tracker;
    }

    void record_alloc(void* ptr, size_t nbytes) {
        if (!ptr || nbytes == 0) return;
        if (!prof::g_mem_capture.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            size_table_[ptr] = nbytes;
            tracked_count_.fetch_add(1, std::memory_order_release);
        }
        prof::mem_record_alloc(ptr, static_cast<int64_t>(nbytes),
                               /*cuda=*/false, /*device=*/-1, /*stream=*/-1);
    }

    void record_free(void* ptr) {
        if (!ptr) return;
        if (tracked_count_.load(std::memory_order_acquire) == 0) return;
        size_t nbytes = 0;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = size_table_.find(ptr);
            if (it != size_table_.end()) {
                nbytes = it->second;
                size_table_.erase(it);
                tracked_count_.fetch_sub(1, std::memory_order_release);
                found = true;
            }
        }
        if (found && prof::g_mem_capture.load(std::memory_order_acquire)) {
            prof::mem_record_free(ptr, static_cast<int64_t>(nbytes),
                                  /*cuda=*/false, /*device=*/-1, /*stream=*/-1);
        }
    }
};

// Default CPU allocator delegating directly to the system aligned allocator.
// Freed blocks are returned immediately so dynamic shapes do not accumulate
// unbounded resident memory and multi-threaded workloads do not contend on a
// global free-list mutex.
class DefaultCPUAllocator final : public Allocator {
public:
    static DefaultCPUAllocator* instance() {
        static DefaultCPUAllocator* inst = new DefaultCPUAllocator();
        return inst;
    }

    static void report_and_delete(void* ptr) {
        if (!ptr) return;
        ProfiledCPUMemoryTracker::instance().record_free(ptr);
        free_cpu(ptr);
    }

    DataPtr allocate(size_t nbytes) const override {
        void* data = alloc_cpu(nbytes);
        ProfiledCPUMemoryTracker::instance().record_alloc(data, nbytes);
        return DataPtr(data, data, &report_and_delete, Device(DeviceType::CPU));
    }
};

} // namespace

// The meta device never owns memory. Allocation still records the requested
// byte count on the storage so size queries stay truthful, but the data
// pointer stays null and releasing it is a no-op.
class MetaAllocator final : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        return DataPtr(nullptr, deleteNothing, Device(DeviceType::Meta));
    }

    DataPtr allocate(size_t nbytes, const Device& device) const override {
        return DataPtr(nullptr, deleteNothing, Device(DeviceType::Meta));
    }
};

Allocator* getMetaAllocator() {
    static MetaAllocator inst;
    return &inst;
}

Allocator* getCPUAllocator() {
    return DefaultCPUAllocator::instance();
}

void copyAllocationBytes(void* destination, const Device& destination_device,
                         const void* source, const Device& source_device,
                         size_t nbytes) {
    if (!destination || !source || nbytes == 0) return;
    if (destination_device.is_cpu() && source_device.is_cpu()) {
        std::memcpy(destination, source, nbytes);
        return;
    }
    if (destination_device.is_privateuse1() || source_device.is_privateuse1()) {
        get_privateuse1_hooks().copy_bytes(destination, destination_device,
                                           source, source_device, nbytes);
        return;
    }
#ifdef USE_VULKAN
    if (destination_device.is_vulkan() || source_device.is_vulkan()) {
        vulkan::copyHostVisibleBytes(
            const_cast<void*>(destination), destination_device,
            const_cast<void*>(source), source_device, nbytes);
        return;
    }
#endif
#ifdef USE_MPS
    if (destination_device.is_mps() || source_device.is_mps()) {
        // MPS buffers use shared (unified) memory, so both sides of the
        // copy are host-visible.  Synchronize pending MPS work before the
        // host copy so a still-in-flight GPU write is observed.
        const Device mps_device = destination_device.is_mps()
            ? destination_device
            : source_device;
        mps::MPSGuard guard(mps_device);
        mps::getCurrentMPSStream()->synchronize(mps::SyncType::COMMIT_AND_WAIT);
        std::memcpy(destination, source, nbytes);
        return;
    }
#endif
#ifdef USE_CUDA
    const Device cuda_device = destination_device.is_cuda()
        ? destination_device
        : source_device;
    cuda::CUDAGuard guard(cuda_device);
    auto stream = cuda::getCurrentCUDAStream(static_cast<int>(cuda_device.index()));
    cudaMemcpyKind kind = cudaMemcpyDefault;
    if (destination_device.is_cuda() && source_device.is_cuda()) {
        kind = cudaMemcpyDeviceToDevice;
    } else if (destination_device.is_cuda()) {
        kind = cudaMemcpyHostToDevice;
    } else {
        kind = cudaMemcpyDeviceToHost;
    }
    cuda::checkCuda(cudaMemcpyAsync(destination, source, nbytes, kind, stream.stream()),
                    "cudaMemcpyAsync (storage resize)");
    if (destination_device.is_cuda()) cuda::recordStream(destination, stream);
    if (source_device.is_cuda()) cuda::recordStream(const_cast<void*>(source), stream);
    if (destination_device.is_cpu() || source_device.is_cpu()) stream.synchronize();
    return;
#else
    if (destination_device.is_cuda() || source_device.is_cuda()) {
        TP_THROW(RuntimeError, "cannot copy CUDA storage in a CPU-only TensorPlay build");
    }
#endif
    TP_THROW(RuntimeError, "cannot copy storage between these devices");
}

#ifdef USE_CUDA
Allocator* getCUDAAllocator();
#endif
#ifdef USE_VULKAN
Allocator* getVulkanAllocator();
#endif
#ifdef USE_MPS
Allocator* getMPSAllocator();
#endif

namespace {

struct RegisteredAllocator {
    std::atomic<Allocator*> allocator{nullptr};
    uint8_t priority = 0;
};

std::array<RegisteredAllocator, kDeviceTypeCount>& registered_allocators() {
    static std::array<RegisteredAllocator, kDeviceTypeCount> slots;
    return slots;
}

std::mutex& registered_allocators_lock() {
    static std::mutex lock;
    return lock;
}

// Device types this build serves with an allocator of its own.
bool has_builtin_allocator(DeviceType t) {
    switch (t) {
        case DeviceType::CPU:
        case DeviceType::Meta:
            return true;
#ifdef USE_CUDA
        case DeviceType::CUDA:
            return true;
#endif
#ifdef USE_VULKAN
        case DeviceType::Vulkan:
            return true;
#endif
#ifdef USE_MPS
        case DeviceType::MPS:
            return true;
#endif
        default:
            return false;
    }
}

} // namespace

void SetAllocator(DeviceType t, Allocator* allocator, uint8_t priority) {
    TP_CHECK(allocator != nullptr, "SetAllocator: allocator must not be null");
    TP_CHECK(!has_builtin_allocator(t),
             "SetAllocator: device type '", device_type_name(t),
             "' is served by this build's own allocator and cannot be replaced");
    auto& slot = registered_allocators()[static_cast<size_t>(t)];
    std::lock_guard<std::mutex> guard(registered_allocators_lock());
    if (slot.allocator.load(std::memory_order_acquire) != nullptr &&
        priority < slot.priority) {
        return;
    }
    slot.priority = priority;
    slot.allocator.store(allocator, std::memory_order_release);
}

Allocator* getAllocator(DeviceType t) {
    if (t == DeviceType::CPU) {
        return getCPUAllocator();
    }
    if (Allocator* registered =
            registered_allocators()[static_cast<size_t>(t)].allocator.load(
                std::memory_order_acquire)) {
        return registered;
    }
    if (t == DeviceType::Meta) {
        return getMetaAllocator();
    }
#ifdef USE_CUDA
    if (t == DeviceType::CUDA) {
        return getCUDAAllocator();
    }
#endif
#ifdef USE_VULKAN
    if (t == DeviceType::Vulkan) {
        return getVulkanAllocator();
    }
#endif
#ifdef USE_MPS
    if (t == DeviceType::MPS) {
        return getMPSAllocator();
    }
#endif

    if (t == DeviceType::PrivateUse1) {
        TP_THROW(NotImplementedError,
                 "no allocator is registered for the out-of-tree backend '" +
                     get_privateuse1_backend() +
                     "'; its extension registers one with "
                     "REGISTER_ALLOCATOR(DeviceType::PrivateUse1, ...)");
    }
    TP_THROW(NotImplementedError,
             "Allocator not implemented for device type '" +
                 device_type_name(t) + "' in this build");
}

} // namespace tensorplay
