#include "Allocator.h"
#include "CUDAGraph.h"
#include "CUDAMemPool.h"
#include "CUDARuntime.h"
#include "Device.h"
#include "Exception.h"
#include "MemoryHistory.h"
#include "MemorySnapshot.h"
#include "Profiler.h"
#include "backend/cuda/DriverApi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tensorplay {
namespace cuda {
namespace {

constexpr size_t kSmallAllocation = 1024 * 1024;
constexpr size_t kSmallRound = 512;
// Keep large requests reasonably granular as well.  Without segment
// splitting, a coarse 2 MiB quantum leaves avoidable internal slack for the
// many differently-sized temporary tensors in decoder layers.
constexpr size_t kLargeRound = 512 * 1024;
constexpr size_t kMinMaxSplitSize = 20 * 1024 * 1024;
constexpr size_t kEventPoolMaxPerDevice = 512;
constexpr size_t kSmallExpandableChunk = 2 * 1024 * 1024;
constexpr size_t kLargeExpandableChunk = 20 * 1024 * 1024;

size_t roundAllocation(size_t nbytes) {
    if (nbytes == 0) return 0;
    const size_t quantum = nbytes <= kSmallAllocation ? kSmallRound : kLargeRound;
    return ((nbytes + quantum - 1) / quantum) * quantum;
}

// Runtime allocator configuration parsed from TP_CUDA_ALLOC_CONF or updated
// via set_allocator_settings().
class AllocatorConfig {
public:
    static AllocatorConfig& instance() {
        static auto* cfg = new AllocatorConfig();
        return *cfg;
    }

    size_t max_split_size() const noexcept {
        return max_split_size_.load(std::memory_order_relaxed);
    }

    double garbage_collection_threshold() const noexcept {
        return gc_threshold_.load(std::memory_order_relaxed);
    }

    bool expandable_segments() const noexcept {
        return expandable_segments_.load(std::memory_order_relaxed);
    }

    void parseArgs(const std::string& spec) {
        size_t new_max_split = max_split_size_.load(std::memory_order_relaxed);
        double new_gc = gc_threshold_.load(std::memory_order_relaxed);
        bool new_expandable = expandable_segments_.load(std::memory_order_relaxed);

        size_t start = 0;
        while (start < spec.size()) {
            size_t end = spec.find(',', start);
            if (end == std::string::npos) end = spec.size();
            std::string token = trim(spec.substr(start, end - start));
            start = end + 1;
            if (token.empty()) continue;

            size_t colon = token.find(':');
            if (colon == std::string::npos) {
                TP_THROW(ValueError,
                         "Invalid allocator config entry (expected key:value): '" +
                             token + "'");
            }
            std::string key = trim(token.substr(0, colon));
            std::string val = trim(token.substr(colon + 1));

            if (key == "max_split_size_mb") {
                long long mb = 0;
                try {
                    mb = std::stoll(val);
                } catch (...) {
                    TP_THROW(ValueError,
                             "Invalid max_split_size_mb value: '" + val + "'");
                }
                if (mb < 0) {
                    TP_THROW(ValueError,
                             "max_split_size_mb must be non-negative");
                }
                if (mb == 0) {
                    new_max_split = std::numeric_limits<size_t>::max();
                } else {
                    size_t bytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
                    new_max_split = std::max(bytes, kMinMaxSplitSize);
                }
            } else if (key == "garbage_collection_threshold") {
                double thresh = 0.0;
                try {
                    thresh = std::stod(val);
                } catch (...) {
                    TP_THROW(ValueError,
                             "Invalid garbage_collection_threshold value: '" +
                                 val + "'");
                }
                if (thresh < 0.0 || thresh > 1.0) {
                    TP_THROW(ValueError,
                             "garbage_collection_threshold must be in [0.0, 1.0]");
                }
                new_gc = thresh;
            } else if (key == "expandable_segments") {
                std::string lower = val;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lower == "true" || lower == "1") {
                    new_expandable = true;
                } else if (lower == "false" || lower == "0") {
                    new_expandable = false;
                } else {
                    TP_THROW(ValueError,
                             "Invalid expandable_segments value (expected True/False): '" +
                                 val + "'");
                }
            } else {
                TP_THROW(ValueError,
                         "Unrecognized allocator config option: '" + key + "'");
            }
        }

        max_split_size_.store(new_max_split, std::memory_order_relaxed);
        gc_threshold_.store(new_gc, std::memory_order_relaxed);
        expandable_segments_.store(new_expandable, std::memory_order_relaxed);
    }

private:
    AllocatorConfig() {
        const char* env = std::getenv("TP_CUDA_ALLOC_CONF");
        if (env != nullptr && *env != '\0') {
            parseArgs(env);
        }
    }

    static std::string trim(std::string s) {
        auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
        s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
        return s;
    }

    std::atomic<size_t> max_split_size_{std::numeric_limits<size_t>::max()};
    std::atomic<double> gc_threshold_{0.0};
    std::atomic<bool> expandable_segments_{false};
};

// Lazy CUDA Driver VMM entry-point table for expandable segments.
struct VmmDriverApi {
#if !defined(USE_ROCM) && !defined(USE_METAX) && !defined(USE_COREX)
    using MemAddressReserveFn = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using MemAddressFreeFn = CUresult (*)(CUdeviceptr, size_t);
    using MemCreateFn = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using MemReleaseFn = CUresult (*)(CUmemGenericAllocationHandle);
    using MemMapFn = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using MemUnmapFn = CUresult (*)(CUdeviceptr, size_t);
    using MemSetAccessFn = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using MemGetGranularityFn = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using DeviceGetAttributeFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);
    using GetErrorStringFn = CUresult (*)(CUresult, const char**);

    MemAddressReserveFn cuMemAddressReserve_ = nullptr;
    MemAddressFreeFn cuMemAddressFree_ = nullptr;
    MemCreateFn cuMemCreate_ = nullptr;
    MemReleaseFn cuMemRelease_ = nullptr;
    MemMapFn cuMemMap_ = nullptr;
    MemUnmapFn cuMemUnmap_ = nullptr;
    MemSetAccessFn cuMemSetAccess_ = nullptr;
    MemGetGranularityFn cuMemGetAllocationGranularity_ = nullptr;
    DeviceGetAttributeFn cuDeviceGetAttribute_ = nullptr;
    GetErrorStringFn cuGetErrorString_ = nullptr;
    bool loaded_ = false;

    static const VmmDriverApi& get() {
        static VmmDriverApi api;
        return api;
    }

    bool supportedOnDevice(int device) const {
        if (!loaded_) return false;
        int supported = 0;
        if (cuDeviceGetAttribute_(&supported,
                                  CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                  device) != CUDA_SUCCESS) {
            return false;
        }
        return supported != 0;
    }

    void checkDriver(CUresult res, const char* op) const {
        if (res == CUDA_SUCCESS) return;
        const char* msg = nullptr;
        if (cuGetErrorString_) (void)cuGetErrorString_(res, &msg);
        TP_THROW(RuntimeError,
                 std::string("CUDA Driver VMM error in ") + op + ": " +
                     (msg ? msg : std::to_string(static_cast<int>(res))));
    }

private:
    VmmDriverApi() {
        cuMemAddressReserve_ = driver::resolve_symbol<MemAddressReserveFn>("cuMemAddressReserve");
        cuMemAddressFree_ = driver::resolve_symbol<MemAddressFreeFn>("cuMemAddressFree");
        cuMemCreate_ = driver::resolve_symbol<MemCreateFn>("cuMemCreate");
        cuMemRelease_ = driver::resolve_symbol<MemReleaseFn>("cuMemRelease");
        cuMemMap_ = driver::resolve_symbol<MemMapFn>("cuMemMap");
        cuMemUnmap_ = driver::resolve_symbol<MemUnmapFn>("cuMemUnmap");
        cuMemSetAccess_ = driver::resolve_symbol<MemSetAccessFn>("cuMemSetAccess");
        cuMemGetAllocationGranularity_ =
            driver::resolve_symbol<MemGetGranularityFn>("cuMemGetAllocationGranularity");
        cuDeviceGetAttribute_ = driver::resolve_symbol<DeviceGetAttributeFn>("cuDeviceGetAttribute");
        cuGetErrorString_ = driver::resolve_symbol<GetErrorStringFn>("cuGetErrorString");
        loaded_ = cuMemAddressReserve_ && cuMemAddressFree_ && cuMemCreate_ &&
                  cuMemRelease_ && cuMemMap_ && cuMemUnmap_ && cuMemSetAccess_ &&
                  cuMemGetAllocationGranularity_ && cuDeviceGetAttribute_;
    }
#else
    static const VmmDriverApi& get() {
        static VmmDriverApi api;
        return api;
    }
    bool supportedOnDevice(int /*device*/) const { return false; }
#endif
};

// Virtual-memory-backed segment that reserves a contiguous VA range up front
// and maps/unmaps physical GPU pages on demand to eliminate fragmentation.
class ExpandableSegment {
public:
    struct MappedRange {
        uintptr_t ptr = 0;
        size_t size = 0;
    };

#if !defined(USE_ROCM) && !defined(USE_METAX) && !defined(USE_COREX)
    ExpandableSegment(int device, cudaStream_t stream, size_t target_chunk_size)
        : device_(device), stream_(stream) {
        const auto& api = VmmDriverApi::get();
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, device_), "cudaGetDeviceProperties");

        CUmemAllocationProp alloc_prop{};
        alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        alloc_prop.location.id = device_;

        size_t granularity = kSmallExpandableChunk;
        api.checkDriver(
            api.cuMemGetAllocationGranularity_(
                &granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
            "cuMemGetAllocationGranularity");
        granularity = std::max<size_t>(granularity, 1);
        chunk_size_ = ((target_chunk_size + granularity - 1) / granularity) * granularity;

        const size_t full_reserve = prop.totalGlobalMem + prop.totalGlobalMem / 8;
        max_chunks_ = std::max<size_t>(1, (full_reserve + chunk_size_ - 1) / chunk_size_);
        va_size_ = max_chunks_ * chunk_size_;

        api.checkDriver(
            api.cuMemAddressReserve_(&base_ptr_, va_size_, 0ULL, 0, 0ULL),
            "cuMemAddressReserve");
        handles_.resize(max_chunks_);
    }

    ~ExpandableSegment() {
        const auto& api = VmmDriverApi::get();
        if (!base_ptr_) return;
        for (size_t i = 0; i < handles_.size(); ++i) {
            if (handles_[i].has_value()) {
                (void)api.cuMemUnmap_(base_ptr_ + i * chunk_size_, chunk_size_);
                (void)api.cuMemRelease_(*handles_[i]);
                handles_[i] = std::nullopt;
            }
        }
        (void)api.cuMemAddressFree_(base_ptr_, va_size_);
        base_ptr_ = 0;
    }

    ExpandableSegment(const ExpandableSegment&) = delete;
    ExpandableSegment& operator=(const ExpandableSegment&) = delete;

    void* base_ptr() const noexcept { return reinterpret_cast<void*>(base_ptr_); }
    uintptr_t base_addr() const noexcept { return static_cast<uintptr_t>(base_ptr_); }
    size_t va_size() const noexcept { return va_size_; }
    size_t chunk_size() const noexcept { return chunk_size_; }
    size_t mapped_size() const noexcept { return mapped_size_; }
    cudaStream_t stream() const noexcept { return stream_; }

    size_t alignedMapSize(uintptr_t addr, size_t size) const noexcept {
        if (size == 0 || addr < base_addr()) return 0;
        const size_t begin = (addr - base_addr()) / chunk_size_;
        const size_t end =
            std::min(max_chunks_, ((addr + size - base_addr()) + chunk_size_ - 1) / chunk_size_);
        return end > begin ? (end - begin) * chunk_size_ : 0;
    }

    MappedRange map(uintptr_t addr, size_t size) {
        const auto& api = VmmDriverApi::get();
        const size_t begin = (addr - base_addr()) / chunk_size_;
        const size_t end =
            std::min(max_chunks_, ((addr + size - base_addr()) + chunk_size_ - 1) / chunk_size_);
        if (begin >= end) return MappedRange{addr, 0};

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        for (size_t i = begin; i < end; ++i) {
            if (handles_[i].has_value()) continue;
            CUmemGenericAllocationHandle handle = 0;
            CUresult status = api.cuMemCreate_(&handle, chunk_size_, &prop, 0ULL);
            if (status != CUDA_SUCCESS) {
                for (size_t j = begin; j < i; ++j) {
                    if (handles_[j].has_value()) {
                        (void)api.cuMemRelease_(*handles_[j]);
                        handles_[j] = std::nullopt;
                    }
                }
                if (status == CUDA_ERROR_OUT_OF_MEMORY) {
                    return MappedRange{addr, 0};
                }
                api.checkDriver(status, "cuMemCreate");
            }
            handles_[i] = handle;
        }

        for (size_t i = begin; i < end; ++i) {
            api.checkDriver(
                api.cuMemMap_(base_ptr_ + i * chunk_size_, chunk_size_, 0, *handles_[i], 0ULL),
                "cuMemMap");
        }
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        api.checkDriver(
            api.cuMemSetAccess_(
                base_ptr_ + begin * chunk_size_, (end - begin) * chunk_size_, &access, 1),
            "cuMemSetAccess");

        const size_t mapped = (end - begin) * chunk_size_;
        mapped_size_ += mapped;
        return MappedRange{base_addr() + begin * chunk_size_, mapped};
    }

    MappedRange unmapInterior(uintptr_t addr, size_t size) {
        const auto& api = VmmDriverApi::get();
        if (size < chunk_size_ || addr < base_addr()) return MappedRange{addr, 0};
        const size_t begin =
            ((addr - base_addr()) + chunk_size_ - 1) / chunk_size_;
        const size_t end = (addr + size - base_addr()) / chunk_size_;
        if (begin >= end || end > max_chunks_) return MappedRange{addr, 0};

        // Synchronize the owning stream before unmapping physical pages so
        // in-flight kernels on this stream cannot fault.
        CUDAGuard guard(device_);
        checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize (unmap)");

        size_t unmapped_chunks = 0;
        for (size_t i = begin; i < end; ++i) {
            if (!handles_[i].has_value()) continue;
            api.checkDriver(
                api.cuMemUnmap_(base_ptr_ + i * chunk_size_, chunk_size_),
                "cuMemUnmap");
            api.checkDriver(api.cuMemRelease_(*handles_[i]), "cuMemRelease");
            handles_[i] = std::nullopt;
            ++unmapped_chunks;
        }
        const size_t unmapped_bytes = unmapped_chunks * chunk_size_;
        mapped_size_ -= std::min(mapped_size_, unmapped_bytes);
        return MappedRange{base_addr() + begin * chunk_size_, unmapped_bytes};
    }

private:
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    size_t chunk_size_ = 0;
    size_t max_chunks_ = 0;
    size_t va_size_ = 0;
    size_t mapped_size_ = 0;
    CUdeviceptr base_ptr_ = 0;
    std::vector<std::optional<CUmemGenericAllocationHandle>> handles_;
#else
    ExpandableSegment(int /*device*/, cudaStream_t /*stream*/, size_t /*target_chunk_size*/) {}
    void* base_ptr() const noexcept { return nullptr; }
    uintptr_t base_addr() const noexcept { return 0; }
    size_t va_size() const noexcept { return 0; }
    size_t chunk_size() const noexcept { return 0; }
    size_t mapped_size() const noexcept { return 0; }
    cudaStream_t stream() const noexcept { return nullptr; }
    size_t alignedMapSize(uintptr_t, size_t) const noexcept { return 0; }
    MappedRange map(uintptr_t addr, size_t) { return MappedRange{addr, 0}; }
    MappedRange unmapInterior(uintptr_t addr, size_t) { return MappedRange{addr, 0}; }
#endif
};

struct Segment {
    void* ptr = nullptr;
    size_t size = 0;
    int device = -1;
    bool is_small = false;
    // Stream whose cache first carved this segment.  Reported by the memory
    // snapshot so a segment can be traced back to the reuse lane it serves.
    int64_t stream = 0;
    // Number of live, cached, or event-pending block metadata objects that
    // still refer to this backing allocation.
    size_t block_count = 0;
    // Non-null when this segment uses CUDA VMM expandable virtual memory.
    std::unique_ptr<ExpandableSegment> expandable;
    // Address-ordered unmapped VA holes within an expandable segment.
    std::map<uintptr_t, size_t> unmapped_ranges;
};

struct Block {
    void* ptr = nullptr;
    size_t size = 0;
    // ``size`` is the rounded backing allocation used by the pool.  Keep the
    // original request separately because memory_allocated() reports live
    // tensor bytes, whereas memory_reserved() reports backing bytes.
    size_t requested_size = 0;
    int device = -1;
    Segment* segment = nullptr;
    size_t offset = 0;
    // CUDA stream on which this block was allocated/last activated.  Work
    // submitted to one stream is totally ordered, so a block can be returned
    // to that stream's cache immediately after release.  Other streams are
    // protected by recorded events, matching the stream-ordered reuse rule of
    // the caching allocator.
    cudaStream_t allocation_stream = nullptr;
    std::unordered_set<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;
    // Non-zero while the block belongs to a graph-private memory pool: its
    // address may be baked into a captured graph, so it is never recycled
    // outside that pool (see CUDAGraph.h).
    uint64_t pool_id = 0;
    // Interned call-site chain for the most recent activation of this block.
    // Zero when history context capture was off at activation time.
    uint32_t context_stack = 0;
};

// Appends the completion half of an alloc/free pair.  The request half is
// recorded by release() when the owning tensor dies; completion is recorded
// only once the bytes are actually reusable (immediately, or after every
// cross-stream fence drains).
void recordFreeCompleted(const std::shared_ptr<Block>& block) {
    if (!block) return;
    memhist::record_free_completed(
        block->ptr, block->requested_size, block->device,
        reinterpret_cast<int64_t>(block->allocation_stream), block->pool_id, 0);
}

// Resolves an interned call-site chain into plain frames.  Called with the
// allocator lock held; the history table has no path back into the allocator,
// so the lock order is safe.
std::vector<MemoryFrame> resolveFrames(uint32_t stack) {
    std::vector<MemoryFrame> out;
    if (stack == 0) return out;
    for (const auto& frame : memhist::frames(stack)) {
        out.push_back(MemoryFrame{frame.file, frame.func, frame.line});
    }
    return out;
}

enum StatPool : size_t {
    kStatAll = 0,
    kStatSmall = 1,
    kStatLarge = 2,
    kStatCount = 3,
};

struct Stat {
    uint64_t current = 0;
    uint64_t peak = 0;
    uint64_t allocated = 0;
    uint64_t freed = 0;

    void increase(uint64_t amount) {
        current += amount;
        if (current > peak) peak = current;
        allocated += amount;
    }

    void decrease(uint64_t amount) {
        current -= std::min(current, amount);
        freed += amount;
    }

    void reset_peak() { peak = current; }

    void reset_accumulated() {
        allocated = 0;
        freed = 0;
    }
};

struct DeviceStats {
    std::array<Stat, kStatCount> allocated_bytes{};
    std::array<Stat, kStatCount> reserved_bytes{};
    std::array<Stat, kStatCount> active_bytes{};
    std::array<Stat, kStatCount> allocation{};
    std::array<Stat, kStatCount> segment{};
    std::array<Stat, kStatCount> active{};
    uint64_t num_alloc_retries = 0;
    uint64_t num_ooms = 0;
    uint64_t num_device_alloc = 0;
    uint64_t num_device_free = 0;

    void reset_peaks() {
        for (size_t i = 0; i < kStatCount; ++i) {
            allocated_bytes[i].reset_peak();
            reserved_bytes[i].reset_peak();
            active_bytes[i].reset_peak();
            allocation[i].reset_peak();
            segment[i].reset_peak();
            active[i].reset_peak();
        }
    }

    void reset_accumulated() {
        for (size_t i = 0; i < kStatCount; ++i) {
            allocated_bytes[i].reset_accumulated();
            reserved_bytes[i].reset_accumulated();
            active_bytes[i].reset_accumulated();
            allocation[i].reset_accumulated();
            segment[i].reset_accumulated();
            active[i].reset_accumulated();
        }
        num_alloc_retries = 0;
        num_ooms = 0;
        num_device_alloc = 0;
        num_device_free = 0;
    }
};

struct PinnedEvent {
    cudaEvent_t event = nullptr;
    int device = -1;
};

struct PinnedStream {
    cudaStream_t stream = nullptr;
    int device = -1;
};

struct PinnedBlock {
    void* ptr = nullptr;
    size_t size = 0;
    std::vector<PinnedStream> streams;
    std::vector<PinnedEvent> events;
};

// Open capture scope: while set, allocations on {device, stream} are routed
// into the graph-private pool (CUDAGraph.h note).
struct ActiveCapture {
    uint64_t pool_id = 0;
    int device = -1;
    cudaStream_t stream = nullptr;
};

struct GraphPool {
    // Free blocks parked after release.  They stay exclusive to this pool so
    // a later allocation routed to this pool can reuse them, while unrelated
    // eager paths do not.
    std::map<size_t, std::vector<std::shared_ptr<Block>>> small;
    std::map<size_t, std::vector<std::shared_ptr<Block>>> large;
    // Address-ordered index of every parked block, enabling split-remainder
    // coalescing so mixed-size allocations sharing one pool cannot shred it
    // into unusable slivers over time.
    std::map<uintptr_t, std::shared_ptr<Block>> free_by_addr;
    // Segments cudaMalloc'd while this pool was the routing target.  Their
    // backing memory is returned to CUDA when the pool is released or emptied.
    std::vector<Segment*> segments;
    // Reference count covering MemPool handles, active use_mem_pool scopes,
    // and CUDAGraph ownership.
    int use_count = 0;
    bool graph_owned = false;
    bool use_on_oom = false;
    bool no_split = false;
    // Optional per-pool custom allocator (e.g. CUDAPluggableAllocator).
    std::shared_ptr<CUDAPluggableAllocator> custom_allocator;
    // Set when use_count reaches 0 while tensors from this pool are still
    // alive. Segments are reclaimed lazily by the free path.
    bool pending_release = false;
};

struct ThreadMemPoolEntry {
    int device = -1;
    uint64_t pool_id = 0;
};

thread_local std::vector<ThreadMemPoolEntry> tls_mem_pool_stack;

uint64_t currentThreadMemPool(int device) {
    for (auto it = tls_mem_pool_stack.rbegin(); it != tls_mem_pool_stack.rend();
         ++it) {
        if (it->device == device) return it->pool_id;
    }
    return 0;
}

struct GlobalCustomAllocatorState {
    std::mutex mutex;
    std::shared_ptr<CUDAPluggableAllocator> allocator;
    std::atomic<bool> initialized{false};

    static GlobalCustomAllocatorState& instance() {
        static auto* state = new GlobalCustomAllocatorState();
        return *state;
    }
};

struct alignas(64) DeviceAllocator {
    int device = -1;
    mutable std::mutex mutex;
    // Small and large allocations are kept in separate best-fit pools so a
    // tiny request cannot consume a very large cached block.
    std::map<size_t, std::vector<std::shared_ptr<Block>>> small;
    std::map<size_t, std::vector<std::shared_ptr<Block>>> large;
    // Address ordering is used for adjacent split-block coalescing.
    std::map<uintptr_t, std::shared_ptr<Block>> free_by_addr;
    std::vector<std::shared_ptr<Block>> pending;
    std::unordered_map<void*, std::unique_ptr<Segment>> segments;
    std::vector<Segment*> expandable_segments;
    std::unordered_map<void*, std::shared_ptr<Block>> live_blocks;
    std::vector<ActiveCapture> active_captures;
    std::unordered_map<uint64_t, GraphPool> pools;
    // Per-device pool of recycled cudaEventDisableTiming handles to avoid
    // event creation/destruction overhead on cross-stream frees.
    std::vector<cudaEvent_t> event_pool;
    DeviceStats stats;
    // Optional cap set by set_per_process_memory_fraction().
    std::optional<size_t> allowed_memory_maximum;
    size_t total_global_mem = 0;

    explicit DeviceAllocator(int dev) : device(dev) {}

    cudaEvent_t acquireEventLocked() {
        if (!event_pool.empty()) {
            cudaEvent_t ev = event_pool.back();
            event_pool.pop_back();
            return ev;
        }
        return nullptr;
    }

    void recycleEventLocked(cudaEvent_t ev, std::vector<cudaEvent_t>& to_destroy) {
        if (!ev) return;
        if (event_pool.size() < kEventPoolMaxPerDevice) {
            event_pool.push_back(ev);
        } else {
            to_destroy.push_back(ev);
        }
    }
};

class AllocatorState {
public:
    static AllocatorState& instance() {
        // Deliberately leaked: DataPtr destructors can run during interpreter
        // teardown after normal static destruction has started.
        static auto* state = new AllocatorState();
        return *state;
    }

    std::shared_ptr<Block> allocate(size_t nbytes, int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        const size_t rounded = roundAllocation(nbytes);
        const bool small_req = isSmall(rounded);
        CUDAGuard guard(device);
        const cudaStream_t allocation_stream =
            getCurrentCUDAStream(device).stream();

        uint64_t pool_target = 0;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            for (const auto& capture : dev.active_captures) {
                if (capture.stream == allocation_stream) {
                    pool_target = capture.pool_id;
                    break;
                }
            }
            if (pool_target == 0) {
                pool_target = currentThreadMemPool(device);
            }
            if (pool_target == 0) {
                if (global_active_captures_.load(std::memory_order_acquire) == 0) {
                    reclaimCompletedLocked(dev);
                }
                if (auto block = takeCachedLocked(dev, rounded, allocation_stream)) {
                    activateLocked(dev, block, allocation_stream, nbytes);
                    return block;
                }
            } else {
                if (auto block = takeGraphPoolLocked(dev, pool_target, rounded,
                                                     allocation_stream)) {
                    activateLocked(dev, block, allocation_stream, nbytes);
                    return block;
                }
            }
        }

        const bool use_expandable =
            pool_target == 0 &&
            AllocatorConfig::instance().expandable_segments() &&
            VmmDriverApi::get().supportedOnDevice(device);

        if (use_expandable) {
            bool exp_capped = false;
            size_t exp_cap_bytes = 0;
            if (auto block = tryAllocateExpandable(
                    dev, device, allocation_stream, small_req, rounded, nbytes,
                    exp_capped, exp_cap_bytes)) {
                return block;
            }
            // Retry once after draining pending events and unmapping/flushing
            // unused cached pages.
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                dev.stats.num_alloc_retries++;
            }
            drainAndFlushForOOM(dev, device);
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                if (auto block = takeCachedLocked(dev, rounded, allocation_stream)) {
                    activateLocked(dev, block, allocation_stream, nbytes);
                    return block;
                }
            }
            exp_capped = false;
            if (auto block = tryAllocateExpandable(
                    dev, device, allocation_stream, small_req, rounded, nbytes,
                    exp_capped, exp_cap_bytes)) {
                return block;
            }
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            (void)cudaMemGetInfo(&free_bytes, &total_bytes);
            memhist::record_oom(rounded, free_bytes, device);
            size_t live_bytes = 0;
            size_t reserved_bytes = 0;
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                dev.stats.num_ooms++;
                live_bytes = static_cast<size_t>(dev.stats.allocated_bytes[kStatAll].current);
                reserved_bytes = static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].current);
            }
            std::ostringstream message;
            message << "CUDA out of memory on cuda:" << device
                    << " (expandable_segments). Tried to allocate " << rounded
                    << " bytes; " << free_bytes << " bytes free of " << total_bytes
                    << " total (after fence-drain + cache flush); allocator reserved="
                    << reserved_bytes << ", allocated=" << live_bytes;
            if (exp_capped) {
                message << "; per-process memory fraction cap=" << exp_cap_bytes << " bytes";
            }
            checkCuda(cudaErrorMemoryAllocation, message.str().c_str());
        }

        // Check per-process memory fraction cap before calling cudaMalloc.
        auto exceedsFractionCap = [&](size_t& cap_out, size_t& reserved_out) -> bool {
            std::lock_guard<std::mutex> lock(dev.mutex);
            if (!dev.allowed_memory_maximum.has_value()) return false;
            cap_out = *dev.allowed_memory_maximum;
            reserved_out = static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].current);
            return reserved_out + rounded > cap_out;
        };

        // Raw cudaMalloc is a "potentially unsafe" API: while a Global-mode
        // capture is open anywhere in the process it would abort the capture
        // with cudaErrorStreamCaptureUnsupported (error 900), yet segments
        // must grow mid-capture to serve graph-pool allocations.  Temporarily
        // relax capture mode around the driver call only.
        cudaStreamCaptureMode previous_mode = cudaStreamCaptureModeGlobal;
        const bool relax = global_active_captures_.load(std::memory_order_acquire) > 0;
        if (relax) {
            cudaStreamCaptureMode relaxed = cudaStreamCaptureModeRelaxed;
            (void)cudaThreadExchangeStreamCaptureMode(&relaxed);
            previous_mode = relaxed;
        }

        void* ptr = nullptr;
        cudaError_t error = cudaSuccess;
        bool flushed = false;
        bool capped = false;
        size_t cap_bytes = 0;
        size_t reserved_before_cap = 0;

        if (exceedsFractionCap(cap_bytes, reserved_before_cap)) {
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                dev.stats.num_alloc_retries++;
            }
            // Retry after draining pending events and flushing unused cached segments.
            drainAndFlushForOOM(dev, device);
            flushed = true;
            // Re-check cache in case drained pending blocks now satisfy the request.
            if (pool_target == 0) {
                std::lock_guard<std::mutex> lock(dev.mutex);
                if (auto block = takeCachedLocked(dev, rounded, allocation_stream)) {
                    if (relax) cudaThreadExchangeStreamCaptureMode(&previous_mode);
                    activateLocked(dev, block, allocation_stream, nbytes);
                    return block;
                }
            }
            if (exceedsFractionCap(cap_bytes, reserved_before_cap)) {
                capped = true;
                error = cudaErrorMemoryAllocation;
            }
        }

        if (!capped) {
            error = cudaMalloc(&ptr, rounded);
            if (error == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                {
                    std::lock_guard<std::mutex> lock(dev.mutex);
                    dev.stats.num_alloc_retries++;
                }
                drainAndFlushForOOM(dev, device);
                flushed = true;
                if (pool_target == 0) {
                    std::lock_guard<std::mutex> lock(dev.mutex);
                    if (auto block = takeCachedLocked(dev, rounded, allocation_stream)) {
                        if (relax) cudaThreadExchangeStreamCaptureMode(&previous_mode);
                        activateLocked(dev, block, allocation_stream, nbytes);
                        return block;
                    }
                }
                error = cudaMalloc(&ptr, rounded);
                if (error == cudaErrorMemoryAllocation && pool_target == 0) {
                    (void)cudaGetLastError();
                    if (reclaimUseOnOomPools(dev, device)) {
                        error = cudaMalloc(&ptr, rounded);
                    }
                }
            }
        }

        if (relax) {
            cudaThreadExchangeStreamCaptureMode(&previous_mode);
        }

        if (error != cudaSuccess) {
            if (error != cudaErrorMemoryAllocation) {
                checkCuda(error, "cudaMalloc");
            }
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            (void)cudaMemGetInfo(&free_bytes, &total_bytes);
            memhist::record_oom(rounded, free_bytes, device);
            size_t live_bytes = 0;
            size_t reserved_bytes = 0;
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                dev.stats.num_ooms++;
                live_bytes = static_cast<size_t>(dev.stats.allocated_bytes[kStatAll].current);
                reserved_bytes = static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].current);
            }
            std::ostringstream message;
            message << "CUDA out of memory on cuda:" << device
                    << ". Tried to allocate " << rounded << " bytes; "
                    << free_bytes << " bytes free of " << total_bytes << " total"
                    << (flushed ? " (after fence-drain + cache flush)" : "")
                    << "; allocator reserved=" << reserved_bytes
                    << ", allocated=" << live_bytes;
            if (capped) {
                message << "; per-process memory fraction cap=" << cap_bytes << " bytes";
            }
            checkCuda(error, message.str().c_str());
        }

        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto segment = std::make_unique<Segment>();
            segment->ptr = ptr;
            segment->size = rounded;
            segment->device = device;
            segment->is_small = small_req;
            segment->stream = reinterpret_cast<int64_t>(allocation_stream);
            segment->block_count = 1;
            Segment* segment_ptr = segment.get();
            dev.segments[ptr] = std::move(segment);

            memhist::record_segment_alloc(
                ptr, rounded, device,
                reinterpret_cast<int64_t>(allocation_stream), pool_target, 0);

            auto block = std::make_shared<Block>();
            block->ptr = ptr;
            block->size = rounded;
            block->requested_size = nbytes;
            block->device = device;
            block->segment = segment_ptr;
            block->offset = 0;
            if (pool_target != 0) {
                block->pool_id = pool_target;
                dev.pools[pool_target].segments.push_back(segment_ptr);
            }
            const StatPool pool_idx = small_req ? kStatSmall : kStatLarge;
            dev.stats.segment[kStatAll].increase(1);
            dev.stats.segment[pool_idx].increase(1);
            dev.stats.reserved_bytes[kStatAll].increase(rounded);
            dev.stats.reserved_bytes[pool_idx].increase(rounded);
            dev.stats.num_device_alloc++;
            activateLocked(dev, block, allocation_stream, nbytes);
            return block;
        }
    }

    // Raw-pointer entry point for DataPtr's function-pointer deleter: the
    // owning shared_ptr is recovered from the device's live-block map.
    void releaseRaw(Block* raw) noexcept {
        if (!raw) return;
        const int device = raw->device;
        if (device < 0) return;
        std::shared_ptr<Block> block;
        try {
            DeviceAllocator& dev = deviceAllocator(device);
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.live_blocks.find(raw->ptr);
            if (it == dev.live_blocks.end()) return;
            block = it->second;
        } catch (...) {
            return;
        }
        release(block);
    }

    void release(const std::shared_ptr<Block>& block) noexcept {
        if (!block || !block->ptr) return;
        try {
            DeviceAllocator& dev = deviceAllocator(block->device);
            std::vector<cudaStream_t> streams;
            cudaStream_t allocation_stream = nullptr;
            {
                std::lock_guard<std::mutex> lock(dev.mutex);
                auto live = dev.live_blocks.find(block->ptr);
                if (live == dev.live_blocks.end()) return;
                dev.live_blocks.erase(live);
                const StatPool pool_idx = blockStatPool(block.get());
                dev.stats.allocation[kStatAll].decrease(1);
                dev.stats.allocation[pool_idx].decrease(1);
                dev.stats.allocated_bytes[kStatAll].decrease(block->requested_size);
                dev.stats.allocated_bytes[pool_idx].decrease(block->requested_size);
                streams.assign(block->streams.begin(), block->streams.end());
                allocation_stream = block->allocation_stream;
                block->streams.clear();
                prof::mem_record_free(block->ptr,
                                      static_cast<int64_t>(block->requested_size),
                                      /*cuda=*/true,
                                      static_cast<int32_t>(block->device),
                                      reinterpret_cast<int64_t>(allocation_stream));
                const uint32_t free_stack = memhist::capture_stack();
                memhist::record_free_requested(
                    block->ptr, block->requested_size, block->device,
                    reinterpret_cast<int64_t>(allocation_stream), block->pool_id,
                    free_stack);
            }

            // The allocation stream is ordered with all work that used the
            // block on that stream.  Do not create an event for it; only
            // streams which are not ordered with the owner need fencing.
            streams.erase(std::remove(streams.begin(), streams.end(), allocation_stream),
                          streams.end());

            if (block->pool_id != 0) {
                std::vector<std::tuple<void*, size_t, int>> segments_to_free;
                {
                    std::lock_guard<std::mutex> lock(dev.mutex);
                    auto pit = dev.pools.find(block->pool_id);
                    if (pit == dev.pools.end()) return;
                    const StatPool pool_idx = blockStatPool(block.get());
                    dev.stats.active[kStatAll].decrease(1);
                    dev.stats.active[pool_idx].decrease(1);
                    dev.stats.active_bytes[kStatAll].decrease(block->size);
                    dev.stats.active_bytes[pool_idx].decrease(block->size);
                    insertGraphCachedLocked(pit->second, block);
                    recordFreeCompleted(block);
                    if (pit->second.pending_release) {
                        tryReleasePendingPoolLocked(dev, block->pool_id, segments_to_free);
                    }
                }
                freeSegmentsUnlocked(segments_to_free);
                return;
            }

            if (streams.empty()) {
                std::lock_guard<std::mutex> lock(dev.mutex);
                const StatPool pool_idx = blockStatPool(block.get());
                dev.stats.active[kStatAll].decrease(1);
                dev.stats.active[pool_idx].decrease(1);
                dev.stats.active_bytes[kStatAll].decrease(block->size);
                dev.stats.active_bytes[pool_idx].decrease(block->size);
                recordFreeCompleted(block);
                insertCachedLocked(dev, block);
                return;
            }

            CUDAGuard guard(block->device);
            bool event_failure = false;
            for (cudaStream_t stream : streams) {
                cudaEvent_t event = nullptr;
                {
                    std::lock_guard<std::mutex> lock(dev.mutex);
                    event = dev.acquireEventLocked();
                }
                cudaError_t error = cudaSuccess;
                if (!event) {
                    error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                }
                if (error == cudaSuccess) error = cudaEventRecord(event, stream);
                if (error != cudaSuccess) {
                    if (event) (void)cudaEventDestroy(event);
                    (void)cudaGetLastError();
                    event_failure = true;
                    break;
                }
                block->events.push_back(event);
            }

            if (event_failure) {
                for (cudaEvent_t event : block->events) (void)cudaEventDestroy(event);
                block->events.clear();
                if (cudaDeviceSynchronize() != cudaSuccess) return;
            }

            std::lock_guard<std::mutex> lock(dev.mutex);
            if (block->events.empty()) {
                const StatPool pool_idx = blockStatPool(block.get());
                dev.stats.active[kStatAll].decrease(1);
                dev.stats.active[pool_idx].decrease(1);
                dev.stats.active_bytes[kStatAll].decrease(block->size);
                dev.stats.active_bytes[pool_idx].decrease(block->size);
                recordFreeCompleted(block);
                insertCachedLocked(dev, block);
            } else {
                dev.pending.push_back(block);
            }
        } catch (...) {
            // DataPtr deleters must never throw, especially during Python or
            // CUDA runtime shutdown.
        }
    }

    void record(void* ptr, const CUDAStream& stream) {
        if (!ptr) return;
        const int stream_dev = stream.device_index();
        {
            DeviceAllocator& dev = deviceAllocator(stream_dev);
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.live_blocks.find(ptr);
            if (it != dev.live_blocks.end()) {
                it->second->streams.insert(stream.stream());
                return;
            }
        }
        // Slow path: verify whether ptr belongs to a different device so
        // cross-device recordStream calls still report DeviceMismatchError.
        const int count = initializedDeviceCount();
        for (int d = 0; d < count; ++d) {
            if (d == stream_dev) continue;
            DeviceAllocator& other = deviceAllocator(d);
            std::lock_guard<std::mutex> lock(other.mutex);
            auto it = other.live_blocks.find(ptr);
            if (it != other.live_blocks.end()) {
                TP_THROW(DeviceMismatchError,
                         "CUDA storage on cuda:" + std::to_string(d) +
                         " was used with a stream on cuda:" +
                         std::to_string(stream_dev));
            }
        }
    }

    size_t allocated(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        return static_cast<size_t>(dev.stats.allocated_bytes[kStatAll].current);
    }

    size_t reserved(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        return static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].current);
    }

    size_t maxAllocated(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        return static_cast<size_t>(dev.stats.allocated_bytes[kStatAll].peak);
    }

    size_t maxReserved(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        return static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].peak);
    }

    void resetPeaks(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        dev.stats.reset_peaks();
    }

    void resetAccumulated(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        dev.stats.reset_accumulated();
    }

    void setMemoryFraction(double fraction, int device) {
        if (fraction < 0.0 || fraction > 1.0) {
            TP_THROW(ValueError,
                     "Invalid memory fraction: " + std::to_string(fraction) +
                     ". Allowed range: [0.0, 1.0]");
        }
        device = normalizeDevice(device);
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        dev.total_global_mem = prop.totalGlobalMem;
        if (fraction < 1.0) {
            dev.allowed_memory_maximum = static_cast<size_t>(
                std::round(fraction * static_cast<double>(prop.totalGlobalMem)));
        } else {
            dev.allowed_memory_maximum = std::nullopt;
        }
    }

    double getMemoryFraction(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        if (!dev.allowed_memory_maximum.has_value() || dev.total_global_mem == 0) {
            return 1.0;
        }
        return static_cast<double>(*dev.allowed_memory_maximum) /
               static_cast<double>(dev.total_global_mem);
    }

    void emptyCache() {
        const int count = initializedDeviceCount();
        for (int device = 0; device < count; ++device) emptyCacheDevice(device);
    }

    // -- graph-private pools (CUDAGraph.h) ------------------------------------

    uint64_t newGraphPoolId() {
        return next_pool_id_.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t beginGraphCapture(int device, const CUDAStream& stream,
                               uint64_t requested_pool_id) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        uint64_t pool_id = requested_pool_id;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            for (const auto& capture : dev.active_captures) {
                if (capture.pool_id == requested_pool_id && requested_pool_id != 0) {
                    TP_THROW(RuntimeError,
                             "CUDA graph memory pool is already the routing "
                             "target of a concurrent capture");
                }
            }
            if (pool_id == 0) {
                pool_id = next_pool_id_.fetch_add(1, std::memory_order_relaxed);
                dev.pools[pool_id] = GraphPool{};
            } else if (dev.pools.find(pool_id) == dev.pools.end()) {
                dev.pools[pool_id] = GraphPool{};
            }
            GraphPool& pool = dev.pools[pool_id];
            if (!pool.graph_owned) {
                pool.graph_owned = true;
                pool.use_count++;
            }
            dev.active_captures.push_back(ActiveCapture{pool_id, device, stream.stream()});
        }
        {
            std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
            pool_to_device_[pool_id] = device;
        }
        global_active_captures_.fetch_add(1, std::memory_order_release);
        return pool_id;
    }

    void endGraphCapture(uint64_t pool_id) {
        int device = lookupPoolDevice(pool_id);
        if (device < 0) return;
        DeviceAllocator& dev = deviceAllocator(device);
        size_t removed = 0;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            const size_t before = dev.active_captures.size();
            dev.active_captures.erase(
                std::remove_if(dev.active_captures.begin(), dev.active_captures.end(),
                               [&](const ActiveCapture& capture) {
                                   return capture.pool_id == pool_id;
                               }),
                dev.active_captures.end());
            removed = before - dev.active_captures.size();
        }
        if (removed > 0) {
            global_active_captures_.fetch_sub(static_cast<int>(removed),
                                              std::memory_order_release);
        }
    }

    void routeStreamToGraphPool(int device, const CUDAStream& stream,
                                uint64_t pool_id) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            dev.active_captures.push_back(ActiveCapture{pool_id, device, stream.stream()});
        }
        global_active_captures_.fetch_add(1, std::memory_order_release);
    }

    void unrouteStreamFromGraphPool(const CUDAStream& stream) {
        const int device = stream.device_index();
        if (device < 0) return;
        DeviceAllocator& dev = deviceAllocator(device);
        bool removed = false;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = std::find_if(dev.active_captures.rbegin(),
                                   dev.active_captures.rend(),
                                   [&](const ActiveCapture& capture) {
                                       return capture.stream == stream.stream();
                                   });
            if (it != dev.active_captures.rend()) {
                dev.active_captures.erase(std::next(it).base());
                removed = true;
            }
        }
        if (removed) {
            global_active_captures_.fetch_sub(1, std::memory_order_release);
        }
    }

    bool isCapturing() const {
        return global_active_captures_.load(std::memory_order_acquire) > 0;
    }

    void releaseGraphPool(uint64_t pool_id) {
        int device = lookupPoolDevice(pool_id);
        if (device < 0) return;
        DeviceAllocator& dev = deviceAllocator(device);
        std::vector<std::tuple<void*, size_t, int>> segments_to_free;
        bool erased = false;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.pools.find(pool_id);
            if (it == dev.pools.end()) return;
            for (const auto& capture : dev.active_captures) {
                if (capture.pool_id == pool_id) {
                    TP_THROW(RuntimeError,
                             "cannot release a CUDA graph memory pool while "
                             "its capture is open");
                }
            }
            if (it->second.graph_owned) {
                it->second.graph_owned = false;
                if (it->second.use_count > 0) {
                    it->second.use_count--;
                }
            }
            if (it->second.use_count > 0) {
                return;
            }
            if (poolLiveRefsLocked(it->second) != 0) {
                it->second.pending_release = true;
                return;
            }
            it->second.pending_release = true;
            erased = tryReleasePendingPoolLocked(dev, pool_id, segments_to_free);
        }
        if (erased) {
            std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
            pool_to_device_.erase(pool_id);
        }
        freeSegmentsUnlocked(segments_to_free);
    }

    uint64_t createOrIncrefPool(
        int device,
        uint64_t pool_id,
        std::shared_ptr<CUDAPluggableAllocator> allocator,
        bool use_on_oom,
        bool no_split) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            if (pool_id == 0) {
                pool_id = next_pool_id_.fetch_add(1, std::memory_order_relaxed);
            }
            auto it = dev.pools.find(pool_id);
            if (it == dev.pools.end()) {
                GraphPool pool;
                pool.use_count = 1;
                pool.use_on_oom = use_on_oom;
                pool.no_split = no_split;
                pool.custom_allocator = std::move(allocator);
                dev.pools[pool_id] = std::move(pool);
            } else {
                it->second.use_count++;
                if (allocator && !it->second.custom_allocator) {
                    it->second.custom_allocator = std::move(allocator);
                }
                if (use_on_oom) it->second.use_on_oom = true;
                if (no_split) it->second.no_split = true;
            }
        }
        {
            std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
            pool_to_device_[pool_id] = device;
        }
        return pool_id;
    }

    int getPoolUseCount(int device, uint64_t pool_id) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        auto it = dev.pools.find(pool_id);
        return it == dev.pools.end() ? 0 : it->second.use_count;
    }

    void setPoolUseOnOOM(int device, uint64_t pool_id, bool use_on_oom) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        auto it = dev.pools.find(pool_id);
        if (it != dev.pools.end()) {
            it->second.use_on_oom = use_on_oom;
        }
    }

    void setPoolNoSplit(int device, uint64_t pool_id) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        auto it = dev.pools.find(pool_id);
        if (it != dev.pools.end()) {
            it->second.no_split = true;
        }
    }

    void beginAllocateCurrentThreadToPool(int device, uint64_t pool_id) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::shared_ptr<CUDAPluggableAllocator> custom_alloc;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.pools.find(pool_id);
            if (it == dev.pools.end()) {
                GraphPool pool;
                pool.use_count = 1;
                dev.pools[pool_id] = std::move(pool);
            } else {
                it->second.use_count++;
                custom_alloc = it->second.custom_allocator;
            }
        }
        {
            std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
            pool_to_device_[pool_id] = device;
        }
        tls_mem_pool_stack.push_back(ThreadMemPoolEntry{device, pool_id});
        if (custom_alloc) {
            custom_alloc->beginAllocateToPool(device, pool_id);
        }
    }

    void endAllocateCurrentThreadToPool(int device, uint64_t pool_id) {
        device = normalizeDevice(device);
        for (auto it = tls_mem_pool_stack.rbegin();
             it != tls_mem_pool_stack.rend(); ++it) {
            if (it->device == device && it->pool_id == pool_id) {
                tls_mem_pool_stack.erase(std::next(it).base());
                break;
            }
        }
        DeviceAllocator& dev = deviceAllocator(device);
        std::shared_ptr<CUDAPluggableAllocator> custom_alloc;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.pools.find(pool_id);
            if (it != dev.pools.end()) {
                custom_alloc = it->second.custom_allocator;
            }
        }
        if (custom_alloc) {
            custom_alloc->endAllocateToPool(device, pool_id);
        }
    }

    void releaseMemPool(int device, uint64_t pool_id) {
        if (pool_id == 0) return;
        int resolved = device < 0 ? lookupPoolDevice(pool_id) : normalizeDevice(device);
        if (resolved < 0) return;
        DeviceAllocator& dev = deviceAllocator(resolved);
        std::vector<std::tuple<void*, size_t, int>> segments_to_free;
        std::shared_ptr<CUDAPluggableAllocator> custom_alloc;
        bool erased = false;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.pools.find(pool_id);
            if (it == dev.pools.end()) return;
            custom_alloc = it->second.custom_allocator;
            if (it->second.use_count > 0) {
                it->second.use_count--;
            }
            if (it->second.use_count > 0) {
                return;
            }
            for (const auto& capture : dev.active_captures) {
                if (capture.pool_id == pool_id) {
                    return;
                }
            }
            it->second.pending_release = true;
            if (poolLiveRefsLocked(it->second) == 0) {
                erased = tryReleasePendingPoolLocked(dev, pool_id, segments_to_free);
            }
        }
        if (erased) {
            std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
            pool_to_device_.erase(pool_id);
            if (custom_alloc) {
                custom_alloc->releasePool(resolved, pool_id);
            }
        }
        freeSegmentsUnlocked(segments_to_free);
    }

    bool emptyPoolCacheLocked(
        DeviceAllocator& dev,
        GraphPool& pool,
        std::vector<std::tuple<void*, size_t, int>>& segments_to_free) {
        bool freed_any = false;
        std::vector<Segment*> remaining;
        remaining.reserve(pool.segments.size());
        for (Segment* segment : pool.segments) {
            auto addr_it = pool.free_by_addr.find(
                reinterpret_cast<uintptr_t>(segment->ptr));
            const bool wholly_idle =
                segment->block_count == 1 &&
                addr_it != pool.free_by_addr.end() &&
                addr_it->second->segment == segment &&
                addr_it->second->size == segment->size;
            if (!wholly_idle) {
                remaining.push_back(segment);
                continue;
            }
            auto block = addr_it->second;
            eraseGraphCachedLocked(pool, block);
            segments_to_free.emplace_back(segment->ptr, segment->size,
                                          segment->device);
            const StatPool pool_idx = segment->is_small ? kStatSmall : kStatLarge;
            dev.stats.segment[kStatAll].decrease(1);
            dev.stats.segment[pool_idx].decrease(1);
            dev.stats.reserved_bytes[kStatAll].decrease(segment->size);
            dev.stats.reserved_bytes[pool_idx].decrease(segment->size);
            dev.stats.num_device_free++;
            dev.segments.erase(segment->ptr);
            freed_any = true;
        }
        pool.segments.swap(remaining);
        return freed_any;
    }

    void emptyPoolCache(int device, uint64_t pool_id) {
        if (pool_id == 0) return;
        int resolved = device < 0 ? lookupPoolDevice(pool_id) : normalizeDevice(device);
        if (resolved < 0) return;
        DeviceAllocator& dev = deviceAllocator(resolved);
        std::vector<std::tuple<void*, size_t, int>> segments_to_free;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.pools.find(pool_id);
            if (it == dev.pools.end()) return;
            emptyPoolCacheLocked(dev, it->second, segments_to_free);
        }
        freeSegmentsUnlocked(segments_to_free);
    }

    bool reclaimUseOnOomPools(DeviceAllocator& dev, int device) {
        (void)device;
        std::vector<std::tuple<void*, size_t, int>> segments_to_free;
        bool freed_any = false;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            for (auto& [pid, pool] : dev.pools) {
                if (!pool.use_on_oom) continue;
                if (emptyPoolCacheLocked(dev, pool, segments_to_free)) {
                    freed_any = true;
                }
            }
        }
        freeSegmentsUnlocked(segments_to_free);
        return freed_any;
    }

    std::shared_ptr<CUDAPluggableAllocator> activePoolCustomAllocator(
        int device, cudaStream_t stream) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        uint64_t pool_target = 0;
        for (const auto& capture : dev.active_captures) {
            if (capture.stream == stream) {
                pool_target = capture.pool_id;
                break;
            }
        }
        if (pool_target == 0) {
            pool_target = currentThreadMemPool(device);
        }
        if (pool_target == 0) return nullptr;
        auto it = dev.pools.find(pool_target);
        if (it == dev.pools.end()) return nullptr;
        return it->second.custom_allocator;
    }

    std::unordered_map<std::string, uint64_t> memoryStatsSnapshot(int device) {
        device = normalizeDevice(device);
        DeviceAllocator& dev = deviceAllocator(device);
        std::lock_guard<std::mutex> lock(dev.mutex);
        auto out = collectStatsLocked(dev);
        out["graph_pools"] = dev.pools.size();
        out["capturing"] = isCapturing() ? 1 : 0;
        out["active_captures"] = dev.active_captures.size();
        return out;
    }

    std::vector<MemorySegmentSnapshot> memorySnapshot(int device_filter) {
        memhist::record_snapshot();
        std::vector<MemorySegmentSnapshot> out;
        const int count = initializedDeviceCount();
        for (int d = 0; d < count; ++d) {
            if (device_filter >= 0 && d != device_filter) continue;
            DeviceAllocator& dev = deviceAllocator(d);
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto dev_snap = collectDeviceSnapshotLocked(dev);
            out.insert(out.end(),
                       std::make_move_iterator(dev_snap.begin()),
                       std::make_move_iterator(dev_snap.end()));
        }
        std::sort(out.begin(), out.end(),
                  [](const MemorySegmentSnapshot& a,
                     const MemorySegmentSnapshot& b) {
                      if (a.device != b.device) return a.device < b.device;
                      return reinterpret_cast<uintptr_t>(a.address) <
                             reinterpret_cast<uintptr_t>(b.address);
                  });
        return out;
    }

    std::vector<MemoryFrame> allocationFrames(void* address) {
        const int count = initializedDeviceCount();
        for (int d = 0; d < count; ++d) {
            DeviceAllocator& dev = deviceAllocator(d);
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.live_blocks.find(address);
            if (it != dev.live_blocks.end()) {
                return resolveFrames(it->second->context_stack);
            }
        }
        return {};
    }

    void annotateBlock(void* address, const std::string& metadata) {
        const int count = initializedDeviceCount();
        for (int d = 0; d < count; ++d) {
            DeviceAllocator& dev = deviceAllocator(d);
            std::lock_guard<std::mutex> lock(dev.mutex);
            auto it = dev.live_blocks.find(address);
            if (it != dev.live_blocks.end()) {
                Block* block = it->second.get();
                const uint32_t stack = memhist::capture_stack();
                memhist::record_annotate(
                    address, block->requested_size, block->device,
                    reinterpret_cast<int64_t>(block->allocation_stream), block->pool_id,
                    metadata, stack);
                return;
            }
        }
    }

private:
    static bool isSmall(size_t size) { return size <= kSmallAllocation; }

    static StatPool blockStatPool(const Block* block) {
        if (block && block->segment) {
            return block->segment->is_small ? kStatSmall : kStatLarge;
        }
        return (block && isSmall(block->size)) ? kStatSmall : kStatLarge;
    }

    int normalizeDevice(int device) const {
        return device < 0 ? currentDevice() : device;
    }

    void ensureDevicesInitialized() const {
        std::call_once(init_flag_, [this]() {
            const int count = std::max(0, deviceCount());
            devices_.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                devices_.push_back(std::make_unique<DeviceAllocator>(i));
            }
        });
    }

    int initializedDeviceCount() const {
        ensureDevicesInitialized();
        return static_cast<int>(devices_.size());
    }

    DeviceAllocator& deviceAllocator(int device) const {
        ensureDevicesInitialized();
        if (device < 0 || device >= static_cast<int>(devices_.size())) {
            TP_THROW(ValueError, "Invalid CUDA device index " + std::to_string(device));
        }
        return *devices_[static_cast<size_t>(device)];
    }

    int lookupPoolDevice(uint64_t pool_id) const {
        std::lock_guard<std::mutex> reg_lock(pool_registry_mutex_);
        auto it = pool_to_device_.find(pool_id);
        return it == pool_to_device_.end() ? -1 : it->second;
    }

    static size_t poolLiveRefsLocked(const GraphPool& pool) {
        size_t parked = 0;
        for (const auto& [size, bucket] : pool.small) parked += bucket.size();
        for (const auto& [size, bucket] : pool.large) parked += bucket.size();
        size_t total_refs = 0;
        for (const Segment* segment : pool.segments) {
            total_refs += segment->block_count;
        }
        return total_refs > parked ? total_refs - parked : 0;
    }

    bool tryReleasePendingPoolLocked(
        DeviceAllocator& dev,
        uint64_t pool_id,
        std::vector<std::tuple<void*, size_t, int>>& segments_to_free) {
        auto it = dev.pools.find(pool_id);
        if (it == dev.pools.end()) return false;
        GraphPool& pool = it->second;
        if (!pool.pending_release || poolLiveRefsLocked(pool) != 0) {
            return false;
        }
        for (Segment* segment : pool.segments) {
            segments_to_free.emplace_back(segment->ptr, segment->size,
                                          segment->device);
            const StatPool pool_idx = segment->is_small ? kStatSmall : kStatLarge;
            dev.stats.segment[kStatAll].decrease(1);
            dev.stats.segment[pool_idx].decrease(1);
            dev.stats.reserved_bytes[kStatAll].decrease(segment->size);
            dev.stats.reserved_bytes[pool_idx].decrease(segment->size);
            dev.stats.num_device_free++;
            dev.segments.erase(segment->ptr);
        }
        dev.pools.erase(it);
        return true;
    }

    static void freeSegmentsUnlocked(
        const std::vector<std::tuple<void*, size_t, int>>& segments_to_free) {
        for (const auto& segment : segments_to_free) {
            CUDAGuard segment_guard(std::get<2>(segment));
            checkCuda(cudaFree(std::get<0>(segment)), "cudaFree");
        }
    }

    static void destroyEventsUnlocked(int device,
                                      const std::vector<cudaEvent_t>& events) {
        if (events.empty()) return;
        CUDAGuard guard(device);
        for (cudaEvent_t ev : events) {
            (void)cudaEventDestroy(ev);
        }
    }

    // -- graph-pool free-list maintenance (address-ordered coalescing) ------

    static void eraseGraphCachedLocked(GraphPool& pool,
                                       const std::shared_ptr<Block>& block) {
        pool.free_by_addr.erase(reinterpret_cast<uintptr_t>(block->ptr));
        auto& pmap = isSmall(block->size) ? pool.small : pool.large;
        auto bucket = pmap.find(block->size);
        if (bucket == pmap.end()) return;
        auto it = std::find_if(bucket->second.begin(), bucket->second.end(),
                               [&](const auto& candidate) {
                                   return candidate.get() == block.get();
                               });
        if (it != bucket->second.end()) bucket->second.erase(it);
        if (bucket->second.empty()) pmap.erase(bucket);
    }

    static void insertGraphCachedLocked(GraphPool& pool,
                                        const std::shared_ptr<Block>& original) {
        auto block = original;
        block->requested_size = 0;
        block->streams.clear();
        const auto same_slice = [&](const std::shared_ptr<Block>& candidate) {
            return candidate->allocation_stream == block->allocation_stream &&
                   candidate->segment == block->segment;
        };

        auto it = pool.free_by_addr.lower_bound(
            reinterpret_cast<uintptr_t>(block->ptr));
        if (it != pool.free_by_addr.begin()) {
            auto prev = std::prev(it)->second;
            const auto prev_end =
                reinterpret_cast<uintptr_t>(prev->ptr) + prev->size;
            if (prev_end == reinterpret_cast<uintptr_t>(block->ptr) &&
                same_slice(prev)) {
                eraseGraphCachedLocked(pool, prev);
                prev->size += block->size;
                if (block->segment) block->segment->block_count--;
                block = prev;
            }
        }

        it = pool.free_by_addr.lower_bound(
            reinterpret_cast<uintptr_t>(block->ptr));
        if (it != pool.free_by_addr.end()) {
            auto next = it->second;
            const auto block_end =
                reinterpret_cast<uintptr_t>(block->ptr) + block->size;
            if (block_end == reinterpret_cast<uintptr_t>(next->ptr) &&
                same_slice(next)) {
                eraseGraphCachedLocked(pool, next);
                block->size += next->size;
                if (next->segment) next->segment->block_count--;
            }
        }

        auto& pmap = isSmall(block->size) ? pool.small : pool.large;
        pmap[block->size].push_back(block);
        pool.free_by_addr[reinterpret_cast<uintptr_t>(block->ptr)] = block;
    }

    static bool blockInSmallPool(const Block* block) {
        if (block && block->segment) return block->segment->is_small;
        return block && isSmall(block->size);
    }

    static void addUnmappedRange(Segment& seg, uintptr_t start, size_t len) {
        if (len == 0) return;
        uintptr_t end = start + len;
        auto it = seg.unmapped_ranges.lower_bound(start);
        if (it != seg.unmapped_ranges.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == start) {
                start = prev->first;
                seg.unmapped_ranges.erase(prev);
            }
        }
        while (it != seg.unmapped_ranges.end() && it->first <= end) {
            end = std::max(end, it->first + it->second);
            it = seg.unmapped_ranges.erase(it);
        }
        seg.unmapped_ranges[start] = end - start;
    }

    static void eraseUnmappedRange(Segment& seg, uintptr_t start, size_t len) {
        if (len == 0) return;
        const uintptr_t end = start + len;
        auto it = seg.unmapped_ranges.upper_bound(start);
        if (it == seg.unmapped_ranges.begin()) return;
        --it;
        const uintptr_t r_start = it->first;
        const uintptr_t r_end = it->first + it->second;
        if (r_end <= start) return;
        seg.unmapped_ranges.erase(it);
        if (r_start < start) {
            seg.unmapped_ranges[r_start] = start - r_start;
        }
        if (r_end > end) {
            seg.unmapped_ranges[end] = r_end - end;
        }
    }

    std::shared_ptr<Block> tryAllocateExpandable(
        DeviceAllocator& dev,
        int device,
        cudaStream_t allocation_stream,
        bool small_req,
        size_t rounded,
        size_t requested_size,
        bool& capped_out,
        size_t& cap_bytes_out) {
        std::lock_guard<std::mutex> lock(dev.mutex);
        const int64_t stream_id = reinterpret_cast<int64_t>(allocation_stream);

        Segment* target_seg = nullptr;
        uintptr_t map_addr = 0;
        size_t map_need = 0;

        auto findSpanInSegment = [&](Segment* seg) -> bool {
            if (!seg || !seg->expandable || seg->is_small != small_req ||
                seg->stream != stream_id) {
                return false;
            }
            for (const auto& [u_start, u_len] : seg->unmapped_ranges) {
                size_t prev_free = 0;
                auto prev_it = dev.free_by_addr.lower_bound(u_start);
                if (prev_it != dev.free_by_addr.begin()) {
                    const auto& prev_blk = std::prev(prev_it)->second;
                    if (prev_blk->segment == seg &&
                        prev_blk->allocation_stream == allocation_stream &&
                        reinterpret_cast<uintptr_t>(prev_blk->ptr) + prev_blk->size == u_start) {
                        prev_free = prev_blk->size;
                    }
                }
                size_t next_free = 0;
                auto next_it = dev.free_by_addr.find(u_start + u_len);
                if (next_it != dev.free_by_addr.end()) {
                    const auto& next_blk = next_it->second;
                    if (next_blk->segment == seg &&
                        next_blk->allocation_stream == allocation_stream) {
                        next_free = next_blk->size;
                    }
                }
                if (prev_free + u_len + next_free >= rounded) {
                    target_seg = seg;
                    map_addr = u_start;
                    map_need = rounded > prev_free
                                   ? std::min(u_len, rounded - prev_free)
                                   : 0;
                    return true;
                }
            }
            return false;
        };

        for (Segment* seg : dev.expandable_segments) {
            if (findSpanInSegment(seg)) break;
        }

        if (!target_seg) {
            const size_t target_chunk =
                small_req ? kSmallExpandableChunk : kLargeExpandableChunk;
            auto es = std::make_unique<ExpandableSegment>(
                device, allocation_stream, target_chunk);
            if (es->va_size() < rounded) {
                return nullptr;
            }
            auto seg = std::make_unique<Segment>();
            seg->ptr = es->base_ptr();
            seg->size = 0;
            seg->device = device;
            seg->is_small = small_req;
            seg->stream = stream_id;
            seg->block_count = 0;
            seg->unmapped_ranges[es->base_addr()] = es->va_size();
            seg->expandable = std::move(es);
            Segment* seg_ptr = seg.get();
            dev.segments[seg_ptr->ptr] = std::move(seg);
            dev.expandable_segments.push_back(seg_ptr);
            const StatPool pool_idx = small_req ? kStatSmall : kStatLarge;
            dev.stats.segment[kStatAll].increase(1);
            dev.stats.segment[pool_idx].increase(1);

            target_seg = seg_ptr;
            map_addr = seg_ptr->expandable->base_addr();
            map_need = rounded;
        }

        if (map_need > 0) {
            const size_t aligned_bytes =
                target_seg->expandable->alignedMapSize(map_addr, map_need);
            if (dev.allowed_memory_maximum.has_value()) {
                const size_t cur_reserved =
                    static_cast<size_t>(dev.stats.reserved_bytes[kStatAll].current);
                if (cur_reserved + aligned_bytes > *dev.allowed_memory_maximum) {
                    capped_out = true;
                    cap_bytes_out = *dev.allowed_memory_maximum;
                    return nullptr;
                }
            }

            const auto mapped = target_seg->expandable->map(map_addr, map_need);
            if (mapped.size == 0) {
                return nullptr;
            }
            eraseUnmappedRange(*target_seg, mapped.ptr, mapped.size);
            target_seg->size = target_seg->expandable->mapped_size();

            const StatPool pool_idx = small_req ? kStatSmall : kStatLarge;
            dev.stats.reserved_bytes[kStatAll].increase(mapped.size);
            dev.stats.reserved_bytes[pool_idx].increase(mapped.size);
            dev.stats.num_device_alloc++;
            memhist::record_segment_map(
                reinterpret_cast<void*>(mapped.ptr), mapped.size, device,
                stream_id, 0, 0);

            auto new_block = std::make_shared<Block>();
            new_block->ptr = reinterpret_cast<void*>(mapped.ptr);
            new_block->size = mapped.size;
            new_block->device = device;
            new_block->segment = target_seg;
            new_block->offset = mapped.ptr - target_seg->expandable->base_addr();
            new_block->allocation_stream = allocation_stream;
            target_seg->block_count++;
            insertCachedLocked(dev, new_block);
        }

        auto block = takeCachedLocked(dev, rounded, allocation_stream);
        if (!block) return nullptr;
        activateLocked(dev, block, allocation_stream, requested_size);
        return block;
    }

    static void eraseCachedLocked(DeviceAllocator& dev,
                                  const std::shared_ptr<Block>& block) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(block->ptr);
        dev.free_by_addr.erase(address);
        auto& pool = blockInSmallPool(block.get()) ? dev.small : dev.large;
        auto bucket = pool.find(block->size);
        if (bucket == pool.end()) return;
        auto it = std::find_if(bucket->second.begin(), bucket->second.end(),
                               [&](const auto& candidate) {
                                   return candidate.get() == block.get();
                               });
        if (it != bucket->second.end()) bucket->second.erase(it);
        if (bucket->second.empty()) pool.erase(bucket);
    }

    static void insertCachedLocked(DeviceAllocator& dev,
                                   const std::shared_ptr<Block>& original) {
        auto block = original;
        block->requested_size = 0;
        block->streams.clear();
        const auto same_stream = [&](const std::shared_ptr<Block>& candidate) {
            return candidate->allocation_stream == block->allocation_stream &&
                   candidate->segment == block->segment;
        };

        auto it = dev.free_by_addr.lower_bound(
            reinterpret_cast<uintptr_t>(block->ptr));
        if (it != dev.free_by_addr.begin()) {
            auto prev = std::prev(it)->second;
            const auto prev_end = reinterpret_cast<uintptr_t>(prev->ptr) + prev->size;
            if (prev_end == reinterpret_cast<uintptr_t>(block->ptr) && same_stream(prev)) {
                eraseCachedLocked(dev, prev);
                prev->size += block->size;
                if (block->segment) block->segment->block_count--;
                block = prev;
            }
        }

        it = dev.free_by_addr.lower_bound(
            reinterpret_cast<uintptr_t>(block->ptr));
        if (it != dev.free_by_addr.end()) {
            auto next = it->second;
            const auto block_end = reinterpret_cast<uintptr_t>(block->ptr) + block->size;
            if (block_end == reinterpret_cast<uintptr_t>(next->ptr) && same_stream(next)) {
                eraseCachedLocked(dev, next);
                block->size += next->size;
                if (next->segment) next->segment->block_count--;
            }
        }

        auto& pool = blockInSmallPool(block.get()) ? dev.small : dev.large;
        pool[block->size].push_back(block);
        dev.free_by_addr[reinterpret_cast<uintptr_t>(block->ptr)] = block;
    }

    static bool shouldSplitBlock(size_t block_size, size_t rounded, bool small_pool,
                                 bool is_expandable, size_t max_split_size) {
        if (block_size <= rounded) return false;
        const size_t remaining = block_size - rounded;
        if (small_pool || is_expandable) {
            return remaining >= kSmallRound;
        }
        return (rounded < max_split_size) && (remaining > kSmallAllocation);
    }

    std::shared_ptr<Block> takeCachedLocked(DeviceAllocator& dev, size_t rounded,
                                            cudaStream_t allocation_stream) {
        const bool small_pool = isSmall(rounded);
        const size_t max_split_size = AllocatorConfig::instance().max_split_size();
        auto& pool = small_pool ? dev.small : dev.large;

        for (auto it = pool.lower_bound(rounded); it != pool.end(); ++it) {
            const size_t candidate_size = it->first;
            auto& bucket = it->second;
            for (auto bucket_it = bucket.begin(); bucket_it != bucket.end(); ++bucket_it) {
                const bool is_exp =
                    (*bucket_it)->segment && (*bucket_it)->segment->expandable != nullptr;
                // Respect max_split_size for fixed (non-expandable) large blocks.
                if (!small_pool && !is_exp &&
                    max_split_size != std::numeric_limits<size_t>::max()) {
                    if (rounded < max_split_size && candidate_size >= max_split_size) {
                        continue;
                    }
                    if (rounded >= max_split_size &&
                        candidate_size >= rounded + max_split_size) {
                        continue;
                    }
                }
                if ((*bucket_it)->allocation_stream != allocation_stream) continue;
                auto block = *bucket_it;
                bucket.erase(bucket_it);
                if (bucket.empty()) pool.erase(it);
                dev.free_by_addr.erase(reinterpret_cast<uintptr_t>(block->ptr));
                if (shouldSplitBlock(block->size, rounded, small_pool, is_exp, max_split_size)) {
                    auto remainder = std::make_shared<Block>();
                    remainder->ptr = static_cast<char*>(block->ptr) + rounded;
                    remainder->size = block->size - rounded;
                    remainder->device = block->device;
                    remainder->segment = block->segment;
                    remainder->offset = block->offset + rounded;
                    remainder->allocation_stream = block->allocation_stream;
                    if (remainder->segment) remainder->segment->block_count++;
                    block->size = rounded;
                    insertCachedLocked(dev, remainder);
                }
                return block;
            }
        }
        return nullptr;
    }

    std::shared_ptr<Block> takeGraphPoolLocked(DeviceAllocator& dev,
                                               uint64_t pool_id, size_t rounded,
                                               cudaStream_t allocation_stream) {
        auto pit = dev.pools.find(pool_id);
        if (pit == dev.pools.end()) return nullptr;
        GraphPool& pool = pit->second;
        auto& pmap = isSmall(rounded) ? pool.small : pool.large;
        for (auto it = pmap.lower_bound(rounded); it != pmap.end(); ++it) {
            auto& bucket = it->second;
            for (auto bucket_it = bucket.begin(); bucket_it != bucket.end(); ++bucket_it) {
                if ((*bucket_it)->allocation_stream != allocation_stream) continue;
                auto block = *bucket_it;
                bucket.erase(bucket_it);
                if (bucket.empty()) pmap.erase(it);
                pool.free_by_addr.erase(reinterpret_cast<uintptr_t>(block->ptr));
                if (!pool.no_split && block->size > rounded) {
                    auto remainder = std::make_shared<Block>();
                    remainder->ptr = static_cast<char*>(block->ptr) + rounded;
                    remainder->size = block->size - rounded;
                    remainder->device = block->device;
                    remainder->segment = block->segment;
                    remainder->offset = block->offset + rounded;
                    remainder->allocation_stream = block->allocation_stream;
                    remainder->pool_id = pool_id;
                    if (remainder->segment) remainder->segment->block_count++;
                    block->size = rounded;
                    insertGraphCachedLocked(pool, remainder);
                }
                return block;
            }
        }
        return nullptr;
    }

    void activateLocked(DeviceAllocator& dev,
                        const std::shared_ptr<Block>& block,
                        cudaStream_t allocation_stream,
                        size_t requested_size) {
        block->events.clear();
        block->streams.clear();
        block->allocation_stream = allocation_stream;
        block->requested_size = requested_size;
        block->context_stack = memhist::capture_stack();
        block->streams.insert(allocation_stream);
        dev.live_blocks[block->ptr] = block;
        const StatPool pool_idx = blockStatPool(block.get());
        dev.stats.allocation[kStatAll].increase(1);
        dev.stats.allocation[pool_idx].increase(1);
        dev.stats.allocated_bytes[kStatAll].increase(requested_size);
        dev.stats.allocated_bytes[pool_idx].increase(requested_size);
        dev.stats.active[kStatAll].increase(1);
        dev.stats.active[pool_idx].increase(1);
        dev.stats.active_bytes[kStatAll].increase(block->size);
        dev.stats.active_bytes[pool_idx].increase(block->size);
        memhist::record_alloc(block->ptr, requested_size, block->device,
                              reinterpret_cast<int64_t>(allocation_stream),
                              block->pool_id, block->context_stack);
    }

    void reclaimCompletedLocked(DeviceAllocator& dev) {
        std::vector<cudaEvent_t> excess_events;
        size_t output = 0;
        for (size_t i = 0; i < dev.pending.size(); ++i) {
            auto& block = dev.pending[i];
            bool ready = true;
            for (cudaEvent_t event : block->events) {
                cudaError_t error = cudaEventQuery(event);
                if (error == cudaErrorNotReady) {
                    (void)cudaGetLastError();
                    ready = false;
                    break;
                }
                if (error != cudaSuccess) {
                    (void)cudaGetLastError();
                    ready = false;
                    break;
                }
            }
            if (ready) {
                for (cudaEvent_t event : block->events) {
                    dev.recycleEventLocked(event, excess_events);
                }
                block->events.clear();
                const StatPool pool_idx = blockStatPool(block.get());
                dev.stats.active[kStatAll].decrease(1);
                dev.stats.active[pool_idx].decrease(1);
                dev.stats.active_bytes[kStatAll].decrease(block->size);
                dev.stats.active_bytes[pool_idx].decrease(block->size);
                recordFreeCompleted(block);
                insertCachedLocked(dev, block);
            } else {
                dev.pending[output++] = block;
            }
        }
        dev.pending.resize(output);
        for (cudaEvent_t ev : excess_events) (void)cudaEventDestroy(ev);
    }

    // Synchronizes all cross-stream fence events for pending blocks on `dev`
    // WITHOUT holding `dev.mutex` during cudaEventSynchronize.
    void drainPendingSyncUnlocked(DeviceAllocator& dev, int device) {
        std::vector<std::shared_ptr<Block>> to_drain;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            if (dev.pending.empty()) return;
            to_drain.swap(dev.pending);
        }

        CUDAGuard guard(device);
        for (auto& block : to_drain) {
            for (cudaEvent_t event : block->events) {
                (void)cudaEventSynchronize(event);
                (void)cudaGetLastError();
            }
        }

        std::vector<cudaEvent_t> excess_events;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            for (auto& block : to_drain) {
                for (cudaEvent_t event : block->events) {
                    dev.recycleEventLocked(event, excess_events);
                }
                block->events.clear();
                const StatPool pool_idx = blockStatPool(block.get());
                dev.stats.active[kStatAll].decrease(1);
                dev.stats.active[pool_idx].decrease(1);
                dev.stats.active_bytes[kStatAll].decrease(block->size);
                dev.stats.active_bytes[pool_idx].decrease(block->size);
                recordFreeCompleted(block);
                insertCachedLocked(dev, block);
            }
        }
        destroyEventsUnlocked(device, excess_events);
    }

    void drainAndFlushForOOM(DeviceAllocator& dev, int device) {
        drainPendingSyncUnlocked(dev, device);
        emptyCacheDevice(device);
    }

    std::unordered_map<std::string, uint64_t> collectStatsLocked(DeviceAllocator& dev) {
        std::unordered_map<std::string, uint64_t> out;
        out["allocated"] = dev.stats.allocated_bytes[kStatAll].current;
        out["reserved"] = dev.stats.reserved_bytes[kStatAll].current;
        out["max_allocated"] = dev.stats.allocated_bytes[kStatAll].peak;
        out["max_reserved"] = dev.stats.reserved_bytes[kStatAll].peak;
        out["pending_blocks"] = dev.pending.size();
        out["segments"] = dev.segments.size();
        out["num_alloc_retries"] = dev.stats.num_alloc_retries;
        out["num_ooms"] = dev.stats.num_ooms;
        out["num_device_alloc"] = dev.stats.num_device_alloc;
        out["num_device_free"] = dev.stats.num_device_free;
        out["max_split_size"] = AllocatorConfig::instance().max_split_size();

        auto emitStatGroup = [&](const char* name,
                                 const std::array<Stat, kStatCount>& arr) {
            static constexpr const char* kPoolNames[kStatCount] = {
                "all", "small_pool", "large_pool"};
            for (size_t i = 0; i < kStatCount; ++i) {
                const std::string prefix = std::string(name) + "." + kPoolNames[i] + ".";
                out[prefix + "current"] = arr[i].current;
                out[prefix + "peak"] = arr[i].peak;
                out[prefix + "allocated"] = arr[i].allocated;
                out[prefix + "freed"] = arr[i].freed;
            }
        };
        emitStatGroup("allocated_bytes", dev.stats.allocated_bytes);
        emitStatGroup("reserved_bytes", dev.stats.reserved_bytes);
        emitStatGroup("active_bytes", dev.stats.active_bytes);
        emitStatGroup("allocation", dev.stats.allocation);
        emitStatGroup("segment", dev.stats.segment);
        emitStatGroup("active", dev.stats.active);

        uint64_t free_blocks = 0;
        uint64_t free_bytes = 0;
        uint64_t largest_free = 0;
        uint64_t pending_bytes = 0;
        for (const auto* pmap : {&dev.small, &dev.large}) {
            for (const auto& [size, bucket] : *pmap) {
                free_blocks += bucket.size();
                free_bytes += static_cast<uint64_t>(size) * bucket.size();
                if (size > largest_free) largest_free = size;
            }
        }
        for (const auto& block : dev.pending) {
            ++free_blocks;
            pending_bytes += block->size;
        }
        out["pending_bytes"] = pending_bytes;
        out["free_blocks"] = free_blocks;
        out["free_bytes"] = free_bytes + pending_bytes;
        out["largest_free_block"] = largest_free;
        const uint64_t reserved_total = dev.stats.reserved_bytes[kStatAll].current;
        const uint64_t allocated_total = dev.stats.allocated_bytes[kStatAll].current;
        const uint64_t inactive = reserved_total > allocated_total
                                      ? reserved_total - allocated_total
                                      : 0;
        out["inactive_split_bytes"] = inactive > free_bytes ? free_bytes : inactive;
        return out;
    }

    std::vector<MemorySegmentSnapshot> collectDeviceSnapshotLocked(DeviceAllocator& dev) {
        struct SliceRef {
            const Block* block;
            bool allocated;
            bool active;
        };
        std::unordered_map<Segment*, std::vector<SliceRef>> slices;
        std::unordered_map<Segment*, uint64_t> segment_pool;

        auto add = [&](const std::shared_ptr<Block>& block, bool allocated,
                       bool active, uint64_t pool_id) {
            if (!block || !block->segment) return;
            slices[block->segment].push_back(SliceRef{block.get(), allocated, active});
            if (pool_id != 0) segment_pool[block->segment] = pool_id;
        };

        for (const auto& entry : dev.live_blocks) {
            const std::shared_ptr<Block>& block = entry.second;
            add(block, /*allocated=*/true, /*active=*/true, block->pool_id);
        }
        for (const auto* free_list : {&dev.small, &dev.large}) {
            for (const auto& bucket : *free_list) {
                for (const auto& block : bucket.second) {
                    add(block, /*allocated=*/false, /*active=*/false, block->pool_id);
                }
            }
        }
        for (const auto& block : dev.pending) {
            add(block, /*allocated=*/false, /*active=*/true, block->pool_id);
        }
        for (const auto& entry : dev.pools) {
            const uint64_t pool_id = entry.first;
            for (const auto* free_list : {&entry.second.small, &entry.second.large}) {
                for (const auto& bucket : *free_list) {
                    for (const auto& block : bucket.second) {
                        add(block, /*allocated=*/false, /*active=*/false, pool_id);
                    }
                }
            }
        }

        std::vector<MemorySegmentSnapshot> out;
        out.reserve(dev.segments.size());
        for (const auto& entry : dev.segments) {
            const std::unique_ptr<Segment>& segment = entry.second;
            MemorySegmentSnapshot snapshot;
            snapshot.device = segment->device;
            snapshot.address = segment->ptr;
            snapshot.total_size = segment->expandable
                                      ? segment->expandable->mapped_size()
                                      : segment->size;
            snapshot.stream = segment->stream;
            snapshot.is_large = !segment->is_small;
            snapshot.is_expandable = (segment->expandable != nullptr);
            auto pooled = segment_pool.find(segment.get());
            if (pooled != segment_pool.end()) snapshot.pool_id = pooled->second;

            auto found = slices.find(segment.get());
            if (found != slices.end()) {
                auto ordered = found->second;
                std::sort(ordered.begin(), ordered.end(),
                          [](const SliceRef& a, const SliceRef& b) {
                              return reinterpret_cast<uintptr_t>(a.block->ptr) <
                                     reinterpret_cast<uintptr_t>(b.block->ptr);
                          });
                snapshot.blocks.reserve(ordered.size());
                for (const SliceRef& slice : ordered) {
                    MemoryBlockSnapshot block;
                    block.address = slice.block->ptr;
                    block.size = slice.block->size;
                    block.requested_size =
                        slice.allocated ? slice.block->requested_size : 0;
                    block.allocated = slice.allocated;
                    block.active = slice.active;
                    if (slice.allocated) {
                        block.frames = resolveFrames(slice.block->context_stack);
                        snapshot.allocated_size += block.size;
                        snapshot.requested_size += block.requested_size;
                    }
                    if (slice.active) snapshot.active_size += block.size;
                    snapshot.blocks.push_back(block);
                }
            }
            out.push_back(std::move(snapshot));
        }
        return out;
    }

    void emptyCacheDevice(int device) {
        device = normalizeDevice(device);
        if (global_active_captures_.load(std::memory_order_acquire) > 0) return;

        DeviceAllocator& dev = deviceAllocator(device);
        // Step 1: Synchronize pending cross-stream events outside the lock so
        // their blocks return to the free lists and coalesce with neighbors.
        drainPendingSyncUnlocked(dev, device);

        // Step 2: Identify segments that are 100% unoccupied (every block in
        // the segment is currently cached free). Partially-live segments keep
        // their free slices intact so they stay reusable and coalescible.
        std::vector<std::tuple<void*, size_t, int>> segments_to_free;
        {
            std::lock_guard<std::mutex> lock(dev.mutex);
            if (global_active_captures_.load(std::memory_order_acquire) > 0) return;

            std::unordered_map<Segment*, std::vector<std::shared_ptr<Block>>> free_by_seg;
            for (const auto* pmap : {&dev.small, &dev.large}) {
                for (const auto& [size, bucket] : *pmap) {
                    for (const auto& block : bucket) {
                        if (block->segment && block->pool_id == 0) {
                            free_by_seg[block->segment].push_back(block);
                        }
                    }
                }
            }

            for (const auto& [segment, seg_blocks] : free_by_seg) {
                if (segment->expandable) {
                    // Expandable VMM segment: unmap every complete physical
                    // chunk inside each free block even when other slices of
                    // the same segment are still live.
                    const size_t chunk_sz = segment->expandable->chunk_size();
                    const StatPool pool_idx =
                        segment->is_small ? kStatSmall : kStatLarge;
                    for (const auto& block : seg_blocks) {
                        if (block->size < chunk_sz) continue;
                        const uintptr_t blk_start =
                            reinterpret_cast<uintptr_t>(block->ptr);
                        const size_t blk_size = block->size;
                        const auto unmapped =
                            segment->expandable->unmapInterior(blk_start, blk_size);
                        if (unmapped.size == 0) continue;

                        eraseCachedLocked(dev, block);
                        if (segment->block_count > 0) segment->block_count--;

                        addUnmappedRange(*segment, unmapped.ptr, unmapped.size);
                        segment->size = segment->expandable->mapped_size();

                        dev.stats.reserved_bytes[kStatAll].decrease(unmapped.size);
                        dev.stats.reserved_bytes[pool_idx].decrease(unmapped.size);
                        dev.stats.num_device_free++;
                        memhist::record_segment_unmap(
                            reinterpret_cast<void*>(unmapped.ptr), unmapped.size,
                            segment->device, segment->stream, 0);

                        const size_t before_sz = unmapped.ptr - blk_start;
                        if (before_sz > 0) {
                            auto before_blk = std::make_shared<Block>();
                            before_blk->ptr = reinterpret_cast<void*>(blk_start);
                            before_blk->size = before_sz;
                            before_blk->device = segment->device;
                            before_blk->segment = segment;
                            before_blk->offset =
                                blk_start - segment->expandable->base_addr();
                            before_blk->allocation_stream = block->allocation_stream;
                            segment->block_count++;
                            insertCachedLocked(dev, before_blk);
                        }
                        const uintptr_t after_start = unmapped.ptr + unmapped.size;
                        const size_t after_sz = (blk_start + blk_size) - after_start;
                        if (after_sz > 0) {
                            auto after_blk = std::make_shared<Block>();
                            after_blk->ptr = reinterpret_cast<void*>(after_start);
                            after_blk->size = after_sz;
                            after_blk->device = segment->device;
                            after_blk->segment = segment;
                            after_blk->offset =
                                after_start - segment->expandable->base_addr();
                            after_blk->allocation_stream = block->allocation_stream;
                            segment->block_count++;
                            insertCachedLocked(dev, after_blk);
                        }
                    }
                    if (segment->block_count == 0 &&
                        segment->expandable->mapped_size() == 0) {
                        auto seg_it = dev.segments.find(segment->ptr);
                        if (seg_it != dev.segments.end()) {
                            dev.expandable_segments.erase(
                                std::remove(dev.expandable_segments.begin(),
                                            dev.expandable_segments.end(),
                                            segment),
                                dev.expandable_segments.end());
                            dev.stats.segment[kStatAll].decrease(1);
                            dev.stats.segment[pool_idx].decrease(1);
                            dev.segments.erase(seg_it);
                        }
                    }
                    continue;
                }

                if (seg_blocks.size() != segment->block_count) continue;
                for (const auto& block : seg_blocks) {
                    eraseCachedLocked(dev, block);
                }
                auto seg_it = dev.segments.find(segment->ptr);
                if (seg_it == dev.segments.end()) continue;
                memhist::record_segment_free(segment->ptr, segment->size,
                                             segment->device, 0);
                segments_to_free.emplace_back(segment->ptr, segment->size,
                                              segment->device);
                const StatPool pool_idx = segment->is_small ? kStatSmall : kStatLarge;
                dev.stats.segment[kStatAll].decrease(1);
                dev.stats.segment[pool_idx].decrease(1);
                dev.stats.reserved_bytes[kStatAll].decrease(segment->size);
                dev.stats.reserved_bytes[pool_idx].decrease(segment->size);
                dev.stats.num_device_free++;
                dev.segments.erase(seg_it);
            }
        }

        // Step 3: Release segments to CUDA outside the device lock.
        freeSegmentsUnlocked(segments_to_free);
    }

    mutable std::once_flag init_flag_;
    mutable std::vector<std::unique_ptr<DeviceAllocator>> devices_;
    mutable std::mutex pool_registry_mutex_;
    std::unordered_map<uint64_t, int> pool_to_device_;
    std::atomic<uint64_t> next_pool_id_{1};
    std::atomic<int> global_active_captures_{0};
};

class PinnedAllocatorState {
public:
    static PinnedAllocatorState& instance() {
        // See AllocatorState::instance(): pinned buffers can also outlive the
        // Python module during interpreter shutdown.
        static auto* state = new PinnedAllocatorState();
        return *state;
    }

    std::shared_ptr<PinnedBlock> allocate(size_t nbytes) {
        const size_t rounded = roundPinned(nbytes);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reclaimCompletedLocked();
            auto it = cache_.lower_bound(rounded);
            if (it != cache_.end()) {
                auto block = it->second.back();
                it->second.pop_back();
                if (it->second.empty()) cache_.erase(it);
                activateLocked(block);
                return block;
            }
        }

        void* ptr = nullptr;
        checkCuda(cudaHostAlloc(&ptr, rounded, cudaHostAllocPortable), "cudaHostAlloc");
        auto block = std::make_shared<PinnedBlock>();
        block->ptr = ptr;
        block->size = rounded;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            activateLocked(block);
        }
        return block;
    }

    void release(const std::shared_ptr<PinnedBlock>& block) noexcept {
        if (!block || !block->ptr) return;
        try {
            std::vector<PinnedStream> streams;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = live_.find(block->ptr);
                if (it == live_.end()) return;
                live_.erase(it);
                streams.swap(block->streams);
            }

            bool event_failure = false;
            for (const auto& recorded : streams) {
                CUDAGuard guard(recorded.device);
                cudaEvent_t event = nullptr;
                cudaError_t error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                if (error == cudaSuccess) error = cudaEventRecord(event, recorded.stream);
                if (error != cudaSuccess) {
                    if (event) (void)cudaEventDestroy(event);
                    (void)cudaGetLastError();
                    event_failure = true;
                    break;
                }
                block->events.push_back({event, recorded.device});
            }

            if (event_failure) {
                for (const auto& event : block->events) {
                    CUDAGuard guard(event.device);
                    (void)cudaEventDestroy(event.event);
                }
                block->events.clear();
                std::unordered_set<int> devices;
                for (const auto& recorded : streams) devices.insert(recorded.device);
                for (int device : devices) {
                    CUDAGuard guard(device);
                    if (cudaDeviceSynchronize() != cudaSuccess) return;
                }
            }

            std::lock_guard<std::mutex> lock(mutex_);
            if (block->events.empty()) {
                cache_[block->size].push_back(block);
            } else {
                pending_.push_back(block);
            }
        } catch (...) {
            // A shutdown-time CUDA failure may leak one host block, but it
            // must never cause early reuse or throw from a DataPtr deleter.
        }
    }

    void record(void* ptr, const CUDAStream& stream) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = live_.find(ptr);
        if (it == live_.end()) return;
        auto& streams = it->second->streams;
        auto duplicate = std::find_if(streams.begin(), streams.end(), [&](const auto& item) {
            return item.device == stream.device_index() && item.stream == stream.stream();
        });
        if (duplicate == streams.end()) {
            streams.push_back({stream.stream(), stream.device_index()});
        }
    }

private:
    static size_t roundPinned(size_t nbytes) {
        constexpr size_t quantum = 512;
        return ((nbytes + quantum - 1) / quantum) * quantum;
    }

    void activateLocked(const std::shared_ptr<PinnedBlock>& block) {
        block->streams.clear();
        block->events.clear();
        live_[block->ptr] = block;
    }

    void reclaimCompletedLocked() {
        size_t output = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            auto& block = pending_[i];
            bool ready = true;
            for (const auto& event : block->events) {
                CUDAGuard guard(event.device);
                cudaError_t error = cudaEventQuery(event.event);
                if (error == cudaErrorNotReady) {
                    (void)cudaGetLastError();
                    ready = false;
                    break;
                }
                if (error != cudaSuccess) {
                    (void)cudaGetLastError();
                    ready = false;
                    break;
                }
            }
            if (ready) {
                for (const auto& event : block->events) {
                    CUDAGuard guard(event.device);
                    checkCuda(cudaEventDestroy(event.event), "cudaEventDestroy");
                }
                block->events.clear();
                cache_[block->size].push_back(block);
            } else {
                pending_[output++] = block;
            }
        }
        pending_.resize(output);
    }

    std::mutex mutex_;
    std::map<size_t, std::vector<std::shared_ptr<PinnedBlock>>> cache_;
    std::vector<std::shared_ptr<PinnedBlock>> pending_;
    std::unordered_map<void*, std::shared_ptr<PinnedBlock>> live_;

public:
    // Raw-pointer entry point for DataPtr's function-pointer deleter.
    void releaseRaw(PinnedBlock* raw) noexcept {
        if (!raw) return;
        std::shared_ptr<PinnedBlock> block;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = live_.find(raw->ptr);
            if (it == live_.end()) return;
            block = it->second;
        }
        release(block);
    }
};

} // namespace

size_t memory_allocated(int device) {
    return AllocatorState::instance().allocated(device);
}

size_t memory_reserved(int device) {
    return AllocatorState::instance().reserved(device);
}

size_t max_memory_allocated(int device) {
    return AllocatorState::instance().maxAllocated(device);
}

size_t max_memory_reserved(int device) {
    return AllocatorState::instance().maxReserved(device);
}

void reset_peak_memory_stats(int device) {
    AllocatorState::instance().resetPeaks(device);
}

void reset_accumulated_memory_stats(int device) {
    AllocatorState::instance().resetAccumulated(device);
}

void set_per_process_memory_fraction(double fraction, int device) {
    AllocatorState::instance().setMemoryFraction(fraction, device);
}

double get_per_process_memory_fraction(int device) {
    return AllocatorState::instance().getMemoryFraction(device);
}

void set_allocator_settings(const std::string& env) {
    AllocatorConfig::instance().parseArgs(env);
}

void empty_cache() {
    AllocatorState::instance().emptyCache();
}

void recordStream(void* base_ptr, const CUDAStream& stream) {
    AllocatorState::instance().record(base_ptr, stream);
}

void recordPinnedStream(void* base_ptr, const CUDAStream& stream) {
    PinnedAllocatorState::instance().record(base_ptr, stream);
}

bool isCapturing() {
    return AllocatorState::instance().isCapturing();
}

uint64_t graph_pool_handle() {
    return AllocatorState::instance().newGraphPoolId();
}

uint64_t beginAllocateToPool(int device, const CUDAStream& stream,
                             uint64_t requested_pool_id) {
    device = device < 0 ? currentDevice() : device;
    return AllocatorState::instance().beginGraphCapture(device, stream,
                                                        requested_pool_id);
}

void endAllocateToPool(uint64_t pool_id) {
    AllocatorState::instance().endGraphCapture(pool_id);
}

void routeStreamToPool(int device, const CUDAStream& stream, uint64_t pool_id) {
    AllocatorState::instance().routeStreamToGraphPool(device, stream, pool_id);
}

void unrouteStreamFromPool(const CUDAStream& stream) {
    AllocatorState::instance().unrouteStreamFromGraphPool(stream);
}

void releasePool(uint64_t pool_id) {
    AllocatorState::instance().releaseGraphPool(pool_id);
}

std::unordered_map<std::string, uint64_t> memory_stats(int device) {
    return AllocatorState::instance().memoryStatsSnapshot(device);
}

std::vector<MemorySegmentSnapshot> memory_snapshot(int device) {
    return AllocatorState::instance().memorySnapshot(device);
}

std::vector<MemoryFrame> memory_allocation_frames(void* address) {
    return AllocatorState::instance().allocationFrames(address);
}

void annotate_allocation(void* address, const std::string& metadata) {
    AllocatorState::instance().annotateBlock(address, metadata);
}

// ---------------------------------------------------------------------------
// CUDAPluggableAllocator & CUDAMemPool
// ---------------------------------------------------------------------------

namespace {

struct PluggableAllocCtx {
    std::shared_ptr<CUDAPluggableAllocator> allocator;
    void* ptr = nullptr;
};

void pluggableReleaseCtx(void* raw) noexcept {
    if (!raw) return;
    auto* ctx = static_cast<PluggableAllocCtx*>(raw);
    if (ctx->allocator && ctx->ptr) {
        ctx->allocator->freePtr(ctx->ptr);
    }
    delete ctx;
}

}  // namespace

CUDAPluggableAllocator::CUDAPluggableAllocator(AllocFn alloc_fn, FreeFn free_fn)
    : alloc_fn_(std::move(alloc_fn)), free_fn_(std::move(free_fn)) {
    TP_CHECK(static_cast<bool>(alloc_fn_),
             "CUDAPluggableAllocator requires a non-null alloc function");
    TP_CHECK(static_cast<bool>(free_fn_),
             "CUDAPluggableAllocator requires a non-null free function");
}

std::shared_ptr<CUDAPluggableAllocator>
CUDAPluggableAllocator::createFromPointers(uintptr_t alloc_fn_ptr,
                                           uintptr_t free_fn_ptr) {
    TP_CHECK(alloc_fn_ptr != 0,
             "CUDAPluggableAllocator: alloc_fn pointer must be non-null");
    TP_CHECK(free_fn_ptr != 0,
             "CUDAPluggableAllocator: free_fn pointer must be non-null");
    using RawAllocFn = void* (*)(size_t, int, cudaStream_t);
    using RawFreeFn = void (*)(void*, size_t, int, cudaStream_t);
    auto raw_alloc = reinterpret_cast<RawAllocFn>(alloc_fn_ptr);
    auto raw_free = reinterpret_cast<RawFreeFn>(free_fn_ptr);
    return std::make_shared<CUDAPluggableAllocator>(
        [raw_alloc](size_t size, int device, cudaStream_t stream) -> void* {
            return raw_alloc(size, device, stream);
        },
        [raw_free](void* ptr, size_t size, int device, cudaStream_t stream) {
            raw_free(ptr, size, device, stream);
        });
}

void CUDAPluggableAllocator::set_init_fn(InitFn fn) { init_fn_ = std::move(fn); }
void CUDAPluggableAllocator::set_reset_fn(ResetFn fn) { reset_fn_ = std::move(fn); }
void CUDAPluggableAllocator::set_memory_fraction_fn(MemoryFractionFn fn) {
    memory_fraction_fn_ = std::move(fn);
}
void CUDAPluggableAllocator::set_base_alloc_fn(BaseAllocFn fn) {
    base_alloc_fn_ = std::move(fn);
}
void CUDAPluggableAllocator::set_record_stream_fn(RecordStreamFn fn) {
    record_stream_fn_ = std::move(fn);
}
void CUDAPluggableAllocator::set_begin_allocate_to_pool_fn(BeginPoolFn fn) {
    begin_pool_fn_ = std::move(fn);
}
void CUDAPluggableAllocator::set_end_allocate_to_pool_fn(EndPoolFn fn) {
    end_pool_fn_ = std::move(fn);
}
void CUDAPluggableAllocator::set_release_pool_fn(ReleasePoolFn fn) {
    release_pool_fn_ = std::move(fn);
}

void CUDAPluggableAllocator::init(int device_count) {
    if (init_fn_) init_fn_(device_count);
    initialized_.store(true, std::memory_order_release);
}

bool CUDAPluggableAllocator::initialized() const {
    return initialized_.load(std::memory_order_acquire);
}

void CUDAPluggableAllocator::setMemoryFraction(double fraction, int device) {
    if (memory_fraction_fn_) memory_fraction_fn_(fraction, device);
}

void* CUDAPluggableAllocator::getBaseAllocation(void* ptr, size_t* size) {
    if (base_alloc_fn_) return base_alloc_fn_(ptr, size);
    return ptr;
}

void CUDAPluggableAllocator::recordStream(void* ptr, cudaStream_t stream) {
    if (record_stream_fn_) record_stream_fn_(ptr, stream);
}

void CUDAPluggableAllocator::beginAllocateToPool(int device, uint64_t pool_id) {
    if (begin_pool_fn_) begin_pool_fn_(device, pool_id);
}

void CUDAPluggableAllocator::endAllocateToPool(int device, uint64_t pool_id) {
    if (end_pool_fn_) end_pool_fn_(device, pool_id);
}

void CUDAPluggableAllocator::releasePool(int device, uint64_t pool_id) {
    if (release_pool_fn_) release_pool_fn_(device, pool_id);
}

void CUDAPluggableAllocator::emptyCache() {
    if (reset_fn_) reset_fn_();
}

DataPtr CUDAPluggableAllocator::allocate(size_t nbytes, int device,
                                         cudaStream_t stream) {
    if (nbytes == 0) {
        return DataPtr(nullptr, nullptr, Device(DeviceType::CUDA, device));
    }
    CUDAGuard guard(device);
    void* ptr = alloc_fn_(nbytes, device, stream);
    TP_CHECK(ptr != nullptr,
             "CUDAPluggableAllocator alloc_fn returned nullptr for ", nbytes,
             " bytes on cuda:", device);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        metadata_[ptr] = PluggableAllocationMetadata{nbytes, device, stream};
    }
    prof::mem_record_alloc(ptr, static_cast<int64_t>(nbytes), /*cuda=*/true,
                           static_cast<int32_t>(device),
                           reinterpret_cast<int64_t>(stream));
    auto* ctx = new PluggableAllocCtx{shared_from_this(), ptr};
    return DataPtr(ptr, ctx, &pluggableReleaseCtx,
                   Device(DeviceType::CUDA, device));
}

void CUDAPluggableAllocator::freePtr(void* ptr) noexcept {
    if (!ptr) return;
    PluggableAllocationMetadata meta;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = metadata_.find(ptr);
        if (it != metadata_.end()) {
            meta = it->second;
            metadata_.erase(it);
            found = true;
        }
    }
    if (!found) return;
    try {
        prof::mem_record_free(ptr, static_cast<int64_t>(meta.size),
                              /*cuda=*/true, static_cast<int32_t>(meta.device),
                              reinterpret_cast<int64_t>(meta.stream));
        CUDAGuard guard(meta.device);
        free_fn_(ptr, meta.size, meta.device, meta.stream);
    } catch (...) {
        // Deleters must remain noexcept.
    }
}

void changeCurrentCUDAAllocator(
    std::shared_ptr<CUDAPluggableAllocator> allocator) {
    TP_CHECK(allocator != nullptr,
             "change_current_allocator: allocator must not be None");
    auto& state = GlobalCustomAllocatorState::instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.initialized.load(std::memory_order_acquire)) {
        TP_THROW(RuntimeError,
                 "Can't swap an already initialized CUDA allocator");
    }
    state.allocator = std::move(allocator);
    state.allocator->init(deviceCount());
}

std::shared_ptr<CUDAPluggableAllocator> getCurrentCUDAPluggableAllocator() {
    auto& state = GlobalCustomAllocatorState::instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.allocator;
}

std::string getCUDAAllocatorBackend() {
    auto& state = GlobalCustomAllocatorState::instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.allocator ? "pluggable" : "native";
}

uint64_t createOrIncrefPool(
    int device,
    uint64_t pool_id,
    std::shared_ptr<CUDAPluggableAllocator> allocator,
    bool use_on_oom,
    bool no_split) {
    return AllocatorState::instance().createOrIncrefPool(
        device, pool_id, std::move(allocator), use_on_oom, no_split);
}

int getPoolUseCount(int device, uint64_t pool_id) {
    return AllocatorState::instance().getPoolUseCount(device, pool_id);
}

void setPoolUseOnOOM(int device, uint64_t pool_id, bool use_on_oom) {
    AllocatorState::instance().setPoolUseOnOOM(device, pool_id, use_on_oom);
}

void setPoolNoSplit(int device, uint64_t pool_id) {
    AllocatorState::instance().setPoolNoSplit(device, pool_id);
}

void beginAllocateCurrentThreadToPool(int device, uint64_t pool_id) {
    AllocatorState::instance().beginAllocateCurrentThreadToPool(device, pool_id);
}

void endAllocateCurrentThreadToPool(int device, uint64_t pool_id) {
    AllocatorState::instance().endAllocateCurrentThreadToPool(device, pool_id);
}

void releaseMemPool(int device, uint64_t pool_id) {
    AllocatorState::instance().releaseMemPool(device, pool_id);
}

void emptyPoolCache(int device, uint64_t pool_id) {
    AllocatorState::instance().emptyPoolCache(device, pool_id);
}

CUDAMemPool::CUDAMemPool(
    std::shared_ptr<CUDAPluggableAllocator> allocator,
    bool is_user_created,
    bool use_on_oom,
    bool no_split,
    int device)
    : is_user_created_(is_user_created),
      device_(device < 0 ? currentDevice() : device),
      allocator_(allocator) {
    pool_id_ = createOrIncrefPool(
        device_, /*pool_id=*/0, std::move(allocator), use_on_oom, no_split);
}

CUDAMemPool::~CUDAMemPool() {
    if (pool_id_ == 0) return;
    try {
        setPoolUseOnOOM(device_, pool_id_, false);
        releaseMemPool(device_, pool_id_);
        emptyPoolCache(device_, pool_id_);
    } catch (...) {
        // Destructors must remain noexcept.
    }
}

int CUDAMemPool::use_count() const {
    return getPoolUseCount(device_, pool_id_);
}

} // namespace tensorplay::cuda

namespace {

// Capture-less deleter for device blocks: recovers the owning shared_ptr from
// the allocator's live-block map (the state singleton is deliberately leaked).
void cudaReleaseBlockCtx(void* ctx) noexcept {
    if (!ctx) return;
    cuda::AllocatorState::instance().releaseRaw(static_cast<cuda::Block*>(ctx));
}



class CUDAAllocator : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::CUDA, cuda::currentDevice()));
    }

    DataPtr allocate(size_t nbytes, const Device& requested_device) const override {
        if (!requested_device.is_cuda()) {
            TP_THROW(ValueError, "CUDAAllocator received a non-CUDA device");
        }
        const int device = requested_device.index() < 0
            ? cuda::currentDevice()
            : static_cast<int>(requested_device.index());
        if (nbytes == 0) {
            return DataPtr(nullptr, nullptr, Device(DeviceType::CUDA, device));
        }
        cuda::GlobalCustomAllocatorState::instance().initialized.store(
            true, std::memory_order_release);
        const cudaStream_t stream = cuda::getCurrentCUDAStream(device).stream();
        // Per-pool custom allocator takes precedence when active on this thread
        // or capturing stream.
        if (auto pool_alloc =
                cuda::AllocatorState::instance().activePoolCustomAllocator(
                    device, stream)) {
            return pool_alloc->allocate(nbytes, device, stream);
        }
        // Global pluggable allocator (set via change_current_allocator).
        if (auto global_alloc = cuda::getCurrentCUDAPluggableAllocator()) {
            return global_alloc->allocate(nbytes, device, stream);
        }
        auto block = cuda::AllocatorState::instance().allocate(nbytes, device);
        // Allocator-level memory capture (profile_memory sessions).  The
        // allocation stream groups the event with the op that produced it.
        prof::mem_record_alloc(
            block->ptr, static_cast<int64_t>(nbytes), /*cuda=*/true,
            static_cast<int32_t>(device),
            reinterpret_cast<int64_t>(block->allocation_stream));
        return DataPtr(
            block->ptr,
            block.get(),
            &cudaReleaseBlockCtx,
            Device(DeviceType::CUDA, device));
    }
};

// Capture-less deleter: recovers the owning shared_ptr from the allocator's
// live-block map (the state singleton is deliberately leaked).
void releasePinnedBlockCtx(void* ctx) noexcept {
    if (!ctx) return;
    cuda::PinnedAllocatorState::instance().releaseRaw(static_cast<cuda::PinnedBlock*>(ctx));
}

class PinnedMemoryAllocator : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        if (nbytes == 0) {
            return DataPtr(nullptr, nullptr, Device(DeviceType::CPU));
        }
        auto block = cuda::PinnedAllocatorState::instance().allocate(nbytes);
        return DataPtr(
            block->ptr,
            block.get(),
            &releasePinnedBlockCtx,
            Device(DeviceType::CPU));
    }
};

} // namespace

Allocator* getCUDAAllocator() {
    static auto* allocator = new CUDAAllocator();
    return allocator;
}

Allocator* getPinnedMemoryAllocator() {
    static auto* allocator = new PinnedMemoryAllocator();
    return allocator;
}

} // namespace tensorplay
