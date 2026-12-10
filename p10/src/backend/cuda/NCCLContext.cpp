#include "NCCLContext.h"

#include "Exception.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>

namespace tensorplay {
namespace nccl {
namespace {

struct FlightEntry {
    uint64_t seq_id = 0;
    int64_t time_created_ns = 0;
    int64_t time_completed_ns = 0;
    std::string pg_name;
    std::string collective;
    uint64_t comm_handle = 0;
    int device = -1;
    int64_t numel = 0;
    int dtype = -1;
    std::string state = "scheduled";
};

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

class FlightRecorderState {
public:
    static FlightRecorderState& instance() {
        static auto* state = new FlightRecorderState();
        return *state;
    }

    FlightRecorderState() {
        const char* env = std::getenv("TP_NCCL_TRACE_BUFFER_SIZE");
        if (env != nullptr && env[0] != '\0') {
            long long parsed = std::strtoll(env, nullptr, 10);
            if (parsed > 0) {
                max_entries_.store(static_cast<size_t>(parsed),
                                   std::memory_order_release);
            }
        }
    }

    void setMaxEntries(size_t max_entries) {
        std::lock_guard<std::mutex> lock(mutex_);
        max_entries_.store(max_entries, std::memory_order_release);
        if (max_entries == 0) {
            entries_.clear();
            by_seq_.clear();
        } else {
            trimLocked(max_entries);
        }
    }

    bool enabled() const {
        return max_entries_.load(std::memory_order_acquire) > 0;
    }

    uint64_t recordStart(const std::string& pg_name,
                         const std::string& collective, Comm comm, int device,
                         int64_t numel, int dtype) {
        const size_t limit = max_entries_.load(std::memory_order_acquire);
        if (limit == 0) return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t seq = next_seq_++;
        FlightEntry e;
        e.seq_id = seq;
        e.time_created_ns = steadyNowNs();
        e.pg_name = pg_name;
        e.collective = collective;
        e.comm_handle = reinterpret_cast<uint64_t>(comm);
        e.device = device;
        e.numel = numel;
        e.dtype = dtype;
        e.state = "scheduled";
        entries_.push_back(std::move(e));
        by_seq_[seq] = &entries_.back();
        trimLocked(limit);
        return seq;
    }

    void recordEnd(uint64_t seq_id, const std::string& state) {
        if (seq_id == 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = by_seq_.find(seq_id);
        if (it == by_seq_.end()) return;
        it->second->time_completed_ns = steadyNowNs();
        it->second->state = state;
    }

    std::string dumpJson(bool only_active) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostringstream os;
        os << "{\"version\":\"1.0\",\"entries\":[";
        bool first = true;
        for (const auto& e : entries_) {
            if (only_active && e.state == "completed") continue;
            if (!first) os << ",";
            first = false;
            os << "{\"record_id\":" << e.seq_id
               << ",\"pg_name\":\"" << jsonEscape(e.pg_name) << "\""
               << ",\"collective\":\"" << jsonEscape(e.collective) << "\""
               << ",\"comm\":" << e.comm_handle
               << ",\"device\":" << e.device
               << ",\"numel\":" << e.numel
               << ",\"dtype\":" << e.dtype
               << ",\"time_created_ns\":" << e.time_created_ns
               << ",\"time_completed_ns\":" << e.time_completed_ns
               << ",\"state\":\"" << jsonEscape(e.state) << "\"}";
        }
        os << "]}";
        return os.str();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        by_seq_.clear();
    }

private:
    void trimLocked(size_t limit) {
        while (entries_.size() > limit) {
            by_seq_.erase(entries_.front().seq_id);
            entries_.pop_front();
        }
    }

    mutable std::mutex mutex_;
    std::atomic<size_t> max_entries_{0};
    uint64_t next_seq_ = 1;
    std::deque<FlightEntry> entries_;
    std::unordered_map<uint64_t, FlightEntry*> by_seq_;
};

}  // namespace

void setFlightRecorderEnabled(size_t max_entries) {
    FlightRecorderState::instance().setMaxEntries(max_entries);
}

bool isFlightRecorderEnabled() {
    return FlightRecorderState::instance().enabled();
}

uint64_t recordCollectiveStart(const std::string& pg_name,
                               const std::string& collective, Comm comm,
                               int device, int64_t numel, int dtype) {
    return FlightRecorderState::instance().recordStart(
        pg_name, collective, comm, device, numel, dtype);
}

void recordCollectiveEnd(uint64_t seq_id, const std::string& state) {
    FlightRecorderState::instance().recordEnd(seq_id, state);
}

std::string dumpFlightRecorderJson(bool only_active) {
    return FlightRecorderState::instance().dumpJson(only_active);
}

void clearFlightRecorder() { FlightRecorderState::instance().clear(); }

}  // namespace nccl
}  // namespace tensorplay

#if !defined(USE_NCCL) && !defined(USE_RCCL)

namespace tensorplay {
namespace nccl {

bool available() { return false; }
const char* version() { return ""; }

void getUniqueId(uint8_t*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
Comm commInitRank(int, int, const uint8_t*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
Comm commInitRankConfig(int, int, const uint8_t*, bool, int, int, int) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
Comm commSplit(Comm, int, int, bool, int) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void commFinalize(Comm) {}
void commDestroy(Comm) {}
void commAbort(Comm) {}
int commCount(Comm) { return 0; }
int commUserRank(Comm) { return -1; }
int commGetAsyncError(Comm) { return 0; }
bool isInProgressCode(int) { return false; }
std::string errorString(int) { return "NCCL unavailable"; }
void checkAsyncError(Comm) {}
#ifdef USE_CUDA
bool waitEventWithWatchdog(const cuda::CUDAEvent&, Comm, int64_t, bool,
                           uint64_t) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
#endif
void* commRegister(Comm, void*, size_t) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void commDeregister(Comm, void*) {}
void* memAlloc(size_t) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void memFree(void*) {}
#ifdef USE_CUDA
std::shared_ptr<cuda::CUDAPluggableAllocator> createNcclMemAllocator() {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
#endif

void allReduce(void*, size_t, DType, ReduceOp, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void broadcast(void*, size_t, DType, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void reduce(void*, size_t, DType, ReduceOp, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void allGather(void*, void*, size_t, DType, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void reduceScatter(void*, void*, size_t, DType, ReduceOp, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void gather(const void*, void*, size_t, DType, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void scatter(const void*, void*, size_t, DType, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void send(const void*, size_t, DType, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void recv(void*, size_t, DType, int, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void groupStart() {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void groupEnd() {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void allToAllSingleEqualSplit(const void*, void*, size_t, DType, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}
void allToAllSingleUnequalSplit(const void*, const size_t*, const size_t*,
                                void*, const size_t*, const size_t*, size_t,
                                DType, Comm, void*) {
    TP_THROW(RuntimeError, "TensorPlay was built without collective support");
}

}  // namespace nccl
}  // namespace tensorplay

#else

#ifdef USE_ROCM
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
using CommStream = hipStream_t;
#else
#include <cuda_runtime.h>
#include <nccl.h>
using CommStream = cudaStream_t;
#endif

namespace tensorplay {
namespace nccl {
namespace {

bool isOkOrInProgress(ncclResult_t result) {
    if (result == ncclSuccess) return true;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0)
    if (result == ncclInProgress) return true;
#endif
    return false;
}

void checkNccl(ncclResult_t result, const char* operation) {
    if (!isOkOrInProgress(result)) {
#ifdef USE_RCCL
        const char* library = "RCCL";
#else
        const char* library = "NCCL";
#endif
        TP_THROW(RuntimeError,
                 std::string(library) + " error in " + operation + ": " +
                     ncclGetErrorString(result) + " (result = " +
                     std::to_string(static_cast<int>(result)) + ")");
    }
}

void waitNonBlockingReady(ncclComm_t comm, const char* op) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0)
    ncclResult_t state = ncclInProgress;
    while (state == ncclInProgress) {
        ncclResult_t err = ncclCommGetAsyncError(comm, &state);
        if (err != ncclSuccess) {
            checkNccl(err, op);
        }
        if (state == ncclInProgress) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    checkNccl(state, op);
#else
    (void)comm;
    (void)op;
#endif
}

ncclDataType_t toNcclDType(DType dtype) {
    switch (dtype) {
        case DType::Int8: return ncclInt8;
        case DType::UInt8: return ncclUint8;
        case DType::Int32: return ncclInt32;
        case DType::Int64: return ncclInt64;
        case DType::Float16: return ncclFloat16;
        case DType::Float32: return ncclFloat32;
        case DType::Float64: return ncclFloat64;
        case DType::BFloat16: return ncclBfloat16;
        default:
#ifdef USE_RCCL
            const char* library = "RCCL";
#else
            const char* library = "NCCL";
#endif
            TP_THROW(RuntimeError,
                     std::string(library) + " does not support dtype " +
                         std::to_string(static_cast<int>(dtype)));
    }
}

ncclRedOp_t toNcclRedOp(ReduceOp op) {
    switch (op) {
        case ReduceOp::Sum: return ncclSum;
        case ReduceOp::Prod: return ncclProd;
        case ReduceOp::Max: return ncclMax;
        case ReduceOp::Min: return ncclMin;
        case ReduceOp::Avg: return ncclAvg;
        default:
            TP_THROW(RuntimeError, "Invalid collective reduce op");
    }
}

inline bool shouldSendRecv(size_t count) { return count != 0; }

size_t ncclElemSize(ncclDataType_t type) {
    switch (type) {
        case ncclInt8:
        case ncclUint8: return 1;
        case ncclInt32:
        case ncclUint32: return 4;
        case ncclInt64:
        case ncclUint64: return 8;
        case ncclFloat16:
        case ncclBfloat16: return 2;
        case ncclFloat32: return 4;
        case ncclFloat64: return 8;
        default:
            TP_THROW(RuntimeError, "unsupported collective dtype");
    }
}

void copyDeviceAsync(void* dst, const void* src, size_t bytes,
                     CommStream stream) {
#ifdef USE_ROCM
    hipError_t error = hipMemcpyAsync(dst, src, bytes,
                                      hipMemcpyDeviceToDevice, stream);
    if (error != hipSuccess) {
        TP_THROW(RuntimeError, std::string("hipMemcpyAsync: ") +
                                   hipGetErrorString(error));
    }
#else
    cudaError_t error = cudaMemcpyAsync(dst, src, bytes,
                                        cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, std::string("cudaMemcpyAsync: ") +
                                   cudaGetErrorString(error));
    }
#endif
}

}  // namespace

bool available() { return true; }

const char* version() {
    static std::string value;
    static bool initialized = false;
    if (!initialized) {
        int code = 0;
        checkNccl(ncclGetVersion(&code), "ncclGetVersion");
        const int major_base = code < 2900 ? 1000 : 10000;
        value = std::to_string(code / major_base) + "." +
                std::to_string((code % major_base) / 100) + "." +
                std::to_string(code % 100);
        initialized = true;
    }
    return value.c_str();
}

void getUniqueId(uint8_t* out128) {
    ncclUniqueId uid;
    checkNccl(ncclGetUniqueId(&uid), "ncclGetUniqueId");
    static_assert(sizeof(uid.internal) == kUniqueIdBytes,
                  "unexpected collective id size");
    for (int i = 0; i < kUniqueIdBytes; ++i) out128[i] = uid.internal[i];
}

Comm commInitRank(int rank, int world_size, const uint8_t* uid128) {
    ncclUniqueId uid;
    for (int i = 0; i < kUniqueIdBytes; ++i) uid.internal[i] = uid128[i];
    ncclComm_t comm = nullptr;
    checkNccl(ncclCommInitRank(&comm, world_size, uid, rank),
              "ncclCommInitRank");
    return static_cast<Comm>(comm);
}

Comm commInitRankConfig(int rank, int world_size, const uint8_t* uid128,
                        bool blocking, int split_share, int min_ctas,
                        int max_ctas) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0) && \
    !defined(USE_RCCL)
    ncclUniqueId uid;
    for (int i = 0; i < kUniqueIdBytes; ++i) uid.internal[i] = uid128[i];
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = blocking ? 1 : 0;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 18, 0)
    config.splitShare = split_share;
#else
    (void)split_share;
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 17, 0)
    if (min_ctas > 0) config.minCTAs = min_ctas;
    if (max_ctas > 0) config.maxCTAs = max_ctas;
#else
    (void)min_ctas;
    (void)max_ctas;
#endif
    ncclComm_t comm = nullptr;
    ncclResult_t res =
        ncclCommInitRankConfig(&comm, world_size, uid, rank, &config);
    checkNccl(res, "ncclCommInitRankConfig");
    if (!blocking && comm != nullptr) {
        waitNonBlockingReady(comm, "ncclCommInitRankConfig");
    }
    return static_cast<Comm>(comm);
#else
    (void)blocking;
    (void)split_share;
    (void)min_ctas;
    (void)max_ctas;
    return commInitRank(rank, world_size, uid128);
#endif
}

Comm commSplit(Comm parent, int color, int key, bool blocking,
               int split_share) {
    TP_CHECK(parent != nullptr, "commSplit: parent communicator is null");
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 18, 0) && \
    !defined(USE_RCCL)
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = blocking ? 1 : 0;
    config.splitShare = split_share;
    int nccl_color = color < 0 ? NCCL_SPLIT_NOCOLOR : color;
    ncclComm_t child = nullptr;
    ncclResult_t res = ncclCommSplit(static_cast<ncclComm_t>(parent),
                                     nccl_color, key, &child, &config);
    checkNccl(res, "ncclCommSplit");
    if (!blocking && child != nullptr) {
        waitNonBlockingReady(child, "ncclCommSplit");
    }
    return static_cast<Comm>(child);
#else
    (void)color;
    (void)key;
    (void)blocking;
    (void)split_share;
    TP_THROW(NotImplementedError,
             "commSplit requires NCCL 2.18 or newer");
#endif
}

void commFinalize(Comm comm) {
    if (!comm) return;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0) && \
    !defined(USE_RCCL)
    ncclComm_t c = static_cast<ncclComm_t>(comm);
    ncclResult_t res = ncclCommFinalize(c);
    if (res == ncclInProgress) {
        waitNonBlockingReady(c, "ncclCommFinalize");
    } else {
        checkNccl(res, "ncclCommFinalize");
    }
#endif
}

void commDestroy(Comm comm) {
    if (comm) {
        checkNccl(ncclCommDestroy(static_cast<ncclComm_t>(comm)),
                  "ncclCommDestroy");
    }
}

void commAbort(Comm comm) {
    if (comm) {
        checkNccl(ncclCommAbort(static_cast<ncclComm_t>(comm)),
                  "ncclCommAbort");
    }
}

int commCount(Comm comm) {
    int count = 0;
    checkNccl(ncclCommCount(static_cast<ncclComm_t>(comm), &count),
              "ncclCommCount");
    return count;
}

int commUserRank(Comm comm) {
    int rank = -1;
    checkNccl(ncclCommUserRank(static_cast<ncclComm_t>(comm), &rank),
              "ncclCommUserRank");
    return rank;
}

int commGetAsyncError(Comm comm) {
    if (!comm) return static_cast<int>(ncclSuccess);
    ncclResult_t async_err = ncclSuccess;
    ncclResult_t res =
        ncclCommGetAsyncError(static_cast<ncclComm_t>(comm), &async_err);
    if (res != ncclSuccess) {
        return static_cast<int>(res);
    }
    return static_cast<int>(async_err);
}

bool isInProgressCode(int result_code) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0)
    return result_code == static_cast<int>(ncclInProgress);
#else
    (void)result_code;
    return false;
#endif
}

std::string errorString(int result_code) {
    const char* s = ncclGetErrorString(static_cast<ncclResult_t>(result_code));
    return s ? std::string(s) : std::string("unknown NCCL error");
}

void checkAsyncError(Comm comm) {
    if (!comm) return;
    const int err = commGetAsyncError(comm);
    if (err != static_cast<int>(ncclSuccess) && !isInProgressCode(err)) {
        TP_THROW(RuntimeError,
                 "NCCL communicator async error: " + errorString(err) +
                     " (code=" + std::to_string(err) + ")");
    }
}

bool waitEventWithWatchdog(const cuda::CUDAEvent& event, Comm comm,
                           int64_t timeout_ms, bool abort_on_timeout,
                           uint64_t trace_seq_id) {
    // Fast path: check immediate completion before entering poll loop.
    if (event.query()) {
        checkAsyncError(comm);
        if (trace_seq_id != 0) recordCollectiveEnd(trace_seq_id, "completed");
        return true;
    }

    const auto start = std::chrono::steady_clock::now();
    int64_t sleep_us = 50;
    while (true) {
        if (event.query()) {
            checkAsyncError(comm);
            if (trace_seq_id != 0) {
                recordCollectiveEnd(trace_seq_id, "completed");
            }
            return true;
        }
        if (comm != nullptr) {
            const int async_err = commGetAsyncError(comm);
            if (async_err != static_cast<int>(ncclSuccess) &&
                !isInProgressCode(async_err)) {
                if (trace_seq_id != 0) {
                    recordCollectiveEnd(trace_seq_id, "error");
                }
                if (abort_on_timeout) {
                    (void)ncclCommAbort(static_cast<ncclComm_t>(comm));
                }
                TP_THROW(RuntimeError,
                         "NCCL watchdog detected async error: " +
                             errorString(async_err) + " (code=" +
                             std::to_string(async_err) + ")");
            }
        }
        if (timeout_ms > 0) {
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count();
            if (elapsed_ms >= timeout_ms) {
                if (trace_seq_id != 0) {
                    recordCollectiveEnd(trace_seq_id, "timeout");
                }
                if (abort_on_timeout && comm != nullptr) {
                    (void)ncclCommAbort(static_cast<ncclComm_t>(comm));
                }
                TP_THROW(RuntimeError,
                         "NCCL collective watchdog timed out after " +
                             std::to_string(elapsed_ms) + " ms (limit=" +
                             std::to_string(timeout_ms) + " ms)");
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        if (sleep_us < 1000) sleep_us *= 2;
    }
}

void* commRegister(Comm comm, void* ptr, size_t size) {
    TP_CHECK(comm != nullptr, "commRegister: communicator is null");
    TP_CHECK(ptr != nullptr && size > 0,
             "commRegister: buffer pointer and size must be non-zero");
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 19, 0) && \
    !defined(USE_RCCL)
    void* handle = nullptr;
    checkNccl(ncclCommRegister(static_cast<ncclComm_t>(comm), ptr, size,
                               &handle),
              "ncclCommRegister");
    return handle;
#else
    TP_THROW(NotImplementedError,
             "commRegister requires NCCL 2.19 or newer");
#endif
}

void commDeregister(Comm comm, void* reg_handle) {
    if (!comm || !reg_handle) return;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 19, 0) && \
    !defined(USE_RCCL)
    checkNccl(ncclCommDeregister(static_cast<ncclComm_t>(comm), reg_handle),
              "ncclCommDeregister");
#endif
}

void* memAlloc(size_t size) {
    if (size == 0) return nullptr;
    void* ptr = nullptr;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 19, 0) && \
    !defined(USE_RCCL)
    ncclResult_t res = ncclMemAlloc(&ptr, size);
    if (res == ncclSuccess && ptr != nullptr) {
        return ptr;
    }
    checkNccl(res, "ncclMemAlloc");
    return ptr;
#else
    cuda::checkCuda(cudaMalloc(&ptr, size), "cudaMalloc");
    return ptr;
#endif
}

void memFree(void* ptr) {
    if (!ptr) return;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 19, 0) && \
    !defined(USE_RCCL)
    checkNccl(ncclMemFree(ptr), "ncclMemFree");
#else
    cuda::checkCuda(cudaFree(ptr), "cudaFree");
#endif
}

#ifdef USE_CUDA
std::shared_ptr<cuda::CUDAPluggableAllocator> createNcclMemAllocator() {
    return std::make_shared<cuda::CUDAPluggableAllocator>(
        [](size_t size, int device, cudaStream_t) -> void* {
            cuda::CUDAGuard guard(device);
            return memAlloc(size);
        },
        [](void* ptr, size_t, int device, cudaStream_t) {
            cuda::CUDAGuard guard(device);
            memFree(ptr);
        });
}
#endif

void allReduce(void* buffer, size_t count, DType dtype, ReduceOp op,
               Comm comm, void* stream) {
    checkNccl(ncclAllReduce(buffer, buffer, count, toNcclDType(dtype),
                            toNcclRedOp(op), static_cast<ncclComm_t>(comm),
                            reinterpret_cast<CommStream>(stream)),
              "ncclAllReduce");
}

void broadcast(void* buffer, size_t count, DType dtype, int root,
               Comm comm, void* stream) {
    checkNccl(ncclBroadcast(buffer, buffer, count, toNcclDType(dtype), root,
                            static_cast<ncclComm_t>(comm),
                            reinterpret_cast<CommStream>(stream)),
              "ncclBroadcast");
}

void reduce(void* buffer, size_t count, DType dtype, ReduceOp op, int root,
            Comm comm, void* stream) {
    checkNccl(ncclReduce(buffer, buffer, count, toNcclDType(dtype),
                         toNcclRedOp(op), root, static_cast<ncclComm_t>(comm),
                         reinterpret_cast<CommStream>(stream)),
              "ncclReduce");
}

void allGather(void* sendbuff, void* recvbuff, size_t count, DType dtype,
               Comm comm, void* stream) {
    checkNccl(ncclAllGather(sendbuff, recvbuff, count, toNcclDType(dtype),
                            static_cast<ncclComm_t>(comm),
                            reinterpret_cast<CommStream>(stream)),
              "ncclAllGather");
}

void reduceScatter(void* sendbuff, void* recvbuff, size_t count, DType dtype,
                   ReduceOp op, Comm comm, void* stream) {
    checkNccl(ncclReduceScatter(sendbuff, recvbuff, count, toNcclDType(dtype),
                                toNcclRedOp(op), static_cast<ncclComm_t>(comm),
                                reinterpret_cast<CommStream>(stream)),
              "ncclReduceScatter");
}

void gather(const void* sendbuff, void* recvbuff, size_t count, DType dtype,
            int root, Comm comm, void* stream) {
#ifdef USE_RCCL
    checkNccl(ncclGather(sendbuff, recvbuff, count, toNcclDType(dtype), root,
                         static_cast<ncclComm_t>(comm),
                         reinterpret_cast<CommStream>(stream)),
              "ncclGather");
#else
    ncclComm_t c = static_cast<ncclComm_t>(comm);
    CommStream s = reinterpret_cast<CommStream>(stream);
    int num_ranks = 0;
    int cur_rank = 0;
    checkNccl(ncclCommCount(c, &num_ranks), "ncclCommCount");
    checkNccl(ncclCommUserRank(c, &cur_rank), "ncclCommUserRank");
    auto type = toNcclDType(dtype);
    const size_t esz = ncclElemSize(type);
    char* rbuf = static_cast<char*>(recvbuff);
    checkNccl(ncclGroupStart(), "ncclGroupStart");
    if (cur_rank == root) {
        for (int r = 0; r < num_ranks; ++r) {
            if (r != root) {
                if (shouldSendRecv(count)) {
                    checkNccl(ncclRecv(rbuf + r * count * esz, count, type, r,
                                       c, s),
                              "ncclRecv");
                }
            } else if (count > 0) {
                copyDeviceAsync(
                    rbuf + static_cast<size_t>(root) * count * esz, sendbuff,
                    count * esz, s);
            }
        }
    } else if (shouldSendRecv(count)) {
        checkNccl(ncclSend(sendbuff, count, type, root, c, s), "ncclSend");
    }
    checkNccl(ncclGroupEnd(), "ncclGroupEnd");
#endif
}

void scatter(const void* sendbuff, void* recvbuff, size_t count, DType dtype,
             int root, Comm comm, void* stream) {
#ifdef USE_RCCL
    checkNccl(ncclScatter(sendbuff, recvbuff, count, toNcclDType(dtype), root,
                          static_cast<ncclComm_t>(comm),
                          reinterpret_cast<CommStream>(stream)),
              "ncclScatter");
#else
    ncclComm_t c = static_cast<ncclComm_t>(comm);
    CommStream s = reinterpret_cast<CommStream>(stream);
    int num_ranks = 0;
    int cur_rank = 0;
    checkNccl(ncclCommCount(c, &num_ranks), "ncclCommCount");
    checkNccl(ncclCommUserRank(c, &cur_rank), "ncclCommUserRank");
    auto type = toNcclDType(dtype);
    const size_t esz = ncclElemSize(type);
    char* rbuf = static_cast<char*>(recvbuff);
    const char* sbuf = static_cast<const char*>(sendbuff);
    checkNccl(ncclGroupStart(), "ncclGroupStart");
    if (cur_rank == root) {
        for (int r = 0; r < num_ranks; ++r) {
            if (r != root) {
                if (shouldSendRecv(count)) {
                    checkNccl(ncclSend(sbuf + r * count * esz, count, type, r,
                                       c, s),
                              "ncclSend");
                }
            } else if (count > 0) {
                copyDeviceAsync(
                    rbuf, sbuf + static_cast<size_t>(root) * count * esz,
                    count * esz, s);
            }
        }
    } else if (shouldSendRecv(count)) {
        checkNccl(ncclRecv(rbuf, count, type, root, c, s), "ncclRecv");
    }
    checkNccl(ncclGroupEnd(), "ncclGroupEnd");
#endif
}

void send(const void* buffer, size_t count, DType dtype, int peer,
          Comm comm, void* stream) {
    checkNccl(ncclSend(buffer, count, toNcclDType(dtype), peer,
                       static_cast<ncclComm_t>(comm),
                       reinterpret_cast<CommStream>(stream)),
              "ncclSend");
}

void recv(void* buffer, size_t count, DType dtype, int peer,
          Comm comm, void* stream) {
    checkNccl(ncclRecv(buffer, count, toNcclDType(dtype), peer,
                       static_cast<ncclComm_t>(comm),
                       reinterpret_cast<CommStream>(stream)),
              "ncclRecv");
}

void groupStart() { checkNccl(ncclGroupStart(), "ncclGroupStart"); }
void groupEnd() { checkNccl(ncclGroupEnd(), "ncclGroupEnd"); }

void allToAllSingleEqualSplit(const void* sendbuff, void* recvbuff,
                              size_t count_total, DType dtype, Comm comm,
                              void* stream) {
    int num_ranks = 0;
    checkNccl(ncclCommCount(static_cast<ncclComm_t>(comm), &num_ranks),
              "ncclCommCount");
    if (num_ranks <= 0) {
        TP_THROW(RuntimeError, "collective communicator has no ranks");
    }
    if (count_total % static_cast<size_t>(num_ranks) != 0) {
        TP_THROW(RuntimeError,
                 "all_to_all_single with equal splits requires the input to be "
                 "evenly divisible by world size");
    }
    const size_t count = count_total / static_cast<size_t>(num_ranks);
#ifdef USE_RCCL
    checkNccl(ncclAllToAll(sendbuff, recvbuff, count, toNcclDType(dtype),
                           static_cast<ncclComm_t>(comm),
                           reinterpret_cast<CommStream>(stream)),
              "ncclAllToAll");
#else
#if defined(NCCL_ALLTOALL_SUPPORTED) || \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    checkNccl(ncclAlltoAll(sendbuff, recvbuff, count, toNcclDType(dtype),
                           static_cast<ncclComm_t>(comm),
                           reinterpret_cast<CommStream>(stream)),
              "ncclAlltoAll");
#else
    auto type = toNcclDType(dtype);
    const size_t rankdiff = count * ncclElemSize(type);
    const char* sbuf = static_cast<const char*>(sendbuff);
    char* rbuf = static_cast<char*>(recvbuff);
    CommStream s = reinterpret_cast<CommStream>(stream);
    checkNccl(ncclGroupStart(), "ncclGroupStart");
    for (int r = 0; r < num_ranks; ++r) {
        if (shouldSendRecv(count)) {
            checkNccl(ncclSend(sbuf + r * rankdiff, count, type, r,
                               static_cast<ncclComm_t>(comm), s),
                      "ncclSend");
            checkNccl(ncclRecv(rbuf + r * rankdiff, count, type, r,
                               static_cast<ncclComm_t>(comm), s),
                      "ncclRecv");
        }
    }
    checkNccl(ncclGroupEnd(), "ncclGroupEnd");
#endif
#endif
}

void allToAllSingleUnequalSplit(
    const void* sendbuff, const size_t* sendcounts, const size_t* senddispls,
    void* recvbuff, const size_t* recvcounts, const size_t* recvdispls,
    size_t element_size, DType dtype, Comm comm, void* stream) {
#ifdef USE_RCCL
    (void)element_size;
    checkNccl(ncclAllToAllv(
                  sendbuff, sendcounts, senddispls, recvbuff, recvcounts,
                  recvdispls, toNcclDType(dtype),
                  static_cast<ncclComm_t>(comm),
                  reinterpret_cast<CommStream>(stream)),
              "ncclAllToAllv");
#else
    auto type = toNcclDType(dtype);
    ncclComm_t c = static_cast<ncclComm_t>(comm);
    CommStream s = reinterpret_cast<CommStream>(stream);
    int num_ranks = 0;
    checkNccl(ncclCommCount(c, &num_ranks), "ncclCommCount");
    checkNccl(ncclGroupStart(), "ncclGroupStart");
    for (int r = 0; r < num_ranks; ++r) {
        if (shouldSendRecv(sendcounts[r])) {
            checkNccl(ncclSend(
                          static_cast<const char*>(sendbuff) +
                              senddispls[r] * element_size,
                          sendcounts[r], type, r, c, s),
                      "ncclSend");
        }
        if (shouldSendRecv(recvcounts[r])) {
            checkNccl(ncclRecv(
                          static_cast<char*>(recvbuff) +
                              recvdispls[r] * element_size,
                          recvcounts[r], type, r, c, s),
                      "ncclRecv");
        }
    }
    checkNccl(ncclGroupEnd(), "ncclGroupEnd");
#endif
}

}  // namespace nccl
}  // namespace tensorplay

#endif
