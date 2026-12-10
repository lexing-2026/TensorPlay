#pragma once

// ProcessGroupNCCL: communicator lifecycle, async error / watchdog support,
// zero-copy buffer registration, communicator splitting, flight recording,
// and collectives on raw device buffers.

#include "CUDAMemPool.h"
#include "CUDARuntime.h"
#include "DType.h"
#include "Macros.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tensorplay {
namespace nccl {

using Comm = void*;

static constexpr int kUniqueIdBytes = 128;

enum class ReduceOp : int {
    Sum = 0,
    Avg = 1,
    Prod = 2,
    Min = 3,
    Max = 4,
};

// Returns true when NCCL/RCCL support was compiled in.
P10_API bool available();

// NCCL/RCCL runtime version string "maj.min.rev".
P10_API const char* version();

P10_API void getUniqueId(uint8_t* out128);

P10_API Comm commInitRank(int rank, int world_size, const uint8_t* uid128);
P10_API Comm commInitRankConfig(int rank, int world_size, const uint8_t* uid128,
                                bool blocking = true, int split_share = 0,
                                int min_ctas = -1, int max_ctas = -1);
P10_API Comm commSplit(Comm parent, int color, int key, bool blocking = true,
                       int split_share = 1);
P10_API void commFinalize(Comm comm);
P10_API void commDestroy(Comm comm);
P10_API void commAbort(Comm comm);
P10_API int commCount(Comm comm);
P10_API int commUserRank(Comm comm);

// Async error inspection and error-code formatting.
// Returns 0 on ncclSuccess, non-zero NCCL status code otherwise.
P10_API int commGetAsyncError(Comm comm);
P10_API bool isInProgressCode(int result_code);
P10_API std::string errorString(int result_code);
P10_API void checkAsyncError(Comm comm);

#ifdef USE_CUDA
// Polls `event` until completion while monitoring `comm` for async errors and
// enforcing `timeout_ms` (<= 0 disables timeout). Throws RuntimeError on async
// NCCL error or timeout (aborting `comm` when `abort_on_timeout` is true).
P10_API bool waitEventWithWatchdog(const cuda::CUDAEvent& event, Comm comm,
                                   int64_t timeout_ms,
                                   bool abort_on_timeout = true,
                                   uint64_t trace_seq_id = 0);
#endif

// User buffer registration for zero-copy collectives (NCCL >= 2.19).
P10_API void* commRegister(Comm comm, void* ptr, size_t size);
P10_API void commDeregister(Comm comm, void* reg_handle);

// Symmetric / NCCL-registered memory allocation (ncclMemAlloc / ncclMemFree).
P10_API void* memAlloc(size_t size);
P10_API void memFree(void* ptr);

#ifdef USE_CUDA
// Returns a CUDAPluggableAllocator backed by ncclMemAlloc / ncclMemFree so it
// can be attached directly to a CUDA MemPool for zero-copy collectives.
P10_API std::shared_ptr<cuda::CUDAPluggableAllocator> createNcclMemAllocator();
#endif

// C++ ring-buffer flight recorder for collective lifecycle tracing and
// post-mortem timeout/error diagnostics.
P10_API void setFlightRecorderEnabled(size_t max_entries);
P10_API bool isFlightRecorderEnabled();
P10_API uint64_t recordCollectiveStart(const std::string& pg_name,
                                       const std::string& collective,
                                       Comm comm, int device, int64_t numel,
                                       int dtype);
P10_API void recordCollectiveEnd(uint64_t seq_id,
                                 const std::string& state = "completed");
P10_API std::string dumpFlightRecorderJson(bool only_active = false);
P10_API void clearFlightRecorder();

// All collectives enqueue on `stream` and return once enqueued (async).
P10_API void allReduce(void* buffer, size_t count, DType dtype, ReduceOp op,
                       Comm comm, void* stream);
P10_API void broadcast(void* buffer, size_t count, DType dtype, int root,
                       Comm comm, void* stream);
P10_API void reduce(void* buffer, size_t count, DType dtype, ReduceOp op,
                    int root, Comm comm, void* stream);
P10_API void allGather(void* sendbuff, void* recvbuff, size_t count,
                       DType dtype, Comm comm, void* stream);
P10_API void reduceScatter(void* sendbuff, void* recvbuff, size_t count,
                           DType dtype, ReduceOp op, Comm comm, void* stream);
// `recvbuff` may be null on non-root ranks; `sendbuff` may be null off root.
P10_API void gather(const void* sendbuff, void* recvbuff, size_t count,
                    DType dtype, int root, Comm comm, void* stream);
P10_API void scatter(const void* sendbuff, void* recvbuff, size_t count,
                     DType dtype, int root, Comm comm, void* stream);
P10_API void send(const void* buffer, size_t count, DType dtype, int peer,
                  Comm comm, void* stream);
P10_API void recv(void* buffer, size_t count, DType dtype, int peer,
                  Comm comm, void* stream);

// Bracket multiple p2p ops between a start/end pair so they enqueue as one
// NCCL group.
P10_API void groupStart();
P10_API void groupEnd();

P10_API void allToAllSingleEqualSplit(const void* sendbuff, void* recvbuff,
                                      size_t count_total, DType dtype,
                                      Comm comm, void* stream);
P10_API void allToAllSingleUnequalSplit(
    const void* sendbuff, const size_t* sendcounts, const size_t* senddispls,
    void* recvbuff, const size_t* recvcounts, const size_t* recvdispls,
    size_t element_size, DType dtype, Comm comm, void* stream);

}  // namespace nccl
}  // namespace tensorplay
