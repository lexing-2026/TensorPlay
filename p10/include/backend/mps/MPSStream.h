#pragma once

#include <atomic>
#include <cstdint>
#include <utility>

#include "Device.h"
#include "Macros.h"
#include "Stream.h"
#include "backend/mps/MPSDevice.h"

#ifdef __OBJC__
// Apple framework headers emit deprecation warnings from CarbonCore and
// missing-attribute warnings from MPSGraph on recent macOS SDKs; the
// diagnostics are scoped to the includes and popped immediately.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-property-no-attribute"
#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#pragma clang diagnostic pop
#pragma clang diagnostic pop
typedef MPSCommandBuffer* MPSCommandBuffer_t;
typedef id<MTLCommandQueue> MTLCommandQueue_t;
typedef id<MTLComputeCommandEncoder> MTLComputeCommandEncoder_t;
typedef id<MTLSharedEvent> MTLSharedEvent_t;
typedef id<MTLDevice> MTLDevice_t;
typedef id<MTLBuffer> MTLBuffer_t;
#else
#include <dispatch/dispatch.h>
typedef void* MPSCommandBuffer_t;
typedef void* MPSGraph;
typedef void* MPSGraphExecutionDescriptor;
typedef void* MPSGraphCompilationDescriptor;
typedef void* MTLCommandQueue_t;
typedef void* MTLComputeCommandEncoder_t;
typedef void* MTLSharedEvent_t;
typedef void* MTLDevice_t;
typedef void* MTLBuffer_t;
typedef void* MTLCommandBufferHandler;
typedef void* NSDictionary;
#define nil NULL
#endif

namespace tensorplay {
namespace mps {

//-----------------------------------------------------------------
//  MPSStream
//-----------------------------------------------------------------

enum class SyncType {
  NONE,              // no commit to command buffer
  COMMIT,            // commit and flush the command buffer
  COMMIT_AND_WAIT,   // flush and wait for command buffer execution to finish
  COMMIT_AND_CONTINUE, // commit and continue with a new underlying command buffer
  COMMIT_ADAPTIVE,   // commit adaptively based on available memory
};

class P10_API MPSStream {
 public:
  enum Unchecked { UNCHECKED };

  // Construct a MPSStream from a Stream.  This construction is checked,
  // and will raise an error if the Stream is not, in fact, a MPS stream.
  explicit MPSStream(Stream stream);

  ~MPSStream();

  MTLCommandQueue_t commandQueue() const {
    return _commandQueue;
  }

  dispatch_queue_t queue() const {
    return _serialQueue;
  }

  MPSCommandBuffer_t commandBuffer();
  MTLComputeCommandEncoder_t commandEncoder();
  void endKernelCoalescing();
  void synchronize(SyncType syncType);

  /// Device buffer a kernel can use to report an asynchronous validation
  /// failure; the report is raised by the wait that drains the work. Layout is
  /// [reported, value, dimension size, reserved] as 64-bit words.
  MTLBuffer_t errorBuffer() const {
    return _errorBuffer;
  }

  /// True while this stream holds work that has not been waited on yet, either
  /// still being encoded or already committed. A host read of shared storage
  /// only has to wait when this is set.
  bool hasPendingWork() const {
    return _pendingWork.load(std::memory_order_relaxed);
  }
  void copy(MTLBuffer_t srcBuffer,
            MTLBuffer_t dstBuffer,
            size_t length,
            size_t srcOffset,
            size_t dstOffset,
            SyncType syncType = SyncType::NONE);
  void executeMPSGraph(MPSGraph* mpsGraph,
                       NSDictionary* feeds,
                       NSDictionary* results,
                       SyncType syncType = SyncType::NONE);
  void addCompletedHandler(MTLCommandBufferHandler block);

  /// Get the MPS device index that this stream is associated with.
  int device_index() const {
    return _stream.device_index();
  }

  MTLCommandQueue_t stream() const {
    return _commandQueue;
  }

  MTLDevice_t device() const;

  /// Explicit conversion to Stream.
  Stream unwrap() const {
    return _stream;
  }

 private:
  Stream _stream;
  MTLCommandQueue_t _commandQueue = nil;
  MTLBuffer_t _errorBuffer = nil;
  MPSCommandBuffer_t _commandBuffer = nil;
  MPSCommandBuffer_t _prevCommandBuffer = nil;
  MTLComputeCommandEncoder_t _commandEncoder = nil;
  MPSGraphExecutionDescriptor* _executionDescriptor = nil;
  MPSGraphCompilationDescriptor* _compilationDescriptor = nil;
  dispatch_queue_t _serialQueue = nullptr;
  // CommitAndContinue is enabled by default.
  bool _enableCommitAndContinue = true;
  // Set when a command buffer is created and cleared once a wait has drained
  // the stream; shared storage is only safe to read from the host when clear.
  std::atomic<bool> _pendingWork{false};

  // Use synchronize() to access any of these commit functions outside MPSStream.
  void commit();
  void commitAndWait();
  void commitAndContinue();
  void flush();
  // Raises a failure reported by a kernel, after the work that wrote it has
  // completed. Clears the report so the next wait starts clean.
  void checkError();
};

/**
 * Get the current MPS stream for this thread. Returns the default stream if no
 * other stream has been set with `setCurrentMPSStream()`.
 */
P10_API MPSStream* getCurrentMPSStream();

/**
 * Set the current MPS stream for this thread. Kernels that call
 * `getCurrentMPSStream()` will enqueue their work onto this stream. Passing
 * nullptr sets to the default stream.
 */
P10_API void setCurrentMPSStream(MPSStream* stream);

/**
 * Get the default MPS stream.
 */
P10_API MPSStream* getDefaultMPSStream();

/**
 * Wait until the work queued on the current stream has run.  MPS storage is
 * mapped into the host address space, so a CPU loop that reads or writes a
 * tensor's elements is only sound once no launch still holds that storage.
 * Anything that walks `data_ptr()` instead of dispatching has to call this
 * first.
 */
P10_API void synchronizeHostAccess();

/**
 * Get a stream from the pool. There are 32 streams in the pool which live for
 * the lifetime of a process. The stream returned by this function is chosen
 * in round-robin order. Note: The default stream is not in the pool.
 */
P10_API MPSStream* getStreamFromPool();

/**
 * Resolve a backend-agnostic Stream value to the matching MPSStream. The
 * default stream (id 0) and pool streams (ids 1..32) are recognized; any
 * other id falls back to the default stream.
 */
P10_API MPSStream* getStreamFromStream(const Stream& stream);

/**
 * Synchronize the default stream and any pool streams created so far.
 */
P10_API void synchronizeAllMPSStreams(SyncType syncType);

/**
 * How many reusable streams the device's pool holds. Stream ids run from 1 to
 * this value; 0 always names the device's default stream.
 */
P10_API uint32_t streamPoolSize();

/**
 * Id of a stream taken from the pool in round-robin order.
 */
P10_API uint32_t getStreamFromPoolId();

/**
 * Id of the calling thread's current stream.
 */
P10_API uint32_t getCurrentStreamId();

/**
 * Makes `id` the calling thread's current stream. Returns false, without
 * changing anything, when no stream exists for that id.
 */
P10_API bool setCurrentStreamId(uint32_t id);

/**
 * Waits on the stream `id` names, leaving the calling thread's current stream
 * untouched. An idle stream is not waited on.
 */
P10_API void synchronizeStreamId(uint32_t id, SyncType syncType);

/**
 * Whether the stream `id` names still holds work that has not been waited on.
 */
P10_API bool streamHasPendingWork(uint32_t id);

//-----------------------------------------------------------------
//  MPSStreamImpl
//-----------------------------------------------------------------

class P10_API MPSStreamImpl {
 public:
  /**
   * Gets single instance of the MPSStream.
   */
  static MPSStream* getInstance();

 private:
  static MPSStream* _stream;
  MPSStreamImpl();
};

} // namespace mps
} // namespace tensorplay