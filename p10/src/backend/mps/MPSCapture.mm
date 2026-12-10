#include "backend/mps/MPSCapture.h"

#include "Exception.h"

#ifdef USE_MPS

#include <Metal/Metal.h>

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"

namespace tensorplay {
namespace mps {

namespace {

MTLCaptureManager* capture_manager() {
  static MTLCaptureManager* manager = [MTLCaptureManager sharedCaptureManager];
  return manager;
}

// Sequence number of the trace written next, so two captures in one run do
// not overwrite each other.
int g_capture_count = 0;

} // namespace

bool isCaptureEnabled() {
  static bool supported = [capture_manager()
      supportsDestination:MTLCaptureDestinationGPUTraceDocument];
  return supported;
}

bool isCapturing() {
  return [capture_manager() isCapturing];
}

void startCapture(const std::string& name) {
  if (!isCaptureEnabled()) {
    TP_THROW(RuntimeError,
             "Metal capture is not available: restart the process with "
             "MTL_CAPTURE_ENABLED=1 to enable it");
  }
  if (isCapturing()) {
    TP_THROW(RuntimeError, "a Metal capture is already in progress");
  }
  NSString* filename =
      [NSString stringWithFormat:@"%04d-%s.gputrace", g_capture_count++,
                                 name.c_str()];
  MTLCaptureDescriptor* descriptor = [[MTLCaptureDescriptor alloc] init];
  descriptor.captureObject = (id)MPSDevice::getInstance()->device();
  descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
  descriptor.outputURL = [NSURL fileURLWithPath:filename];
  NSError* error = nil;
  const BOOL started =
      [capture_manager() startCaptureWithDescriptor:descriptor error:&error];
  [descriptor release];
  if (!started) {
    checkMPS(error, "start Metal capture");
    TP_THROW(RuntimeError, "Metal refused to start the capture");
  }
}

void stopCapture() {
  if (!isCapturing()) {
    return;
  }
  std::exception_ptr drain_error;
  try {
    synchronizeAllMPSStreams(SyncType::COMMIT_AND_WAIT);
  } catch (...) {
    drain_error = std::current_exception();
  }
  [capture_manager() stopCapture];
  if (drain_error) {
    std::rethrow_exception(drain_error);
  }
}

} // namespace mps
} // namespace tensorplay

#endif // USE_MPS
