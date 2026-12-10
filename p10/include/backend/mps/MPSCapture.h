#pragma once

#include <string>

#include "Macros.h"

namespace tensorplay {
namespace mps {

// Whether Metal work can be captured into a .gputrace document on this host.
// The capture manager has to support the document destination, which it only
// does when the process was started with MTL_CAPTURE_ENABLED set.
P10_API bool isCaptureEnabled();

// Whether a capture is in progress.
P10_API bool isCapturing();

// Starts a device-wide capture that is written to "<seq>-<name>.gputrace" in
// the process' working directory once stopCapture() runs.
P10_API void startCapture(const std::string& name);

// Drains every stream, then stops the capture. Draining first is defensive:
// stopping while work is still in flight has trapped in capture teardown on
// some systems. A device-side error surfaced by the drain is rethrown after
// the capture has been closed.
P10_API void stopCapture();

} // namespace mps
} // namespace tensorplay
