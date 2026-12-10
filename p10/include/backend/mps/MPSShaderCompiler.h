#pragma once

#include <string>
#include <vector>

#include "Macros.h"

namespace tensorplay {
namespace mps {

// Compiles Metal source with the device's default compiler options and keeps
// the resulting library alive for the process. Returns the names of the
// functions it defines; throws with Metal's own diagnostic when compilation
// fails.
P10_API std::vector<std::string> compileShaderSource(const std::string& source);

// Loads a precompiled .metallib from `path` and keeps it alive for the process.
// Returns the names of the functions it defines.
P10_API std::vector<std::string> loadMetallib(const std::string& path);

// Whether `name` resolves to a function of the bundled kernel library or of a
// library added by the two calls above.
P10_API bool hasShaderFunction(const std::string& name);

// Releases every library added by compileShaderSource()/loadMetallib(). The
// bundled kernel library is not affected.
P10_API void emptyShaderCache();

} // namespace mps
} // namespace tensorplay
