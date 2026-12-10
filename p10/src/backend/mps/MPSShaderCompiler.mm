#include "backend/mps/MPSShaderCompiler.h"

#include "Exception.h"

#ifdef USE_MPS

#include <Metal/Metal.h>

#include <mutex>
#include <vector>

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MetalShaderLibrary.h"

namespace tensorplay {
namespace mps {

namespace {

std::mutex g_shader_mutex;
// Libraries added at runtime, kept alive for the process so a pipeline built
// from one of their functions stays valid.
std::vector<MTLLibrary_t>* g_user_libraries = nullptr;

void ensure_user_libraries_locked() {
  if (!g_user_libraries) {
    g_user_libraries = new std::vector<MTLLibrary_t>();
  }
}

std::vector<std::string> function_names(MTLLibrary_t library) {
  std::vector<std::string> names;
  for (NSString* name in [library functionNames]) {
    names.emplace_back([name UTF8String]);
  }
  return names;
}

} // namespace

std::vector<std::string> compileShaderSource(const std::string& source) {
  std::lock_guard<std::mutex> lock(g_shader_mutex);
  MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
  NSError* error = nil;
  NSString* text = [NSString stringWithUTF8String:source.c_str()];
  MTLLibrary_t library = [MPSDevice::getInstance()->device()
      newLibraryWithSource:text
                   options:options
                     error:&error];
  [options release];
  if (error) {
    checkMPS(error, "compile Metal shader source");
  }
  if (!library) {
    TP_THROW(RuntimeError,
             "Metal returned no library for the compiled shader source");
  }
  ensure_user_libraries_locked();
  g_user_libraries->push_back(library);
  return function_names(library);
}

std::vector<std::string> loadMetallib(const std::string& path) {
  std::lock_guard<std::mutex> lock(g_shader_mutex);
  NSError* error = nil;
  NSString* file = [NSString stringWithUTF8String:path.c_str()];
  MTLLibrary_t library =
      [MPSDevice::getInstance()->device() newLibraryWithFile:file error:&error];
  if (error) {
    checkMPS(error, "load Metal library");
  }
  if (!library) {
    TP_THROW(RuntimeError, "Metal returned no library for ", path);
  }
  ensure_user_libraries_locked();
  g_user_libraries->push_back(library);
  return function_names(library);
}

bool hasShaderFunction(const std::string& name) {
  std::lock_guard<std::mutex> lock(g_shader_mutex);
  if (MetalShaderLibrary::getBundledLibrary().hasFunction(name)) {
    return true;
  }
  if (!g_user_libraries) {
    return false;
  }
  NSString* fname = [NSString stringWithUTF8String:name.c_str()];
  for (MTLLibrary_t library : *g_user_libraries) {
    MTLFunction_t function = [library newFunctionWithName:fname];
    if (function != nil) {
      [function release];
      return true;
    }
  }
  return false;
}

void emptyShaderCache() {
  std::lock_guard<std::mutex> lock(g_shader_mutex);
  if (!g_user_libraries) {
    return;
  }
  for (MTLLibrary_t library : *g_user_libraries) {
    [library release];
  }
  g_user_libraries->clear();
}

} // namespace mps
} // namespace tensorplay

#endif // USE_MPS
