# Locate the CoreX SDK and expose what a device build needs.
#
# CoreX ships a CUDA-shaped toolchain.  The device compiler is
# <root>/bin/clang++, a CUDA-capable clang that accepts `-x ivcore` and
# `--cuda-gpu-arch=<arch>`; the runtime, BLAS, DNN, FFT, RNG, solver, sparse
# and collective libraries keep the CUDA file names (libcudart.so.10.2,
# libcublas.so, libcudnn.so.7, ...) and the headers under <root>/include
# expose the CUDA surface.  A translation unit therefore keeps
# #include <cuda_runtime.h> and friends and is compiled by clang++ instead
# of a host C++ compiler.
#
# Sets:
#   TP_COREX_FOUND          TRUE when the SDK is usable
#   TP_COREX_PATH           SDK root (/usr/local/corex by default)
#   TP_COREX_CC             compiler driver (bin/clang++)
#   TP_COREX_INCLUDE_DIRS   include search path for device and host TUs
#   TP_COREX_LIBRARY_DIR    directory holding the CUDA-named libraries
#   TP_COREX_LIBRARIES      libraries a device build links
#   TP_COREX_DEVICE_ARCH    device architecture (ivcore11 on BI-V100/MR-V100)

set(TP_COREX_FOUND FALSE)

set(_tp_corex_root_env "")
if(DEFINED ENV{COREX_PATH} AND EXISTS "$ENV{COREX_PATH}")
  set(_tp_corex_root_env "$ENV{COREX_PATH}")
elseif(DEFINED ENV{COREX_HOME} AND EXISTS "$ENV{COREX_HOME}")
  set(_tp_corex_root_env "$ENV{COREX_HOME}")
elseif(DEFINED ENV{COREX_ROOT} AND EXISTS "$ENV{COREX_ROOT}")
  set(_tp_corex_root_env "$ENV{COREX_ROOT}")
endif()

if(COREX_PATH)
  set(TP_COREX_PATH "${COREX_PATH}" CACHE PATH "CoreX SDK root")
elseif(_tp_corex_root_env)
  set(TP_COREX_PATH "${_tp_corex_root_env}" CACHE PATH "CoreX SDK root")
else()
  set(TP_COREX_PATH "/usr/local/corex" CACHE PATH "CoreX SDK root")
endif()

# Some releases install into a versioned directory with an unversioned
# symlink; resolve the symlink only after the SDK files are confirmed, so a
# relocated SDK is reported instead of silently replaced.
if(NOT EXISTS "${TP_COREX_PATH}/include/cuda_runtime.h")
  message(STATUS "CoreX SDK not found at ${TP_COREX_PATH}; the corex backend is unavailable.")
  return()
endif()

set(TP_COREX_CC "${TP_COREX_PATH}/bin/clang++" CACHE FILEPATH "CoreX compiler driver")
if(NOT EXISTS "${TP_COREX_CC}")
  message(STATUS "CoreX clang++ not found at ${TP_COREX_CC}; the corex backend is unavailable.")
  return()
endif()

# Library directory: newer SDKs keep everything under lib64, older packages
# under lib.  Pick the one that actually carries the runtime.
set(TP_COREX_LIBRARY_DIR "")
foreach(_tp_corex_libdir "${TP_COREX_PATH}/lib64" "${TP_COREX_PATH}/lib")
  if(EXISTS "${_tp_corex_libdir}/libcudart.so" OR
     EXISTS "${_tp_corex_libdir}/libcudart.so.10.2")
    set(TP_COREX_LIBRARY_DIR "${_tp_corex_libdir}")
    break()
  endif()
endforeach()
if(NOT TP_COREX_LIBRARY_DIR)
  message(STATUS "CoreX CUDA runtime not found under ${TP_COREX_PATH}/lib64 or lib.")
  return()
endif()

# Device architecture.  ivcore11 is the 7.1-class part (BI-V100 / MR-V100);
# ivcore30 is accepted for the newer BI-V150 class.  A user override is
# authoritative because the mapping between marketing name and ISA is
# released with the SDK, not with this build file.
if(NOT TP_COREX_DEVICE_ARCH)
  set(TP_COREX_DEVICE_ARCH "ivcore11" CACHE STRING
      "CoreX device architecture (ivcore11 or ivcore30)")
endif()

set(TP_COREX_INCLUDE_DIRS
  "${TP_COREX_PATH}/include"
)

# Header search path used for host compilation.  The SDK keeps the
# compatibility headers in include/ and the implementation headers in
# include/IX; both are reached by the CUDA spellings, so one root is enough.
set(TP_COREX_HOST_INCLUDE_DIRS
  "${TP_COREX_PATH}/include"
)

# Parse the CUDA compatibility version from cuda.h (e.g. 10020 -> 10.2) and
# extract the SDK release string from the resolved root path when versioned.
set(TP_COREX_CUDA_VERSION "10.2")
if(EXISTS "${TP_COREX_PATH}/include/cuda.h")
  file(STRINGS "${TP_COREX_PATH}/include/cuda.h" _tp_corex_cuda_ver_lines
       REGEX "^[ \t]*#[ \t]*define[ \t]+CUDA_VERSION[ \t]+[0-9]+")
  if(_tp_corex_cuda_ver_lines)
    list(GET _tp_corex_cuda_ver_lines 0 _tp_corex_cuda_ver_line)
    if(_tp_corex_cuda_ver_line MATCHES "CUDA_VERSION[ \t]+([0-9]+)")
      set(_tp_corex_cuda_num "${CMAKE_MATCH_1}")
      math(EXPR _tp_corex_cuda_maj "${_tp_corex_cuda_num} / 1000")
      math(EXPR _tp_corex_cuda_min "(${_tp_corex_cuda_num} % 1000) / 10")
      set(TP_COREX_CUDA_VERSION "${_tp_corex_cuda_maj}.${_tp_corex_cuda_min}")
    endif()
  endif()
endif()

set(TP_COREX_VERSION "")
get_filename_component(_tp_corex_realpath "${TP_COREX_PATH}" REALPATH)
if(_tp_corex_realpath MATCHES "corex-([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
  set(TP_COREX_VERSION "${CMAKE_MATCH_1}")
endif()

# The CUDA-named libraries are the vendor implementation: libcublas maps to
# ixblas, libcudnn to ixdnn, and so on.  Link the ones the backend uses.
# Missing optional libraries are dropped here rather than at link time; the
# sources that need them are gated by the matching capability macro.
set(TP_COREX_LIBRARIES "")
foreach(_tp_corex_libname IN ITEMS
    cudart cublas cublasLt cudnn cufft curand cusolver cusparse nccl ixattnbkd nvrtc)
  find_library(TP_COREX_LIB_${_tp_corex_libname}
      NAMES ${_tp_corex_libname}
      PATHS "${TP_COREX_LIBRARY_DIR}"
      NO_DEFAULT_PATH)
  if(TP_COREX_LIB_${_tp_corex_libname})
    list(APPEND TP_COREX_LIBRARIES "${TP_COREX_LIB_${_tp_corex_libname}}")
  endif()
endforeach()

if(NOT TP_COREX_LIB_cudart)
  message(STATUS "CoreX libcudart not found in ${TP_COREX_LIBRARY_DIR}.")
  return()
endif()

# Whether cuDNN-compatible headers and a v7-compatible library are present.
# The graph-plan frontend is a separate, newer surface and is never assumed.
if(TP_COREX_LIB_cudnn AND EXISTS "${TP_COREX_PATH}/include/cudnn.h")
  set(TP_COREX_HAS_CUDNN TRUE)
else()
  set(TP_COREX_HAS_CUDNN FALSE)
endif()
if(TP_COREX_LIB_ixattnbkd AND EXISTS "${TP_COREX_PATH}/include/ixattnbkd.h")
  set(TP_COREX_HAS_IXATTNBKD TRUE)
else()
  set(TP_COREX_HAS_IXATTNBKD FALSE)
endif()
if(TP_COREX_LIB_cusolver AND EXISTS "${TP_COREX_PATH}/include/cusolverDn.h")
  set(TP_COREX_HAS_CUSOLVER TRUE)
else()
  set(TP_COREX_HAS_CUSOLVER FALSE)
endif()
if(TP_COREX_LIB_cusparse AND EXISTS "${TP_COREX_PATH}/include/cusparse.h")
  set(TP_COREX_HAS_CUSPARSE TRUE)
else()
  set(TP_COREX_HAS_CUSPARSE FALSE)
endif()

# Device code generation dominates a CoreX build: lowering one unit's
# optimized module takes tens of minutes, and the module is unchanged by edits
# that only touch declarations, comments or helpers the unit never emits.
# A wrapper around the SDK's code generator caches module -> object results so
# those edits skip that stage.  The SDK stays untouched: the wrapper lives in a
# shim directory that stands in for the SDK through symlinks and replaces only
# the code generator, and the compiler is pointed at the shim with --cuda-path.
set(TP_COREX_DEVICE_TOOLCHAIN "${TP_COREX_PATH}")
option(TP_COREX_LLC_CACHE "Cache device code generation results by module content" ON)
if(TP_COREX_LLC_CACHE)
  set(TP_COREX_LLC_CACHE_DIR "${CMAKE_BINARY_DIR}/corex_llc_cache"
      CACHE PATH "Directory holding cached device objects")
  set(TP_COREX_LLC_BINARY "${TP_COREX_PATH}/bin/llc")
  set(_tp_corex_shim "${CMAKE_BINARY_DIR}/corex_llc_shim")
  file(MAKE_DIRECTORY "${_tp_corex_shim}/bin" "${TP_COREX_LLC_CACHE_DIR}")
  file(GLOB _tp_corex_sdk_top RELATIVE "${TP_COREX_PATH}" "${TP_COREX_PATH}/*")
  foreach(_tp_corex_entry IN LISTS _tp_corex_sdk_top)
    if(NOT _tp_corex_entry STREQUAL "bin" AND NOT EXISTS "${_tp_corex_shim}/${_tp_corex_entry}")
      file(CREATE_LINK "${TP_COREX_PATH}/${_tp_corex_entry}"
                       "${_tp_corex_shim}/${_tp_corex_entry}" SYMBOLIC)
    endif()
  endforeach()
  file(GLOB _tp_corex_sdk_bin RELATIVE "${TP_COREX_PATH}/bin"
       "${TP_COREX_PATH}/bin/*")
  foreach(_tp_corex_entry IN LISTS _tp_corex_sdk_bin)
    if(NOT _tp_corex_entry STREQUAL "llc" AND NOT EXISTS "${_tp_corex_shim}/bin/${_tp_corex_entry}")
      file(CREATE_LINK "${TP_COREX_PATH}/bin/${_tp_corex_entry}"
                       "${_tp_corex_shim}/bin/${_tp_corex_entry}" SYMBOLIC)
    endif()
  endforeach()
  configure_file("${CMAKE_CURRENT_LIST_DIR}/corex_llc_cache.sh.in"
                 "${_tp_corex_shim}/bin/llc" @ONLY)
  execute_process(COMMAND chmod 755 "${_tp_corex_shim}/bin/llc")
  set(TP_COREX_DEVICE_TOOLCHAIN "${_tp_corex_shim}")
  message(STATUS "CoreX device code cache: ${TP_COREX_LLC_CACHE_DIR}")
endif()

# Flags shared by every device translation unit.
#
#   -x ivcore            the CoreX device language; `-x cu` is accepted only
#                        as a deprecated spelling and warns on every TU.
#   --cuda-path          selects the SDK headers, device libraries and the
#                        linker's fat-binary machinery; it also locates the
#                        code generator, so the shim directory stands in for
#                        the SDK when the cache is enabled.
#   --cuda-gpu-arch      the target ISA; the runtime loads the matching image.
#   -ffp-contract=off    keep reductions reproducible across host and device.
#   -DUSE_CUDA/-DUSE_CUDNN
#                        the source-level backend switch, independent of the
#                        compiler's own __CUDACC__/__ILUVATAR__ macros.
set(TP_COREX_COMPILE_FLAGS
  -x
  ivcore
  --cuda-path=${TP_COREX_DEVICE_TOOLCHAIN}
  --cuda-gpu-arch=${TP_COREX_DEVICE_ARCH}
  -std=c++20
  -O3
  -fPIC
  -ffp-contract=off
  -DUSE_CUDA
  -DUSE_CUDNN
  -DUSE_COREX
  -D__ILUVATAR_WORKAROUND__
  -DTP_WARP_SIZE=64
)

# Host translation units that include the SDK's CUDA-spelling headers are
# ordinary C++ as far as the language is concerned: clang++ (or the host
# compiler) with the include path and no device pass.  The device macro is
# deliberately absent so headers that mark host/device helpers keep their
# host declarations.
set(TP_COREX_HOST_COMPILE_FLAGS
  -std=c++20
  -DUSE_CUDA
  -DUSE_CUDNN
  -DUSE_COREX
  -D__ILUVATAR_WORKAROUND__
  -DTP_WARP_SIZE=64
  -fPIC
  -O3
)

set(TP_COREX_FOUND TRUE)
message(STATUS "CoreX SDK: ${TP_COREX_PATH} (clang++: ${TP_COREX_CC}, arch: ${TP_COREX_DEVICE_ARCH}, libs: ${TP_COREX_LIBRARY_DIR})")

# Device compiles hold several GB while clang optimizes the elementwise
# fan-out.  Bound them with one Ninja pool sized from physical memory, and
# let TP_COREX_JOBS override the result.
if(NOT TP_COREX_MB_PER_JOB)
  set(TP_COREX_MB_PER_JOB 6000)
endif()
if(NOT TP_COREX_JOBS)
  cmake_host_system_information(RESULT _tp_corex_mem_mb
                                QUERY TOTAL_PHYSICAL_MEMORY)
  math(EXPR _tp_corex_jobs "${_tp_corex_mem_mb} / ${TP_COREX_MB_PER_JOB}")
  if(_tp_corex_jobs LESS 1)
    set(_tp_corex_jobs 1)
  elseif(_tp_corex_jobs GREATER 8)
    set(_tp_corex_jobs 8)
  endif()
  set(TP_COREX_JOBS "${_tp_corex_jobs}")
endif()
set_property(GLOBAL APPEND PROPERTY JOB_POOLS "tp_corex_device=${TP_COREX_JOBS}")
message(STATUS "CoreX device compiles: ${TP_COREX_JOBS} concurrent")

# Compile one source into an object file with the CoreX driver.
#
#   tp_corex_compile_object(<output-object> <source> <mode> <include-dirs...>)
#
# <mode> is DEVICE for a translation unit that carries device code and HOST
# for one that only includes the SDK's headers.  clang++ writes a make-style
# depfile next to the object, so a header edit recompiles exactly the
# translation units that include it.
function(tp_corex_compile_object out_obj src mode)
  if(mode STREQUAL "HOST")
    set(_flags ${TP_COREX_HOST_COMPILE_FLAGS})
  else()
    set(_flags ${TP_COREX_COMPILE_FLAGS})
    if(src STREQUAL "src/backend/cuda/UnaryCircularKernels.cu"
       OR src STREQUAL "src/backend/cuda/UnaryCircularInverseKernels.cu"
       OR src STREQUAL "src/backend/cuda/UnaryHyperbolicForwardKernels.cu"
       OR src STREQUAL "src/backend/cuda/UnaryHyperbolicInverseKernels.cu")
      # The device instruction selector cannot lower packed BF16 transcendental
      # math. The kernels still use explicit vector loads and stores.
      list(APPEND _flags -Xarch_device -fno-slp-vectorize
                         -Xarch_device -fno-vectorize)
    endif()
  endif()
  set(_includes "")
  foreach(_dir IN LISTS ARGN)
    list(APPEND _includes "-I${_dir}")
  endforeach()
  # Two sources may share a basename (CopyKernels.cu and CopyKernels.cpp);
  # keep the relative path in the object name so they cannot collide.
  set(_obj_dir "${CMAKE_CURRENT_BINARY_DIR}/corex_objects")
  string(REPLACE "/" "_" _obj_name "${src}")
  set(_obj "${_obj_dir}/${_obj_name}.o")
  # clang names the compiled object in the depfile after the path it was
  # given with -o.  That path is absolute, while the build edge declares the
  # object relative to the binary directory; -MT spells the target the way
  # the edge declares it.
  file(RELATIVE_PATH _obj_rel "${CMAKE_BINARY_DIR}" "${_obj}")
  add_custom_command(
    OUTPUT "${_obj}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_obj_dir}"
    COMMAND "${TP_COREX_CC}" ${_flags} ${_includes}
            -MD -MF "${_obj}.d" -MT "${_obj_rel}"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/${src}" -o "${_obj}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src}"
    DEPFILE "${_obj}.d"
    JOB_POOL tp_corex_device
    VERBATIM
    COMMENT "corex clang++ ${src}")
  set(${out_obj} "${_obj}" PARENT_SCOPE)
endfunction()
