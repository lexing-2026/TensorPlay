// Unary hypotenuse - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

// The float-wide square root is several times cheaper than the double one,
// and the extra double digits cannot survive the float result anyway.
struct HypotFloatPair {
    __host__ __device__ double operator()(double x, double y) const {
        return static_cast<double>(
            ::hypotf(static_cast<float>(x), static_cast<float>(y)));
    }
    __host__ __device__ float runf(float x, float y) const {
        return ::hypotf(x, y);
    }
};

Tensor hypot_cuda(const Tensor& a, const Tensor& b) {
    if (promoteTypes(a.dtype(), b.dtype()) == DType::Float64) {
        return binary_float_cuda(a, b, HFn43{}, "hypot");
    }
    return binary_float_cuda(a, b, HypotFloatPair{}, "hypot");
}

Tensor& hypot_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    if (promoteTypes(a.dtype(), b.dtype()) == DType::Float64) {
        return binary_float_cuda_out(a, b, out, HFn43{}, "hypot");
    }
    return binary_float_cuda_out(a, b, out, HypotFloatPair{}, "hypot");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("hypot", hypot_cuda);
    m.impl("hypot.out", hypot_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
