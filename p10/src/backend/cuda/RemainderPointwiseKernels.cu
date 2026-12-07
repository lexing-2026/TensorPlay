// Pointwise CUDA kernels: remainder and fmod, integral and floating.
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

// A float remainder is exact in its own width; widening the operands to
// double only costs instructions.
struct RemainderTypedFn {
    template <typename T>
    __host__ __device__ T operator()(T x, T y) const {
        T r;
        if constexpr (std::is_integral_v<T>) {
            r = static_cast<T>(x % y);
        } else if constexpr (std::is_same_v<T, float>) {
            r = ::fmodf(x, y);
        } else if constexpr (std::is_same_v<T, double>) {
            r = ::fmod(x, y);
        } else {
            r = static_cast<T>(::fmodf(static_cast<float>(x),
                                       static_cast<float>(y)));
        }
        if (r != T(0) && ((r < T(0)) != (y < T(0))))
            r = static_cast<T>(r + y);
        return r;
    }
};

struct FmodTypedFn {
    template <typename T>
    __host__ __device__ T operator()(T x, T y) const {
        if constexpr (std::is_integral_v<T>) {
            return static_cast<T>(x % y);
        } else if constexpr (std::is_same_v<T, float>) {
            return ::fmodf(x, y);
        } else if constexpr (std::is_same_v<T, double>) {
            return ::fmod(x, y);
        } else {
            return static_cast<T>(::fmodf(static_cast<float>(x),
                                          static_cast<float>(y)));
        }
    }
};

Tensor remainder_tensor_cuda(const Tensor& self, const Tensor& other) {
    return binary_same_cuda(self, other,
                            RemainderTypedFn{},
                            "remainder");
}

Tensor remainder_scalar_cuda(const Tensor& self, const Scalar& other) {
    // Forcing the scalar into self's dtype would truncate a float divisor
    // against an integral tensor; the pair promotes first.
    const DType dt = scalar_promote(self.dtype(), other);
    return remainder_tensor_cuda(self.to(dt), Tensor::full({}, other, dt, self.device()));
}

Tensor remainder_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    const DType dt = scalar_promote(other.dtype(), self);
    return remainder_tensor_cuda(Tensor::full({}, self, dt, other.device()), other.to(dt));
}

Tensor fmod_tensor_cuda(const Tensor& self, const Tensor& other) {
    return binary_same_cuda(self, other,
                            FmodTypedFn{},
                            "fmod");
}

Tensor fmod_scalar_cuda(const Tensor& self, const Scalar& other) {
    const DType dt = scalar_promote(self.dtype(), other);
    return fmod_tensor_cuda(self.to(dt), Tensor::full({}, other, dt, self.device()));
}

Tensor& remainder_tensor_out_cuda(const Tensor& self, const Tensor& other,
                                  Tensor& out) {
    return binary_same_cuda_out(self, other, out, RemainderTypedFn{}, "remainder");
}

Tensor& fmod_tensor_out_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    return binary_same_cuda_out(self, other, out, FmodTypedFn{}, "fmod");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryPointwiseKernels) {
    m.impl("remainder.Tensor", remainder_tensor_cuda);
    m.impl("remainder.Scalar", remainder_scalar_cuda);
    m.impl("remainder.Tensor_out", remainder_tensor_out_cuda);
    m.impl("remainder.Scalar_Tensor", remainder_scalar_tensor_cuda);
    m.impl("fmod.Tensor", fmod_tensor_cuda);
    m.impl("fmod.Scalar", fmod_scalar_cuda);
    m.impl("fmod.Tensor_out", fmod_tensor_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
