// Unary sign and reciprocal - CUDA kernels.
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

Tensor negative_cuda(const Tensor& self) {
    return dtype_unary_cuda(self,
                            HFn9{},
                            "negative");
}

Tensor positive_cuda(const Tensor& self) {
    // Unary plus is the identity: the operand answers itself, with no launch
    // and no new geometry.  Bool carries no sign to keep, so it is refused.
    if (self.dtype() == DType::Bool) {
        TP_THROW(NotImplementedError,
                 "positive(): the unary plus operator is not defined for bool");
    }
    // A tensor that carries a gradient gets its own handle instead: the
    // autograd layer above tags the result with this operation's history,
    // and writing that onto the operand would rewrite its graph in place.
    if (self.requires_grad()) {
        return self.as_strided(static_cast<std::vector<int64_t>>(self.shape()),
                               static_cast<std::vector<int64_t>>(self.strides()));
    }
    return self;
}

// ===========================================================================
// Comparisons / logic
// ===========================================================================

Tensor reciprocal_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        if (self.dtype() != DType::ComplexFloat &&
            self.dtype() != DType::ComplexDouble)
            TP_THROW(NotImplementedError,
                     "CUDA reciprocal: half complexes not supported");
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        const int64_t n = self.numel();
        auto stream = getCurrentCUDAStream().stream();
        Tensor sc = self.contiguous();
        if (self.dtype() == DType::ComplexFloat)
            cuda::cplx::launch_unary<float>(
                n, sc.data_ptr(), result.data_ptr(),
                cuda::cplx::RecipOp{}, stream);
        else
            cuda::cplx::launch_unary<double>(
                n, sc.data_ptr(), result.data_ptr(),
                cuda::cplx::RecipOp{}, stream);
        CUDA_CHECK(cudaGetLastError());
        return result;
    }
    return float_math_cuda(self, HFn25{}, "reciprocal");
}

namespace {

// z/|z| for nonzero z, zero at the origin; NaN flows through the division.
struct ComplexSgnOp {
    template <typename T>
    __device__ tensorplay::complex<T> operator()(tensorplay::complex<T> z) const {
        if (z.real() == T(0) && z.imag() == T(0)) return tensorplay::complex<T>(T(0), T(0));
        const T r = ::hypot(z.real(), z.imag());
        return tensorplay::complex<T>(z.real() / r, z.imag() / r);
    }
};

}  // namespace

Tensor sgn_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        if (self.dtype() != DType::ComplexFloat &&
            self.dtype() != DType::ComplexDouble)
            TP_THROW(NotImplementedError, "CUDA sgn: half complexes not supported");
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        const int64_t n = self.numel();
        if (n == 0) return result;
        auto stream = getCurrentCUDAStream().stream();
        Tensor sc = self.contiguous();
        if (self.dtype() == DType::ComplexFloat)
            cuda::cplx::launch_unary<float>(
                n, sc.data_ptr(), result.data_ptr(), ComplexSgnOp{}, stream);
        else
            cuda::cplx::launch_unary<double>(
                n, sc.data_ptr(), result.data_ptr(), ComplexSgnOp{}, stream);
        CUDA_CHECK(cudaGetLastError());
        return result;
    }
    return dtype_unary_cuda(self,
                            HFn26{},
                            "sgn");
}

Tensor& reciprocal_out_cuda(const Tensor& self, Tensor& out) {
    if (isComplexType(self.dtype())) {
        return write_out(out, reciprocal_cuda(self));
    }
    return float_math_out(self, out, HFn25{}, "reciprocal");
}

Tensor& sgn_out_cuda(const Tensor& self, Tensor& out) {
    if (isComplexType(self.dtype())) {
        return write_out(out, sgn_cuda(self));
    }
    return dtype_unary_out(self, out, HFn26{}, "sgn");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("negative", negative_cuda);
    m.impl("positive", positive_cuda);
    m.impl("reciprocal", reciprocal_cuda);
    m.impl("sgn", sgn_cuda);
    m.impl("reciprocal.out", reciprocal_out_cuda);
    m.impl("sgn.out", sgn_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
