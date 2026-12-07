// Pointwise CUDA kernels: reverse subtract, subtract and multiply.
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

Tensor rsub_scalar_cuda(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    return rsub_scalar_kernel(self, other, alpha);
}

Tensor rsub_tensor_cuda(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    return sub_kernel(other, self, alpha);
}

Tensor subtract_tensor_cuda(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    // alpha == 1 is by far the common call and keeps the unscaled loop.
    if (!alpha.isComplex() && alpha.toDouble() == 1.0) {
        return binary_same_cuda(self, other,
                                HFn4{}, "subtract");
    }
    const double al = alpha.toDouble();
    return binary_same_cuda(self, other,
                            HFn5{al}, "subtract");
}

Tensor subtract_scalar_cuda(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    const DType dt = scalar_promote(self.dtype(), other);
    return subtract_tensor_cuda(self.to(dt),
                                Tensor::full({}, other, dt, self.device()), alpha);
}

Tensor multiply_tensor_cuda(const Tensor& self, const Tensor& other) {
    return binary_same_cuda(self, other,
                            HFn6{}, "multiply");
}

Tensor multiply_scalar_cuda(const Tensor& self, const Scalar& other) {
    double ov = other.toDouble();
    return dtype_unary_cuda(self,
                            HFn7{ov},
                            "multiply");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryPointwiseKernels) {
    m.impl("rsub.Scalar", rsub_scalar_cuda);
    m.impl("rsub.Tensor", rsub_tensor_cuda);
    m.impl("subtract.Tensor", subtract_tensor_cuda);
    m.impl("subtract.Scalar", subtract_scalar_cuda);
    m.impl("multiply.Tensor", multiply_tensor_cuda);
    m.impl("multiply.Scalar", multiply_scalar_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
