// Pointwise CUDA kernels: the hard shrink map and its gradient.
// Activation kernels: the hard and soft shrink maps and their gradients.
#include "QuantTensorOperators.h"
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "PointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "Exception.h"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "CUDNNUtils.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <type_traits>
#include <limits>
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

// The shrink maps are defined on the half, bfloat16, float and double
// elements.  A reduced-precision float has no band to compare against, and an
// integral, boolean or complex element has none either, so every other element
// is refused rather than answered in kind.
inline void check_shrink_dtype(const Tensor& self, const char* name) {
    const DType dtype = self.dtype();
    if (!isFloatingType(dtype) || isFloat8Type(dtype)) {
        TP_THROW(NotImplementedError, name, " not implemented for '",
                 toString(dtype), "'");
    }
}

// The shrink maps and threshold compute in the element width rather than
// widening to double, but only for the full-precision floats.  A double
// compare and double add run on the device's double-precision units, which
// consumer cards expose at a fraction of the single-precision rate, so the
// shrink maps -- pure compares and adds -- ran well behind the reference even
// though their arithmetic is trivial.  A reduced-precision float instead keeps
// the widening path: the scalar has to be rounded to the element type before it
// is compared, and rounding it to float first would move the boundary.

inline bool full_precision_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64;
}

struct HardshrinkFunctor {
    double l_;
    __host__ __device__ HardshrinkFunctor(double l) : l_(l) {}
    template <typename T> __device__ T operator()(T x) const {
        const T l = static_cast<T>(l_);
        return (x >= -l && x <= l) ? static_cast<T>(0) : x;
    }
};
Tensor hardshrink_cuda(const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "hardshrink");
    double l = lambd.toDouble();
    if (full_precision_float(self.dtype())) {
        // lambd.to<scalar_t>(), so float32 boundary values compare exactly.
        return unary_float_op_kernel_v2(self, HardshrinkFunctor{l});
    }
    return dtype_unary_cuda(self, HFn54{l}, "hardshrink");
}

Tensor hardshrink_backward_cuda(const Tensor& grad_out, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "hardshrink_backward");
    double l = lambd.toDouble();
    return binary_same_cuda(grad_out, self,
                            HFn56{l},
                            "hardshrink_backward");
}
TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("hardshrink", hardshrink_cuda);
    m.impl("hardshrink_backward", hardshrink_backward_cuda);
}

} // namespace cuda
} // namespace tensorplay
