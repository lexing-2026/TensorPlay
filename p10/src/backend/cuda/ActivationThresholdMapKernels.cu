// Activation kernels: the threshold map and its destination form.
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

inline bool full_precision_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64;
}

struct ThresholdFunctor {
    double t_;
    double v_;
    __host__ __device__ ThresholdFunctor(double t, double v) : t_(t), v_(v) {}
    template <typename T> __device__ T operator()(T x) const {
        return x <= static_cast<T>(t_) ? static_cast<T>(v_) : x;
    }
};

// eps>=0 values outside [eps, 1-eps] (compared in the element dtype) are
// masked to zero. Exact 0/1 fall through to the division (dy/0 -> inf).
Tensor threshold_cuda(const Tensor& self, const Scalar& threshold, const Scalar& value) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 6, threshold.toDouble(), value.toDouble());

    double t = threshold.toDouble(), val = value.toDouble();
    // The full-precision floats take the single-precision compare; reduced
    // floats and integral operands keep the element-typed widening path, where
    // the scalar is rounded to the element width before it is compared.
    if (full_precision_float(self.dtype())) {
        return unary_float_op_kernel_v2(self, ThresholdFunctor{t, val});
    }
    return dtype_unary_cuda(self,
                            HFn61{t, val},
                            "threshold");
}

// Destination form: an already matching buffer takes the map in one pass.
// A quantized operand keeps the quantized route, which owns its own output.
Tensor& threshold_out_cuda(const Tensor& self, const Scalar& threshold,
                           const Scalar& value, Tensor& out) {
    if (isQuantizedType(self.dtype())) {
        return write_out(out, quantized::activation(self, 6, threshold.toDouble(),
                                                    value.toDouble()));
    }
    double t = threshold.toDouble(), val = value.toDouble();
    if (full_precision_float(self.dtype())) {
        return unary_float_op_kernel_out(self, out, ThresholdFunctor{t, val});
    }
    return dtype_unary_out(self, out, HFn61{t, val}, "threshold");
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("threshold", threshold_cuda);
    m.impl("threshold.out", threshold_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
