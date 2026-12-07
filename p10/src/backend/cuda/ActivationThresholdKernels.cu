// Activation kernels: threshold, its gradient, and the shrink maps.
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

template <typename T>
inline void run_threshold_backward_iter(TensorIteratorBase& iter, T threshold) {
    gpu_kernel(iter, [threshold] __host__ __device__(T output_value, T grad_value) -> T {
        return output_value > threshold ? grad_value : T(0);
    });
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& output, const Scalar& threshold) {
    if (grad_output.numel() != output.numel()) {
        TP_THROW(RuntimeError, "threshold_backward: grad_output and output must have same size");
    }

    if (grad_output.dtype() != DType::Float32 &&
        grad_output.dtype() != DType::Float64 &&
        grad_output.dtype() != DType::Float16 &&
        grad_output.dtype() != DType::BFloat16) {
        TP_THROW(NotImplementedError,
                 "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    Tensor grad_input = Tensor::empty_like(
        grad_output, DType::Undefined, grad_output.device());
    if (grad_input.numel() == 0) return grad_input;
    Tensor output_cast = output.dtype() == grad_output.dtype()
        ? output
        : output.to(grad_output.dtype());
    TensorIterator iter = TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .check_all_same_dtype(true)
        .resize_outputs(false)
        .add_output(grad_input)
        .add_const_input(output_cast)
        .add_const_input(grad_output)
        .build();

    switch (grad_output.dtype()) {
        case DType::Float32:
            run_threshold_backward_iter<float>(iter, threshold.to<float>());
            break;
        case DType::Float64:
            run_threshold_backward_iter<double>(iter, threshold.to<double>());
            break;
        case DType::Float16:
            run_threshold_backward_iter<Half>(iter, threshold.to<Half>());
            break;
        case DType::BFloat16:
            run_threshold_backward_iter<BFloat16>(iter, threshold.to<BFloat16>());
            break;
        default:
            TP_THROW(NotImplementedError,
                     "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    return grad_input;
}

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
struct SoftshrinkFunctor {
    double l_;
    __host__ __device__ SoftshrinkFunctor(double l) : l_(l) {}
    template <typename T> __device__ T operator()(T x) const {
        const T l = static_cast<T>(l_);
        if (x > l) return static_cast<T>(x - l);
        if (x < -l) return static_cast<T>(x + l);
        return static_cast<T>(x * static_cast<T>(0));
    }
};
struct ThresholdFunctor {
    double t_;
    double v_;
    __host__ __device__ ThresholdFunctor(double t, double v) : t_(t), v_(v) {}
    template <typename T> __device__ T operator()(T x) const {
        return x <= static_cast<T>(t_) ? static_cast<T>(v_) : x;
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
Tensor softshrink_cuda(const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink");
    double l = lambd.toDouble();
    if (full_precision_float(self.dtype())) {
        // (a < -l ? a+l : 0)); the x*0 middle branch keeps NaN propagating.
        return unary_float_op_kernel_v2(self, SoftshrinkFunctor{l});
    }
    return dtype_unary_cuda(self, HFn55{l}, "softshrink");
}
// hard/soft): grad passes through where self is outside the inclusive
// [-lambd, lambd] band.
Tensor hardshrink_backward_cuda(const Tensor& grad_out, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "hardshrink_backward");
    double l = lambd.toDouble();
    return binary_same_cuda(grad_out, self,
                            HFn56{l},
                            "hardshrink_backward");
}
Tensor softshrink_backward_cuda(const Tensor& grad_output, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink_backward");
    double l = lambd.toDouble();
    return binary_same_cuda(grad_output, self,
                            HFn57{l},
                            "softshrink_backward");
}
Tensor sigmoid_backward_cuda(const Tensor& grad_output, const Tensor& output) {
    return binary_same_cuda(grad_output, output,
                            HFn58{},
                            "sigmoid_backward");
}
Tensor tanh_backward_cuda(const Tensor& grad_output, const Tensor& output) {
    return binary_same_cuda(grad_output, output,
                            HFn59{},
                            "tanh_backward");
}
// eps (eps<0) the gradient is dy/(x(1-x)) inside [0,1] and NaN outside; with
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
    m.impl("threshold_backward", threshold_backward_kernel);
    m.impl("hardshrink", hardshrink_cuda);
    m.impl("hardshrink_backward", hardshrink_backward_cuda);
    m.impl("softshrink", softshrink_cuda);
    m.impl("softshrink_backward", softshrink_backward_cuda);
    m.impl("sigmoid_backward", sigmoid_backward_cuda);
    m.impl("tanh_backward", tanh_backward_cuda);
    m.impl("threshold", threshold_cuda);
    m.impl("threshold.out", threshold_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
