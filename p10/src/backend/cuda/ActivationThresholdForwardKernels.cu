// Pointwise CUDA kernels: the rectified and thresholded activation maps, and
// the randomized leaky rectifier whose noise buffer drives its gradient.
#include "QuantTensorOperators.h"
#include "PointwiseCommon.cuh"
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

struct HardtanhFunctor {
    double min_val_, max_val_;
    HardtanhFunctor(double lo, double hi) : min_val_(lo), max_val_(hi) {}
    template<typename T> __device__ T operator()(T x) const {
        T lo = static_cast<T>(min_val_), hi = static_cast<T>(max_val_);
        return x < lo ? lo : (x > hi ? hi : x);
    }
};

struct HardswishFunctor {
    template<typename T> __device__ T operator()(T x) const {
        T v = x + static_cast<T>(3);
        v = v < static_cast<T>(0) ? static_cast<T>(0) : (v > static_cast<T>(6) ? static_cast<T>(6) : v);
        return x * v / static_cast<T>(6);
    }
};

struct HardsigmoidFunctor {
    template<typename T> __device__ T operator()(T x) const {
        T v = x + static_cast<T>(3);
        v = v < static_cast<T>(0) ? static_cast<T>(0) : (v > static_cast<T>(6) ? static_cast<T>(6) : v);
        return v / static_cast<T>(6);
    }
};

struct LeakyReluFunctor {
    double negative_slope_;
    LeakyReluFunctor(double s) : negative_slope_(s) {}
    template<typename T> __device__ T operator()(T x) const {
        return x > static_cast<T>(0) ? x : static_cast<T>(negative_slope_) * x;
    }
};

struct EluFunctor {
    double negcoef_, poscoef_, negiptcoef_;
    EluFunctor(double alpha, double scale, double input_scale)
        : negcoef_(alpha * scale), poscoef_(scale), negiptcoef_(input_scale) {}
    template<typename T> __device__ T operator()(T a) const {
        //   a < 0 ? ::expm1(a*input_scale)*negcoef : a*poscoef
        return a < static_cast<T>(0)
            ? ::expm1(a * static_cast<T>(negiptcoef_)) * static_cast<T>(negcoef_)
            : a * static_cast<T>(poscoef_);
    }
};

// Reused from ArithmeticKernels.cu so the binary kernel below keeps
// broadcasting, promotion and complex support without a second loop.
Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor mul_kernel(const Tensor& self, const Tensor& other);

Tensor relu_kernel_cuda(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 10);
 return unary_float_op_kernel_v2(self, ReluFunctor()); }

Tensor hardtanh_kernel_cuda(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 7, min_val.toDouble(), max_val.toDouble());

    return unary_float_op_kernel_v2(self, HardtanhFunctor(min_val.toDouble(), max_val.toDouble()));
}

Tensor relu6_kernel_cuda(const Tensor& self) { return hardtanh_kernel_cuda(self, Scalar(0.0), Scalar(6.0)); }
Tensor hardswish_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, HardswishFunctor()); }

Tensor squared_difference_kernel_cuda(const Tensor& self, const Tensor& other) {
    Tensor d = sub_kernel(self, other, Scalar(1));
    return mul_kernel(d, d);
}

Tensor hardsigmoid_kernel_cuda(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 3);
 return unary_float_op_kernel_v2(self, HardsigmoidFunctor()); }

Tensor leaky_relu_kernel_cuda(const Tensor& self, const Scalar& negative_slope) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 0, negative_slope.toDouble());

    return unary_float_op_kernel_v2(self, LeakyReluFunctor(negative_slope.toDouble()));
}

Tensor elu_kernel_cuda(const Tensor& self, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale) {
    return unary_float_op_kernel_v2(self, EluFunctor(alpha.toDouble(), scale.toDouble(), input_scale.toDouble()));
}

// the caller-provided noise; eval is leaky_relu with slope (lower+upper)/2.
template<typename Functor>
Tensor binary_float_op_kernel_v2(const Tensor& self, const Tensor& other, Functor functor);

// Training draws a slope from U(lower, upper) for every non-positive element
// and records it in noise (1 elsewhere), so the backward is noise * grad;
// evaluation applies the midpoint slope.
void draw_rrelu_noise_cuda(const Tensor& self, Tensor& noise, const Scalar& lower,
                           const Scalar& upper, std::optional<Generator> generator) {
    TP_CHECK(self.shape() == noise.shape(),
             "noise tensor shape must match self tensor shape. Got self.shape = ",
             self.shape(), " noise.shape = ", noise.shape());
    Tensor draw = Tensor::empty(static_cast<std::vector<int64_t>>(noise.shape()),
                                noise.dtype(), noise.device());
    draw.uniform_(lower.toDouble(), upper.toDouble(), generator);
    noise.copy_(draw.masked_fill(self.gt(Scalar(0)), Scalar(1)));
}

Tensor rrelu_with_noise_kernel_cuda(const Tensor& self, Tensor& noise, const Scalar& lower,
                                    const Scalar& upper, bool training,
                                    std::optional<Generator> generator) {
    if (training) {
        draw_rrelu_noise_cuda(self, noise, lower, upper, generator);
        return binary_float_op_kernel_v2(self, noise,
            RreluWithNoiseFunctor(lower.toDouble(), upper.toDouble(), training));
    }
    // Evaluation keeps the noise buffer untouched and needs no second
    // operand, so run the midpoint slope as a plain leaky relu.
    return leaky_relu_kernel_cuda(
        self, Scalar((lower.toDouble() + upper.toDouble()) / 2.0));
}

Tensor& rrelu_with_noise__cuda(Tensor& self, Tensor& noise, const Scalar& lower,
                               const Scalar& upper, bool training,
                               std::optional<Generator> generator) {
    if (training) {
        draw_rrelu_noise_cuda(self, noise, lower, upper, generator);
        self.copy_(binary_float_op_kernel_v2(self, noise,
            RreluWithNoiseFunctor(lower.toDouble(), upper.toDouble(), training)));
        return self;
    }
    return unary_float_op_kernel_out(
        self, self, LeakyReluFunctor((lower.toDouble() + upper.toDouble()) / 2.0));
}

Tensor& glu_backward_grad_input_cuda(const Tensor& grad_output, const Tensor& self,
                                     int64_t dim, Tensor& grad_input) {
    write_out(grad_input, glu_backward_cuda(grad_output, self, dim));
    return grad_input;
}

Tensor rrelu_with_noise_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const Tensor& noise, const Scalar& lower, const Scalar& upper, bool training, bool self_is_result) {
    // Training uses the saved per-element noise; evaluation uses the mean
    // slope (lower + upper) / 2.
    if (training) {
        if (grad_output.shape() != noise.shape())
            TP_THROW(RuntimeError, "rrelu_with_noise_backward: shape mismatch");
        return binary_float_op_kernel_v2(
            grad_output, noise, RreluWithNoiseTrainBackwardFunctor());
    }
    (void)self_is_result; // result >= 0 iff self >= 0 for a positive slope.
    const double slope = (lower.toDouble() + upper.toDouble()) / 2.0;
    return binary_float_op_kernel_v2(grad_output, self, RreluWithNoiseEvalBackwardFunctor(slope));
}

// out= entries: run the activation straight into a destination that already
// matches the allocating form; quantized and complex inputs, and
// destinations needing a resize or a cast, go back through the allocating
// form.

Tensor& relu6_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, relu6_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, HardtanhFunctor(0.0, 6.0));
}

Tensor& hardswish_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, hardswish_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, HardswishFunctor());
}

Tensor& hardsigmoid_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, hardsigmoid_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, HardsigmoidFunctor());
}

Tensor& hardtanh_out_cuda(const Tensor& self, const Scalar& min_val, const Scalar& max_val, Tensor& out) {
    if (isQuantizedType(self.dtype()))
        return out = hardtanh_kernel_cuda(self, min_val, max_val);
    if (isComplexType(self.dtype()))
        return write_out(out, hardtanh_kernel_cuda(self, min_val, max_val));
    return unary_float_op_kernel_out(self, out, HardtanhFunctor(min_val.toDouble(), max_val.toDouble()));
}

Tensor& leaky_relu_out_cuda(const Tensor& self, const Scalar& negative_slope, Tensor& out) {
    if (isQuantizedType(self.dtype()))
        return quantized::activation_out(self, out, 0, negative_slope.toDouble());
    if (isComplexType(self.dtype()))
        return write_out(out, leaky_relu_kernel_cuda(self, negative_slope));
    return unary_float_op_kernel_out(self, out, LeakyReluFunctor(negative_slope.toDouble()));
}

Tensor& elu_out_cuda(const Tensor& self, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale, Tensor& out) {
    if (isComplexType(self.dtype()))
        return write_out(out, elu_kernel_cuda(self, alpha, scale, input_scale));
    return unary_float_op_kernel_out(self, out, EluFunctor(alpha.toDouble(), scale.toDouble(), input_scale.toDouble()));
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("relu", relu_kernel_cuda);
    m.impl("hardtanh", hardtanh_kernel_cuda);
    m.impl("relu6", relu6_kernel_cuda);
    m.impl("hardswish", hardswish_kernel_cuda);
    m.impl("hardsigmoid", hardsigmoid_kernel_cuda);
    m.impl("leaky_relu", leaky_relu_kernel_cuda);
    m.impl("elu", elu_kernel_cuda);
    m.impl("squared_difference", squared_difference_kernel_cuda);
    m.impl("rrelu_with_noise", rrelu_with_noise_kernel_cuda);
    m.impl("rrelu_with_noise_", rrelu_with_noise__cuda);
    m.impl("rrelu_with_noise_backward", rrelu_with_noise_backward_kernel_cuda);
    m.impl("glu_backward.grad_input", glu_backward_grad_input_cuda);
    m.impl("relu6.out", relu6_out_cuda);
    m.impl("hardswish.out", hardswish_out_cuda);
    m.impl("hardsigmoid.out", hardsigmoid_out_cuda);
    m.impl("hardtanh.out", hardtanh_out_cuda);
    m.impl("leaky_relu.out", leaky_relu_out_cuda);
    m.impl("elu.out", elu_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
