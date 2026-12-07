// Pointwise CUDA kernels: the activation gradients.
#include "QuantTensorOperators.h"
#include "PointwiseCommon.cuh"
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

template<typename Functor>
Tensor activation_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, Functor functor);

template<typename Functor>
Tensor activation_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, Functor functor) {
    if (grad_output.shape() != self.shape()) TP_THROW(RuntimeError, "CUDA activation backward: shape mismatch");
    DType out_dtype = grad_output.dtype();
    if (!isFloatingType(out_dtype)) TP_THROW(TypeError, "CUDA activation backward: expected floating point dtype");
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()), out_dtype, grad_output.device());
    if (grad_output.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(grad_output)
        .add_input(self)
        .build();

    switch (out_dtype) {
        case DType::Float16:
            gpu_kernel(iter, [functor] __host__ __device__(Half dy, Half x) -> Half {
                return static_cast<Half>(functor(static_cast<float>(dy),
                                                 static_cast<float>(x)));
            });
            break;
        case DType::BFloat16:
            gpu_kernel(iter, [functor] __host__ __device__(BFloat16 dy,
                                                  BFloat16 x) -> BFloat16 {
                return static_cast<BFloat16>(functor(static_cast<float>(dy),
                                                     static_cast<float>(x)));
            });
            break;
        case DType::Float32:
            gpu_kernel(iter, [functor] __host__ __device__(float dy, float x) -> float {
                return functor(dy, x);
            });
            break;
        case DType::Float64:
            gpu_kernel(iter, [functor] __host__ __device__(double dy, double x) -> double {
                return functor(dy, x);
            });
            break;
        default:
            TP_THROW(TypeError, "CUDA activation backward: Unsupported dtype");
    }
    return result;
}

struct HardtanhBackwardFunctor {
    double min_val_, max_val_;
    HardtanhBackwardFunctor(double lo, double hi) : min_val_(lo), max_val_(hi) {}
    template<typename T> __device__ T operator()(T dy, T x) const {
        return (x <= static_cast<T>(min_val_) || x >= static_cast<T>(max_val_)) ? static_cast<T>(0) : dy;
    }
};

struct HardswishBackwardFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        // d/dx [x * relu6(x + 3) / 6]
        return x <= static_cast<T>(-3) ? static_cast<T>(0)
             : x < static_cast<T>(3) ? dy * (x / static_cast<T>(3) + static_cast<T>(0.5))
             : dy;
    }
};

struct HardsigmoidBackwardFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        // d/dx [relu6(x + 3) / 6]
        return (x <= static_cast<T>(-3) || x >= static_cast<T>(3)) ? static_cast<T>(0)
                                                                   : dy / static_cast<T>(6);
    }
};

struct LeakyReluBackwardFunctor {
    double negative_slope_;
    LeakyReluBackwardFunctor(double s) : negative_slope_(s) {}
    template<typename T> __device__ T operator()(T dy, T x) const {
        return x > static_cast<T>(0) ? dy : static_cast<T>(negative_slope_) * dy;
    }
};

struct EluBackwardFunctor {
    double negcoef_, poscoef_, negiptcoef_;
    bool is_result_;
    EluBackwardFunctor(double alpha, double scale, double input_scale, bool is_result)
        : negcoef_(alpha * scale), poscoef_(scale), negiptcoef_(input_scale), is_result_(is_result) {}
    template<typename T> __device__ T operator()(T dy, T b) const {
        //   is_result: b <= 0 ? dy*negiptcoef*(b+negcoef) : dy*poscoef
        //   else:      b <= 0 ? dy*negiptcoef*negcoef*::exp(b*negiptcoef) : dy*poscoef
        return b <= static_cast<T>(0)
            ? (is_result_
                  ? dy * static_cast<T>(negiptcoef_) * (b + static_cast<T>(negcoef_))
                  : dy * static_cast<T>(negiptcoef_) * static_cast<T>(negcoef_) * ::exp(b * static_cast<T>(negiptcoef_)))
            : dy * static_cast<T>(poscoef_);
    }
};

struct MishBackwardFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        T sp = ::log1p(::exp(x));
        T tanh_sp = ::tanh(sp);
        T sech2 = static_cast<T>(1) - tanh_sp * tanh_sp;
        T gsp = static_cast<T>(1) / (static_cast<T>(1) + ::exp(-x));
        return dy * (tanh_sp + x * sech2 * gsp);
    }
};

struct SoftplusBackwardFunctor {
    double beta_, threshold_;
    SoftplusBackwardFunctor(double beta, double threshold) : beta_(beta), threshold_(threshold) {}
    template<typename T> __device__ T operator()(T dy, T a) const {
        //   beta*a > threshold ? dy : dy * sigmoid(beta*a)
        T beta_in = static_cast<T>(beta_);
        return a * beta_in > static_cast<T>(threshold_)
            ? dy
            : dy / (static_cast<T>(1) + ::exp(-a * beta_in));
    }
};

struct GeluBackwardNoneFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        //   kAlpha = M_SQRT1_2; kBeta = M_2_SQRTPI*M_SQRT1_2*0.5
        //   cdf = 0.5*(1+::erf(x*kAlpha)); pdf = kBeta*::exp(-0.5*x*x)
        constexpr T kAlpha = static_cast<T>(0.70710678118654752440);
        constexpr T kBeta = static_cast<T>(1.12837916709551257390) * static_cast<T>(0.70710678118654752440) * static_cast<T>(0.5);
        T cdf = static_cast<T>(0.5) * (static_cast<T>(1) + ::erf(x * kAlpha));
        T pdf = kBeta * ::exp(x * x * static_cast<T>(-0.5));
        return dy * (cdf + x * pdf);
    }
};

struct GeluBackwardTanhFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        constexpr T kBeta = static_cast<T>(1.41421356237309504880) * static_cast<T>(1.12837916709551257390) * static_cast<T>(0.5);
        constexpr T kKappa = static_cast<T>(0.044715);
        T x_sq = x * x;
        T x_cube = x_sq * x;
        T inner = kBeta * (x + kKappa * x_cube);
        T tanh_inner = ::tanh(inner);
        T left = static_cast<T>(0.5) * x;
        T right = static_cast<T>(1) + tanh_inner;
        T left_derivative = static_cast<T>(0.5) * right;
        T tanh_derivative = static_cast<T>(1) - tanh_inner * tanh_inner;
        T inner_derivative = kBeta * (static_cast<T>(1) + static_cast<T>(3) * kKappa * x_sq);
        T right_derivative = left * tanh_derivative * inner_derivative;
        return dy * (left_derivative + right_derivative);
    }
};

// branch-split so ::exp() never overflows.
struct LogSigmoidBackwardFunctor {
    template<typename T> __device__ T operator()(T dy, T x) const {
        if (x >= static_cast<T>(0)) {
            T e = ::exp(-x);
            return dy * (e / (static_cast<T>(1) + e));
        }
        return dy / (static_cast<T>(1) + ::exp(x));
    }
};

Tensor silu_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_kernel_cuda(grad_output, self, SiluBackwardFunctor());
}

Tensor gelu_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const std::string& approximate) {
    if (approximate == "tanh") return activation_backward_kernel_cuda(grad_output, self, GeluBackwardTanhFunctor());
    else if (approximate != "none") TP_THROW(ValueError, "approximate argument must be either none or tanh, but got " + approximate);
    return activation_backward_kernel_cuda(grad_output, self, GeluBackwardNoneFunctor());
}

Tensor hardtanh_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    return activation_backward_kernel_cuda(grad_output, self, HardtanhBackwardFunctor(min_val.toDouble(), max_val.toDouble()));
}

Tensor hardswish_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_kernel_cuda(grad_output, self, HardswishBackwardFunctor());
}

Tensor hardsigmoid_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_kernel_cuda(grad_output, self, HardsigmoidBackwardFunctor());
}

Tensor leaky_relu_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const Scalar& negative_slope, bool self_is_result) {
    (void)self_is_result;
    return activation_backward_kernel_cuda(grad_output, self, LeakyReluBackwardFunctor(negative_slope.toDouble()));
}

Tensor elu_backward_kernel_cuda(const Tensor& grad_output, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale, bool is_result, const Tensor& self_or_result) {
    return activation_backward_kernel_cuda(grad_output, self_or_result,
        EluBackwardFunctor(alpha.toDouble(), scale.toDouble(), input_scale.toDouble(), is_result));
}

Tensor mish_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_kernel_cuda(grad_output, self, MishBackwardFunctor());
}

Tensor softplus_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    return activation_backward_kernel_cuda(grad_output, self, SoftplusBackwardFunctor(beta.toDouble(), threshold.toDouble()));
}

Tensor log_sigmoid_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_kernel_cuda(grad_output, self, LogSigmoidBackwardFunctor());
}

// out-variant: the saved buffer only feeds the CPU loop's stable form; the
// CUDA elementwise formula recomputes the same expression from x directly.
Tensor& log_sigmoid_backward_out_cuda(const Tensor& grad_output,
                                      const Tensor& self, const Tensor& buffer,
                                      Tensor& grad_input) {
    (void)buffer;
    write_out(grad_input, activation_backward_kernel_cuda(grad_output, self,
                                                 LogSigmoidBackwardFunctor()));
    return grad_input;
}

Tensor& gelu_backward_grad_input_cuda(const Tensor& grad_output,
                                      const Tensor& self,
                                      const std::string& approximate,
                                      Tensor& grad_input) {
    write_out(grad_input, gelu_backward_kernel_cuda(grad_output, self, approximate));
    return grad_input;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("silu_backward", silu_backward_kernel_cuda);
    m.impl("gelu_backward", gelu_backward_kernel_cuda);
    m.impl("hardtanh_backward", hardtanh_backward_kernel_cuda);
    m.impl("hardswish_backward", hardswish_backward_kernel_cuda);
    m.impl("hardsigmoid_backward", hardsigmoid_backward_kernel_cuda);
    m.impl("leaky_relu_backward", leaky_relu_backward_kernel_cuda);
    m.impl("elu_backward", elu_backward_kernel_cuda);
    m.impl("mish_backward", mish_backward_kernel_cuda);
    m.impl("softplus_backward", softplus_backward_kernel_cuda);
    m.impl("log_sigmoid_backward", log_sigmoid_backward_kernel_cuda);
    m.impl("log_sigmoid_backward.grad_input", log_sigmoid_backward_out_cuda);
    m.impl("gelu_backward.grad_input", gelu_backward_grad_input_cuda);
}

} // namespace cuda
} // namespace tensorplay
