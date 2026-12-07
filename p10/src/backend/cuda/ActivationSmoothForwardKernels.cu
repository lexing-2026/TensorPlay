// Pointwise CUDA kernels: the smooth activation maps.
#include "QuantTensorOperators.h"
#include "PointwiseCommon.cuh"
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

Tensor gelu_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, GeluFunctor()); }
Tensor silu_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, SiluFunctor()); }

struct GeluTanhFunctor {
    template<typename T> __device__ T operator()(T x) const {
        const T kBeta = static_cast<T>(1.41421356237309504880) * static_cast<T>(1.12837916709551257390) * static_cast<T>(0.5);
        const T kKappa = static_cast<T>(0.044715);
        T x_cube = x * x * x;
        T inner = kBeta * (x + kKappa * x_cube);
        return static_cast<T>(0.5) * x * (static_cast<T>(1) + ::tanh(inner));
    }
};

struct SecFunctor {
    template<typename T> __device__ T operator()(T x) const {
        return static_cast<T>(1) / ::cos(x);
    }
};

struct CscFunctor {
    template<typename T> __device__ T operator()(T x) const {
        return static_cast<T>(1) / ::sin(x);
    }
};

struct CotFunctor {
    template<typename T> __device__ T operator()(T x) const {
        return static_cast<T>(1) / ::tan(x);
    }
};

struct TanhshrinkFunctor {
    template<typename T> __device__ T operator()(T x) const {
        return x - ::tanh(x);
    }
};

struct MishFunctor {
    template<typename T> __device__ T operator()(T x) const {
        T sp = ::log1p(::exp(x));
        return x * ::tanh(sp);
    }
};

struct SeluFunctor {
    template<typename T> __device__ T operator()(T x) const {
        constexpr double lambda_ = 1.0507009873554804934193349852946;
        constexpr double alpha_ = 1.6732632423543772848170429916717;
        return x > static_cast<T>(0) ? static_cast<T>(lambda_) * x
                                     : static_cast<T>(alpha_ * lambda_) * ::expm1(x);
    }
};

struct CeluFunctor {
    double alpha_;
    CeluFunctor(double a) : alpha_(a) {}
    template<typename T> __device__ T operator()(T x) const {
        return x > static_cast<T>(0) ? x : static_cast<T>(alpha_) * ::expm1(x / static_cast<T>(alpha_));
    }
};

struct SoftplusFunctor {
    double beta_, threshold_;
    SoftplusFunctor(double beta, double threshold) : beta_(beta), threshold_(threshold) {}
    template<typename T> __device__ T operator()(T a) const {
        //   beta*a > threshold ? a : ::log1p(::exp(beta*a)) / beta
        T beta_in = static_cast<T>(beta_);
        return a * beta_in > static_cast<T>(threshold_)
            ? a
            : ::log1p(::exp(a * beta_in)) / beta_in;
    }
};

Tensor gelu_kernel_cuda_v2(const Tensor& self, const std::string& approximate) {
    if (isQuantizedType(self.dtype())) { TP_CHECK(approximate == "none" || approximate == "tanh", "GELU approximation must be none or tanh"); return quantized::activation(self, approximate == "tanh" ? 9 : 8); }

    if (approximate == "tanh") return unary_float_op_kernel_v2(self, GeluTanhFunctor());
    else if (approximate != "none") TP_THROW(ValueError, "approximate argument must be either none or tanh, but got " + approximate);
    return unary_float_op_kernel_v2(self, GeluFunctor());
}

Tensor sec_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, SecFunctor()); }
Tensor csc_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, CscFunctor()); }
Tensor cot_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, CotFunctor()); }
Tensor tanhshrink_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, TanhshrinkFunctor()); }

Tensor mish_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, MishFunctor()); }

Tensor selu_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, SeluFunctor()); }
Tensor celu_kernel_cuda(const Tensor& self, const Scalar& alpha) { return unary_float_op_kernel_v2(self, CeluFunctor(alpha.toDouble())); }

Tensor softplus_kernel_cuda(const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    return unary_float_op_kernel_v2(self, SoftplusFunctor(beta.toDouble(), threshold.toDouble()));
}

// out-variants: run the value kernel directly into the caller's buffer
// (the allocating form plus a cast-back copy would double the memory pass).
Tensor& gelu_out_cuda(const Tensor& self, const std::string& approximate,
                      Tensor& out) {
    if (approximate == "tanh") {
        return unary_float_op_kernel_out(self, out, GeluTanhFunctor());
    }
    if (approximate != "none") {
        TP_THROW(ValueError, "approximate argument must be either none or tanh, but got " + approximate);
    }
    return unary_float_op_kernel_out(self, out, GeluFunctor());
}

Tensor& silu_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, silu_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, SiluFunctor());
}

Tensor& mish_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, mish_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, MishFunctor());
}

Tensor& selu_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype()))
        return write_out(out, selu_kernel_cuda(self));
    return unary_float_op_kernel_out(self, out, SeluFunctor());
}

Tensor& celu_out_cuda(const Tensor& self, const Scalar& alpha, Tensor& out) {
    if (isComplexType(self.dtype()))
        return write_out(out, celu_kernel_cuda(self, alpha));
    return unary_float_op_kernel_out(self, out, CeluFunctor(alpha.toDouble()));
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("gelu", gelu_kernel_cuda_v2);
    m.impl("silu", silu_kernel_cuda);
    m.impl("swish", silu_kernel_cuda);
    m.impl("mish", mish_kernel_cuda);
    m.impl("selu", selu_kernel_cuda);
    m.impl("celu", celu_kernel_cuda);
    m.impl("softplus", softplus_kernel_cuda);
    m.impl("sec", sec_kernel_cuda);
    m.impl("csc", csc_kernel_cuda);
    m.impl("cot", cot_kernel_cuda);
    m.impl("tanhshrink", tanhshrink_kernel_cuda);
    m.impl("silu.out", silu_out_cuda);
    m.impl("mish.out", mish_out_cuda);
    m.impl("selu.out", selu_out_cuda);
    m.impl("gelu.out", gelu_out_cuda);
    m.impl("celu.out", celu_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
