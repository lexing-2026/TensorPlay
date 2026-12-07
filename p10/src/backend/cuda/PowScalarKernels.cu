// Power pointwise CUDA kernels: the scalar exponent and the scalar base.
#include "PowPointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <thrust/iterator/counting_iterator.h>

namespace tensorplay {
namespace cuda {

// A power with a fixed small exponent folds into one multiply, a hardware
// square root or a reciprocal; only the remaining exponents pay for the
// general power.  These functors are private to this translation unit so that
// each of them has exactly one instantiation of the element loop.
namespace {
struct PowSquare { template<typename T> __device__ T operator()(T x) const { return x * x; } };
struct PowCube { template<typename T> __device__ T operator()(T x) const { return x * x * x; } };
struct PowReciprocal {
    template<typename T> __device__ T operator()(T x) const { return static_cast<T>(1) / x; }
};
struct PowReciprocalSquare {
    template<typename T> __device__ T operator()(T x) const {
        return static_cast<T>(1.0 / (x * x));
    }
};
struct PowSqrt { template<typename T> __device__ T operator()(T x) const { return ::sqrt(x); } };
struct PowRsqrt { template<typename T> __device__ T operator()(T x) const { return ::rsqrt(x); } };
}  // namespace
struct PowScalarFunctor {
    double exponent;
    PowScalarFunctor(double e) : exponent(e) {}
    template<typename T> __device__ T operator()(T x) const {
        return ::pow(x, static_cast<T>(exponent));
    }
};
struct PowBaseFunctor {
    double base;
    template<typename T> __device__ T operator()(T exponent) const {
        return ::pow(static_cast<T>(base), exponent);
    }
};
struct CxPowBase {
    tensorplay::complex<double> base;
    explicit CxPowBase(tensorplay::complex<double> value) : base(value) {}

    template <typename T>
    __device__ tensorplay::complex<T> operator()(
        tensorplay::complex<T> exponent) const {
        const tensorplay::complex<T> base_value(
            static_cast<T>(base.real()), static_cast<T>(base.imag()));
        return tensorplay_complex_math::pow(base_value, exponent);
    }
};
Tensor pow_scalar_kernel_cuda(const Tensor& self, const Scalar& exponent) {
    if (!isComplexType(self.dtype()) && !exponent.isComplex() &&
        isIntegralType(self.dtype()) && !exponent.isFloatingPoint() &&
        exponent.to<int64_t>() < 0) {
        TP_THROW(RuntimeError, "Integers to negative integer powers are not allowed.");
    }
    if (isComplexType(self.dtype()) || exponent.isComplex()) {
        DType rd = isComplexType(self.dtype())
            ? self.dtype()
            : (isFloatingType(self.dtype()) ? toComplexType(self.dtype())
                                            : DType::ComplexFloat);
        Tensor base = self.to(rd);
        if (exponent.isFloatingPoint() && !exponent.isComplex()) {
            double ev = exponent.toDouble();
            if (ev == 0.5) return sqrt_kernel_cuda(base);
            if (ev == -0.5) return rsqrt_kernel_cuda(base);
            if (ev == 2.0) return square_kernel_cuda(base);
            return complex_math_kernel_cuda(base, CxPowScalar{ev});
        }
        return complex_math_kernel_cuda(
            base, CxPowScalar{exponent.to<tensorplay::complex<double>>()});
    }
    // A named exponent replaces the general power with one multiply, a
    // hardware square root or a reciprocal.
    const double exponent_value = exponent.toDouble();
    if (exponent_value == 2.0) return unary_float_op_kernel_v2(self, PowSquare());
    if (exponent_value == 3.0) return unary_float_op_kernel_v2(self, PowCube());
    if (exponent_value == -1.0) return unary_float_op_kernel_v2(self, PowReciprocal());
    if (exponent_value == -2.0) return unary_float_op_kernel_v2(self, PowReciprocalSquare());
    if (exponent_value == 0.5) return unary_float_op_kernel_v2(self, PowSqrt());
    if (exponent_value == -0.5) return unary_float_op_kernel_v2(self, PowRsqrt());
    return unary_float_op_kernel_v2(self, PowScalarFunctor(exponent_value));
}
Tensor pow_scalar_tensor_kernel_cuda(const Scalar& base, const Tensor& exponent) {
    const DType result_dtype = ops::result_type(base, exponent);
    if (!base.isComplex() && base.toDouble() == 1.0) {
        return Tensor::ones(static_cast<std::vector<int64_t>>(exponent.shape()),
                            result_dtype, exponent.device());
    }
    Tensor exponent_cast = exponent.dtype() == result_dtype
        ? exponent : exponent.to(result_dtype);
    if (isComplexType(result_dtype)) {
        const auto base_value = base.to<tensorplay::complex<double>>();
        return complex_math_kernel_cuda(
            exponent_cast, CxPowBase{base_value});
    }
    return unary_float_op_kernel_v2(
        exponent_cast, PowBaseFunctor{base.toDouble()});
}

Tensor& pow_tensor_scalar_out_cuda(const Tensor& self, const Scalar& exponent, Tensor& out) {
    if (!isComplexType(self.dtype()) && !exponent.isComplex() &&
        isIntegralType(self.dtype()) && !exponent.isFloatingPoint() &&
        exponent.to<int64_t>() < 0) {
        TP_THROW(RuntimeError, "Integers to negative integer powers are not allowed.");
    }
    if (isComplexType(self.dtype()) || exponent.isComplex()) {
        return write_out(out, pow_scalar_kernel_cuda(self, exponent));
    }
    DType out_dtype = self.dtype();
    if (isIntegralType(out_dtype)) out_dtype = DType::Float32;
    const auto shape = static_cast<std::vector<int64_t>>(self.shape());
    if (destination_takes(out, self.device(), out_dtype, shape) &&
        read_while_write_is_safe(self, out)) {
        const double exponent_value = exponent.toDouble();
        if (exponent_value == 2.0) {
            unary_float_op_kernel_into(self, out, PowSquare());
        } else if (exponent_value == 3.0) {
            unary_float_op_kernel_into(self, out, PowCube());
        } else if (exponent_value == -1.0) {
            unary_float_op_kernel_into(self, out, PowReciprocal());
        } else if (exponent_value == -2.0) {
            unary_float_op_kernel_into(self, out, PowReciprocalSquare());
        } else if (exponent_value == 0.5) {
            unary_float_op_kernel_into(self, out, PowSqrt());
        } else if (exponent_value == -0.5) {
            unary_float_op_kernel_into(self, out, PowRsqrt());
        } else {
            unary_float_op_kernel_into(self, out, PowScalarFunctor(exponent_value));
        }
        return out;
    }
    return write_out(out, pow_scalar_kernel_cuda(self, exponent));
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("pow.Tensor_Scalar", pow_scalar_kernel_cuda);
    m.impl("pow.Scalar", pow_scalar_tensor_kernel_cuda);
    m.impl("pow.Tensor_Scalar_out", pow_tensor_scalar_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
