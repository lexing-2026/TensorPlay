// Pointwise CUDA kernels: the element loop shared by binary floating ops, and the power families.
#include "PointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <thrust/iterator/counting_iterator.h>

namespace tensorplay {
namespace cuda {


Tensor abs_kernel_cuda(const Tensor& self);
Tensor neg_kernel_cuda(const Tensor& self);
Tensor sqrt_kernel_cuda(const Tensor& self);
Tensor rsqrt_kernel_cuda(const Tensor& self);
Tensor square_kernel_cuda(const Tensor& self);
Tensor pow_kernel_cuda(const Tensor& self, const Tensor& other);

// --- Binary Ops ---

template<typename Functor>
void binary_float_op_kernel_into(const Tensor& self, const Tensor& other, Tensor& result,
                                 Functor functor) {
    if (result.numel() == 0) return;
    const DType out_dtype = result.dtype();
    Tensor a = self.dtype() == out_dtype ? self : self.to(out_dtype);
    Tensor b = other.dtype() == out_dtype ? other : other.to(out_dtype);
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(a)
        .add_input(b)
        .build();

    switch (out_dtype) {
        case DType::Float16:
            gpu_kernel(iter, [functor] __host__ __device__(Half lhs, Half rhs) -> Half {
                return functor(lhs, rhs);
            });
            break;
        case DType::BFloat16:
            gpu_kernel(iter, [functor] __host__ __device__(BFloat16 lhs,
                                                  BFloat16 rhs) -> BFloat16 {
                return functor(lhs, rhs);
            });
            break;
        case DType::Float32:
            gpu_kernel(iter, [functor] __host__ __device__(float lhs, float rhs) -> float {
                return functor(lhs, rhs);
            });
            break;
        case DType::Float64:
            gpu_kernel(iter, [functor] __host__ __device__(double lhs, double rhs) -> double {
                return functor(lhs, rhs);
            });
            break;
        default:
            TP_THROW(TypeError, "CUDA binary op: Unsupported output dtype");
    }
}

template<typename Functor>
Tensor binary_float_op_kernel_v2(const Tensor& self, const Tensor& other, Functor functor) {
    // The operands meet in their common broadcast shape; the iterator reads
    // each at its own positions of it.
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));

    DType out_dtype = self.dtype();
    if (isIntegralType(out_dtype)) out_dtype = DType::Float32;

    Tensor result = Tensor::empty(out_shape, out_dtype, self.device());
    binary_float_op_kernel_into(self, other, result, functor);
    return result;
}

struct PowFunctor { template<typename T> __device__ T operator()(T a, T b) const { return ::pow(a, b); } };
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
// Dtype for an elementwise op between a tensor and a 0-dim operand created
// from a Python scalar: the placeholder side does not widen the result, it
// adopts the tensor side's dtype. A floating scalar acting on an integer
// tensor still promotes to Float32, a complex scalar to ComplexFloat.
inline DType wrapped_scalar_pair_dtype(DType tensor_dtype, DType scalar_dtype) {
    if (isFloatingOrComplexType(tensor_dtype)) return tensor_dtype;
    if (isComplexType(scalar_dtype)) return DType::ComplexFloat;
    if (isFloatingType(scalar_dtype)) return DType::Float32;
    return tensor_dtype;
}
Tensor pow_kernel_cuda(const Tensor& self, const Tensor& other) {
    const bool self_wrapped =
        self.dim() == 0 && self.unsafeGetTensorImpl()->is_wrapped_number();
    const bool other_wrapped =
        other.dim() == 0 && other.unsafeGetTensorImpl()->is_wrapped_number();
    DType rd = promoteTypes(self.dtype(), other.dtype());
    if (self_wrapped != other_wrapped) {
        rd = self_wrapped
            ? wrapped_scalar_pair_dtype(other.dtype(), self.dtype())
            : wrapped_scalar_pair_dtype(self.dtype(), other.dtype());
    }
    if (isComplexType(rd)) {
        std::vector<int64_t> out_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(self.shape()),
            static_cast<std::vector<int64_t>>(other.shape()));
        Tensor result = Tensor::empty(out_shape, rd, self.device());
        if (result.numel() == 0) return result;
        Tensor a = self.to(rd);
        Tensor b = other.to(rd);
        TensorIterator iter = TensorIteratorConfig()
            .check_all_same_dtype(true)
            .add_output(result)
            .add_const_input(a)
            .add_const_input(b)
            .build();
        switch (rd) {
            case DType::ComplexHalf:
                gpu_kernel(iter, [] __host__ __device__(
                    tensorplay::complex<Half> base,
                    tensorplay::complex<Half> exponent) {
                    const auto b = static_cast<tensorplay::complex<float>>(base);
                    const auto e = static_cast<tensorplay::complex<float>>(exponent);
                    return static_cast<tensorplay::complex<Half>>(
                        tensorplay_complex_math::pow(b, e));
                });
                break;
            case DType::ComplexFloat:
                gpu_kernel(iter, [] __host__ __device__(
                    tensorplay::complex<float> base,
                    tensorplay::complex<float> exponent) {
                    return tensorplay_complex_math::pow(base, exponent);
                });
                break;
            case DType::ComplexDouble:
                gpu_kernel(iter, [] __host__ __device__(
                    tensorplay::complex<double> base,
                    tensorplay::complex<double> exponent) {
                    return tensorplay_complex_math::pow(base, exponent);
                });
                break;
            case DType::BComplex32:
                gpu_kernel(iter, [] __host__ __device__(
                    tensorplay::complex<BFloat16> base,
                    tensorplay::complex<BFloat16> exponent) {
                    const auto b = static_cast<tensorplay::complex<float>>(base);
                    const auto e = static_cast<tensorplay::complex<float>>(exponent);
                    return static_cast<tensorplay::complex<BFloat16>>(
                        tensorplay_complex_math::pow(b, e));
                });
                break;
            default:
                TP_THROW(NotImplementedError, "CUDA pow: unsupported complex dtype");
        }
        return result;
    }
    // Same-dtype elementwise path: cast both sides to the result dtype and
    // stretch a lower-rank operand to the common shape, since the shared
    // binary kernel requires matching shapes.
    Tensor a = self.dtype() == rd ? self : self.to(rd);
    Tensor b = other.dtype() == rd ? other : other.to(rd);
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    if (static_cast<std::vector<int64_t>>(a.shape()) != out_shape) {
        a = a.expand(out_shape);
    }
    if (static_cast<std::vector<int64_t>>(b.shape()) != out_shape) {
        b = b.expand(out_shape);
    }
    return binary_float_op_kernel_v2(a, b, PowFunctor());
}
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

Tensor& pow_tensor_tensor_out_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    const bool self_wrapped =
        self.dim() == 0 && self.unsafeGetTensorImpl()->is_wrapped_number();
    const bool other_wrapped =
        other.dim() == 0 && other.unsafeGetTensorImpl()->is_wrapped_number();
    DType rd = promoteTypes(self.dtype(), other.dtype());
    if (self_wrapped != other_wrapped) {
        rd = self_wrapped
            ? wrapped_scalar_pair_dtype(other.dtype(), self.dtype())
            : wrapped_scalar_pair_dtype(self.dtype(), other.dtype());
    }
    if (isComplexType(rd)) {
        return write_out(out, pow_kernel_cuda(self, other));
    }
    // Same-dtype elementwise path: the answer width follows the promoting
    // binary kernel (integral pairs answer in Float32).
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType out_dtype = rd;
    if (isIntegralType(out_dtype)) out_dtype = DType::Float32;
    if (destination_takes(out, self.device(), out_dtype, out_shape) &&
        read_while_write_is_safe(self, out) && read_while_write_is_safe(other, out)) {
        binary_float_op_kernel_into(self, other, out, PowFunctor());
        return out;
    }
    return write_out(out, pow_kernel_cuda(self, other));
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

Tensor& float_power_tensor_tensor_out_cuda(const Tensor& self, const Tensor& exponent, Tensor& out) {
    // The pair widens to double width (complex pairs to double complex)
    // before the power, so the destination width follows that widening.
    const DType dt = (isComplexType(self.dtype()) || isComplexType(exponent.dtype()))
                         ? DType::ComplexDouble
                         : DType::Float64;
    return pow_tensor_tensor_out_cuda(self.to(dt), exponent.to(dt), out);
}

Tensor float_power_tensor_tensor_cuda(const Tensor& self, const Tensor& exponent) {
    const DType dt = (isComplexType(self.dtype()) || isComplexType(exponent.dtype()))
                         ? DType::ComplexDouble
                         : DType::Float64;
    Tensor out = Tensor::empty(
        broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()),
                         static_cast<std::vector<int64_t>>(exponent.shape())),
        dt, self.device());
    return float_power_tensor_tensor_out_cuda(self, exponent, out);
}

Tensor& float_power_tensor_scalar_out_cuda(const Tensor& self, const Scalar& exponent, Tensor& out) {
    const DType dt = (isComplexType(self.dtype()) || exponent.isComplex())
                         ? DType::ComplexDouble
                         : DType::Float64;
    return pow_tensor_scalar_out_cuda(self.to(dt), exponent, out);
}

Tensor float_power_tensor_scalar_cuda(const Tensor& self, const Scalar& exponent) {
    const DType dt = (isComplexType(self.dtype()) || exponent.isComplex())
                         ? DType::ComplexDouble
                         : DType::Float64;
    Tensor out = Tensor::empty(self.shape(), dt, self.device());
    return float_power_tensor_scalar_out_cuda(self, exponent, out);
}

// The activation TU instantiates this template for the rrelu backward
// functors; the definition lives here, so export both instantiations.
template Tensor binary_float_op_kernel_v2<RreluWithNoiseTrainBackwardFunctor>(
    const Tensor&, const Tensor&, RreluWithNoiseTrainBackwardFunctor);
template Tensor binary_float_op_kernel_v2<RreluWithNoiseEvalBackwardFunctor>(
    const Tensor&, const Tensor&, RreluWithNoiseEvalBackwardFunctor);
template Tensor binary_float_op_kernel_v2<RreluWithNoiseFunctor>(
    const Tensor&, const Tensor&, RreluWithNoiseFunctor);

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("pow.Tensor_Tensor", pow_kernel_cuda);
    m.impl("pow.Tensor_Scalar", pow_scalar_kernel_cuda);
    m.impl("pow.Scalar", pow_scalar_tensor_kernel_cuda);
    m.impl("pow.Tensor_Tensor_out", pow_tensor_tensor_out_cuda);
    m.impl("pow.Tensor_Scalar_out", pow_tensor_scalar_out_cuda);
    m.impl("float_power.Tensor_Tensor_out", float_power_tensor_tensor_out_cuda);
    m.impl("float_power.Tensor_Scalar_out", float_power_tensor_scalar_out_cuda);
    m.impl("float_power.Tensor_Scalar", float_power_tensor_scalar_cuda);
    m.impl("float_power.Tensor_Tensor", float_power_tensor_tensor_cuda);
    m.impl("float_power", float_power_tensor_tensor_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
