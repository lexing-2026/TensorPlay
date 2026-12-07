// Unary special functions - CUDA kernels.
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

// Reflection to a positive argument, recurrence up to ten, then the
// asymptotic series in 1/v^2.  The poles are compile-time constants: a signed
// zero keeps its one-sided limit and a negative integer has no finite value.
// The series is written out rather than looped over a coefficient table so the
// device backend keeps it in registers.
struct DigammaWideFn : GenFnBase<DigammaWideFn> {
    __host__ __device__ double run(double v) const {
#if defined(USE_COREX)
        // This device has no wide transcendental functions: log and exp return
        // constants for double arguments, so the finite value is evaluated in
        // single precision.  Poles and non-finite inputs are assembled from
        // their double bit patterns, because widening a single-precision
        // special value does not preserve it on this device.
        const unsigned long long bits =
            __builtin_bit_cast(unsigned long long, v);
        const unsigned long long exponent = (bits >> 52) & 0x7ffull;
        const unsigned long long mantissa = bits & 0x000fffffffffffffull;
        if (exponent == 0x7ffull) {  // infinity or NaN
            const bool positive_infinity = mantissa == 0 && (bits >> 63) == 0;
            return __builtin_bit_cast(
                double, positive_infinity ? 0x7ff0000000000000ull
                                          : 0x7ff8000000000000ull);
        }
        if (bits == 0ull) {  // +0
            return __builtin_bit_cast(double, 0xfff0000000000000ull);
        }
        if (bits == 0x8000000000000000ull) {  // -0
            return __builtin_bit_cast(double, 0x7ff0000000000000ull);
        }
        if ((bits >> 63) != 0 && exponent >= 1023 && mantissa == 0) {
            // A negative integer is a pole.
            return __builtin_bit_cast(double, 0x7ff8000000000000ull);
        }
        return static_cast<double>(runf(static_cast<float>(v)));
#else
        double result = 0.0;
        if (v == 0.0) return ::copysign(HUGE_VAL, -v);
        if (v < 0.0) {
            if (v == ::trunc(v)) return NAN;
            double whole = 0.0;
            const double frac = ::modf(v, &whole);
            constexpr double kPi = 3.14159265358979323846;
            result = -kPi / ::tan(kPi * frac);
            v = 1.0 - v;
        }
        while (v < 10.0) {
            result -= 1.0 / v;
            v += 1.0;
        }
        double y = 0.0;
        if (v < 1.0e17) {
            const double z = 1.0 / (v * v);
            y = 8.33333333333333333333e-2;
            y = y * z + -2.10927960927960927961e-2;
            y = y * z + 7.57575757575757575758e-3;
            y = y * z + -4.16666666666666666667e-3;
            y = y * z + 3.96825396825396825397e-3;
            y = y * z + -8.33333333333333333333e-3;
            y = y * z + 8.33333333333333333333e-2;
            y = z * y;
        }
        return ::log(v) - (0.5 / v) - y + result;
#endif
    }

#if defined(USE_COREX)
    __host__ __device__ float runf(float v) const {
        float result = 0.0f;
        if (v == 0.0f) return ::copysignf(HUGE_VALF, -v);
        if (v < 0.0f) {
            if (v == ::truncf(v)) return NAN;
            float whole = 0.0f;
            const float frac = ::modff(v, &whole);
            constexpr float kPiF = 3.14159265358979323846f;
            result = -kPiF / ::tanf(kPiF * frac);
            v = 1.0f - v;
        }
        while (v < 10.0f) {
            result -= 1.0f / v;
            v += 1.0f;
        }
        float y = 0.0f;
        if (v < 1.0e17f) {
            const float z = 1.0f / (v * v);
            y = 8.33333333333333333333e-2f;
            y = y * z + -2.10927960927960927961e-2f;
            y = y * z + 7.57575757575757575758e-3f;
            y = y * z + -4.16666666666666666667e-3f;
            y = y * z + 3.96825396825396825397e-3f;
            y = y * z + -8.33333333333333333333e-3f;
            y = y * z + 8.33333333333333333333e-2f;
            y = z * y;
        }
        return ::logf(v) - (0.5f / v) - y + result;
    }
#endif
};

Tensor digamma_cuda(const Tensor& self) {
#if !defined(USE_COREX)
    if (self.dtype() != DType::Float64) {
        return float_math_cuda(self, HFn34{}, "digamma");
    }
#endif
    return float_math_cuda(self, DigammaWideFn{}, "digamma");
}

Tensor& digamma_inplace_cuda(Tensor& self) {
    // In-place takes the same staging-buffer route as the allocating form: the
    // elementwise iterator is built for disjoint operands, so aliased
    // output/input is served by compute-and-hand-over.
    return write_out(self, digamma_cuda(self));
}

Tensor i0_cuda(const Tensor& self) {
    // Chebyshev expansion, valid over the whole range; see i0_cpu.
    return float_math_cuda(self, HFn35{}, "i0");
}

Tensor& i0_out_cuda(const Tensor& self, Tensor& out) {
    // The destination is written by the same launch that reads the operand, so
    // the in-place form needs no staging copy.
    return float_math_out(self, out, HFn35{}, "i0");
}

void nan_to_num_into(const Tensor& self, Tensor& out, double nan_v,
                     const std::optional<double>& posinf, const std::optional<double>& neginf) {
    if (out.numel() == 0) return;
    if (isIntegralType(self.dtype(), true)) {
        out.copy_(self);
        return;
    }

    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(self)
        .build();
    if (isComplexType(self.dtype())) {
        switch (self.dtype()) {
            case DType::ComplexFloat: {
                using value_t = float;
                using complex_t = tensorplay::complex<value_t>;
                value_t nan_replacement = static_cast<value_t>(nan_v);
                value_t posinf_replacement = posinf.has_value()
                    ? static_cast<value_t>(*posinf)
                    : std::numeric_limits<value_t>::max();
                value_t neginf_replacement = neginf.has_value()
                    ? static_cast<value_t>(*neginf)
                    : std::numeric_limits<value_t>::lowest();
                gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(tensorplay::complex<float> value) -> tensorplay::complex<float> {
                    return tensorplay::complex<float>(
                        nan_to_num_replace_cuda(
                            value.real(), nan_replacement, posinf_replacement,
                            neginf_replacement),
                        nan_to_num_replace_cuda(
                            value.imag(), nan_replacement, posinf_replacement,
                            neginf_replacement));
                });
                break;
            }
            case DType::ComplexDouble: {
                using value_t = double;
                using complex_t = tensorplay::complex<value_t>;
                value_t nan_replacement = static_cast<value_t>(nan_v);
                value_t posinf_replacement = posinf.has_value()
                    ? static_cast<value_t>(*posinf)
                    : std::numeric_limits<value_t>::max();
                value_t neginf_replacement = neginf.has_value()
                    ? static_cast<value_t>(*neginf)
                    : std::numeric_limits<value_t>::lowest();
                gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(tensorplay::complex<double> value) -> tensorplay::complex<double> {
                    return tensorplay::complex<double>(
                        nan_to_num_replace_cuda(
                            value.real(), nan_replacement, posinf_replacement,
                            neginf_replacement),
                        nan_to_num_replace_cuda(
                            value.imag(), nan_replacement, posinf_replacement,
                            neginf_replacement));
                });
                break;
            }
            default:
                TP_THROW(NotImplementedError,
                         "nan_to_num: reduced complex types are not supported on CUDA");
        }
    } else {
#define TP_NTN_FLOAT(ctype, name_) \
        case DType::name_: { \
            ctype nan_replacement = static_cast<ctype>(nan_v); \
            ctype posinf_replacement = posinf.has_value() \
                ? static_cast<ctype>(*posinf) \
                : std::numeric_limits<ctype>::max(); \
            ctype neginf_replacement = neginf.has_value() \
                ? static_cast<ctype>(*neginf) \
                : std::numeric_limits<ctype>::lowest(); \
            gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(ctype value) -> ctype { \
                return nan_to_num_replace_cuda( \
                    value, nan_replacement, posinf_replacement, \
                    neginf_replacement); \
            }); \
            break; \
        }
        switch (self.dtype()) {
            TP_NTN_FLOAT(float, Float32)
            TP_NTN_FLOAT(double, Float64)
            TP_NTN_FLOAT(Half, Float16)
            TP_NTN_FLOAT(BFloat16, BFloat16)
            default: TP_THROW(TypeError, "nan_to_num: unsupported dtype");
        }
#undef TP_NTN_FLOAT
    }
    CUDA_CHECK(cudaGetLastError());
}

Tensor nan_to_num_cuda(const Tensor& self, const Scalar& nan,
                       const std::optional<Scalar>& posinf, const std::optional<Scalar>& neginf) {
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    nan_to_num_into(self, out, nan.toDouble(),
                    posinf.has_value() ? std::optional<double>(posinf->toDouble()) : std::nullopt,
                    neginf.has_value() ? std::optional<double>(neginf->toDouble()) : std::nullopt);
    return out;
}

Tensor& nan_to_num_out_cuda(const Tensor& self, std::optional<double> nan,
                            std::optional<double> posinf,
                            std::optional<double> neginf, Tensor& out) {
    if (destination_takes(out, self.device(), self.dtype(), shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        nan_to_num_into(self, out, nan.value_or(0.0), posinf, neginf);
        return out;
    }
    return write_out(out, nan_to_num_cuda(self, Scalar(nan.value_or(0.0)),
                                          posinf.has_value() ? std::optional<Scalar>(Scalar(*posinf)) : std::nullopt,
                                          neginf.has_value() ? std::optional<Scalar>(Scalar(*neginf)) : std::nullopt));
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("digamma", digamma_cuda);
    m.impl("digamma_", digamma_inplace_cuda);
    m.impl("i0", i0_cuda);
    m.impl("i0.out", i0_out_cuda);
    m.impl("nan_to_num", nan_to_num_cuda);
    m.impl("nan_to_num.out", nan_to_num_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
