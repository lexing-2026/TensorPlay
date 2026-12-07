#pragma once

// Comparison and selection plumbing shared by the pointwise comparison
// families: the dtype check, the tensor and scalar dispatch drivers, the
// per-operator functors and the complex comparison helper.  Each operator
// translation unit includes this and instantiates only its own functor.

#include "PointwiseCommon.cuh"
#include "Quantizer.h"

namespace tensorplay {
namespace cuda {

// Complex values have no order: lt/le/gt/ge refuse them by name.
inline void check_orderable(DType dtype) {
    if (isComplexType(dtype)) {
        TP_THROW(NotImplementedError, "comparison not implemented for '", toString(dtype), "'");
    }
}

template <bool AllowFloat8, typename Functor>
Tensor comparison_op_kernel(const Tensor& self, const Tensor& other, Functor functor) {
    if (isQuantizedType(self.dtype()) || isQuantizedType(other.dtype())) {
        Tensor a = isQuantizedType(self.dtype()) ? quantized::quantizer_of(self)->dequantize(self) : self;
        Tensor b = isQuantizedType(other.dtype()) ? quantized::quantizer_of(other)->dequantize(other) : other;
        return comparison_op_kernel<AllowFloat8>(a, b, functor);
    }
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType common_dtype = promoteTypes(self.dtype(), other.dtype());
    check_orderable(common_dtype);
    Tensor result = Tensor::empty(out_shape, DType::Bool, self.device());
    Tensor a = (self.dtype() == common_dtype) ? self : self.to(common_dtype);
    Tensor b = (other.dtype() == common_dtype) ? other : other.to(common_dtype);
    if (result.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(result)
        .add_input(a)
        .add_input(b)
        .build();

    #define COMP_CASE(ctype, name) \
    case DType::name: \
        gpu_kernel(iter, [functor] __host__ __device__(ctype lhs, ctype rhs) -> bool { \
            return functor(lhs, rhs); \
        }); \
        break;
    switch (common_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(COMP_CASE)
        default:
            if constexpr (AllowFloat8) {
                switch (common_dtype) {
                    TENSORPLAY_FORALL_FP8_TYPES(COMP_CASE)
                    default: TP_THROW(TypeError, "CUDA comparison: Unsupported dtype");
                }
            } else {
                TP_THROW(TypeError, "CUDA comparison: Unsupported dtype");
            }
    }
    #undef COMP_CASE
    return result;
}

template <bool AllowFloat8, typename Functor>
Tensor comparison_scalar_op_kernel(const Tensor& self, Scalar other, Functor functor) {
    if (isQuantizedType(self.dtype())) {
        Tensor input = quantized::quantizer_of(self)->dequantize(self);
        return comparison_scalar_op_kernel<AllowFloat8>(input, other, functor);
    }
    DType common = result_type_with_scalar_cuda(self, other);
    check_orderable(common);
    Tensor in = (self.dtype() == common) ? self : self.to(common);
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(in.shape()), DType::Bool, self.device());
    if (in.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(result)
        .add_input(in)
        .build();

    #define COMP_SCALAR_CASE(ctype, name) \
    case DType::name: { \
        const ctype rhs = other.to<ctype>(); \
        gpu_kernel(iter, [functor, rhs] __host__ __device__(ctype lhs) -> bool { \
            return functor(lhs, rhs); \
        }); \
        break; \
    }
    switch (common) {
        TENSORPLAY_FORALL_SCALAR_TYPES(COMP_SCALAR_CASE)
        default:
            if constexpr (AllowFloat8) {
                switch (common) {
                    TENSORPLAY_FORALL_FP8_TYPES(COMP_SCALAR_CASE)
                    default: TP_THROW(TypeError, "CUDA comparison: Unsupported dtype");
                }
            } else {
                TP_THROW(TypeError, "CUDA comparison: Unsupported dtype");
            }
    }
    #undef COMP_SCALAR_CASE
    return result;
}

struct EqFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a == b; } };
struct NeFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a != b; } };
struct LtFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a < b; } };
struct LeFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a <= b; } };
struct GtFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a > b; } };
struct GeFunctor { template<typename T> __device__ bool operator()(T a, T b) const { return a >= b; } };

template <typename complex_t, typename math_t, typename Functor>
Tensor complex_comparison_kernel(const Tensor& self, const Tensor& other,
                                 Functor functor) {
    const DType rd = promoteTypes(self.dtype(), other.dtype());
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    Tensor result = Tensor::empty(out_shape, DType::Bool, self.device());
    if (result.numel() == 0) return result;
    Tensor a = self.to(rd);
    Tensor b = other.to(rd);
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(result)
        .add_const_input(a)
        .add_const_input(b)
        .build();
    gpu_kernel(iter, [functor] __host__ __device__(complex_t lhs, complex_t rhs) -> bool {
        return functor(static_cast<math_t>(lhs), static_cast<math_t>(rhs));
    });
    return result;
}

template <typename Functor>
Tensor complex_comparison_kernel(const Tensor& self, const Tensor& other,
                                 Functor functor) {
    const DType rd = promoteTypes(self.dtype(), other.dtype());
    switch (rd) {
        case DType::ComplexHalf:
            return complex_comparison_kernel<tensorplay::complex<Half>,
                                              tensorplay::complex<float>>(
                self, other, functor);
        case DType::ComplexFloat:
            return complex_comparison_kernel<tensorplay::complex<float>,
                                              tensorplay::complex<float>>(
                self, other, functor);
        case DType::ComplexDouble:
            return complex_comparison_kernel<tensorplay::complex<double>,
                                              tensorplay::complex<double>>(
                self, other, functor);
        case DType::BComplex32:
            return complex_comparison_kernel<tensorplay::complex<BFloat16>,
                                              tensorplay::complex<float>>(
                self, other, functor);
        default:
            TP_THROW(NotImplementedError, "CUDA complex comparison: unsupported dtype");
    }
}

} // namespace cuda
} // namespace tensorplay
