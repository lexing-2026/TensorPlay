// Pointwise CUDA kernels: the element loop shared by the binary floating
// ops, and the power with a tensor exponent.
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
    m.impl("pow.Tensor_Tensor_out", pow_tensor_tensor_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
