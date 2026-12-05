#include "QuantTensorOperators.h"
// Pointwise CUDA kernels: core unary family.
#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor abs_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        DType out_dt = toRealValueType(self.dtype());
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), out_dt,
            self.device());
        if (result.numel() == 0) return result;
        switch (self.dtype()) {
            case DType::ComplexHalf:
                complex_abs_loop<tensorplay::complex<Half>,
                                 tensorplay::complex<float>, Half>(self, result);
                break;
            case DType::ComplexFloat:
                complex_abs_loop<tensorplay::complex<float>,
                                 tensorplay::complex<float>, float>(self, result);
                break;
            case DType::ComplexDouble:
                complex_abs_loop<tensorplay::complex<double>,
                                 tensorplay::complex<double>, double>(self, result);
                break;
            case DType::BComplex32:
                complex_abs_loop<tensorplay::complex<BFloat16>,
                                 tensorplay::complex<float>, BFloat16>(self, result);
                break;
            default:
                TP_THROW(NotImplementedError, "CUDA abs: unsupported complex dtype");
        }
        return result;
    }
    return unary_op_kernel_v2(self, AbsFunctor());
}
template <typename complex_t, typename math_t>
void complex_sign_loop(const Tensor& input, const Tensor& output) {
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_const_input(input)
        .build();
    gpu_kernel(iter, [] __host__ __device__(complex_t value) -> complex_t {
        const math_t z = static_cast<math_t>(value);
        const auto real = z.real();
        const auto imag = z.imag();
        const auto magnitude = ::sqrt(real * real + imag * imag);
        if (magnitude == 0) return complex_t(0, 0);
        return static_cast<complex_t>(z / math_t(magnitude, 0));
    });
}

Tensor sign_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
        if (self.numel() == 0) return result;
        switch (self.dtype()) {
            case DType::ComplexHalf:
                complex_sign_loop<tensorplay::complex<Half>,
                                  tensorplay::complex<float>>(self, result);
                break;
            case DType::ComplexFloat:
                complex_sign_loop<tensorplay::complex<float>,
                                  tensorplay::complex<float>>(self, result);
                break;
            case DType::ComplexDouble:
                complex_sign_loop<tensorplay::complex<double>,
                                  tensorplay::complex<double>>(self, result);
                break;
            case DType::BComplex32:
                complex_sign_loop<tensorplay::complex<BFloat16>,
                                  tensorplay::complex<float>>(self, result);
                break;
            default:
                TP_THROW(NotImplementedError, "CUDA sign: unsupported complex dtype");
        }
        return result;
    }
    return unary_op_kernel_v2(self, SignFunctor());
}

Tensor neg_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxNeg{});
    return unary_op_kernel_v2(self, NegFunctor());
}
Tensor square_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSquare{});
    return unary_op_kernel_v2(self, SquareFunctor());
}

Tensor tanh_kernel_cuda(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 5);

    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxTanh{});
    return unary_float_op_kernel_v2(self, TanhFunctor());
}
Tensor sigmoid_kernel_cuda(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 4);

    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSigmoid{});
    return unary_float_op_kernel_v2(self, SigmoidFunctor());
}

Tensor ceil_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, CeilFunctor()); }
Tensor floor_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, FloorFunctor()); }
Tensor round_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, RoundFunctor()); }
Tensor trunc_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, TruncFunctor()); }
Tensor frac_kernel_cuda(const Tensor& self) {
    if (isIntegralType(self.dtype())) {
        TP_THROW(NotImplementedError, "frac is not implemented for integral tensors");
    }
    return unary_float_op_kernel_v2(self, FracFunctor());
}

// --- out= entries ---
// The composite out= wrappers compute a fresh tensor and copy it into the
// caller's buffer; these run the same body straight into a destination that
// already matches what the allocating form produces.  A destination that
// needs a resize, a cast, or that overlaps an operand in an unsafe way keeps
// the compute-and-hand-over route inside the helpers.

#define TP_KEEP_UNARY_OUT(op, FunctorType)                                    \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_op_kernel_out(self, out, FunctorType());                 \
    }

TP_KEEP_UNARY_OUT(abs, AbsFunctor)
TP_KEEP_UNARY_OUT(neg, NegFunctor)
TP_KEEP_UNARY_OUT(square, SquareFunctor)
TP_KEEP_UNARY_OUT(sign, SignFunctor)
TP_KEEP_UNARY_OUT(trunc, TruncFunctor)

Tensor& frac_out_cuda(const Tensor& self, Tensor& out) {
    if (isIntegralType(self.dtype()) || isComplexType(self.dtype())) {
        return write_out(out, frac_kernel_cuda(self));
    }
    return unary_float_op_kernel_out(self, out, FracFunctor());
}

TP_KEEP_UNARY_OUT(ceil, CeilFunctor)
TP_KEEP_UNARY_OUT(floor, FloorFunctor)
TP_KEEP_UNARY_OUT(round, RoundFunctor)

// tanh and sigmoid carry a second registration that serves quantized and
// complex inputs, so the cases the direct path does not cover go back through
// the dispatcher and land on whichever implementation the operator resolves to.
Tensor& tanh_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {
        return write_out(out, ops::tanh(self));
    }
    return unary_float_op_kernel_out(self, out, TanhFunctor());
}

Tensor& sigmoid_out_cuda(const Tensor& self, Tensor& out) {
    if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {
        return write_out(out, ops::sigmoid(self));
    }
    return unary_float_op_kernel_out(self, out, SigmoidFunctor());
}

#undef TP_KEEP_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("abs", abs_kernel_cuda);
    m.impl("neg", neg_kernel_cuda);
    m.impl("square", square_kernel_cuda);
    m.impl("sign", sign_kernel_cuda);

    m.impl("ceil", ceil_kernel_cuda);
    m.impl("floor", floor_kernel_cuda);
    m.impl("round", round_kernel_cuda);

    m.impl("tanh", tanh_kernel_cuda);
    m.impl("trunc", trunc_kernel_cuda);
    m.impl("frac", frac_kernel_cuda);

    m.impl("sigmoid", sigmoid_kernel_cuda);

    // out= entries: write the same body straight into a matching destination.
    m.impl("abs.out", abs_out_cuda);
    m.impl("neg.out", neg_out_cuda);
    m.impl("square.out", square_out_cuda);
    m.impl("sign.out", sign_out_cuda);
    m.impl("trunc.out", trunc_out_cuda);
    m.impl("frac.out", frac_out_cuda);

    m.impl("ceil.out", ceil_out_cuda);
    m.impl("floor.out", floor_out_cuda);
    m.impl("round.out", round_out_cuda);
    m.impl("tanh.out", tanh_out_cuda);
    m.impl("sigmoid.out", sigmoid_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
