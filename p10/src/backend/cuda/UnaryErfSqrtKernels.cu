// Unary exponential kernels: the error functions and the square roots.
#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor erf_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, ErfFunctor()); }

Tensor erfc_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, ErfcFunctor()); }

Tensor sqrt_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSqrt{});
    return unary_float_op_kernel_v2(self, SqrtFunctor());
}

Tensor rsqrt_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxRsqrt{});
    return unary_float_op_kernel_v2(self, RsqrtFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(erf, ErfFunctor)
TP_FLOAT_UNARY_OUT(erfc, ErfcFunctor)
TP_FLOAT_UNARY_OUT(sqrt, SqrtFunctor)
TP_FLOAT_UNARY_OUT(rsqrt, RsqrtFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryExponentialKernels) {
    m.impl("erf", erf_kernel_cuda);
    m.impl("erf.out", erf_out_cuda);
    m.impl("erfc", erfc_kernel_cuda);
    m.impl("erfc.out", erfc_out_cuda);
    m.impl("sqrt", sqrt_kernel_cuda);
    m.impl("sqrt.out", sqrt_out_cuda);
    m.impl("rsqrt", rsqrt_kernel_cuda);
    m.impl("rsqrt.out", rsqrt_out_cuda);
}

}  // namespace tensorplay::cuda
