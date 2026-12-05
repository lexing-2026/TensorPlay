#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor exp_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxExp{});
    return unary_float_op_kernel_v2(self, ExpFunctor());
}

Tensor expm1_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxExpm1{});
    return unary_float_op_kernel_v2(self, Expm1Functor());
}

Tensor erf_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, ErfFunctor()); }

Tensor erfc_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, ErfcFunctor()); }

Tensor log_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog{});
    return unary_float_op_kernel_v2(self, LogFunctor());
}

Tensor log10_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog10{});
    return unary_float_op_kernel_v2(self, Log10Functor());
}

Tensor log1p_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog1p{});
    return unary_float_op_kernel_v2(self, Log1pFunctor());
}

Tensor log2_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog2{});
    return unary_float_op_kernel_v2(self, Log2Functor());
}

Tensor lgamma_kernel_cuda(const Tensor& self) { return unary_float_op_kernel_v2(self, LgammaFunctor()); }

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

TP_FLOAT_UNARY_OUT(exp, ExpFunctor)
TP_FLOAT_UNARY_OUT(expm1, Expm1Functor)
TP_FLOAT_UNARY_OUT(erf, ErfFunctor)
TP_FLOAT_UNARY_OUT(erfc, ErfcFunctor)
TP_FLOAT_UNARY_OUT(log, LogFunctor)
TP_FLOAT_UNARY_OUT(log10, Log10Functor)
TP_FLOAT_UNARY_OUT(log1p, Log1pFunctor)
TP_FLOAT_UNARY_OUT(log2, Log2Functor)
TP_FLOAT_UNARY_OUT(lgamma, LgammaFunctor)
TP_FLOAT_UNARY_OUT(sqrt, SqrtFunctor)
TP_FLOAT_UNARY_OUT(rsqrt, RsqrtFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryExponentialKernels) {
    m.impl("exp", exp_kernel_cuda);
    m.impl("exp.out", exp_out_cuda);
    m.impl("expm1", expm1_kernel_cuda);
    m.impl("expm1.out", expm1_out_cuda);
    m.impl("erf", erf_kernel_cuda);
    m.impl("erf.out", erf_out_cuda);
    m.impl("erfc", erfc_kernel_cuda);
    m.impl("erfc.out", erfc_out_cuda);
    m.impl("log", log_kernel_cuda);
    m.impl("log.out", log_out_cuda);
    m.impl("log10", log10_kernel_cuda);
    m.impl("log10.out", log10_out_cuda);
    m.impl("log1p", log1p_kernel_cuda);
    m.impl("log1p.out", log1p_out_cuda);
    m.impl("log2", log2_kernel_cuda);
    m.impl("log2.out", log2_out_cuda);
    m.impl("lgamma", lgamma_kernel_cuda);
    m.impl("lgamma.out", lgamma_out_cuda);
    m.impl("sqrt", sqrt_kernel_cuda);
    m.impl("sqrt.out", sqrt_out_cuda);
    m.impl("rsqrt", rsqrt_kernel_cuda);
    m.impl("rsqrt.out", rsqrt_out_cuda);
}

} // namespace tensorplay::cuda
