// Unary exponential kernels: the natural exponential and expm1.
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

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(exp, ExpFunctor)
TP_FLOAT_UNARY_OUT(expm1, Expm1Functor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryExponentialKernels) {
    m.impl("exp", exp_kernel_cuda);
    m.impl("exp.out", exp_out_cuda);
    m.impl("expm1", expm1_kernel_cuda);
    m.impl("expm1.out", expm1_out_cuda);
}

}  // namespace tensorplay::cuda
