// Unary hyperbolic kernels: the forward maps.
#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor cosh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxCosh{});
    return unary_float_op_kernel_v2(self, CoshFunctor());
}

Tensor sinh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSinh{});
    return unary_float_op_kernel_v2(self, SinhFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(cosh, CoshFunctor)
TP_FLOAT_UNARY_OUT(sinh, SinhFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryTrigonometricKernels) {
    m.impl("cosh", cosh_kernel_cuda);
    m.impl("cosh.out", cosh_out_cuda);
    m.impl("sinh", sinh_kernel_cuda);
    m.impl("sinh.out", sinh_out_cuda);
}

}  // namespace tensorplay::cuda
