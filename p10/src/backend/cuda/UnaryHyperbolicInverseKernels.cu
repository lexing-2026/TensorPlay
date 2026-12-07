// Unary hyperbolic kernels: the inverse maps.
#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor acosh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAcosh{});
    return unary_float_op_kernel_v2(self, AcoshFunctor());
}

Tensor asinh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAsinh{});
    return unary_float_op_kernel_v2(self, AsinhFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(acosh, AcoshFunctor)
TP_FLOAT_UNARY_OUT(asinh, AsinhFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryTrigonometricKernels) {
    m.impl("acosh", acosh_kernel_cuda);
    m.impl("acosh.out", acosh_out_cuda);
    m.impl("asinh", asinh_kernel_cuda);
    m.impl("asinh.out", asinh_out_cuda);
}

}  // namespace tensorplay::cuda
