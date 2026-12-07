// Unary trigonometric kernels: the inverse circular maps.
#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor acos_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAcos{});
    return unary_float_op_kernel_v2(self, AcosFunctor());
}

Tensor asin_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAsin{});
    return unary_float_op_kernel_v2(self, AsinFunctor());
}

Tensor atan_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAtan{});
    return unary_float_op_kernel_v2(self, AtanFunctor());
}

Tensor atanh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAtanh{});
    return unary_float_op_kernel_v2(self, AtanhFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(acos, AcosFunctor)
TP_FLOAT_UNARY_OUT(asin, AsinFunctor)
TP_FLOAT_UNARY_OUT(atan, AtanFunctor)
TP_FLOAT_UNARY_OUT(atanh, AtanhFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryTrigonometricKernels) {
    m.impl("acos", acos_kernel_cuda);
    m.impl("acos.out", acos_out_cuda);
    m.impl("asin", asin_kernel_cuda);
    m.impl("asin.out", asin_out_cuda);
    m.impl("atan", atan_kernel_cuda);
    m.impl("atan.out", atan_out_cuda);
    m.impl("atanh", atanh_kernel_cuda);
    m.impl("atanh.out", atanh_out_cuda);
}

}  // namespace tensorplay::cuda
