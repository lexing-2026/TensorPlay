// Pointwise CUDA kernels: the logistic and hyperbolic tangent maps, which also
// serve quantized inputs through the quantized activation dispatcher.
#include "QuantTensorOperators.h"
#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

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

#define TP_KEEP_UNARY_OUT(op, FunctorType)                                    \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_op_kernel_out(self, out, FunctorType());                 \
    }


#undef TP_KEEP_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("tanh", tanh_kernel_cuda);
    m.impl("sigmoid", sigmoid_kernel_cuda);
    m.impl("tanh.out", tanh_out_cuda);
    m.impl("sigmoid.out", sigmoid_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
