// Equality comparison - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor eq_kernel_cuda(const Tensor& self, const Tensor& other) {
    if (isQuantizedType(self.dtype()) || isQuantizedType(other.dtype())) {
        Tensor a = isQuantizedType(self.dtype()) ? quantized::quantizer_of(self)->dequantize(self) : self;
        Tensor b = isQuantizedType(other.dtype()) ? quantized::quantizer_of(other)->dequantize(other) : other;
        return eq_kernel_cuda(a, b);
    }
    if (isComplexType(promoteTypes(self.dtype(), other.dtype())))
        return complex_comparison_kernel(self, other, EqFunctor{});
    return comparison_op_kernel<true>(self, other, EqFunctor());
}

Tensor eq_scalar_kernel_cuda(const Tensor& self, const Scalar& other) {
    if (isQuantizedType(self.dtype())) {
        return eq_scalar_kernel_cuda(quantized::quantizer_of(self)->dequantize(self), other);
    }
    if (other.isComplex() || isComplexType(self.dtype())) {
        DType rd = isComplexType(self.dtype())
            ? self.dtype()
            : (isFloatingType(self.dtype())
                   ? promoteTypes(toComplexType(self.dtype()), other.dtype())
                   : promoteTypes(DType::ComplexFloat, other.dtype()));
        Tensor o = Tensor::full({}, other, rd, self.device());
        return eq_kernel_cuda(self.to(rd), o);
    }
    return comparison_scalar_op_kernel<true>(self, other, EqFunctor());
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("eq.Tensor", eq_kernel_cuda);
    m.impl("eq.Scalar", eq_scalar_kernel_cuda);
}

} // namespace cuda
} // namespace tensorplay
