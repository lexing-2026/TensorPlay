// Power pointwise CUDA kernels: the forms that widen to double width.
#include "PowPointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <thrust/iterator/counting_iterator.h>

namespace tensorplay {
namespace cuda {

Tensor& float_power_tensor_tensor_out_cuda(const Tensor& self, const Tensor& exponent, Tensor& out) {
    // The pair widens to double width (complex pairs to double complex)
    // before the power, so the destination width follows that widening.
    const DType dt = (isComplexType(self.dtype()) || isComplexType(exponent.dtype()))
                         ? DType::ComplexDouble
                         : DType::Float64;
    return pow_tensor_tensor_out_cuda(self.to(dt), exponent.to(dt), out);
}

Tensor float_power_tensor_tensor_cuda(const Tensor& self, const Tensor& exponent) {
    const DType dt = (isComplexType(self.dtype()) || isComplexType(exponent.dtype()))
                         ? DType::ComplexDouble
                         : DType::Float64;
    Tensor out = Tensor::empty(
        broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()),
                         static_cast<std::vector<int64_t>>(exponent.shape())),
        dt, self.device());
    return float_power_tensor_tensor_out_cuda(self, exponent, out);
}

Tensor& float_power_tensor_scalar_out_cuda(const Tensor& self, const Scalar& exponent, Tensor& out) {
    const DType dt = (isComplexType(self.dtype()) || exponent.isComplex())
                         ? DType::ComplexDouble
                         : DType::Float64;
    return pow_tensor_scalar_out_cuda(self.to(dt), exponent, out);
}

Tensor float_power_tensor_scalar_cuda(const Tensor& self, const Scalar& exponent) {
    const DType dt = (isComplexType(self.dtype()) || exponent.isComplex())
                         ? DType::ComplexDouble
                         : DType::Float64;
    Tensor out = Tensor::empty(self.shape(), dt, self.device());
    return float_power_tensor_scalar_out_cuda(self, exponent, out);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("float_power.Tensor_Tensor_out", float_power_tensor_tensor_out_cuda);
    m.impl("float_power.Tensor_Scalar_out", float_power_tensor_scalar_out_cuda);
    m.impl("float_power.Tensor_Scalar", float_power_tensor_scalar_cuda);
    m.impl("float_power.Tensor_Tensor", float_power_tensor_tensor_cuda);
    m.impl("float_power", float_power_tensor_tensor_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
