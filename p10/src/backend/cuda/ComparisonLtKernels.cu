// Less-than comparison - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor lt_kernel_cuda(const Tensor& self, const Tensor& other) { return comparison_op_kernel<false>(self, other, LtFunctor()); }

Tensor lt_scalar_kernel_cuda(const Tensor& self, const Scalar& other) { return comparison_scalar_op_kernel<false>(self, other, LtFunctor()); }

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("lt.Tensor", lt_kernel_cuda);
    m.impl("lt.Scalar", lt_scalar_kernel_cuda);
}

} // namespace cuda
} // namespace tensorplay
