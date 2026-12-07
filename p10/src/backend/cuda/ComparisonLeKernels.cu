// Less-or-equal comparison - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor le_kernel_cuda(const Tensor& self, const Tensor& other) { return comparison_op_kernel<false>(self, other, LeFunctor()); }

Tensor le_scalar_kernel_cuda(const Tensor& self, const Scalar& other) { return comparison_scalar_op_kernel<false>(self, other, LeFunctor()); }

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("le.Tensor", le_kernel_cuda);
    m.impl("le.Scalar", le_scalar_kernel_cuda);
}

} // namespace cuda
} // namespace tensorplay
