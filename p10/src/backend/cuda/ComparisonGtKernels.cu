// Greater-than comparison - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor gt_kernel_cuda(const Tensor& self, const Tensor& other) { return comparison_op_kernel<false>(self, other, GtFunctor()); }

Tensor gt_scalar_kernel_cuda(const Tensor& self, const Scalar& other) { return comparison_scalar_op_kernel<false>(self, other, GtFunctor()); }

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("gt.Tensor", gt_kernel_cuda);
    m.impl("gt.Scalar", gt_scalar_kernel_cuda);
}

} // namespace cuda
} // namespace tensorplay
