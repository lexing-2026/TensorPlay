// Greater-or-equal comparison - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor ge_kernel_cuda(const Tensor& self, const Tensor& other) { return comparison_op_kernel<false>(self, other, GeFunctor()); }

Tensor ge_scalar_kernel_cuda(const Tensor& self, const Scalar& other) { return comparison_scalar_op_kernel<false>(self, other, GeFunctor()); }

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("ge.Tensor", ge_kernel_cuda);
    m.impl("ge.Scalar", ge_scalar_kernel_cuda);
}

} // namespace cuda
} // namespace tensorplay
