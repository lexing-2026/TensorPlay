// Pointwise CUDA kernels: the in-place unary spellings that reuse the out= paths.
#include "PointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <thrust/iterator/counting_iterator.h>

namespace tensorplay {
namespace cuda {


Tensor abs_kernel_cuda(const Tensor& self);
Tensor neg_kernel_cuda(const Tensor& self);
Tensor sqrt_kernel_cuda(const Tensor& self);
Tensor rsqrt_kernel_cuda(const Tensor& self);
Tensor square_kernel_cuda(const Tensor& self);
Tensor pow_kernel_cuda(const Tensor& self, const Tensor& other);

Tensor& abs_inplace_kernel_cuda(Tensor& self) {
    tensorplay::detail::redispatch_abs_out_function(self, self);
    return self;
}

Tensor& neg_inplace_kernel_cuda(Tensor& self) {
    tensorplay::detail::redispatch_neg_out_function(self, self);
    return self;
}

Tensor& sqrt_inplace_kernel_cuda(Tensor& self) {
    tensorplay::detail::redispatch_sqrt_out_function(self, self);
    return self;
}

Tensor& rsqrt_inplace_kernel_cuda(Tensor& self) {
    tensorplay::detail::redispatch_rsqrt_out_function(self, self);
    return self;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("abs_", abs_inplace_kernel_cuda);
    m.impl("neg_", neg_inplace_kernel_cuda);
    m.impl("sqrt_", sqrt_inplace_kernel_cuda);
    m.impl("rsqrt_", rsqrt_inplace_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
