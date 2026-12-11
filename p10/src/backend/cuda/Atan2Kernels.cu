// Pointwise CUDA kernels: the two-argument arctangent.
#include "PointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace cuda {
namespace {

// The angle of a pair, computed in the width the answer is carried in: float
// for every narrower dtype and for integer inputs, double only for a double
// pair.  The float wide form is what makes the packed walk worth taking.
struct Atan2Fn {
    __host__ __device__ double operator()(double y, double x) const {
        return ::atan2(y, x);
    }
    __host__ __device__ float runf(float y, float x) const {
        return ::atan2f(y, x);
    }
};

}  // namespace

Tensor atan2_kernel_cuda(const Tensor& self, const Tensor& other) {
    return binary_float_cuda(self, other, Atan2Fn{}, "atan2");
}

Tensor& atan2_out_kernel_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    return binary_float_cuda_out(self, other, out, Atan2Fn{}, "atan2");
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("atan2", atan2_kernel_cuda);
    m.impl("atan2.out", atan2_out_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
