// Pointwise CUDA kernels: the two-argument arctangent.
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

void atan2_kernel_into_cuda(const Tensor& self, const Tensor& other, Tensor& result,
                            DType out_dtype) {
    if (result.numel() == 0) return;
    Tensor a = self.dtype() == out_dtype ? self : self.to(out_dtype);
    Tensor b = other.dtype() == out_dtype ? other : other.to(out_dtype);
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(a)
        .add_input(b)
        .build();

    switch (out_dtype) {
        case DType::Float16:
        case DType::BFloat16:
            opmath_gpu_kernel_with_scalars<float, float, float>(
                iter, [] __host__ __device__(float lhs, float rhs) -> float {
                    return ::atan2(lhs, rhs);
                });
            break;
        case DType::Float32:
            gpu_kernel_with_scalars(iter, [] __host__ __device__(float lhs,
                                                                  float rhs) -> float {
                return ::atan2(lhs, rhs);
            });
            break;
        case DType::Float64:
            gpu_kernel_with_scalars(iter, [] __host__ __device__(double lhs,
                                                                  double rhs) -> double {
                return ::atan2(lhs, rhs);
            });
            break;
        default: TP_THROW(TypeError, "CUDA atan2: Unsupported output dtype");
    }
}

Tensor atan2_kernel_cuda(const Tensor& self, const Tensor& other) {
    // The pair is promoted together (a whole-number pair answers in float)
    // and meets in its common broadcast shape.
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));

    DType out_dtype = ops::result_type(self, other);
    if (isIntegralType(out_dtype, /*includeBool=*/true)) out_dtype = DType::Float32;

    Tensor result = Tensor::empty(out_shape, out_dtype, self.device());
    atan2_kernel_into_cuda(self, other, result, out_dtype);
    return result;
}

Tensor& atan2_out_kernel_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType out_dtype = ops::result_type(self, other);
    if (isIntegralType(out_dtype, /*includeBool=*/true)) out_dtype = DType::Float32;

    if (destination_takes(out, self.device(), out_dtype, out_shape) &&
        read_while_write_is_safe(self, out) && read_while_write_is_safe(other, out)) {
        atan2_kernel_into_cuda(self, other, out, out_dtype);
        return out;
    }
    return write_out(out, atan2_kernel_cuda(self, other));
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("atan2", atan2_kernel_cuda);
    m.impl("atan2.out", atan2_out_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
