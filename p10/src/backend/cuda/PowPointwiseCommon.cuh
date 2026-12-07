#pragma once

// Power plumbing shared by the pointwise power families: the entry points
// one power translation unit calls into another, and the maps the
// scalar-exponent forms lean on.

#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor sqrt_kernel_cuda(const Tensor& self);
Tensor rsqrt_kernel_cuda(const Tensor& self);
Tensor square_kernel_cuda(const Tensor& self);

Tensor pow_kernel_cuda(const Tensor& self, const Tensor& other);
Tensor& pow_tensor_tensor_out_cuda(const Tensor& self, const Tensor& other, Tensor& out);
Tensor pow_scalar_kernel_cuda(const Tensor& self, const Scalar& exponent);
Tensor& pow_tensor_scalar_out_cuda(const Tensor& self, const Scalar& exponent, Tensor& out);

}  // namespace cuda
}  // namespace tensorplay
