// Pointwise CUDA kernels: linear interpolation with scalar and tensor weights.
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

// --- Lerp ---
template <typename math_t>
__device__ bool lerp_weight_small(math_t value) {
    if constexpr (std::is_same_v<math_t, float>) {
        return ::fabsf(value) < 0.5f;
    } else {
        return ::fabs(value) < 0.5;
    }
}

template <typename scalar_t, typename math_t>
void lerp_tensor_loop(TensorIterator& iter) {
    gpu_kernel(iter, [] __host__ __device__(scalar_t start, scalar_t finish,
                                   scalar_t weight) -> scalar_t {
        const math_t s = static_cast<math_t>(start);
        const math_t e = static_cast<math_t>(finish);
        const math_t w = static_cast<math_t>(weight);
        const math_t value = lerp_weight_small(w)
            ? s + w * (e - s)
            : e - (e - s) * (static_cast<math_t>(1) - w);
        return static_cast<scalar_t>(value);
    });
}

template <typename math_t>
__device__ bool complex_lerp_weight_small(const math_t& value) {
    const auto real = value.real();
    const auto imag = value.imag();
    return real * real + imag * imag < 0.25;
}

template <typename scalar_t, typename math_t>
void complex_lerp_tensor_loop(TensorIterator& iter) {
    gpu_kernel(iter, [] __host__ __device__(scalar_t start, scalar_t finish,
                                   scalar_t weight) -> scalar_t {
        const math_t s = static_cast<math_t>(start);
        const math_t e = static_cast<math_t>(finish);
        const math_t w = static_cast<math_t>(weight);
        const math_t value = complex_lerp_weight_small(w)
            ? s + w * (e - s)
            : e - (e - s) * (math_t(1) - w);
        return static_cast<scalar_t>(value);
    });
}

Tensor lerp_scalar_kernel_cuda(const Tensor& self, const Tensor& end, const Scalar& weight) {
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(end.shape()));
    Tensor result = Tensor::empty(out_shape, self.dtype(), self.device());
    if (self.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_const_input(self)
        .add_const_input(end)
        .build();

    switch (self.dtype()) {
        case DType::Float32: {
            const float weight_value = weight.to<float>();
            gpu_kernel(iter, [weight_value] __host__ __device__(float start, float finish) -> float {
                return (fabsf(weight_value) < 0.5f)
                    ? start + weight_value * (finish - start)
                    : finish - (finish - start) * (1.0f - weight_value);
            });
            break;
        }
        case DType::Float64: {
            const double weight_value = weight.to<double>();
            gpu_kernel(iter, [weight_value] __host__ __device__(double start, double finish) -> double {
                return (fabs(weight_value) < 0.5)
                    ? start + weight_value * (finish - start)
                    : finish - (finish - start) * (1.0 - weight_value);
            });
            break;
        }
        case DType::Float16: {
            const float weight_value = weight.to<float>();
            gpu_kernel(iter, [weight_value] __host__ __device__(Half start, Half finish) -> Half {
                const float s = static_cast<float>(start);
                const float e = static_cast<float>(finish);
                const float value = (fabsf(weight_value) < 0.5f)
                    ? s + weight_value * (e - s)
                    : e - (e - s) * (1.0f - weight_value);
                return static_cast<Half>(value);
            });
            break;
        }
        case DType::BFloat16: {
            const float weight_value = weight.to<float>();
            gpu_kernel(iter, [weight_value] __host__ __device__(BFloat16 start,
                                                        BFloat16 finish) -> BFloat16 {
                const float s = static_cast<float>(start);
                const float e = static_cast<float>(finish);
                const float value = (fabsf(weight_value) < 0.5f)
                    ? s + weight_value * (e - s)
                    : e - (e - s) * (1.0f - weight_value);
                return static_cast<BFloat16>(value);
            });
            break;
        }
        default: TP_THROW(NotImplementedError, "CUDA lerp: unsupported dtype");
    }
    return result;
}

Tensor lerp_tensor_kernel_cuda(const Tensor& self, const Tensor& end, const Tensor& weight) {
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(end.shape()),
        static_cast<std::vector<int64_t>>(weight.shape()));
    DType common_dtype = promoteTypes(self.dtype(), end.dtype());
    common_dtype = promoteTypes(common_dtype, weight.dtype());
    if (isIntegralType(common_dtype)) common_dtype = DType::Float32;
    Tensor s = self.dtype() == common_dtype ? self : self.to(common_dtype);
    Tensor e = end.dtype() == common_dtype ? end : end.to(common_dtype);
    Tensor w = weight.dtype() == common_dtype ? weight : weight.to(common_dtype);
    Tensor result = Tensor::empty(out_shape, common_dtype, self.device());
    if (result.numel() == 0) return result;

    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_const_input(s)
        .add_const_input(e)
        .add_const_input(w)
        .build();

    switch (common_dtype) {
        case DType::Float32: lerp_tensor_loop<float, float>(iter); break;
        case DType::Float64: lerp_tensor_loop<double, double>(iter); break;
        case DType::Float16: lerp_tensor_loop<Half, float>(iter); break;
        case DType::BFloat16: lerp_tensor_loop<BFloat16, float>(iter); break;
        case DType::ComplexHalf:
            complex_lerp_tensor_loop<tensorplay::complex<Half>,
                                     tensorplay::complex<float>>(iter);
            break;
        case DType::ComplexFloat:
            complex_lerp_tensor_loop<tensorplay::complex<float>,
                                     tensorplay::complex<float>>(iter);
            break;
        case DType::ComplexDouble:
            complex_lerp_tensor_loop<tensorplay::complex<double>,
                                     tensorplay::complex<double>>(iter);
            break;
        case DType::BComplex32:
            complex_lerp_tensor_loop<tensorplay::complex<BFloat16>,
                                     tensorplay::complex<float>>(iter);
            break;
        default: TP_THROW(NotImplementedError, "CUDA lerp: unsupported dtype");
    }
    return result;
}

Tensor& lerp_scalar_inplace_kernel_cuda(Tensor& self, const Tensor& end, const Scalar& weight) {
    self.copy_(lerp_scalar_kernel_cuda(self, end, weight));
    return self;
}

Tensor& lerp_tensor_inplace_kernel_cuda(Tensor& self, const Tensor& end, const Tensor& weight) {
    self.copy_(lerp_tensor_kernel_cuda(self, end, weight));
    return self;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("lerp", lerp_scalar_kernel_cuda);
    m.impl("lerp.Tensor", lerp_tensor_kernel_cuda);
    m.impl("lerp_.Scalar", lerp_scalar_inplace_kernel_cuda);
    m.impl("lerp_.Tensor", lerp_tensor_inplace_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
