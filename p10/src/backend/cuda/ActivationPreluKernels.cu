// Activation kernels: parametric rectified linear and its gradient.
#include "QuantTensorOperators.h"
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "PointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "Exception.h"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "CUDNNUtils.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <type_traits>
#include <limits>
#include "OutWrite.h"

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

namespace tensorplay {
namespace cuda {

Tensor prelu_forward_common(const Tensor& self, const Tensor& weight) {
    Tensor output = Tensor::empty(shape_of(self), self.dtype(), self.device());
    if (output.numel() == 0) return output;

    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_const_input(self)
        .add_const_input(weight)
        .build();
#define TP_PRELU_FWD(ctype, name_)                                             \
    case DType::name_:                                                         \
        gpu_kernel(iter, [] __host__ __device__(ctype input, ctype slope) -> ctype {    \
            using math_t = typename PReluMath<ctype>::type;                   \
            const math_t x = static_cast<math_t>(input);                      \
            const math_t w = static_cast<math_t>(slope);                      \
            return static_cast<ctype>(x > math_t(0) ? x : w * x);              \
        });                                                                    \
        break;
    switch (self.dtype()) {
        TP_PRELU_FWD(float, Float32)
        TP_PRELU_FWD(double, Float64)
        TP_PRELU_FWD(Half, Float16)
        TP_PRELU_FWD(BFloat16, BFloat16)
        default: TP_THROW(TypeError, "prelu: unsupported dtype");
    }
#undef TP_PRELU_FWD
    CUDA_CHECK(cudaGetLastError());
    return output;
}

Tensor prelu_cuda(const Tensor& self, const Tensor& weight) {
    TP_CHECK(self.dtype() == weight.dtype(),
             "prelu: Type promoting not supported");
    if (weight.numel() != 1) {
        TP_CHECK(self.dim() > 0, "prelu: non-scalar input is required");
        const int64_t channel_size = self.dim() > 1 ? self.size(1) : 1;
        TP_CHECK(channel_size == weight.numel(),
                 "prelu: weight numel does not match the input channel count");
    }
    TP_CHECK(weight.dim() <= 1,
             "prelu: weight must be a scalar or a 1D tensor");

    Tensor shaped_weight = weight;
    if (self.dim() != weight.dim()) {
        std::vector<int64_t> weight_shape(self.dim(), 1);
        if (self.dim() > 1) weight_shape[1] = weight.numel();
        shaped_weight = weight.reshape(weight_shape);
    }
    return prelu_forward_common(self, shaped_weight);
}
Tensor _prelu_kernel_cuda(const Tensor& self, const Tensor& weight) {
    if (isQuantizedType(self.dtype())) return quantized::prelu(self, weight);

    return prelu_forward_common(self, weight);
}
std::tuple<Tensor, Tensor> _prelu_kernel_backward_cuda(const Tensor& grad_output,
                                                       const Tensor& self,
                                                       const Tensor& weight) {
    TP_CHECK(self.dtype() == weight.dtype() &&
                 self.dtype() == grad_output.dtype(),
             "_prelu_kernel_backward: input, weight and grad_output must share "
             "one dtype");
    const std::vector<int64_t> out_shape = broadcast_shapes(
        shape_of(self), shape_of(weight), shape_of(grad_output));
    Tensor grad_input = Tensor::empty(out_shape, self.dtype(), self.device());
    Tensor grad_weight = Tensor::empty(out_shape, weight.dtype(), weight.device());
    if (grad_input.numel() == 0) return {grad_input, grad_weight};

    TensorIterator iter = TensorIteratorConfig()
        .resize_outputs(false)
        .check_all_same_dtype(true)
        .add_output(grad_input)
        .add_output(grad_weight)
        .add_const_input(self)
        .add_const_input(weight)
        .add_const_input(grad_output)
        .build();
#define TP_PRELU_BWD(ctype, name_)                                             \
    case DType::name_:                                                         \
        gpu_kernel_multiple_outputs(                                          \
            iter, [] __host__ __device__(ctype input, ctype slope, ctype grad)          \
                -> std::tuple<ctype, ctype> {                                  \
                using math_t = typename PReluMath<ctype>::type;               \
                const math_t x = static_cast<math_t>(input);                  \
                const math_t w = static_cast<math_t>(slope);                  \
                const math_t g = static_cast<math_t>(grad);                   \
                const bool positive = x > math_t(0);                         \
                return {                                                        \
                    static_cast<ctype>(positive ? g : w * g),                \
                    static_cast<ctype>(positive ? math_t(0) : x * g)};        \
            });                                                                 \
        break;
    switch (self.dtype()) {
        TP_PRELU_BWD(float, Float32)
        TP_PRELU_BWD(double, Float64)
        TP_PRELU_BWD(Half, Float16)
        TP_PRELU_BWD(BFloat16, BFloat16)
        default:
            TP_THROW(TypeError, "_prelu_kernel_backward: unsupported dtype");
    }
#undef TP_PRELU_BWD
    return {grad_input, grad_weight};
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("prelu", prelu_cuda);
    m.impl("_prelu_kernel", _prelu_kernel_cuda);
    m.impl("_prelu_kernel_backward", _prelu_kernel_backward_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
