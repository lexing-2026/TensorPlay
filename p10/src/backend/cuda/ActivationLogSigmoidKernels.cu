// Pointwise CUDA kernels: the log-sigmoid map and the fused forward that also
// emits the buffer its gradient consumes.
#include "QuantTensorOperators.h"
#include "PointwiseCommon.cuh"
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

//   out = min(x, 0) - ::log1p(::exp(-|x|))
struct LogSigmoidFunctor {
    template<typename T> __device__ T operator()(T x) const {
        T z = x < static_cast<T>(0) ? x : static_cast<T>(0);
        T neg_abs = x < static_cast<T>(0) ? x : -x;
        return z - ::log1p(::exp(neg_abs));
    }
};

Tensor log_sigmoid_kernel_cuda(const Tensor& self) {
    return unary_float_op_kernel_v2(self, LogSigmoidFunctor());
}

// log_sigmoid forward with its saved buffer: log_sigmoid(x) = min(0, x) -
// log1p(exp(-|x|)); the buffer caches exp(-|x|), the stable remainder of the
// softplus evaluation the backward reuses elementwise.  One fused pass emits
// both tensors.
std::tuple<Tensor, Tensor> log_sigmoid_forward_components_cuda(const Tensor& self) {
    Tensor output = Tensor::empty(self.shape(), self.dtype(), self.device());
    Tensor buffer = Tensor::empty(self.shape(), self.dtype(), self.device());
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_output(buffer)
        .add_const_input(self)
        .build();
    if (self.dtype() == DType::Float64) {
        gpu_kernel_multiple_outputs(
            iter, [] __host__ __device__(double x) -> std::tuple<double, double> {
                const double b = ::exp(-::fabs(x));
                // min(0, x) without a library call: the lambda runs on both
                // the host and the device, and the translation stage rewrites
                // std::min into a form that only resolves on the device.
                const double base = x < 0.0 ? x : 0.0;
                return {base - ::log1p(b), b};
            });
    } else {
        gpu_kernel_multiple_outputs(
            iter, [] __host__ __device__(float x) -> std::tuple<float, float> {
                const float b = ::expf(-::fabsf(x));
                const float base = x < 0.0f ? x : 0.0f;
                return {base - ::log1pf(b), b};
            });
    }
    CUDA_CHECK(cudaGetLastError());
    return {output, buffer};
}

std::tuple<Tensor, Tensor> log_sigmoid_forward_out_cuda(const Tensor& self,
                                                        Tensor& output,
                                                        Tensor& buffer) {
    auto [o, b] = log_sigmoid_forward_components_cuda(self);
    write_out(output, o);
    write_out(buffer, b);
    return std::make_tuple(output, buffer);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("log_sigmoid", log_sigmoid_kernel_cuda);
    m.impl("log_sigmoid_forward", log_sigmoid_forward_components_cuda);
    m.impl("log_sigmoid_forward.output", log_sigmoid_forward_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
