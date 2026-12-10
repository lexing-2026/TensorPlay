// Activation kernels: gated fused activations and their gradients.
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


namespace tensorplay {
namespace cuda {

// Fused gated activations stay in the activation translation unit, matching
// kernels.  The packed variant consumes [gate | up] on the last dimension.
namespace {

inline bool fused_activation_dtype(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64 ||
           dtype == DType::Float16 || dtype == DType::BFloat16;
}

inline void check_silu_mul_inputs(const Tensor& gate, const Tensor& up,
                                  const char* op) {
    if (gate.device() != up.device()) {
        TP_THROW(DeviceMismatchError, op,
                 ": gate and up must be on the same device");
    }
    if (gate.shape() != up.shape()) {
        TP_THROW(RuntimeError, op, ": gate and up must have the same shape");
    }
    if (gate.dtype() != up.dtype()) {
        TP_THROW(RuntimeError, op, ": gate and up must have the same dtype");
    }
    if (!fused_activation_dtype(gate.dtype())) {
        TP_THROW(NotImplementedError, op,
                 ": only floating point dtypes are supported");
    }
}

// A thread walks 16-byte spans: a memory-bound elementwise pass reaches the
// bandwidth roof only when each access moves a full transaction, and the packed
// span also removes the per-element divide the scalar form pays to rebuild the
// row and column of an element.
template <typename T, typename Acc>
union PackedSpan {
    uint4 raw;
    T element[16 / sizeof(T)];
};

template <typename T, typename Acc>
__global__ void fused_silu_mul_span_kernel(const T* __restrict__ gate,
                                           const T* __restrict__ up,
                                           T* __restrict__ output,
                                           int64_t spans) {
    constexpr int kWidth = 16 / sizeof(T);
    const int64_t start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t span = start; span < spans; span += stride) {
        PackedSpan<T, Acc> gate_span;
        PackedSpan<T, Acc> up_span;
        PackedSpan<T, Acc> out_span;
        gate_span.raw = reinterpret_cast<const uint4*>(gate)[span];
        up_span.raw = reinterpret_cast<const uint4*>(up)[span];
        #pragma unroll
        for (int i = 0; i < kWidth; ++i) {
            const Acc x = static_cast<Acc>(gate_span.element[i]);
            const Acc y = static_cast<Acc>(up_span.element[i]);
            const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-x));
            out_span.element[i] = static_cast<T>(x * sigmoid * y);
        }
        reinterpret_cast<uint4*>(output)[span] = out_span.raw;
    }
}

template <typename T, typename Acc>
__global__ void fused_silu_mul_kernel(const T* gate, const T* up, T* output,
                                      int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
    if (i >= n) return;
    const Acc x = static_cast<Acc>(gate[i]);
    const Acc y = static_cast<Acc>(up[i]);
    const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-x));
    output[i] = static_cast<T>(x * sigmoid * y);
}

// The packed layout keeps both branches in one row, so a span is two 16-byte
// loads that never leave the row: the row and column of a span are rebuilt once
// per span rather than once per element.
template <typename T, typename Acc>
__global__ void fused_silu_and_mul_span_kernel(const T* __restrict__ input,
                                               T* __restrict__ output,
                                               int64_t spans,
                                               int64_t half_width) {
    constexpr int kWidth = 16 / sizeof(T);
    const int64_t start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t span = start; span < spans; span += stride) {
        const int64_t flat = span * kWidth;
        const int64_t row = flat / half_width;
        const int64_t base = row * (2 * half_width) + (flat - row * half_width);
        PackedSpan<T, Acc> gate_span;
        PackedSpan<T, Acc> up_span;
        PackedSpan<T, Acc> out_span;
        gate_span.raw = *reinterpret_cast<const uint4*>(input + base);
        up_span.raw = *reinterpret_cast<const uint4*>(input + base + half_width);
        #pragma unroll
        for (int i = 0; i < kWidth; ++i) {
            const Acc x = static_cast<Acc>(gate_span.element[i]);
            const Acc y = static_cast<Acc>(up_span.element[i]);
            const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-x));
            out_span.element[i] = static_cast<T>(x * sigmoid * y);
        }
        *reinterpret_cast<uint4*>(output + flat) = out_span.raw;
    }
}

template <typename T, typename Acc>
__global__ void fused_silu_and_mul_kernel(const T* input, T* output,
                                          int64_t n, int64_t half_width) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / half_width;
    const int64_t col = i - row * half_width;
    const int64_t base = row * (2 * half_width);
    const Acc gate = static_cast<Acc>(input[base + col]);
    const Acc up = static_cast<Acc>(input[base + half_width + col]);
    const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-gate));
    output[i] = static_cast<T>(gate * sigmoid * up);
}

template <typename T>
Tensor fused_silu_mul_typed(const Tensor& gate, const Tensor& up) {
    Tensor gate_c = gate.is_contiguous() ? gate : gate.contiguous();
    Tensor up_c = up.is_contiguous() ? up : up.contiguous();
    Tensor output = Tensor::empty(
        static_cast<std::vector<int64_t>>(gate_c.shape()), gate_c.dtype(),
        gate_c.device());
    if (gate_c.numel() == 0) return output;
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    constexpr int64_t kWidth = 16 / sizeof(T);
    const int64_t total = gate_c.numel();
    const int64_t spans = total / kWidth;
    const dim3 block(256);
    const cudaStream_t stream = getCurrentCUDAStream().stream();
    if (spans > 0) {
        const int64_t wanted = (spans + 255) / 256;
        const dim3 grid(static_cast<unsigned>(wanted > 4096 ? 4096 : wanted));
        fused_silu_mul_span_kernel<T, Acc><<<grid, block, 0, stream>>>(
            gate_c.data_ptr<T>(), up_c.data_ptr<T>(), output.data_ptr<T>(), spans);
    }
    const int64_t tail = total - spans * kWidth;
    if (tail > 0) {
        const int64_t offset = spans * kWidth;
        fused_silu_mul_kernel<T, Acc><<<1, static_cast<unsigned>(kWidth), 0, stream>>>(
            gate_c.data_ptr<T>() + offset, up_c.data_ptr<T>() + offset,
            output.data_ptr<T>() + offset, tail);
    }
    checkCuda(cudaGetLastError(), "silu_mul CUDA kernel launch");
    return output;
}

template <typename T>
Tensor fused_silu_and_mul_typed(const Tensor& input, int64_t half_width) {
    Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    std::vector<int64_t> output_shape =
        static_cast<std::vector<int64_t>>(input_c.shape());
    output_shape.back() = half_width;
    Tensor output = Tensor::empty(output_shape, input_c.dtype(),
                                  input_c.device());
    if (output.numel() == 0) return output;
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    constexpr int64_t kWidth = 16 / sizeof(T);
    const dim3 block(256);
    const cudaStream_t stream = getCurrentCUDAStream().stream();
    const int64_t total = output.numel();
    if (half_width % kWidth == 0) {
        // A span stays inside its row, so the packed layout can be walked without
        // a tail case.
        const int64_t spans = total / kWidth;
        const int64_t wanted = (spans + 255) / 256;
        const dim3 grid(static_cast<unsigned>(wanted > 4096 ? 4096 : wanted));
        fused_silu_and_mul_span_kernel<T, Acc><<<grid, block, 0, stream>>>(
            input_c.data_ptr<T>(), output.data_ptr<T>(), spans, half_width);
        return output;
    }
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    fused_silu_and_mul_kernel<T, Acc><<<grid, block, 0, stream>>>(
        input_c.data_ptr<T>(), output.data_ptr<T>(), total, half_width);
    checkCuda(cudaGetLastError(), "silu_and_mul CUDA kernel launch");
    return output;
}

// y = silu(gate) * up, so the two branch gradients are
// d/dgate = grad * up * silu'(gate) and d/dup = grad * silu(gate), with
// silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x))).
template <typename T, typename Acc>
__global__ void fused_silu_mul_backward_kernel(const T* grad, const T* gate,
                                               const T* up, T* gate_grad,
                                               T* up_grad, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
    if (i >= n) return;
    const Acc g = static_cast<Acc>(gate[i]);
    const Acc u = static_cast<Acc>(up[i]);
    const Acc dy = static_cast<Acc>(grad[i]);
    const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-g));
    gate_grad[i] = static_cast<T>(
        dy * u * sigmoid * (Acc(1) + g * (Acc(1) - sigmoid)));
    up_grad[i] = static_cast<T>(dy * g * sigmoid);
}

template <typename T, typename Acc>
__global__ void fused_silu_and_mul_backward_kernel(
    const T* grad, const T* input, T* grad_input, int64_t n,
    int64_t half_width) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / half_width;
    const int64_t col = i - row * half_width;
    const int64_t base = row * (2 * half_width);
    const Acc g = static_cast<Acc>(input[base + col]);
    const Acc u = static_cast<Acc>(input[base + half_width + col]);
    const Acc dy = static_cast<Acc>(grad[i]);
    const Acc sigmoid = Acc(1) / (Acc(1) + ::exp(-g));
    grad_input[base + col] = static_cast<T>(
        dy * u * sigmoid * (Acc(1) + g * (Acc(1) - sigmoid)));
    grad_input[base + half_width + col] = static_cast<T>(dy * g * sigmoid);
}

template <typename T>
std::tuple<Tensor, Tensor> fused_silu_mul_backward_typed(
    const Tensor& grad, const Tensor& gate, const Tensor& up) {
    Tensor grad_c = grad.is_contiguous() ? grad : grad.contiguous();
    Tensor gate_c = gate.is_contiguous() ? gate : gate.contiguous();
    Tensor up_c = up.is_contiguous() ? up : up.contiguous();
    Tensor gate_grad = Tensor::empty(
        static_cast<std::vector<int64_t>>(gate_c.shape()), gate_c.dtype(),
        gate_c.device());
    Tensor up_grad = Tensor::empty(
        static_cast<std::vector<int64_t>>(up_c.shape()), up_c.dtype(),
        up_c.device());
    if (gate_c.numel() == 0) return {gate_grad, up_grad};
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((gate_c.numel() + 255) / 256));
    fused_silu_mul_backward_kernel<T, Acc><<<
        grid, block, 0, getCurrentCUDAStream().stream()>>>(
        grad_c.data_ptr<T>(), gate_c.data_ptr<T>(), up_c.data_ptr<T>(),
        gate_grad.data_ptr<T>(), up_grad.data_ptr<T>(), gate_c.numel());
    checkCuda(cudaGetLastError(), "silu_mul_backward CUDA kernel launch");
    return {gate_grad, up_grad};
}

template <typename T>
Tensor fused_silu_and_mul_backward_typed(const Tensor& grad,
                                         const Tensor& input) {
    Tensor grad_c = grad.is_contiguous() ? grad : grad.contiguous();
    Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor grad_input = Tensor::empty(
        static_cast<std::vector<int64_t>>(input_c.shape()), input_c.dtype(),
        input_c.device());
    if (grad_c.numel() == 0) return grad_input;
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    const int64_t half_width = input_c.size(-1) / 2;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((grad_c.numel() + 255) / 256));
    fused_silu_and_mul_backward_kernel<T, Acc><<<
        grid, block, 0, getCurrentCUDAStream().stream()>>>(
        grad_c.data_ptr<T>(), input_c.data_ptr<T>(),
        grad_input.data_ptr<T>(), grad_c.numel(), half_width);
    checkCuda(cudaGetLastError(), "silu_and_mul_backward CUDA kernel launch");
    return grad_input;
}

inline void check_silu_mul_grad(const Tensor& grad, const Tensor& gate,
                                const Tensor& up, const char* op) {
    check_silu_mul_inputs(gate, up, op);
    if (grad.device() != gate.device() || grad.dtype() != gate.dtype() ||
        grad.shape() != gate.shape()) {
        TP_THROW(RuntimeError, op,
                 ": grad must match gate in shape, dtype, and device");
    }
}

inline void check_silu_and_mul_grad(const Tensor& grad, const Tensor& input,
                                    const char* op) {
    if (grad.device() != input.device() || grad.dtype() != input.dtype()) {
        TP_THROW(RuntimeError, op,
                 ": grad must match input in dtype and device");
    }
    if (grad.dim() != input.dim()) {
        TP_THROW(RuntimeError, op, ": grad must match the input rank");
    }
    for (int64_t d = 0; d + 1 < input.dim(); ++d) {
        if (grad.size(d) != input.size(d)) {
            TP_THROW(RuntimeError, op, ": grad shape mismatch");
        }
    }
    if (grad.size(-1) * 2 != input.size(-1)) {
        TP_THROW(RuntimeError, op, ": grad must hold half the packed width");
    }
}

} // namespace

Tensor silu_mul_cuda(const Tensor& gate, const Tensor& up) {
    check_silu_mul_inputs(gate, up, "silu_mul");
    switch (gate.dtype()) {
        case DType::Float32:
            return fused_silu_mul_typed<float>(gate, up);
        case DType::Float64:
            return fused_silu_mul_typed<double>(gate, up);
        case DType::Float16:
            return fused_silu_mul_typed<Half>(gate, up);
        case DType::BFloat16:
            return fused_silu_mul_typed<BFloat16>(gate, up);
        default:
            TP_THROW(NotImplementedError, "silu_mul: unsupported dtype");
    }
}

Tensor fused_swiglu_cuda(const Tensor& gate, const Tensor& up) {
    return silu_mul_cuda(gate, up);
}

Tensor silu_and_mul_cuda(const Tensor& input) {
    if (input.dim() < 1) {
        TP_THROW(RuntimeError,
                 "silu_and_mul: input must have at least one dimension");
    }
    const int64_t width = input.size(-1);
    if ((width & 1) != 0) {
        TP_THROW(RuntimeError,
                 "silu_and_mul: the packed last dimension must be even");
    }
    if (!fused_activation_dtype(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "silu_and_mul: only floating point dtypes are supported");
    }
    const int64_t half_width = width / 2;
    switch (input.dtype()) {
        case DType::Float32:
            return fused_silu_and_mul_typed<float>(input, half_width);
        case DType::Float64:
            return fused_silu_and_mul_typed<double>(input, half_width);
        case DType::Float16:
            return fused_silu_and_mul_typed<Half>(input, half_width);
        case DType::BFloat16:
            return fused_silu_and_mul_typed<BFloat16>(input, half_width);
        default:
            TP_THROW(NotImplementedError, "silu_and_mul: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> silu_mul_backward_cuda(const Tensor& grad,
                                                  const Tensor& gate,
                                                  const Tensor& up) {
    check_silu_mul_grad(grad, gate, up, "silu_mul_backward");
    switch (gate.dtype()) {
        case DType::Float32:
            return fused_silu_mul_backward_typed<float>(grad, gate, up);
        case DType::Float64:
            return fused_silu_mul_backward_typed<double>(grad, gate, up);
        case DType::Float16:
            return fused_silu_mul_backward_typed<Half>(grad, gate, up);
        case DType::BFloat16:
            return fused_silu_mul_backward_typed<BFloat16>(grad, gate, up);
        default:
            TP_THROW(NotImplementedError,
                     "silu_mul_backward: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> fused_swiglu_backward_cuda(const Tensor& grad,
                                                      const Tensor& gate,
                                                      const Tensor& up) {
    return silu_mul_backward_cuda(grad, gate, up);
}

Tensor silu_and_mul_backward_cuda(const Tensor& grad, const Tensor& input) {
    check_silu_and_mul_grad(grad, input, "silu_and_mul_backward");
    switch (input.dtype()) {
        case DType::Float32:
            return fused_silu_and_mul_backward_typed<float>(grad, input);
        case DType::Float64:
            return fused_silu_and_mul_backward_typed<double>(grad, input);
        case DType::Float16:
            return fused_silu_and_mul_backward_typed<Half>(grad, input);
        case DType::BFloat16:
            return fused_silu_and_mul_backward_typed<BFloat16>(grad, input);
        default:
            TP_THROW(NotImplementedError,
                     "silu_and_mul_backward: unsupported dtype");
    }
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("silu_mul", silu_mul_cuda);
    m.impl("fused_swiglu", fused_swiglu_cuda);
    m.impl("silu_and_mul", silu_and_mul_cuda);
    m.impl("silu_mul_backward", silu_mul_backward_cuda);
    m.impl("fused_swiglu_backward", fused_swiglu_backward_cuda);
    m.impl("silu_and_mul_backward", silu_and_mul_backward_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
