#include "QuantNative.h"
#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "Exception.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

std::pair<int64_t, int64_t> get_pair(const std::vector<int64_t>& value) {
    if (value.size() == 1) return {value[0], value[0]};
    if (value.size() == 2) return {value[0], value[1]};
    TP_THROW(ValueError, "adaptive_avg_pool2d: output_size must have one or two elements");
}

bool is_adaptive_pool_cuda_dtype(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64 ||
           dtype == DType::Float16 || dtype == DType::BFloat16;
}

Tensor& write_pooling_out(const char* op, Tensor value, Tensor& out) {
    if (!out.defined()) {
        out = std::move(value);
        return out;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match result dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

}

template <typename T, typename M>
__global__ void adaptive_avg_pool2d_forward_kernel(
    const T* input,
    T* output,
    int64_t isizeH,
    int64_t isizeW,
    int64_t osizeH,
    int64_t osizeW,
    int64_t h_blocks) {
    // One block covers a (plane, output-row band) pair: index math reduces to
    // two divisions per thread, and the grid keeps enough blocks resident.
    const int64_t plane = blockIdx.x / h_blocks;
    const int64_t h_band = blockIdx.x % h_blocks;
    input += plane * isizeH * isizeW;
    output += plane * osizeH * osizeW;

    const int64_t oh = h_band * blockDim.y + threadIdx.y;
    if (oh >= osizeH) return;

    const int64_t h_start = (oh * isizeH) / osizeH;
    const int64_t h_end = ((oh + 1) * isizeH + osizeH - 1) / osizeH;

    const int64_t ostepW = blockDim.x;
    for (int64_t ow = threadIdx.x; ow < osizeW; ow += ostepW) {
        const int64_t w_start = (ow * isizeW) / osizeW;
        const int64_t w_end = ((ow + 1) * isizeW + osizeW - 1) / osizeW;

        M sum = M(0);
        for (int64_t ih = h_start; ih < h_end; ++ih) {
            const T* row = input + ih * isizeW;
            for (int64_t iw = w_start; iw < w_end; ++iw) {
                sum += static_cast<M>(row[iw]);
            }
        }
        output[oh * osizeW + ow] = static_cast<T>(
            sum / static_cast<M>((h_end - h_start) * (w_end - w_start)));
    }
}

// Fold of one sixteen-byte span into the carry type.  The span holds ordinary
// elements of the plane, so a wide load is just a cheaper way to read them.
template <typename T, typename M>
__device__ __forceinline__ M span_sum(const uint4& raw) {
    const T* values = reinterpret_cast<const T*>(&raw);
    constexpr int kSpan = static_cast<int>(16 / sizeof(T));
    M sum = M(0);
#pragma unroll
    for (int i = 0; i < kSpan; ++i) {
        sum += static_cast<M>(values[i]);
    }
    return sum;
}

// One slice of one plane folded into a single value.  Every input position
// feeds the one output, so the parallelism has to come from the window instead
// of from the output count: a block owns a contiguous stretch of the plane,
// threads walk it with wide loads and fold their lanes once at the end.
// Handing one thread a plane would leave all but a handful of the machine's
// lanes idle, and tying a block to a whole plane would do the same for inputs
// with few large planes.  When the plane is split, the block writes into the
// partial buffer; when it is not, the block is the whole answer and writes
// straight to the output.
template <typename T, typename M>
__global__ void adaptive_avg_pool2d_slice_kernel(const T* __restrict__ input,
                                                 T* __restrict__ direct,
                                                 M* __restrict__ partials,
                                                 int64_t count,
                                                 int64_t chunk,
                                                 int64_t slices) {
    const int64_t plane = blockIdx.x / slices;
    const int64_t slice = blockIdx.x - plane * slices;
    const T* src = input + plane * count;
    const int64_t begin = slice * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    constexpr int kSpan = static_cast<int>(16 / sizeof(T));
    M sum = M(0);
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const int64_t spans = (end / kSpan) - (begin / kSpan);
        const uint4* packs = reinterpret_cast<const uint4*>(src);
        const int64_t first = begin / kSpan;
        for (int64_t i = threadIdx.x; i < spans; i += blockDim.x) {
            sum += span_sum<T, M>(packs[first + i]);
        }
        for (int64_t i = begin + (spans * kSpan) + threadIdx.x; i < end;
             i += blockDim.x) {
            sum += static_cast<M>(src[i]);
        }
    } else {
        for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
            sum += static_cast<M>(src[i]);
        }
    }

    __shared__ M warp_sums[32];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) >> 5;
        M total = (lane < warps) ? warp_sums[lane] : M(0);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            if (partials != nullptr) {
                partials[blockIdx.x] = total;
            } else {
                direct[plane] = static_cast<T>(total / static_cast<M>(count));
            }
        }
    }
}

// Combine the slice partials of every plane.  The order is fixed by the slice
// index, so the answer does not depend on how the machine scheduled the blocks.
template <typename T, typename M>
__global__ void adaptive_avg_pool2d_fold_kernel(const M* __restrict__ partials,
                                                T* __restrict__ output,
                                                int64_t slices,
                                                int64_t count) {
    const M* base = partials + static_cast<int64_t>(blockIdx.x) * slices;
    M sum = M(0);
    for (int64_t i = threadIdx.x; i < slices; i += blockDim.x) {
        sum += base[i];
    }
    __shared__ M warp_sums[32];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) >> 5;
        M total = (lane < warps) ? warp_sums[lane] : M(0);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            output[blockIdx.x] = static_cast<T>(total / static_cast<M>(count));
        }
    }
}

template <typename T, typename M>
__global__ void adaptive_avg_pool2d_backward_kernel(
    const T* grad_output,
    T* grad_input,
    int64_t N,
    int64_t C,
    int64_t H_in,
    int64_t W_in,
    int64_t H_out,
    int64_t W_out) {
    int64_t input_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t input_elements = N * C * H_in * W_in;
    if (input_index >= input_elements) return;

    int64_t iw = input_index % W_in;
    int64_t ih = (input_index / W_in) % H_in;
    int64_t c = (input_index / (W_in * H_in)) % C;
    int64_t n = input_index / (W_in * H_in * C);

    M value = M(0);
    for (int64_t h = 0; h < H_out; ++h) {
        int64_t h_start = (h * H_in) / H_out;
        int64_t h_end = ((h + 1) * H_in + H_out - 1) / H_out;
        if (ih < h_start || ih >= h_end) continue;
        for (int64_t w = 0; w < W_out; ++w) {
            int64_t w_start = (w * W_in) / W_out;
            int64_t w_end = ((w + 1) * W_in + W_out - 1) / W_out;
            if (iw < w_start || iw >= w_end) continue;
            int64_t output_index = ((n * C + c) * H_out + h) * W_out + w;
            M area = static_cast<M>((h_end - h_start) * (w_end - w_start));
            value += static_cast<M>(grad_output[output_index]) / area;
        }
    }
    grad_input[input_index] = static_cast<T>(value);
}

// Split every plane across enough blocks to keep the machine fed.  A small
// plane stays one block, which keeps the common global-pool shape at a single
// launch; a long plane is cut into fixed-size stretches and folded afterwards.
template <typename T, typename M>
void launch_plane_pool(const Tensor& input, Tensor& output, int64_t planes,
                       int64_t count, cudaStream_t stream) {
    constexpr int64_t kSpan = static_cast<int64_t>(16 / sizeof(T));
    // A plane shorter than this already gives every block enough work that a
    // second launch to fold partials would cost more than it recovers, so it
    // stays one block.  A longer plane is cut into equal stretches so that a
    // few large planes cannot leave the machine with almost nothing to run.
    constexpr int64_t kSplitFrom = 32768;
    constexpr int64_t kPerBlock = 8192;
    constexpr int64_t kMaxBlocks = 8192;
    int64_t chunk = count >= kSplitFrom ? kPerBlock : count;
    chunk = ((chunk + kSpan - 1) / kSpan) * kSpan;
    int64_t slices = (count + chunk - 1) / chunk;
    if (planes * slices > kMaxBlocks) {
        slices = kMaxBlocks / planes;
        if (slices < 1) slices = 1;
        chunk = ((count + slices - 1) / slices + kSpan - 1) / kSpan * kSpan;
        slices = (count + chunk - 1) / chunk;
    }
    const unsigned blocks = static_cast<unsigned>(planes * slices);
    // A plane that does not fill a block gets a narrower one, so a long grid of
    // tiny planes does not pay for warps with nothing to read.
    const unsigned threads =
        slices > 1 || count >= 256
            ? 256u
            : static_cast<unsigned>(((count + 31) / 32) * 32);
    if (slices == 1) {
        adaptive_avg_pool2d_slice_kernel<T, M><<<blocks, threads, 0, stream>>>(
            input.data_ptr<T>(), output.data_ptr<T>(), nullptr, count, chunk,
            slices);
        return;
    }
    Tensor partials = Tensor::empty(
        {planes * slices},
        std::is_same<M, double>::value ? DType::Float64 : DType::Float32,
        output.device());
    adaptive_avg_pool2d_slice_kernel<T, M><<<blocks, threads, 0, stream>>>(
        input.data_ptr<T>(), nullptr, partials.data_ptr<M>(), count, chunk,
        slices);
    adaptive_avg_pool2d_fold_kernel<T, M>
        <<<static_cast<unsigned>(planes), 256, 0, stream>>>(
            partials.data_ptr<M>(), output.data_ptr<T>(), slices, count);
}

Tensor adaptive_avg_pool2d_cuda(const Tensor& input,
                                 const std::vector<int64_t>& output_size) {
    if (isQuantizedType(input.dtype())) return quant::pool_cuda(input, output_size, {}, {}, {}, false, false, {}, 1);

    if (input.dim() == 3) {
        return adaptive_avg_pool2d_cuda(input.unsqueeze(0), output_size).squeeze(0);
    }
    if (input.dim() != 4) {
        TP_THROW(RuntimeError, "adaptive_avg_pool2d: Expected 4D input");
    }
    if (!is_adaptive_pool_cuda_dtype(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    auto [H_out, W_out] = get_pair(output_size);
    if (H_out <= 0 || W_out <= 0) {
        TP_THROW(RuntimeError, "adaptive_avg_pool2d: Invalid output size");
    }

    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    Tensor output = Tensor::empty(
        {input.size(0), input.size(1), H_out, W_out}, input.dtype(), input.device());
    int64_t elements = output.numel();
    if (elements == 0) return output;
    const cudaStream_t stream = getCurrentCUDAStream().stream();
    if (H_out == 1 && W_out == 1) {
        // One output per plane, so the whole plane is the window and the
        // reduction has to carry the parallelism.
        const int64_t planes = input.size(0) * input.size(1);
        const int64_t isizeH = input.size(2);
        const int64_t isizeW = input.size(3);
        switch (input.dtype()) {
            case DType::Float32:
                launch_plane_pool<float, float>(input_contig, output, planes,
                                                isizeH * isizeW, stream);
                break;
            case DType::Float64:
                launch_plane_pool<double, double>(input_contig, output, planes,
                                                  isizeH * isizeW, stream);
                break;
            case DType::Float16:
                launch_plane_pool<tensorplay::Half, float>(
                    input_contig, output, planes, isizeH * isizeW, stream);
                break;
            case DType::BFloat16:
                launch_plane_pool<tensorplay::BFloat16, float>(
                    input_contig, output, planes, isizeH * isizeW, stream);
                break;
            default:
                TP_THROW(NotImplementedError,
                         "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        cudaError_t plane_error = cudaGetLastError();
        if (plane_error != cudaSuccess) {
            TP_THROW(RuntimeError,
                     std::string("adaptive_avg_pool2d CUDA: ") +
                         cudaGetErrorString(plane_error));
        }
        return output;
    }
    dim3 threads(32, 8);
    int64_t planes = input.size(0) * input.size(1);
    int64_t h_blocks = (H_out + static_cast<int64_t>(threads.y) - 1) / threads.y;
    dim3 blocks(static_cast<unsigned>(planes * h_blocks));
    switch (input.dtype()) {
        case DType::Float32:
            adaptive_avg_pool2d_forward_kernel<float, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<float>(), output.data_ptr<float>(),
                    input.size(2), input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::Float64:
            adaptive_avg_pool2d_forward_kernel<double, double>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<double>(), output.data_ptr<double>(),
                    input.size(2), input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::Float16:
            adaptive_avg_pool2d_forward_kernel<tensorplay::Half, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<tensorplay::Half>(),
                    output.data_ptr<tensorplay::Half>(), input.size(2),
                    input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::BFloat16:
            adaptive_avg_pool2d_forward_kernel<tensorplay::BFloat16, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<tensorplay::BFloat16>(),
                    output.data_ptr<tensorplay::BFloat16>(), input.size(2),
                    input.size(3), H_out, W_out, h_blocks);
            break;
        default:
            TP_THROW(NotImplementedError,
                     "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("adaptive_avg_pool2d CUDA: ") + cudaGetErrorString(error));
    }
    return output;
}

Tensor adaptive_avg_pool2d_backward_cuda(const Tensor& grad_output,
                                          const Tensor& input) {
    if (input.dim() == 3 && grad_output.dim() == 3) {
        return adaptive_avg_pool2d_backward_cuda(
                   grad_output.unsqueeze(0), input.unsqueeze(0)).squeeze(0);
    }
    if (input.dim() != 4 || grad_output.dim() != 4) {
        TP_THROW(RuntimeError,
                 "adaptive_avg_pool2d_backward: Expected 4D input and grad_output");
    }
    if (!is_adaptive_pool_cuda_dtype(input.dtype()) ||
        input.dtype() != grad_output.dtype()) {
        TP_THROW(NotImplementedError,
                 "adaptive_avg_pool2d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    Tensor grad_output_contig = grad_output.is_contiguous()
        ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::empty_like(
        input_contig, DType::Undefined, input_contig.device());
    int64_t elements = grad_input.numel();
    if (elements == 0) return grad_input;
    int threads = 256;
    int blocks = static_cast<int>((elements + threads - 1) / threads);
    switch (input.dtype()) {
        case DType::Float32:
            adaptive_avg_pool2d_backward_kernel<float, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<float>(), grad_input.data_ptr<float>(),
                    input.size(0), input.size(1), input.size(2), input.size(3),
                    grad_output.size(2), grad_output.size(3));
            break;
        case DType::Float64:
            adaptive_avg_pool2d_backward_kernel<double, double>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<double>(), grad_input.data_ptr<double>(),
                    input.size(0), input.size(1), input.size(2), input.size(3),
                    grad_output.size(2), grad_output.size(3));
            break;
        case DType::Float16:
            adaptive_avg_pool2d_backward_kernel<tensorplay::Half, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<tensorplay::Half>(),
                    grad_input.data_ptr<tensorplay::Half>(), input.size(0), input.size(1),
                    input.size(2), input.size(3), grad_output.size(2), grad_output.size(3));
            break;
        case DType::BFloat16:
            adaptive_avg_pool2d_backward_kernel<tensorplay::BFloat16, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<tensorplay::BFloat16>(),
                    grad_input.data_ptr<tensorplay::BFloat16>(), input.size(0), input.size(1),
                    input.size(2), input.size(3), grad_output.size(2), grad_output.size(3));
            break;
        default:
            TP_THROW(NotImplementedError,
                     "adaptive_avg_pool2d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("adaptive_avg_pool2d_backward CUDA: ") +
                     cudaGetErrorString(error));
    }
    return grad_input;
}

Tensor& interop_adaptive_avg_pool2d_out_cuda(
    const Tensor& self, const std::vector<int64_t>& output_size, Tensor& out) {
    return write_pooling_out(
        "adaptive_avg_pool2d", adaptive_avg_pool2d_cuda(self, output_size), out);
}

Tensor& interop_adaptive_avg_pool2d_backward_grad_input_cuda(
    const Tensor& grad_output, const Tensor& input, Tensor& grad_input) {
    return write_pooling_out(
        "adaptive_avg_pool2d_backward",
        adaptive_avg_pool2d_backward_cuda(grad_output, input), grad_input);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, AdaptiveAveragePool2dKernels) {
    m.impl("adaptive_avg_pool2d", adaptive_avg_pool2d_cuda);
    m.impl("adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_cuda);
    m.impl("adaptive_avg_pool2d.out", interop_adaptive_avg_pool2d_out_cuda);
    m.impl("adaptive_avg_pool2d_backward.grad_input",
           interop_adaptive_avg_pool2d_backward_grad_input_cuda);
}

}
}
