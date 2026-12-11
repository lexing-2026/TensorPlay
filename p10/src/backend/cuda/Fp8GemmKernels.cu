// Device code for the narrow-batch eight-bit weight-only product.
//
// The weight stays in eight-bit form and is decoded where it is used: at this
// batch size the call is bound by weight bytes, so materializing a wide copy
// would move twice the bytes for arithmetic the machine already has spare.
//
// Two properties decide the schedule.  A lane reads four neighbouring output
// columns at once, so one instruction covers a full 128-byte row segment of the
// weight instead of a sliver of it.  And because the strip of columns a block
// owns is fixed by the output width, the reduction axis is split across blocks
// whenever the width alone would not fill the machine; the partial sums are then
// combined in one short pass.  Without the split a narrow output leaves most of
// the multiprocessors with nothing to do.
//
// The weight scale is applied in the final pass and stays on the device: the
// call never waits for a scalar to travel back to the host.

#include "Fp8GemmKernels.h"

#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "DType.h"
#include "Exception.h"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace tensorplay {
namespace cuda {
namespace {

constexpr int kFp8ColumnsPerLane = 4;
constexpr int kFp8ColumnsPerBlock = 32 * kFp8ColumnsPerLane;
constexpr int kFp8WarpsPerBlock = 8;
constexpr int kFp8Threads = kFp8WarpsPerBlock * 32;
// Loading a run of reduction steps before spending them keeps several requests
// per warp in flight, which is what a stream of this size needs to reach rate.
constexpr int kFp8Unroll = 8;
// Blocks wanted in total: enough to fill the machine, few enough that the
// partial sums stay small.
constexpr int kFp8TargetBlocks = 256;
constexpr int64_t kFp8MinChunk = 64;

// The epilogue reads one bias value per column, so its storage kind is a
// runtime detail rather than a template parameter.
constexpr int kFp8BiasNone = 0;
constexpr int kFp8BiasFloat = 1;
constexpr int kFp8BiasHalf = 2;
constexpr int kFp8BiasBFloat16 = 3;

// The device converts a pair of eight-bit values to half in one instruction, so
// decoding costs no more than the multiply that follows it.
template <bool kE5M2>
__device__ __forceinline__ void decodePair(uint16_t raw, float* first, float* second) {
    const __half2 pair = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw), kE5M2 ? __NV_E5M2 : __NV_E4M3);
    const float2 wide = __half22float2(pair);
    *first = wide.x;
    *second = wide.y;
}

template <bool kE5M2>
__device__ __forceinline__ float narrowToFloat(uint8_t raw) {
    float first = 0.0f;
    float second = 0.0f;
    decodePair<kE5M2>(raw, &first, &second);
    return first;
}

__device__ __forceinline__ float biasAt(const void* bias, int kind, int64_t col) {
    if (kind == kFp8BiasFloat) {
        return __ldg(static_cast<const float*>(bias) + col);
    }
    if (kind == kFp8BiasHalf) {
        return __half2float(__ldg(static_cast<const __half*>(bias) + col));
    }
    if (kind == kFp8BiasBFloat16) {
        return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(bias) + col));
    }
    return 0.0f;
}

// Walks the reduction for one strip of columns.  Shared by the two epilogues
// below: one writes the product of a single block, the other a partial sum.
template <int kRows, bool kE5M2>
__device__ __forceinline__ void accumulateColumns(
    const uint8_t* __restrict__ activation,
    const uint8_t* __restrict__ weight,
    int64_t reduction,
    int64_t out_features,
    int64_t begin,
    int64_t end,
    int64_t columns,
    int warp,
    bool active,
    float acc[kRows][kFp8ColumnsPerLane]) {
    // A lane past the end of the output width sits out the walk.  It must stay
    // in the block: every thread takes part in clearing the shared sum below.
    if (!active) {
        return;
    }
    // The warps of a block take interleaved reduction steps, so the block reads
    // one contiguous run of the weight rather than eight strided streams.
    int64_t k = begin + warp;
    const int64_t unrolled_end = end - (kFp8Unroll - 1) * kFp8WarpsPerBlock;
    for (; k < unrolled_end; k += kFp8Unroll * kFp8WarpsPerBlock) {
        uint32_t raw[kFp8Unroll];
#pragma unroll
        for (int u = 0; u < kFp8Unroll; ++u) {
            const int64_t step = k + u * kFp8WarpsPerBlock;
            raw[u] = *reinterpret_cast<const uint32_t*>(
                weight + step * out_features + columns);
        }
#pragma unroll
        for (int u = 0; u < kFp8Unroll; ++u) {
            const int64_t step = k + u * kFp8WarpsPerBlock;
            float weight_value[kFp8ColumnsPerLane];
            decodePair<kE5M2>(static_cast<uint16_t>(raw[u] & 0xFFFFu),
                              &weight_value[0], &weight_value[1]);
            decodePair<kE5M2>(static_cast<uint16_t>(raw[u] >> 16),
                              &weight_value[2], &weight_value[3]);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float activation_value = narrowToFloat<kE5M2>(
                    __ldg(activation + r * reduction + step));
#pragma unroll
                for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                    acc[r][c] = fmaf(activation_value, weight_value[c], acc[r][c]);
                }
            }
        }
    }
    for (; k < end; k += kFp8WarpsPerBlock) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(
            weight + k * out_features + columns);
        float weight_value[kFp8ColumnsPerLane];
        decodePair<kE5M2>(static_cast<uint16_t>(raw & 0xFFFFu),
                          &weight_value[0], &weight_value[1]);
        decodePair<kE5M2>(static_cast<uint16_t>(raw >> 16),
                          &weight_value[2], &weight_value[3]);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float activation_value = narrowToFloat<kE5M2>(
                __ldg(activation + r * reduction + k));
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                acc[r][c] = fmaf(activation_value, weight_value[c], acc[r][c]);
            }
        }
    }
}

template <int kRows, bool kE5M2>
__global__ void fp8WeightGemmSplitKernel(const uint8_t* __restrict__ activation,
                                         const uint8_t* __restrict__ weight,
                                         float* __restrict__ partial,
                                         int64_t reduction,
                                         int64_t out_features,
                                         int64_t chunk) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t columns =
        static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
        lane * kFp8ColumnsPerLane;
    const bool active = columns < out_features;
    const int64_t begin = static_cast<int64_t>(blockIdx.y) * chunk;
    const int64_t end = begin + chunk < reduction ? begin + chunk : reduction;

    float acc[kRows][kFp8ColumnsPerLane];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    accumulateColumns<kRows, kE5M2>(activation, weight, reduction, out_features,
                                    begin, end, columns, warp, active, acc);

    // The warps of a block split the reduction, so their partial products meet
    // in shared memory before anything leaves the block.
    __shared__ float reduced[kRows][kFp8ColumnsPerBlock];
    float* flat = &reduced[0][0];
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        flat[i] = 0.0f;
    }
    __syncthreads();
    const int lane_column = lane * kFp8ColumnsPerLane;
    if (active) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                atomicAdd(&reduced[r][lane_column + c], acc[r][c]);
            }
        }
    }
    __syncthreads();

    const int64_t base = static_cast<int64_t>(blockIdx.y) * kRows * out_features;
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
                            (i % kFp8ColumnsPerBlock);
        if (col >= out_features) {
            continue;
        }
        const int row = i / kFp8ColumnsPerBlock;
        partial[base + static_cast<int64_t>(row) * out_features + col] = flat[i];
    }
}

template <int kRows, typename OutT, bool kE5M2>
__global__ void fp8WeightGemmDirectKernel(
    const uint8_t* __restrict__ activation,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const void* __restrict__ bias,
    int bias_kind,
    const float* __restrict__ scale_result,
    OutT* __restrict__ out,
    int64_t reduction,
    int64_t out_features) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t columns =
        static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
        lane * kFp8ColumnsPerLane;
    const bool active = columns < out_features;
    float acc[kRows][kFp8ColumnsPerLane];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    accumulateColumns<kRows, kE5M2>(activation, weight, reduction, out_features,
                                    0, reduction, columns, warp, active, acc);

    __shared__ float reduced[kRows][kFp8ColumnsPerBlock];
    float* flat = &reduced[0][0];
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        flat[i] = 0.0f;
    }
    __syncthreads();
    const int lane_column = lane * kFp8ColumnsPerLane;
    if (active) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                atomicAdd(&reduced[r][lane_column + c], acc[r][c]);
            }
        }
    }
    __syncthreads();

    const float combined = __ldg(scale_a) * __ldg(scale_b);
    const float result_scale =
        scale_result == nullptr ? 1.0f : __ldg(scale_result);
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
                            (i % kFp8ColumnsPerBlock);
        if (col >= out_features) {
            continue;
        }
        float value = flat[i] * combined;
        if (bias != nullptr) {
            value += biasAt(bias, bias_kind, col);
        }
        const int row = i / kFp8ColumnsPerBlock;
        out[static_cast<int64_t>(row) * out_features + col] =
            static_cast<OutT>(value * result_scale);
    }
}

template <typename OutT>
__global__ void fp8CombineKernel(const float* __restrict__ partial,
                                 const float* __restrict__ scale_a,
                                 const float* __restrict__ scale_b,
                                 const void* __restrict__ bias,
                                 int bias_kind,
                                 const float* __restrict__ scale_result,
                                 OutT* __restrict__ out,
                                 int64_t elements,
                                 int64_t out_features,
                                 int64_t splits) {
    const float combined = __ldg(scale_a) * __ldg(scale_b);
    const float result_scale =
        scale_result == nullptr ? 1.0f : __ldg(scale_result);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
         index < elements;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float sum = 0.0f;
        for (int64_t split = 0; split < splits; ++split) {
            sum += partial[split * elements + index];
        }
        float value = sum * combined;
        if (bias != nullptr) {
            value += biasAt(bias, bias_kind, index % out_features);
        }
        out[index] = static_cast<OutT>(value * result_scale);
    }
}

int64_t pickSplits(int64_t column_blocks, int64_t reduction) {
    int64_t splits = (kFp8TargetBlocks + column_blocks - 1) / column_blocks;
    const int64_t cap = reduction / kFp8MinChunk;
    if (splits > cap) {
        splits = cap;
    }
    return splits < 1 ? 1 : splits;
}

template <int kRows, typename OutT, bool kE5M2>
void launchKernels(const uint8_t* activation,
                   const uint8_t* weight,
                   const float* scale_a,
                   const float* scale_b,
                   const void* bias,
                   int bias_kind,
                   const float* scale_result,
                   OutT* out,
                   float* partial,
                   int64_t splits,
                   int64_t reduction,
                   int64_t out_features,
                   cudaStream_t stream) {
    const int64_t column_blocks =
        (out_features + kFp8ColumnsPerBlock - 1) / kFp8ColumnsPerBlock;
    const dim3 grid(static_cast<unsigned>(column_blocks),
                    static_cast<unsigned>(splits));
    if (splits == 1) {
        fp8WeightGemmDirectKernel<kRows, OutT, kE5M2>
            <<<grid, kFp8Threads, 0, stream>>>(activation, weight, scale_a,
                                               scale_b, bias, bias_kind,
                                               scale_result, out, reduction,
                                               out_features);
        return;
    }
    const int64_t chunk = (reduction + splits - 1) / splits;
    fp8WeightGemmSplitKernel<kRows, kE5M2><<<grid, kFp8Threads, 0, stream>>>(
        activation, weight, partial, reduction, out_features, chunk);
    const int64_t elements = kRows * out_features;
    const int64_t wanted = (elements + 255) / 256;
    const dim3 combine_grid(static_cast<unsigned>(wanted > 1024 ? 1024 : wanted));
    fp8CombineKernel<OutT><<<combine_grid, 256, 0, stream>>>(
        partial, scale_a, scale_b, bias, bias_kind, scale_result, out, elements,
        out_features, splits);
}

template <int kRows>
void launchByDType(const uint8_t* activation,
                   const uint8_t* weight,
                   const float* scale_a,
                   const float* scale_b,
                   const void* bias,
                   int bias_kind,
                   const float* scale_result,
                   void* out,
                   float* partial,
                   int64_t splits,
                   DType out_dtype,
                   bool e5m2,
                   int64_t reduction,
                   int64_t out_features,
                   cudaStream_t stream) {
#define TENSORPLAY_LAUNCH_FP8_DTYPE(OUT_TYPE, IS_E5M2)                         \
    launchKernels<kRows, OUT_TYPE, IS_E5M2>(                                   \
        activation, weight, scale_a, scale_b, bias, bias_kind, scale_result,   \
        static_cast<OUT_TYPE*>(out), partial, splits, reduction, out_features, \
        stream)
    if (e5m2) {
        if (out_dtype == DType::Float32) {
            TENSORPLAY_LAUNCH_FP8_DTYPE(float, true);
        } else if (out_dtype == DType::Float16) {
            TENSORPLAY_LAUNCH_FP8_DTYPE(Half, true);
        } else {
            TENSORPLAY_LAUNCH_FP8_DTYPE(BFloat16, true);
        }
        return;
    }
    if (out_dtype == DType::Float32) {
        TENSORPLAY_LAUNCH_FP8_DTYPE(float, false);
    } else if (out_dtype == DType::Float16) {
        TENSORPLAY_LAUNCH_FP8_DTYPE(Half, false);
    } else {
        TENSORPLAY_LAUNCH_FP8_DTYPE(BFloat16, false);
    }
#undef TENSORPLAY_LAUNCH_FP8_DTYPE
}

}  // namespace

bool try_fp8_weight_gemv(const Tensor& self,
                         const Tensor& mat2,
                         const Tensor& scale_a,
                         const Tensor& scale_b,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& scale_result,
                         Tensor& out) {
    if (!self.device().is_cuda() || !mat2.device().is_cuda() ||
        !out.device().is_cuda()) {
        return false;
    }
    const DType a_dtype = self.dtype();
    if (a_dtype != DType::Float8_e4m3fn && a_dtype != DType::Float8_e5m2) {
        return false;
    }
    if (mat2.dtype() != a_dtype) {
        return false;
    }
    if (self.dim() != 2 || mat2.dim() != 2 || out.dim() != 2) {
        return false;
    }
    const int64_t rows = self.size(0);
    const int64_t reduction = self.size(1);
    const int64_t out_features = mat2.size(1);
    if (mat2.size(0) != reduction) {
        return false;
    }
    if (rows < 1 || rows > 16) {
        return false;
    }
    // The cut stays on the row count, not on the work.  A row-major weight is
    // not what the matrix pipe accepts, so the library call underneath has to
    // transpose the whole operand first, and that copy costs more than the
    // arithmetic this path spends: at 14336 by 4096 the transpose alone is
    // about 130 us against a library call of 18 us.  Declining on work would
    // hand those shapes to the transpose, so the narrow path takes every batch
    // it can hold.
    if (reduction < 256 || out_features < kFp8ColumnsPerBlock) {
        return false;
    }
    // Each lane reads four weight bytes at once, so a width that is not a
    // multiple of four would have the last lane read past the end of its row.
    if (out_features % kFp8ColumnsPerLane != 0) {
        return false;
    }
    if (scale_a.numel() != 1 || scale_b.numel() != 1) {
        return false;
    }
    if (scale_result.has_value() && scale_result->numel() != 1) {
        return false;
    }
    int bias_kind = kFp8BiasNone;
    if (bias.has_value()) {
        if (bias->numel() != out_features || !bias->is_contiguous()) {
            return false;
        }
        if (bias->dtype() == DType::Float32) {
            bias_kind = kFp8BiasFloat;
        } else if (bias->dtype() == DType::Float16) {
            bias_kind = kFp8BiasHalf;
        } else if (bias->dtype() == DType::BFloat16) {
            bias_kind = kFp8BiasBFloat16;
        } else {
            return false;
        }
    }
    const DType out_dtype = out.dtype();
    if (out_dtype != DType::Float32 && out_dtype != DType::Float16 &&
        out_dtype != DType::BFloat16) {
        return false;
    }
    if (self.stride(1) != 1 || self.stride(0) != reduction) {
        return false;
    }
    if (mat2.stride(1) != 1 || mat2.stride(0) != out_features) {
        return false;
    }
    if (!out.is_contiguous() || out.numel() != rows * out_features) {
        return false;
    }

    const bool e5m2 = a_dtype == DType::Float8_e5m2;
    const std::optional<Tensor> result_scale_holder =
        scale_result.has_value()
            ? std::optional<Tensor>(scale_result->contiguous())
            : std::nullopt;
    const std::optional<Tensor> bias_holder =
        bias.has_value() ? std::optional<Tensor>(bias->contiguous()) : std::nullopt;

    const int64_t column_blocks =
        (out_features + kFp8ColumnsPerBlock - 1) / kFp8ColumnsPerBlock;
    const int64_t splits = pickSplits(column_blocks, reduction);
    std::optional<Tensor> partial_holder;
    if (splits > 1) {
        partial_holder = Tensor::empty({splits, rows, out_features},
                                       DType::Float32, self.device());
    }

    const uint8_t* activation_ptr = static_cast<const uint8_t*>(self.data_ptr());
    const uint8_t* weight_ptr = static_cast<const uint8_t*>(mat2.data_ptr());
    const float* scale_a_ptr = static_cast<const float*>(scale_a.data_ptr());
    const float* scale_b_ptr = static_cast<const float*>(scale_b.data_ptr());
    const void* bias_ptr =
        bias_holder.has_value() ? bias_holder->data_ptr() : nullptr;
    const float* result_scale_ptr =
        result_scale_holder.has_value()
            ? static_cast<const float*>(result_scale_holder->data_ptr())
            : nullptr;
    float* partial_ptr =
        partial_holder.has_value()
            ? static_cast<float*>(partial_holder->data_ptr())
            : nullptr;
    void* out_ptr = out.data_ptr();
    const cudaStream_t stream = getCurrentCUDAStream().stream();

    // Every row count the path accepts is instantiated at its own width.  A
    // shared wider kernel would either read activation rows the batch does not
    // have or, with a runtime bound inside the unrolled row loop, lose the
    // unrolling altogether -- the same kernel measured 74 us instead of 34 us on
    // a 4096 square.
    switch (rows) {
        case 1:
            launchByDType<1>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 2:
            launchByDType<2>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 3:
            launchByDType<3>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 4:
            launchByDType<4>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 5:
            launchByDType<5>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 6:
            launchByDType<6>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 7:
            launchByDType<7>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 8:
            launchByDType<8>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 9:
            launchByDType<9>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 10:
            launchByDType<10>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 11:
            launchByDType<11>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 12:
            launchByDType<12>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 13:
            launchByDType<13>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 14:
            launchByDType<14>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 15:
            launchByDType<15>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 16:
            launchByDType<16>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return true;
}

}  // namespace cuda
}  // namespace tensorplay
