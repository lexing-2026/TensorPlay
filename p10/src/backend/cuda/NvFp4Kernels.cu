// CUDA kernels for the narrow four-bit weight-only matrix-vector product.
//
// The weight is held as E2M1 codes, two per byte, together with one E4M3 scale
// per sixteen neighbouring codes along the reduction axis and one global float
// scale for the whole weight.  A decoded weight element is therefore
//
//     w[n, k] = e2m1(code[n, k]) * block_scale[n, k / 16] * global_scale
//
// which is the layout a per-block four-bit quantizer produces.  Decoding happens
// inside the kernel: the value is only ever needed next to the product it feeds,
// so materializing a wide form of the weight would move four times the bytes for
// no arithmetic gain.
//
// The schedule serves a short activation (a decode step), where the call is
// bound by weight bytes rather than by math: one warp owns an output row and
// walks the packed row in 16-byte loads, so a warp step covers 512 contiguous
// bytes of the weight.  Every activation row of the call is carried in
// registers, so the packed weight is decoded once and spent on all of them: a
// step that serves eight rows costs no more weight traffic than a step that
// serves one.  The activation is read eight values at a time, which keeps its
// load count an eighth of the code count.

#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tensorplay {
namespace cuda {
namespace {

// Codes sharing one block scale, and the widest activation the warp-per-row
// schedule is launched for.
constexpr int64_t kNvFp4BlockElems = 16;
constexpr int kNvFp4MaxRows = 16;
// Codes one lane consumes per step, so a warp step is 32 * 32 codes.
constexpr int kNvFp4CodesPerLane = 32;
constexpr int kNvFp4WarpsPerBlock = 8;
// Output columns one warp owns.  Each of them costs a packed weight stream but
// shares the activation load, so the factor trades registers for activation
// traffic.
constexpr int kNvFp4ColumnsPerWarp = 4;

// Magnitude of an E2M1 code: one sign bit, two exponent bits, one mantissa bit,
// with an exponent bias that puts the largest magnitude at six.
__device__ __forceinline__ float nvFp4Magnitude(int code) {
    const int exponent = code >> 1;
    const int mantissa = code & 1;
    if (exponent == 0) {
        return 0.5f * static_cast<float>(mantissa);
    }
    return ldexpf(1.0f + 0.5f * static_cast<float>(mantissa), exponent - 1);
}

// E4M3 block scale to float: four exponent bits biased by seven, three mantissa
// bits, and a subnormal range whose unit is 2^-9.
__device__ __forceinline__ float nvFp4BlockScale(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exponent = (bits >> 3) & 15;
    const int mantissa = bits & 7;
    float value;
    if (exponent == 0) {
        value = static_cast<float>(mantissa) * (1.0f / 512.0f);
    } else {
        value = (1.0f + 0.125f * static_cast<float>(mantissa)) *
                exp2f(static_cast<float>(exponent) - 7.0f);
    }
    return sign ? -value : value;
}

// The low and the high half of a 32-bit word hold two neighbouring reduction
// positions.  Both are handed back as floats without touching memory: a wide
// value's top half is already a float, and a narrow one needs one shift or one
// conversion.  Staying in registers matters here because the same eight
// activation values are spent on every output column of the block.
template <bool kBFloat16>
__device__ __forceinline__ float lowHalf(uint32_t word) {
    if (kBFloat16) {
        return __uint_as_float((word & 0xffffu) << 16);
    }
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word & 0xffffu)));
}

template <bool kBFloat16>
__device__ __forceinline__ float highHalf(uint32_t word) {
    if (kBFloat16) {
        return __uint_as_float(word & 0xffff0000u);
    }
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> 16)));
}

template <bool kBFloat16>
__device__ __forceinline__ uint16_t storeResult(float value) {
    if (kBFloat16) {
        uint32_t bits = __float_as_uint(value);
        // Round to nearest even at the 16-bit boundary.
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    }
    return __half_as_ushort(__float2half(value));
}

template <bool kBFloat16, int kRows, int kCols>
__global__ void nvFp4GemvKernel(const uint16_t* __restrict__ x,
                                const uint8_t* __restrict__ packed,
                                const uint8_t* __restrict__ block_scales,
                                const float* __restrict__ global_scale,
                                uint16_t* __restrict__ out,
                                int64_t out_features,
                                int64_t reduction) {
    // Every code a byte can hold, with the sign bit applied, so the inner loop
    // turns a nibble into a value with one shared-memory read.
    __shared__ float magnitude[16];
    if (threadIdx.x < 16) {
        const int code = threadIdx.x;
        const float value = nvFp4Magnitude(code & 7);
        magnitude[code] = (code & 8) ? -value : value;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t column =
        (static_cast<int64_t>(blockIdx.x) * kNvFp4WarpsPerBlock + warp) * kCols;
    if (column >= out_features) {
        return;
    }
    // One word, read once per thread and served from cache for the rest of the
    // block's walks: the scale is uniform over the whole weight.
    const float global = __ldg(global_scale);

    const uint4* __restrict__ packed_row[kCols];
    const uint8_t* __restrict__ scale_row[kCols];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (column + c < out_features) ? column + c : column;
        packed_row[c] = reinterpret_cast<const uint4*>(packed + owner * (reduction / 2));
        scale_row[c] = block_scales + owner * (reduction / kNvFp4BlockElems);
    }

    float accumulator[kCols][kRows];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            accumulator[c][row] = 0.0f;
        }
    }

    // A step covers 32 codes per lane, held as four 32-bit words.  One word is
    // eight codes, which is exactly eight reduction positions, so one aligned
    // 16-byte activation load per row pairs with it and serves every column the
    // warp owns -- that reuse is what keeps a multi-row step from paying the
    // activation once per column.
    constexpr int64_t kStep = kNvFp4CodesPerLane * 32;
    for (int64_t base = lane * kNvFp4CodesPerLane; base + kNvFp4CodesPerLane <= reduction;
         base += kStep) {
        uint32_t words[kCols][4];
        float scale_low[kCols];
        float scale_high[kCols];
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = packed_row[c][base >> 5];
            words[c][0] = raw.x;
            words[c][1] = raw.y;
            words[c][2] = raw.z;
            words[c][3] = raw.w;
            // Eight bytes of a word share one block scale, so a step needs the
            // two scales its sixteen bytes fall into.
            const int64_t scale_index = base >> 4;
            scale_low[c] = nvFp4BlockScale(scale_row[c][scale_index]) * global;
            scale_high[c] = nvFp4BlockScale(scale_row[c][scale_index + 1]) * global;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // One row's eight reduction positions at a time: the same window
            // then serves every column the warp owns, and a wide batch does not
            // need a window per row resident at once.
            #pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const uint4 packed_activation = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(row) * reduction + base + 8 * i);
                float activation[8];
                activation[0] = lowHalf<kBFloat16>(packed_activation.x);
                activation[1] = highHalf<kBFloat16>(packed_activation.x);
                activation[2] = lowHalf<kBFloat16>(packed_activation.y);
                activation[3] = highHalf<kBFloat16>(packed_activation.y);
                activation[4] = lowHalf<kBFloat16>(packed_activation.z);
                activation[5] = highHalf<kBFloat16>(packed_activation.z);
                activation[6] = lowHalf<kBFloat16>(packed_activation.w);
                activation[7] = highHalf<kBFloat16>(packed_activation.w);

                #pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const float scale = (i < 2) ? scale_low[c] : scale_high[c];
                    const uint32_t word = words[c][i];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int code_byte = static_cast<int>((word >> (8 * b)) & 0xffu);
                        const float weight_low = magnitude[code_byte & 15] * scale;
                        const float weight_high = magnitude[code_byte >> 4] * scale;
                        accumulator[c][row] =
                            fmaf(activation[2 * b], weight_low, accumulator[c][row]);
                        accumulator[c][row] = fmaf(activation[2 * b + 1], weight_high,
                                                   accumulator[c][row]);
                    }
                }
            }
        }
    }

    // The row is reduced across the lanes that walked it before it is written.
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = column + c;
        if (owner >= out_features) {
            continue;
        }
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            float total = accumulator[c][row];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            if (lane == 0) {
                out[static_cast<int64_t>(row) * out_features + owner] =
                    storeResult<kBFloat16>(total);
            }
        }
    }
}

template <bool kBFloat16, int kRows>
void launchNvFp4Rows(const uint16_t* x, const uint8_t* packed, const uint8_t* scales,
                     const float* global, uint16_t* out, int64_t out_features,
                     int64_t reduction, cudaStream_t stream) {
    constexpr int kCols = kNvFp4ColumnsPerWarp;
    const dim3 block(kNvFp4WarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>(
        (out_features + kNvFp4WarpsPerBlock * kCols - 1) / (kNvFp4WarpsPerBlock * kCols)));
    nvFp4GemvKernel<kBFloat16, kRows, kCols><<<grid, block, 0, stream>>>(
        x, packed, scales, global, out, out_features, reduction);
}

template <bool kBFloat16>
void launchNvFp4Gemv(const uint16_t* x, const uint8_t* packed,
                     const uint8_t* scales, const float* global, uint16_t* out,
                     int64_t rows, int64_t out_features, int64_t reduction,
                     cudaStream_t stream) {
    switch (rows) {
        case 1:
            launchNvFp4Rows<kBFloat16, 1>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 2:
            launchNvFp4Rows<kBFloat16, 2>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 3:
            launchNvFp4Rows<kBFloat16, 3>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 4:
            launchNvFp4Rows<kBFloat16, 4>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 5:
            launchNvFp4Rows<kBFloat16, 5>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 6:
            launchNvFp4Rows<kBFloat16, 6>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 7:
            launchNvFp4Rows<kBFloat16, 7>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 8:
            launchNvFp4Rows<kBFloat16, 8>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 9:
            launchNvFp4Rows<kBFloat16, 9>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 10:
            launchNvFp4Rows<kBFloat16, 10>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 11:
            launchNvFp4Rows<kBFloat16, 11>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 12:
            launchNvFp4Rows<kBFloat16, 12>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 13:
            launchNvFp4Rows<kBFloat16, 13>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 14:
            launchNvFp4Rows<kBFloat16, 14>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 15:
            launchNvFp4Rows<kBFloat16, 15>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        default:
            launchNvFp4Rows<kBFloat16, 16>(x, packed, scales, global, out,
                                           out_features, reduction, stream);
            return;
    }
}

Tensor nvfp4Gemv(const Tensor& self, const Tensor& packed,
                 const Tensor& block_scales, const Tensor& global_scale) {
    TP_CHECK(self.dim() == 2, "nvfp4 gemv expects a 2-D activation");
    TP_CHECK(packed.dim() == 2, "nvfp4 gemv expects a 2-D packed weight");
    TP_CHECK(block_scales.dim() == 2, "nvfp4 gemv expects 2-D block scales");
    TP_CHECK(self.device().is_cuda() && packed.device().is_cuda() &&
                 block_scales.device().is_cuda() && global_scale.device().is_cuda(),
             "nvfp4 gemv expects CUDA tensors");
    TP_CHECK(packed.dtype() == DType::Byte, "nvfp4 gemv expects packed bytes");
    TP_CHECK(block_scales.dtype() == DType::Float8_e4m3fn,
             "nvfp4 gemv expects E4M3 block scales");
    TP_CHECK(global_scale.dtype() == DType::Float32 && global_scale.numel() == 1,
             "nvfp4 gemv expects a single float global scale");
    TP_CHECK(self.dtype() == DType::BFloat16 || self.dtype() == DType::Float16,
             "nvfp4 gemv expects a half-precision activation");
    TP_CHECK(self.size(1) == packed.size(1) * 2,
             "nvfp4 gemv packed weight does not match the reduction extent");
    TP_CHECK(self.size(1) == block_scales.size(1) * kNvFp4BlockElems,
             "nvfp4 gemv block scales do not match the reduction extent");
    TP_CHECK(self.size(0) >= 1 && self.size(0) <= kNvFp4MaxRows,
             "nvfp4 gemv serves between one and sixteen activation rows");
    TP_CHECK(self.size(1) % (kNvFp4CodesPerLane * 2) == 0,
             "nvfp4 gemv reduction extent must be a multiple of 64");

    const Tensor self_contig = self.contiguous();
    const Tensor packed_contig = packed.contiguous();
    const Tensor scales_contig = block_scales.contiguous();
    const Tensor global_contig = global_scale.contiguous();

    const int64_t rows = self_contig.size(0);
    const int64_t out_features = packed_contig.size(0);
    const int64_t reduction = self_contig.size(1);

    Tensor out = Tensor::empty({rows, out_features}, self_contig.dtype(),
                               self_contig.device());

    // The scale stays on the device: the kernel reads it, so the call never
    // waits for a word to travel back to the host.
    const float* global_ptr = static_cast<const float*>(global_contig.data_ptr());
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(self_contig.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
    const uint8_t* packed_ptr = static_cast<const uint8_t*>(packed_contig.data_ptr());
    const uint8_t* scales_ptr = reinterpret_cast<const uint8_t*>(scales_contig.data_ptr());
    cudaStream_t stream = getCurrentCUDAStream().stream();

    if (self_contig.dtype() == DType::BFloat16) {
        launchNvFp4Gemv<true>(x_ptr, packed_ptr, scales_ptr, global_ptr, out_ptr, rows,
                              out_features, reduction, stream);
    } else {
        launchNvFp4Gemv<false>(x_ptr, packed_ptr, scales_ptr, global_ptr, out_ptr, rows,
                               out_features, reduction, stream);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, NvFp4Kernels) {
    m.impl("_nvfp4_gemv", nvfp4Gemv);
}

}  // namespace cuda
}  // namespace tensorplay
