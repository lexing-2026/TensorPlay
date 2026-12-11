#include "QuantNative.h"
// Upsampling CUDA kernels: nearest-neighbour sampling of 2-D planes, including the
// integer-scale, rational-scale and exact (half-pixel) variants.
//
// Kernels operate on contiguous NCT(D)HW tensors.  The linear/bicubic
// backwards accumulate with atomicAdd, so their reduction order (and
// therefore bit-exact results) is nondeterministic across runs.

#include "UpsampleCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Context.h"
#include "CUDARuntime.h"
#include "Utils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Atomic.cuh"
#include "OutWrite.h"
#include <cmath>
#include <limits>

namespace tensorplay {
namespace cuda {
namespace {

// A plane addressed by a 32-bit offset covers every element of one spatial
// plane; the plane stack itself is still stepped with 64-bit pointers.
inline bool plane_fits_narrow_index(int64_t height, int64_t width) {
    return height * width <= std::numeric_limits<int>::max();
}

// A nearest-neighbour step repeats one input value into a contiguous run of
// outputs.  Writing that run with one store of the run's own width keeps every
// cache sector fully covered; a narrow element written one at a time leaves
// each sector half written, and the cache then fetches the line it is about to
// overwrite.  Runs whose width has no matching scalar store fall back to the
// element-by-element form.
template <typename T, int Count>
__device__ __forceinline__ void store_splat(T* dst, T value) {
    T run[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) run[i] = value;
    constexpr int kBytes = Count * static_cast<int>(sizeof(T));
    if constexpr (kBytes == 2) {
        unsigned short bits;
        __builtin_memcpy(&bits, run, sizeof(bits));
        *reinterpret_cast<unsigned short*>(dst) = bits;
    } else if constexpr (kBytes == 4) {
        unsigned int bits;
        __builtin_memcpy(&bits, run, sizeof(bits));
        *reinterpret_cast<unsigned int*>(dst) = bits;
    } else if constexpr (kBytes == 8) {
        unsigned long long bits;
        __builtin_memcpy(&bits, run, sizeof(bits));
        *reinterpret_cast<unsigned long long*>(dst) = bits;
    } else if constexpr (kBytes == 16) {
        uint4 bits;
        __builtin_memcpy(&bits, run, sizeof(bits));
        *reinterpret_cast<uint4*>(dst) = bits;
    } else {
#pragma unroll
        for (int i = 0; i < Count; ++i) dst[i] = run[i];
    }
}

template <typename scalar_t, int ScaleH, int ScaleW>
__global__ void upsample_nearest2d_integer_scale_kernel(
    const scalar_t* __restrict__ idata, scalar_t* __restrict__ odata,
    const int64_t nc, const int64_t height1, const int64_t width1,
    const int64_t height2, const int64_t width2) {
    const int64_t w2 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * ScaleW;
    const int64_t h2 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (w2 >= width2 || h2 >= height2) return;
    const int64_t nc_start = static_cast<int64_t>(blockIdx.z) * blockDim.z + threadIdx.z;
    const int64_t nc_stride = static_cast<int64_t>(blockDim.z) * gridDim.z;
    const int64_t h1 = h2 / ScaleH;
    const int64_t w1 = w2 / ScaleW;
    for (int64_t n_c = nc_start; n_c < nc; n_c += nc_stride) {
        const scalar_t value = idata[(n_c * height1 + h1) * width1 + w1];
        store_splat<scalar_t, ScaleW>(
            odata + (n_c * height2 + h2) * width2 + w2, value);
    }
}

// One thread covers a sixteen-byte run of output: it reads the few input
// elements that run repeats, expands them in registers, and writes the run with
// a single store per output row.  Sixteen bytes per thread means a warp covers
// a contiguous 512-byte span with each store, so no two instructions split a
// cache sector.  A run that is not a whole divisor of sixteen bytes, or a row
// whose length is not a whole number of runs, is answered by the per-element
// form above.
template <typename scalar_t, int ScaleH, int ScaleW>
__global__ void upsample_nearest2d_integer_scale_vec_kernel(
    const scalar_t* __restrict__ idata, scalar_t* __restrict__ odata,
    const int64_t nc, const int64_t height1, const int64_t width1,
    const int64_t height2, const int64_t width2, const int64_t groups) {
    constexpr int kRunBytes = ScaleW * static_cast<int>(sizeof(scalar_t));
    constexpr int kInputs = kRunBytes <= 16 && 16 % kRunBytes == 0
                                ? 16 / kRunBytes
                                : 1;
    constexpr int kLoadBytes = kInputs * static_cast<int>(sizeof(scalar_t));
    constexpr int kRunElems = 16 / static_cast<int>(sizeof(scalar_t));
    const unsigned rows = static_cast<unsigned>(height1) *
                          static_cast<unsigned>(groups);
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= rows) return;
    const unsigned g = pos % static_cast<unsigned>(groups);
    const unsigned h1 = pos / static_cast<unsigned>(groups);
    const int64_t nc_start = static_cast<int64_t>(blockIdx.y);
    const int64_t nc_stride = static_cast<int64_t>(gridDim.y);
    for (int64_t n_c = nc_start; n_c < nc; n_c += nc_stride) {
        const scalar_t* src = idata + (n_c * height1 + h1) * width1 +
                              static_cast<int64_t>(g) * kInputs;
        scalar_t values[kInputs];
        if constexpr (kLoadBytes == 4) {
            unsigned raw;
            __builtin_memcpy(&raw, src, sizeof(raw));
            __builtin_memcpy(values, &raw, sizeof(raw));
        } else if constexpr (kLoadBytes == 8) {
            unsigned long long raw;
            __builtin_memcpy(&raw, src, sizeof(raw));
            __builtin_memcpy(values, &raw, sizeof(raw));
        } else {
#pragma unroll
            for (int i = 0; i < kInputs; ++i) values[i] = src[i];
        }
        scalar_t run[kRunElems];
#pragma unroll
        for (int i = 0; i < kInputs; ++i) {
            const scalar_t value = values[i];
#pragma unroll
            for (int k = 0; k < ScaleW; ++k) run[i * ScaleW + k] = value;
        }
        scalar_t* dst = odata +
            (n_c * height2 + static_cast<int64_t>(h1) * ScaleH) * width2 +
            static_cast<int64_t>(g) * kRunElems;
#pragma unroll
        for (int r = 0; r < ScaleH; ++r) {
            uint4 chunk;
            __builtin_memcpy(&chunk, run, 16);
            *reinterpret_cast<uint4*>(dst +
                static_cast<int64_t>(r) * width2) = chunk;
        }
    }
}

template <typename accscalar_t, typename scalar_t, int ScaleH, int ScaleW>
__global__ void upsample_nearest2d_integer_scale_backward_out_frame(
    const scalar_t* __restrict__ grad_o, const int64_t dim_b, const int64_t dim_c,
    const int64_t src_dim_h, const int64_t src_dim_w,
    const int64_t dst_dim_h, const int64_t dst_dim_w,
    scalar_t* __restrict__ grad_i) {
    const int64_t spatial = src_dim_h * src_dim_w;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= dim_b * dim_c * spatial) return;
    const int64_t nc = index / spatial;
    const int64_t rem = index % spatial;
    const int64_t src_h = rem / src_dim_w;
    const int64_t src_w = rem % src_dim_w;
    accscalar_t grad = 0;
    for (int64_t dh = 0; dh < ScaleH; ++dh) {
        for (int64_t dw = 0; dw < ScaleW; ++dw) {
            const int64_t dst_h = src_h * ScaleH + dh;
            const int64_t dst_w = src_w * ScaleW + dw;
            grad += grad_o[(nc * dst_dim_h + dst_h) * dst_dim_w + dst_w];
        }
    }
    grad_i[index] = static_cast<scalar_t>(grad);
}

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_nearest2d_rational_backward_out_frame(
    const scalar_t* __restrict__ grad_o, const int64_t dim_b, const int64_t dim_c,
    const int64_t src_dim_h, const int64_t src_dim_w,
    const int64_t dst_dim_h, const int64_t dst_dim_w,
    scalar_t* __restrict__ grad_i) {
    const int64_t spatial = src_dim_h * src_dim_w;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= dim_b * dim_c * spatial) return;
    const int64_t nc = index / spatial;
    const int64_t rem = index % spatial;
    const int64_t src_h = rem / src_dim_w;
    const int64_t src_w = rem % src_dim_w;
    const int64_t dst_h_begin = (src_h * dst_dim_h + src_dim_h - 1) / src_dim_h;
    const int64_t dst_h_end = std::min(
        dst_dim_h, ((src_h + 1) * dst_dim_h + src_dim_h - 1) / src_dim_h);
    const int64_t dst_w_begin = (src_w * dst_dim_w + src_dim_w - 1) / src_dim_w;
    const int64_t dst_w_end = std::min(
        dst_dim_w, ((src_w + 1) * dst_dim_w + src_dim_w - 1) / src_dim_w);
    accscalar_t grad = 0;
    for (int64_t dst_h = dst_h_begin; dst_h < dst_h_end; ++dst_h) {
        for (int64_t dst_w = dst_w_begin; dst_w < dst_w_end; ++dst_w) {
            grad += grad_o[(nc * dst_dim_h + dst_h) * dst_dim_w + dst_w];
        }
    }
    grad_i[index] = static_cast<scalar_t>(grad);
}

// A thread covers one output element and walks the plane stack.  The offset
// inside a plane is carried in the narrow width; a plane wider than that keeps
// the wide form.  The running pointers mean the plane stack costs an add per
// step instead of a full index product.
template <typename scalar_t, typename intra_t>
__global__ void upsample_nearest2d_out_frame(
    const scalar_t* idata, scalar_t* odata,
    const int64_t nc, const int height1, const int width1,
    const int height2, const int width2,
    float height_scale, float width_scale) {
    const int w2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int h2 = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (w2 >= width2 || h2 >= height2) return;

    const int h1 = height1 == height2
        ? h2
        : nearest_neighbor_compute_source_index(height_scale, h2, height1);
    const int w1 = width1 == width2
        ? w2
        : nearest_neighbor_compute_source_index(width_scale, w2, width1);
    const int64_t src_plane = static_cast<int64_t>(height1) * width1;
    const int64_t dst_plane = static_cast<int64_t>(height2) * width2;
    const int64_t nc_start = static_cast<int64_t>(blockIdx.z);
    const int64_t nc_stride = static_cast<int64_t>(blockDim.z) * gridDim.z;
    const int64_t src_step = nc_stride * src_plane;
    const int64_t dst_step = nc_stride * dst_plane;
    const scalar_t* src = idata + nc_start * src_plane +
                          (static_cast<intra_t>(h1) * static_cast<intra_t>(width1) +
                           static_cast<intra_t>(w1));
    scalar_t* dst = odata + nc_start * dst_plane +
                    (static_cast<intra_t>(h2) * static_cast<intra_t>(width2) +
                     static_cast<intra_t>(w2));
    for (int64_t n_c = nc_start; n_c < nc; n_c += nc_stride) {
        *dst = *src;
        src += src_step;
        dst += dst_step;
    }
}

// One thread covers a packet of output columns on one output row and walks the
// plane stack.  A nearest step repeats one input value over a run of outputs,
// so a packet needs only the handful of input values its run spans: the index
// math happens once per packet instead of once per element, the gather reads a
// contiguous span of the source row, and the store moves the packet in one
// wide access.  The element form stays for widths that do not fill a packet.
template <typename scalar_t, int kPack>
__global__ void upsample_nearest2d_rational_pack_kernel(
    const scalar_t* idata, scalar_t* odata, const int64_t nc,
    const int height1, const int width1, const int height2, const int width2,
    float height_scale, float width_scale) {
    // One flat index over (row, packet) so a block keeps every lane busy even
    // when a row holds only a few packets.
    const int packets = width2 / kPack;
    const int64_t flat =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t rows_total = static_cast<int64_t>(height2) * packets;
    if (flat >= rows_total) return;
    const int h2 = static_cast<int>(flat / packets);
    const int pkt = static_cast<int>(flat - static_cast<int64_t>(h2) * packets);
    const int w2_0 = pkt * kPack;
    const int h1 = height1 == height2
        ? h2
        : nearest_neighbor_compute_source_index(height_scale, h2, height1);
    const int n = (width2 - w2_0) < kPack ? (width2 - w2_0) : kPack;
    int w1[kPack];
#pragma unroll
    for (int j = 0; j < kPack; ++j) {
        w1[j] = (j < n)
            ? (width1 == width2
                   ? w2_0 + j
                   : nearest_neighbor_compute_source_index(width_scale, w2_0 + j,
                                                           width1))
            : 0;
    }
    const int64_t src_plane = static_cast<int64_t>(height1) * width1;
    const int64_t dst_plane = static_cast<int64_t>(height2) * width2;
    const int64_t nc_start = static_cast<int64_t>(blockIdx.z);
    const int64_t nc_stride = static_cast<int64_t>(blockDim.z) * gridDim.z;
    const scalar_t* src =
        idata + nc_start * src_plane + static_cast<int64_t>(h1) * width1;
    scalar_t* dst = odata + nc_start * dst_plane +
                    static_cast<int64_t>(h2) * width2 + w2_0;
    const int64_t src_step = nc_stride * src_plane;
    const int64_t dst_step = nc_stride * dst_plane;
    for (int64_t c = nc_start; c < nc; c += nc_stride) {
        scalar_t vals[kPack];
#pragma unroll
        for (int j = 0; j < kPack; ++j) vals[j] = (j < n) ? src[w1[j]] : scalar_t(0);
        if (n == kPack) {
            constexpr int kBytes = kPack * static_cast<int>(sizeof(scalar_t));
            if constexpr (kBytes == 4) {
                unsigned int bits;
                __builtin_memcpy(&bits, vals, sizeof(bits));
                *reinterpret_cast<unsigned int*>(dst) = bits;
            } else if constexpr (kBytes == 8) {
                unsigned long long bits;
                __builtin_memcpy(&bits, vals, sizeof(bits));
                *reinterpret_cast<unsigned long long*>(dst) = bits;
            } else if constexpr (kBytes == 16) {
                uint4 bits;
                __builtin_memcpy(&bits, vals, sizeof(bits));
                *reinterpret_cast<uint4*>(dst) = bits;
            } else {
#pragma unroll
                for (int j = 0; j < kPack; ++j) dst[j] = vals[j];
            }
        } else {
            for (int j = 0; j < n; ++j) dst[j] = vals[j];
        }
        src += src_step;
        dst += dst_step;
    }
}

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_nearest2d_backward_out_frame(
    const scalar_t* grad_o, const int64_t dim_b, const int64_t dim_c,
    const int64_t src_dim_h, const int64_t src_dim_w,
    const int64_t dst_dim_h, const int64_t dst_dim_w,
    scalar_t* grad_i, float height_scale, float width_scale) {
    const int64_t dst_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (dst_idx >= dim_c * dst_dim_h * dst_dim_w) return;

    const int64_t dst_c_stride = dst_dim_h * dst_dim_w;
    const int64_t src_c_stride = src_dim_h * src_dim_w;
    const int64_t c = (dst_idx / dst_c_stride) % dim_c;
    const int dst_y = static_cast<int>((dst_idx / dst_dim_w) % dst_dim_h);
    // note that we do not want to clamp src_y to src_dim_y, since we might
    // intentionally want to skip in case of scale_factor < 1.0
    const int src_y = nearest_neighbor_bw_compute_source_index(height_scale, dst_y, static_cast<int>(src_dim_h));
    const int src_y_up = nearest_neighbor_bw_compute_source_index(height_scale, dst_y + 1, static_cast<int>(src_dim_h));
    const int dst_x = static_cast<int>(dst_idx % dst_dim_w);
    const int src_x = nearest_neighbor_bw_compute_source_index(width_scale, dst_x, static_cast<int>(src_dim_w));
    const int src_x_up = nearest_neighbor_bw_compute_source_index(width_scale, dst_x + 1, static_cast<int>(src_dim_w));

    for (int64_t b = 0; b < dim_b; ++b) {
        accscalar_t grad = 0;
        for (int y = src_y; y < src_y_up; ++y) {
            for (int x = src_x; x < src_x_up; ++x) {
                grad += grad_o[b * dim_c * src_c_stride + c * src_c_stride + y * src_dim_w + x];
            }
        }
        grad_i[dst_idx + b * dim_c * dst_c_stride] = static_cast<scalar_t>(grad);
    }
}

Tensor upsample_nearest2d_cuda(const Tensor& self, const std::vector<int64_t>& output_size, std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cuda(self, output_size, {scales_h, scales_w}, false, false, false);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;
    if (H1 == H2 && W1 == W2) {
        result.copy_(in);
        return result;
    }
    UP_NEAREST_DISPATCH(in, {
        const int64_t scale_h = H2 / H1;
        const int64_t scale_w = W2 / W1;
        if (H2 % H1 == 0 && W2 % W1 == 0 &&
            integer_scale_matches(scales_h, H1, H2) &&
            integer_scale_matches(scales_w, W1, W2) &&
            scale_h >= 2 && scale_h <= 4 && scale_w >= 2 && scale_w <= 4) {
            auto launch_integer = [&]<int ScaleH, int ScaleW>() {
                constexpr int kRunBytes =
                    ScaleW * static_cast<int>(sizeof(scalar_t));
                constexpr bool kVector =
                    kRunBytes <= 16 && 16 % kRunBytes == 0;
                constexpr int kInputs = kVector ? 16 / kRunBytes : 1;
                const int64_t groups = W1 / kInputs;
                if (kVector && W1 % kInputs == 0 && groups > 0) {
                    constexpr unsigned kThreads = 256;
                    const int64_t rows = H1 * groups;
                    const unsigned grid_x = static_cast<unsigned>(
                        (rows + kThreads - 1) / kThreads);
                    const unsigned grid_y = static_cast<unsigned>(
                        std::min<int64_t>(65535, N * C));
                    upsample_nearest2d_integer_scale_vec_kernel<
                        scalar_t, ScaleH, ScaleW>
                        <<<dim3(grid_x, grid_y), kThreads, 0,
                            getCurrentCUDAStream().stream()>>>(
                            in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(),
                            N * C, H1, W1, H2, W2, groups);
                    return;
                }
                const unsigned block_x = static_cast<unsigned>(std::min<int64_t>(
                    32, std::max<int64_t>(1, W2 / ScaleW)));
                const unsigned block_y = static_cast<unsigned>(std::min<int64_t>(
                    8, std::max<int64_t>(1, H2)));
                const unsigned grid_x = static_cast<unsigned>(
                    (W2 / ScaleW + block_x - 1) / block_x);
                const unsigned grid_y = static_cast<unsigned>(
                    (H2 + block_y - 1) / block_y);
                const unsigned grid_z = static_cast<unsigned>(std::min<int64_t>(
                    65535, N * C));
                dim3 block(block_x, block_y, 1);
                dim3 grid(grid_x, grid_y, grid_z);
                upsample_nearest2d_integer_scale_kernel<scalar_t, ScaleH, ScaleW>
                    <<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
                        in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(),
                        N * C, H1, W1, H2, W2);
            };
            bool launched = true;
            switch (scale_h * 10 + scale_w) {
                case 22: launch_integer.template operator()<2, 2>(); break;
                case 23: launch_integer.template operator()<2, 3>(); break;
                case 24: launch_integer.template operator()<2, 4>(); break;
                case 32: launch_integer.template operator()<3, 2>(); break;
                case 33: launch_integer.template operator()<3, 3>(); break;
                case 34: launch_integer.template operator()<3, 4>(); break;
                case 42: launch_integer.template operator()<4, 2>(); break;
                case 43: launch_integer.template operator()<4, 3>(); break;
                case 44: launch_integer.template operator()<4, 4>(); break;
                default: launched = false; break;
            }
            if (launched) {
                CUDA_CHECK(cudaGetLastError());
                return result;
            }
        }
        const float h_scale_pack =
            compute_scales_value_h<accscalar_t>(scales_h, H1, H2);
        const float w_scale_pack =
            compute_scales_value_h<accscalar_t>(scales_w, W1, W2);
        constexpr int kPack = 4;
        if (W2 % kPack == 0 && W2 >= kPack && H2 * W2 * N * C >= (1 << 18)) {
            constexpr unsigned kPackThreads = 128;
            const int64_t packets = W2 / kPack;
            const int64_t flat_rows = H2 * packets;
            const unsigned grid_x = static_cast<unsigned>(
                (flat_rows + kPackThreads - 1) / kPackThreads);
            const dim3 pack_grid(grid_x, 1,
                                 static_cast<unsigned>(
                                     std::min<int64_t>(65535, N * C)));
            upsample_nearest2d_rational_pack_kernel<scalar_t, kPack>
                <<<pack_grid, kPackThreads, 0, getCurrentCUDAStream().stream()>>>(
                    in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), N * C,
                    static_cast<int>(H1), static_cast<int>(W1),
                    static_cast<int>(H2), static_cast<int>(W2), h_scale_pack,
                    w_scale_pack);
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        const unsigned block_x = static_cast<unsigned>(
            std::min<int64_t>(32, std::max<int64_t>(1, W2)));
        const unsigned block_y = static_cast<unsigned>(
            std::min<int64_t>(8, std::max<int64_t>(1, H2)));
        const unsigned grid_x = static_cast<unsigned>((W2 + block_x - 1) / block_x);
        const unsigned grid_y = static_cast<unsigned>((H2 + block_y - 1) / block_y);
        const unsigned grid_z = static_cast<unsigned>(std::min<int64_t>(
            65535, N * C));
        dim3 block(block_x, block_y, 1);
        dim3 grid(grid_x, grid_y, grid_z);
        const float h_scale = compute_scales_value_h<accscalar_t>(scales_h, H1, H2);
        const float w_scale = compute_scales_value_h<accscalar_t>(scales_w, W1, W2);
        if (plane_fits_narrow_index(H1, W1)) {
            upsample_nearest2d_out_frame<scalar_t, int><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
                in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), N * C,
                static_cast<int>(H1), static_cast<int>(W1),
                static_cast<int>(H2), static_cast<int>(W2), h_scale, w_scale);
        } else {
            upsample_nearest2d_out_frame<scalar_t, int64_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
                in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), N * C,
                static_cast<int>(H1), static_cast<int>(W1),
                static_cast<int>(H2), static_cast<int>(W2), h_scale, w_scale);
        }
    });
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor upsample_nearest2d_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size, const std::vector<int64_t>& input_size, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::empty(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    const int64_t H1 = input_size[2], W1 = input_size[3];
    if (go.numel() == 0 || H2 * W2 == 0 || H1 * W1 == 0) return grad_input;
    UP_NEAREST_DISPATCH(go, {
        const int64_t scale_h = H2 / H1;
        const int64_t scale_w = W2 / W1;
        if (H2 % H1 == 0 && W2 % W1 == 0 &&
            integer_scale_matches(scales_h, H1, H2) &&
            integer_scale_matches(scales_w, W1, W2) &&
            scale_h >= 2 && scale_h <= 4 && scale_w >= 2 && scale_w <= 4) {
            auto launch_integer = [&]<int ScaleH, int ScaleW>() {
                dim3 block, grid;
                launch_dims(dim_b * dim_c * H1 * W1, block, grid);
                upsample_nearest2d_integer_scale_backward_out_frame<accscalar_t, scalar_t, ScaleH, ScaleW>
                    <<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
                        go.data_ptr<scalar_t>(), dim_b, dim_c, H1, W1, H2, W2,
                        grad_input.data_ptr<scalar_t>());
            };
            bool launched = true;
            switch (scale_h * 10 + scale_w) {
                case 22: launch_integer.template operator()<2, 2>(); break;
                case 23: launch_integer.template operator()<2, 3>(); break;
                case 24: launch_integer.template operator()<2, 4>(); break;
                case 32: launch_integer.template operator()<3, 2>(); break;
                case 33: launch_integer.template operator()<3, 3>(); break;
                case 34: launch_integer.template operator()<3, 4>(); break;
                case 42: launch_integer.template operator()<4, 2>(); break;
                case 43: launch_integer.template operator()<4, 3>(); break;
                case 44: launch_integer.template operator()<4, 4>(); break;
                default: launched = false; break;
            }
            if (launched) {
                CUDA_CHECK(cudaGetLastError());
                return grad_input;
            }
        }
        if (H2 >= H1 && W2 >= W1 &&
            integer_scale_matches(scales_h, H1, H2) &&
            integer_scale_matches(scales_w, W1, W2) &&
            (H2 > H1 || W2 > W1)) {
            dim3 block, grid;
            launch_dims(dim_b * dim_c * H1 * W1, block, grid);
            upsample_nearest2d_rational_backward_out_frame<accscalar_t, scalar_t>
                <<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
                    go.data_ptr<scalar_t>(), dim_b, dim_c, H1, W1, H2, W2,
                    grad_input.data_ptr<scalar_t>());
            CUDA_CHECK(cudaGetLastError());
            return grad_input;
        }
        dim3 block, grid;
        launch_dims(dim_c * H1 * W1, block, grid);
        upsample_nearest2d_backward_out_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            go.data_ptr<scalar_t>(), dim_b, dim_c, H2, W2, H1, W1,
            grad_input.data_ptr<scalar_t>(),
            compute_scales_value_backwards_h<accscalar_t>(scales_h, H2, H1), compute_scales_value_backwards_h<accscalar_t>(scales_w, W2, W1));
    });
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

template <typename scalar_t, typename intra_t>
__global__ void upsample_nearest_exact2d_out_frame(
    const scalar_t* idata, scalar_t* odata,
    const int64_t nc, const int height1, const int width1,
    const int height2, const int width2,
    const float height_scale, const float width_scale) {
    const int w2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int h2 = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (w2 >= width2 || h2 >= height2) return;
    const int h1 = static_cast<int>(
        nearest_exact_source_index_h(height_scale, h2, height1));
    const int w1 = static_cast<int>(
        nearest_exact_source_index_h(width_scale, w2, width1));
    const int64_t src_plane = static_cast<int64_t>(height1) * width1;
    const int64_t dst_plane = static_cast<int64_t>(height2) * width2;
    const int64_t nc_stride = static_cast<int64_t>(gridDim.z);
    const int64_t src_step = nc_stride * src_plane;
    const int64_t dst_step = nc_stride * dst_plane;
    const scalar_t* src = idata + static_cast<int64_t>(blockIdx.z) * src_plane +
                          (static_cast<intra_t>(h1) * static_cast<intra_t>(width1) +
                           static_cast<intra_t>(w1));
    scalar_t* dst = odata + static_cast<int64_t>(blockIdx.z) * dst_plane +
                    (static_cast<intra_t>(h2) * static_cast<intra_t>(width2) +
                     static_cast<intra_t>(w2));
    for (int64_t n_c = blockIdx.z; n_c < nc; n_c += nc_stride) {
        *dst = *src;
        src += src_step;
        dst += dst_step;
    }
}

template <typename scalar_t>
__global__ void upsample_nearest_exact2d_backward_out_frame(
    const int64_t o_numel, const float height_scale, const float width_scale,
    scalar_t* idata, const scalar_t* odata,
    const int64_t nc, const int64_t height1, const int64_t width1,
    const int64_t height2, const int64_t width2) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= nc * height2 * width2) return;
    const int64_t w2 = index % width2;
    const int64_t h2 = (index / width2) % height2;
    const int64_t c = index / (width2 * height2);
    const int64_t h1 = nearest_exact_source_index_h(height_scale, h2, height1);
    const int64_t w1 = nearest_exact_source_index_h(width_scale, w2, width1);
    atomicAdd(idata + (c * height1 + h1) * width1 + w1, static_cast<scalar_t>(odata[index]));
}

Tensor _upsample_nearest_exact2d_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                      std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cuda(self, output_size, {scales_h, scales_w}, true, false, false);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;
    UP_DISPATCH(in, {
        const float scale_h = nearest_exact_scale_h(H1, H2, scales_h);
        const float scale_w = nearest_exact_scale_h(W1, W2, scales_w);
        dim3 nblock(static_cast<unsigned>(std::min<int64_t>(32, std::max<int64_t>(1, W2))),
                    static_cast<unsigned>(std::min<int64_t>(8, std::max<int64_t>(1, H2))), 1);
        dim3 ngrid(static_cast<unsigned>((W2 + nblock.x - 1) / nblock.x),
                   static_cast<unsigned>((H2 + nblock.y - 1) / nblock.y),
                   static_cast<unsigned>(std::min<int64_t>(65535, N * C)));
        if (plane_fits_narrow_index(H1, W1)) {
            upsample_nearest_exact2d_out_frame<scalar_t, int><<<ngrid, nblock, 0, getCurrentCUDAStream().stream()>>>(
                in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), N * C,
                static_cast<int>(H1), static_cast<int>(W1),
                static_cast<int>(H2), static_cast<int>(W2), scale_h, scale_w);
        } else {
            upsample_nearest_exact2d_out_frame<scalar_t, int64_t><<<ngrid, nblock, 0, getCurrentCUDAStream().stream()>>>(
                in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), N * C,
                static_cast<int>(H1), static_cast<int>(W1),
                static_cast<int>(H2), static_cast<int>(W2), scale_h, scale_w);
        }
    });
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor _upsample_nearest_exact2d_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                               const std::vector<int64_t>& input_size, std::optional<double> scales_h,
                                               std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t N = go.size(0), C = go.size(1);
    const int64_t H1 = input_size[2], W1 = input_size[3];
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (go.numel() == 0 || H1 * W1 == 0 || H2 * W2 == 0) return grad_input;
    UP_DISPATCH(go, {
        dim3 block, grid;
        launch_dims(N * C * H2 * W2, block, grid);
        upsample_nearest_exact2d_backward_out_frame<scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            N * C * H2 * W2, nearest_exact_scale_h(H1, H2, scales_h), nearest_exact_scale_h(W1, W2, scales_w),
            grad_input.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(), N * C, H1, W1, H2, W2);
    });
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

Tensor& upsample_nearest_exact2d_out_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                          std::optional<double> scales_h, std::optional<double> scales_w,
                                          Tensor& out) {
    write_out(out, _upsample_nearest_exact2d_cuda(self, std::move(output_size), scales_h, scales_w));
    return out;
}

Tensor& upsample_nearest_exact2d_backward_grad_input_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                          const std::vector<int64_t>& input_size, std::optional<double> scales_h,
                                                          std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, _upsample_nearest_exact2d_backward_cuda(grad_output, std::move(output_size),
                                                         std::move(input_size), scales_h, scales_w));
    return grad_input;
}

Tensor& upsample_nearest2d_out_cuda(const Tensor& self,
                                    const std::vector<int64_t>& output_size,
                                    std::optional<double> scales_h,
                                    std::optional<double> scales_w,
                                    Tensor& out) {
    write_out(out, upsample_nearest2d_cuda(self, std::move(output_size), scales_h,
                                  scales_w));
    return out;
}

Tensor& upsample_nearest2d_backward_grad_input_cuda(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_nearest2d_backward_cuda(
        grad_output, std::move(output_size), std::move(input_size), scales_h,
        scales_w));
    return grad_input;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UpsampleNearest2dKernels) {
    m.impl("upsample_nearest2d", upsample_nearest2d_cuda);
    m.impl("upsample_nearest2d_backward", upsample_nearest2d_backward_cuda);
    m.impl("_upsample_nearest_exact2d", _upsample_nearest_exact2d_cuda);
    m.impl("_upsample_nearest_exact2d.out", upsample_nearest_exact2d_out_cuda);
    m.impl("_upsample_nearest_exact2d_backward", _upsample_nearest_exact2d_backward_cuda);
    m.impl("_upsample_nearest_exact2d_backward.grad_input", upsample_nearest_exact2d_backward_grad_input_cuda);
    m.impl("upsample_nearest2d.out", upsample_nearest2d_out_cuda);
    m.impl("upsample_nearest2d_backward.grad_input", upsample_nearest2d_backward_grad_input_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
