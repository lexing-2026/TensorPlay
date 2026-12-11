#pragma once

#include <algorithm>
#include <cstdint>

namespace tensorplay {
namespace cuda {

// One output row is the element-wise interleave of K equally long contiguous
// runs of the source.  A row is short and narrow -- an upscale of a few dozen
// columns -- so a warp carries one row and every lane fills one sixteen-byte
// packet of it: the stores of a row stay contiguous and full width while the
// lanes of one run cover a single contiguous span.  RowBase maps an output row
// to the element offset of its first run, so a layout whose row identity needs
// a quotient pays it once per row instead of once per element.
template <typename T, int K, typename RowBase>
__global__ void interleave_rows_kernel(uint4* __restrict__ dst,
                                       const T* __restrict__ src,
                                       RowBase row_base, int64_t run_stride,
                                       int64_t row_vec, int64_t out_rows) {
    constexpr int kPacket = 16 / sizeof(T);
    constexpr int kPerRun = kPacket / K;
    constexpr int kWarp = 32;
    const int lane = threadIdx.x & (kWarp - 1);
    const int warps = blockDim.x / kWarp;
    const int64_t rows_per_grid = static_cast<int64_t>(gridDim.x) * warps;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * warps + threadIdx.x / kWarp;
         row < out_rows; row += rows_per_grid) {
        const T* runs = src + row_base(row);
        uint4* to = dst + row * row_vec;
        for (int64_t col = lane; col < row_vec; col += kWarp) {
            __align__(16) T packet[kPacket];
#pragma unroll
            for (int t = 0; t < kPerRun; ++t) {
#pragma unroll
                for (int iw = 0; iw < K; ++iw) {
                    packet[t * K + iw] = runs[iw * run_stride + col * kPerRun + t];
                }
            }
            to[col] = *reinterpret_cast<const uint4*>(packet);
        }
    }
}

// A row count above the grid limit only means a block visits several rows.
inline int interleave_rows_blocks(int64_t out_rows, int threads) {
    const int warps = threads / 32;
    const int64_t blocks = (out_rows + warps - 1) / warps;
    return static_cast<int>(std::min<int64_t>(blocks < 1 ? 1 : blocks, 65535));
}

// Every element written K times in a row over the whole buffer: the source is
// a flat run and the destination is that run with each element repeated, so a
// thread fills one packet from K copies of each of its V/K source elements.
// There is one row here, hence no row dimension in the walk.
template <typename T, int K>
__global__ void repeat_element_kernel(uint4* __restrict__ dst,
                                      const T* __restrict__ src,
                                      int64_t nvec) {
    constexpr int kPacket = 16 / sizeof(T);
    constexpr int kPerRun = kPacket / K;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < nvec; i += step) {
        const T* from = src + i * kPerRun;
        __align__(16) T packet[kPacket];
#pragma unroll
        for (int t = 0; t < kPerRun; ++t) {
            const T v = from[t];
#pragma unroll
            for (int r = 0; r < K; ++r) packet[t * K + r] = v;
        }
        dst[i] = *reinterpret_cast<const uint4*>(packet);
    }
}

inline int packet_blocks(int64_t nvec, int threads) {
    const int64_t blocks = (nvec + threads - 1) / threads;
    return static_cast<int>(std::min<int64_t>(blocks < 1 ? 1 : blocks, 65535));
}

}  // namespace cuda
}  // namespace tensorplay
