#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "SparseKernels.h"
#include "Exception.h"
#include "TensorIterator.h"
#include "CUDALoops.cuh"
#include "InterleaveRowsCommon.cuh"
#include "Complex.h"
#include "Quantizer.h"
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>

namespace tensorplay {
namespace cuda {

namespace {

constexpr int kTransTile = 32;
constexpr int kTransBlockRows = 8;

template <typename T>
__global__ void transpose_tiled_kernel(
    T* __restrict__ dst, const T* __restrict__ src,
    int64_t rows, int64_t cols) {
    __shared__ T tile[kTransTile][kTransTile + 1];

    const int64_t plane_off = static_cast<int64_t>(blockIdx.z) * rows * cols;
    const T* src_p = src + plane_off;
    T* dst_p = dst + plane_off;

    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * kTransTile;
    const int64_t c_base = static_cast<int64_t>(blockIdx.y) * kTransTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Read phase: one warp per column stripe, lanes stride along the view's
    // contiguous axis (rows) at unit stride.
    const int64_t r = r_base + tx;
    const int64_t c = c_base + ty;
#pragma unroll
    for (int j = 0; j < kTransTile; j += kTransBlockRows) {
        if (r < rows && c + j < cols)
            tile[ty + j][tx] = src_p[r + (c + j) * rows];
    }
    __syncthreads();

    // Write phase: transpose the lane mapping (tx now indexes the column
    // axis) so dst writes also walk unit stride along dst rows.
    const int64_t r2 = r_base + ty;
    const int64_t c2 = c_base + tx;
#pragma unroll
    for (int j = 0; j < kTransTile; j += kTransBlockRows) {
        if (r2 + j < rows && c2 < cols)
            dst_p[(r2 + j) * cols + c2] = tile[tx][ty + j];
    }
}

template <typename T>
__global__ void transpose_strided_outer_kernel(
    T* __restrict__ dst, const T* __restrict__ src,
    int64_t rows, int64_t cols, int64_t outer_count, int64_t heads,
    int64_t src_batch_stride, int64_t src_head_stride, int64_t src_col_stride,
    int64_t dst_batch_stride, int64_t dst_head_stride) {
    __shared__ T tile[kTransTile][kTransTile + 1];
    const int64_t outer = blockIdx.z;
    if (outer >= outer_count) return;
    const int64_t batch = outer / heads;
    const int64_t head = outer - batch * heads;
    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * kTransTile;
    const int64_t c_base = static_cast<int64_t>(blockIdx.y) * kTransTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const T* src_slice = src + batch * src_batch_stride + head * src_head_stride;
    T* dst_slice = dst + batch * dst_batch_stride + head * dst_head_stride;
    const int64_t r = r_base + tx;
    const int64_t c = c_base + ty;
    for (int j = 0; j < kTransTile; j += kTransBlockRows) {
        if (r < rows && c + j < cols)
            tile[ty + j][tx] = src_slice[r + (c + j) * src_col_stride];
    }
    __syncthreads();
    const int64_t r2 = r_base + ty;
    const int64_t c2 = c_base + tx;
    for (int j = 0; j < kTransTile; j += kTransBlockRows) {
        if (r2 + j < rows && c2 < cols)
            dst_slice[(r2 + j) * cols + c2] = tile[tx][ty + j];
    }
}

// Vectorized rectangular transpose: a 64x64 tile staged by 256 threads, each
// moving one 16-byte packet per stripe on both the read and the write pass.
// Every global transaction therefore spans 512 contiguous bytes instead of
// the 128 bytes a lane-per-element walk produces, which is what separates
// this schedule from the scalar tile above on narrow-memory parts.
constexpr int kTransVecTile = 64;

__global__ void transpose_tiled_vec4_kernel(
    float* __restrict__ dst, const float* __restrict__ src,
    int64_t rows, int64_t cols) {
    __shared__ float tile[kTransVecTile][kTransVecTile + 1];

    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * kTransVecTile;
    const int64_t c_base = static_cast<int64_t>(blockIdx.y) * kTransVecTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Full 4x4 sub-tiles take the packet path; sub-tiles that straddle the
    // matrix edge fall back to guarded scalar moves so no element is
    // skipped.  Packet starts stay 16-byte aligned whenever both extents are
    // multiples of four (gated by the host launcher).  The write phase swaps
    // the axis roles of the lane indices, so it carries its own bounds flags.
    const bool full = (r_base + tx * 4 + 4 <= rows) && (c_base + ty * 4 + 4 <= cols);
    const bool any = (r_base + tx * 4 < rows) && (c_base + ty * 4 < cols);

    float v[4][4];
    if (full) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 pack = *reinterpret_cast<const float4*>(
                src + (r_base + tx * 4) + (c_base + ty * 4 + i) * rows);
            v[i][0] = pack.x;
            v[i][1] = pack.y;
            v[i][2] = pack.z;
            v[i][3] = pack.w;
        }
    } else if (any) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c_base + ty * 4 + i;
                const int64_t r = r_base + tx * 4 + j;
                v[i][j] = (r < rows && c < cols) ? src[r + c * rows] : 0.0f;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            tile[ty * 4 + i][tx * 4 + j] = v[i][j];
    }
    __syncthreads();

    // Write phase: swap tx and ty so adjacent lanes along threadIdx.x write
    // contiguous 4-wide packets along cols.
    const bool full_w = (r_base + ty * 4 + 4 <= rows) && (c_base + tx * 4 + 4 <= cols);
    const bool any_w = (r_base + ty * 4 < rows) && (c_base + tx * 4 < cols);
    if (full_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 out;
            out.x = tile[tx * 4 + 0][ty * 4 + j];
            out.y = tile[tx * 4 + 1][ty * 4 + j];
            out.z = tile[tx * 4 + 2][ty * 4 + j];
            out.w = tile[tx * 4 + 3][ty * 4 + j];
            *reinterpret_cast<float4*>(
                dst + (r_base + ty * 4 + j) * cols + (c_base + tx * 4)) = out;
        }
    } else if (any_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t r = r_base + ty * 4 + j;
                const int64_t col = c_base + tx * 4 + c;
                if (r < rows && col < cols)
                    dst[r * cols + col] = tile[tx * 4 + c][ty * 4 + j];
            }
        }
    }
}

// Vectorized two-byte transpose: same 64x64 schedule as the float packet
// tile, with each thread moving a 4x4 element sub-tile in 8-byte packets
// (four 16-bit values), so a warp stripe spans 128 contiguous bytes on both
// the read and the write pass instead of the 64 bytes the scalar tile
// produces.  One 16-bit slot of padding per shared row separates consecutive
// packet rows onto distinct banks.
constexpr int kTransHalfTile = 64;

__global__ void transpose_tiled_vec2_halfpack_kernel(
    uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
    int64_t rows, int64_t cols) {
    __shared__ uint16_t tile[kTransHalfTile][kTransHalfTile + 2];

    const int64_t plane_off = static_cast<int64_t>(blockIdx.z) * rows * cols;
    const uint16_t* src_p = src + plane_off;
    uint16_t* dst_p = dst + plane_off;

    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * kTransHalfTile;
    const int64_t c_base = static_cast<int64_t>(blockIdx.y) * kTransHalfTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Full 4x4 sub-tiles take the packet path; sub-tiles that straddle the
    // matrix edge fall back to guarded scalar moves so no element is
    // skipped.  Packet starts stay 8-byte aligned whenever both extents are
    // multiples of four (gated by the host launcher).
    const bool full = (r_base + tx * 4 + 4 <= rows) && (c_base + ty * 4 + 4 <= cols);
    const bool any = (r_base + tx * 4 < rows) && (c_base + ty * 4 < cols);

    uint16_t v[4][4];
    if (full) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint2 pack = *reinterpret_cast<const uint2*>(
                src_p + (r_base + tx * 4) + (c_base + ty * 4 + i) * rows);
            v[i][0] = static_cast<uint16_t>(pack.x & 0xffffu);
            v[i][1] = static_cast<uint16_t>(pack.x >> 16);
            v[i][2] = static_cast<uint16_t>(pack.y & 0xffffu);
            v[i][3] = static_cast<uint16_t>(pack.y >> 16);
        }
    } else if (any) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c_base + ty * 4 + i;
                const int64_t r = r_base + tx * 4 + j;
                v[i][j] = (r < rows && c < cols) ? src_p[r + c * rows] : 0;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            tile[ty * 4 + i][tx * 4 + j] = v[i][j];
    }
    __syncthreads();

    // Write phase: swap tx and ty so adjacent lanes along threadIdx.x write
    // contiguous 4-wide packets along cols.
    const bool full_w = (r_base + ty * 4 + 4 <= rows) && (c_base + tx * 4 + 4 <= cols);
    const bool any_w = (r_base + ty * 4 < rows) && (c_base + tx * 4 < cols);
    if (full_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 out;
            out.x = static_cast<uint32_t>(tile[tx * 4 + 0][ty * 4 + j]) |
                    (static_cast<uint32_t>(tile[tx * 4 + 1][ty * 4 + j]) << 16);
            out.y = static_cast<uint32_t>(tile[tx * 4 + 2][ty * 4 + j]) |
                    (static_cast<uint32_t>(tile[tx * 4 + 3][ty * 4 + j]) << 16);
            *reinterpret_cast<uint2*>(
                dst_p + (r_base + ty * 4 + j) * cols + (c_base + tx * 4)) = out;
        }
    } else if (any_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t r = r_base + ty * 4 + j;
                const int64_t col = c_base + tx * 4 + c;
                if (r < rows && col < cols)
                    dst_p[r * cols + col] = tile[tx * 4 + c][ty * 4 + j];
            }
        }
    }
}

// Batched float transpose: batch independent [rows, cols] matrices, each the
// transpose view of a row-major [cols, rows] plane with contiguous batches.
// The 64x64 packet schedule is identical to the 2-D kernel; blockIdx.z picks
// the plane, so the per-plane work stays coalesced while the batch dimension
// adds grid-level parallelism for free.
__global__ void transpose_tiled_vec4_batched_kernel(
    float* __restrict__ dst, const float* __restrict__ src,
    int64_t rows, int64_t cols, int64_t batch) {
    __shared__ float tile[kTransVecTile][kTransVecTile + 1];

    const int64_t plane = blockIdx.z;
    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * kTransVecTile;
    const int64_t c_base = static_cast<int64_t>(blockIdx.y) * kTransVecTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Per-plane source base: plane is contiguous (rows * cols elements);
    // dst planes come from the contiguous [batch, cols, rows] result.
    const float* src_p = src + plane * rows * cols;
    float* dst_p = dst + plane * rows * cols;

    const bool full = (r_base + tx * 4 + 4 <= rows) && (c_base + ty * 4 + 4 <= cols);
    const bool any = (r_base + tx * 4 < rows) && (c_base + ty * 4 < cols);

    float v[4][4];
    if (full) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 pack = *reinterpret_cast<const float4*>(
                src_p + (r_base + tx * 4) + (c_base + ty * 4 + i) * rows);
            v[i][0] = pack.x;
            v[i][1] = pack.y;
            v[i][2] = pack.z;
            v[i][3] = pack.w;
        }
    } else if (any) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c_base + ty * 4 + i;
                const int64_t r = r_base + tx * 4 + j;
                v[i][j] = (r < rows && c < cols) ? src_p[r + c * rows] : 0.0f;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            tile[ty * 4 + i][tx * 4 + j] = v[i][j];
    }
    __syncthreads();

    const bool full_w = (r_base + ty * 4 + 4 <= rows) && (c_base + tx * 4 + 4 <= cols);
    const bool any_w = (r_base + ty * 4 < rows) && (c_base + tx * 4 < cols);
    if (full_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 out;
            out.x = tile[tx * 4 + 0][ty * 4 + j];
            out.y = tile[tx * 4 + 1][ty * 4 + j];
            out.z = tile[tx * 4 + 2][ty * 4 + j];
            out.w = tile[tx * 4 + 3][ty * 4 + j];
            *reinterpret_cast<float4*>(
                dst_p + (r_base + ty * 4 + j) * cols + (c_base + tx * 4)) = out;
        }
    } else if (any_w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t r = r_base + ty * 4 + j;
                const int64_t col = c_base + tx * 4 + c;
                if (r < rows && col < cols)
                    dst_p[r * cols + col] = tile[tx * 4 + c][ty * 4 + j];
            }
        }
    }
}

// dst is a [rows, cols] column-major view of a [cols, rows] row-major
// source: the two storages agree element for element, so the copy
// degenerates to memcpy.
// The two layouts place every element at the same offset of one dense
// block (a transposed or channels-last tensor copied onto the same layout),
// so a byte copy moves each element onto itself.  Equal extents are
// required: a block that only matches after relabelling the dimensions is
// a different tensor.
bool transpose_layout_is_identity(const Tensor& self, const Tensor& src) {
    if (self.dim() != src.dim()) return false;
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.size(d) != src.size(d)) return false;
        if (self.size(d) > 1 && self.stride(d) != src.stride(d)) return false;
    }
    return SizesAndStrides::is_non_overlapping_and_dense(
        static_cast<std::vector<int64_t>>(self.shape()), self.strides());
}

// src is the [rows, cols] (or batched [batch, rows, cols]) transpose view of
// row-major [cols, rows] (or [batch, cols, rows]) storage: unit stride over
// rows, the destination row count over cols.
bool transpose_layout_is_tiled_copy(const Tensor& self, const Tensor& src) {
    if (self.dim() != src.dim() || self.dtype() != src.dtype())
        return false;
    if (self.dim() != 2 && self.dim() != 3) return false;
    if (!self.is_contiguous()) return false;
    int64_t batch = 1, rows = 0, cols = 0;
    if (self.dim() == 2) {
        if (self.size(0) != src.size(0) || self.size(1) != src.size(1))
            return false;
        rows = self.size(0);
        cols = self.size(1);
        if (src.stride(0) != 1 || src.stride(1) != rows) return false;
    } else {
        if (self.size(0) != src.size(0) || self.size(1) != src.size(1) ||
            self.size(2) != src.size(2))
            return false;
        batch = self.size(0);
        rows = self.size(1);
        cols = self.size(2);
        if (batch <= 0 || batch > 65535) return false;
        if (src.stride(0) != rows * cols) return false;
        if (src.stride(1) != 1 || src.stride(2) != rows) return false;
    }
    const int64_t total = self.numel();
    if (total < kTransTile * kTransTile * 4) return false;
    switch (src.itemsize()) {
        case 1: case 2: case 4: case 8: return true;
        default: return false;
    }
}

// Same layout contract as the scalar tile, restricted to the float32 case
// with both extents multiple of four (so every 4-float packet starts
// 16-byte aligned) and both base pointers 16-byte aligned.
bool transpose_layout_is_tiled_copy_vec(const Tensor& self, const Tensor& src) {
#if defined(USE_COREX)
    // On 64-lane wavefront GPUs, 4-byte scalar tiled transpose matches the
    // optimal 4B/lane memory width and uses 4x less shared memory than the
    // 16B/lane float4 tile.
    (void)self;
    (void)src;
    return false;
#else
    // The tile moves raw four-byte packets, so both sides must hold float32.
    if (self.dim() != 2 || src.dim() != 2 ||
        self.dtype() != DType::Float32 || src.dtype() != DType::Float32)
        return false;
    if (!self.is_contiguous()) return false;
    if (self.size(0) != src.size(0) || self.size(1) != src.size(1))
        return false;
    if (src.stride(0) != 1 || src.stride(1) != self.size(0)) return false;
    const int64_t rows = self.size(0);
    const int64_t cols = self.size(1);
    if (rows < 256 || cols < 256) return false;
    if (rows % 4 != 0 || cols % 4 != 0) return false;
    if ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
         reinterpret_cast<uintptr_t>(src.data_ptr())) & 15u)
        return false;
    return true;
#endif
}

// Same layout contract as the float packet tile, for the two-byte element
// types (fp16 / bf16 storages share the 16-bit bit pattern), supporting both
// 2D and batched 3D planes: 8-byte packet alignment requires both extents to
// be multiples of four and both base pointers 8-byte aligned.
bool transpose_layout_is_tiled_copy_vec2_half(const Tensor& self,
                                              const Tensor& src) {
    if (self.dim() != src.dim() || self.dtype() != src.dtype())
        return false;
    if (self.dim() != 2 && self.dim() != 3) return false;
    if (src.itemsize() != 2) return false;
    if (!self.is_contiguous()) return false;
    int64_t batch = 1, rows = 0, cols = 0;
    if (self.dim() == 2) {
        if (self.size(0) != src.size(0) || self.size(1) != src.size(1))
            return false;
        rows = self.size(0);
        cols = self.size(1);
        if (src.stride(0) != 1 || src.stride(1) != rows) return false;
    } else {
        if (self.size(0) != src.size(0) || self.size(1) != src.size(1) ||
            self.size(2) != src.size(2))
            return false;
        batch = self.size(0);
        rows = self.size(1);
        cols = self.size(2);
        if (batch <= 0 || batch > 65535) return false;
        if (src.stride(0) != rows * cols) return false;
        if (src.stride(1) != 1 || src.stride(2) != rows) return false;
    }
    if (rows < 256 || cols < 256) return false;
    if (rows % 4 != 0 || cols % 4 != 0) return false;
    if ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
         reinterpret_cast<uintptr_t>(src.data_ptr())) & 7u)
        return false;
    return true;
}

// Batched plane transposes: dst is a contiguous [batch, rows, cols] float32
// tensor; src is a [batch, rows, cols] view whose planes are each the
// transpose of a row-major [cols, rows] matrix with unit batch stride.
// This is exactly the permute(0, 2, 1) view of a contiguous batch, the most
// common rank-3 layout change.
bool transpose_layout_is_tiled_copy_vec3(const Tensor& self, const Tensor& src) {
#if defined(USE_COREX)
    (void)self;
    (void)src;
    return false;
#else
    if (self.dim() != 3 || src.dim() != 3 ||
        self.dtype() != DType::Float32 || src.dtype() != DType::Float32)
        return false;
    if (!self.is_contiguous()) return false;
    if (self.size(0) != src.size(0) || self.size(1) != src.size(1) ||
        self.size(2) != src.size(2))
        return false;
    const int64_t batch = self.size(0);
    const int64_t rows = self.size(1);
    const int64_t cols = self.size(2);
    if (batch == 0 || rows < 256 || cols < 256) return false;
    if (rows % 4 != 0 || cols % 4 != 0) return false;
    if (src.stride(0) != rows * cols) return false;
    if (src.stride(1) != 1 || src.stride(2) != rows) return false;
    if ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
         reinterpret_cast<uintptr_t>(src.data_ptr())) & 15u)
        return false;
    return true;
#endif
}

bool transpose_layout_is_strided_outer_4d(const Tensor& self, const Tensor& src) {
    if (self.dim() != 4 || src.dim() != 4 || self.dtype() != src.dtype())
        return false;
    if (!self.is_contiguous()) return false;
    for (int64_t dim = 0; dim < 4; ++dim) {
        if (self.size(dim) != src.size(dim)) return false;
    }
    if (src.stride(2) != 1 || src.stride(3) <= 1) return false;
    if (src.stride(0) <= 0 || src.stride(1) <= 0) return false;
    const int64_t outer_count = self.size(0) * self.size(1);
    return outer_count <= 65535 && self.numel() > 0;
}

// A broadcast source whose zero stride covers a leading run of dimensions
// repeats one contiguous block.  Returns that block length in elements, or -1
// when the layout is anything else.
int64_t broadcast_block_repeat(const Tensor& dst, const Tensor& src) {
    if (dst.dim() < 1 || dst.numel() == 0) return -1;
    int64_t block = 1;
    int64_t dim = src.dim() - 1;
    for (; dim >= 0; --dim) {
        if (src.size(dim) == 1) continue;
        if (src.stride(dim) == 0) break;
        if (src.stride(dim) != block) return -1;
        block *= src.size(dim);
    }
    if (dim < 0) return -1;  // nothing repeats
    for (int64_t q = 0; q <= dim; ++q) {
        if (src.size(q) == 1) continue;
        if (src.stride(q) != 0) return -1;
    }
    if (block <= 0 || dst.numel() % block != 0) return -1;
    return block;
}

// The other shape of a repeated dimension: it is the innermost one, so the
// destination is the source with every element written `reps` times in a row
// and the whole buffer is one flat run.  Returns `reps`, or -1.
int64_t repeat_element_layout(const Tensor& dst, const Tensor& src) {
    if (!dst.is_contiguous() || dst.dim() < 1 || dst.numel() == 0) return -1;
    int64_t repeated = -1;
    for (int64_t d = 0; d < dst.dim(); ++d) {
        if (src.size(d) != dst.size(d)) return -1;
        if (dst.size(d) == 1) continue;
        if (src.stride(d) == 0) {
            if (repeated >= 0) return -1;
            repeated = d;
            continue;
        }
        if (repeated >= 0) return -1;  // the repeated run has to reach the end
    }
    if (repeated < 0) return -1;
    const int64_t reps = dst.size(repeated);
    if (reps < 2) return -1;
    for (int64_t d = 0; d < repeated; ++d) {
        if (dst.size(d) == 1) continue;
        if (src.stride(d) * reps != dst.stride(d)) return -1;
    }
    return reps;
}

// Writes one contiguous block over and over.  Sixteen bytes per thread per
// step: the same repetition through the generic strided walker issues one
// scalar store per element and reaches half the store bandwidth.
__global__ void repeat_block_vec16_kernel(uint4* __restrict__ dst,
                                          const uint4* __restrict__ src,
                                          int64_t nvec, int64_t block_vec) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < nvec; i += step) {
        dst[i] = src[i % block_vec];
    }
}

// A broadcast source whose zero stride sits inside the shape instead of in
// front of it repeats whole rows rather than one block: the destination is the
// source's rows written `repeats` times in a row (an interleaved repeat).
struct RowRepeat {
    int64_t inner = 0;    // elements per row
    int64_t outer = 0;    // rows in the source
    int64_t repeats = 0;  // times each row is written
};

bool repeat_rows_layout(const Tensor& self, const Tensor& src, RowRepeat& out) {
    if (!self.is_contiguous() || self.dim() < 1) return false;
    int64_t broadcast_dim = -1;
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (src.size(d) != self.size(d)) return false;
        if (src.stride(d) != 0) continue;
        if (self.size(d) == 1) continue;
        if (broadcast_dim >= 0) return false;
        broadcast_dim = d;
    }
    if (broadcast_dim < 0) return false;
    int64_t expected = 1;
    for (int64_t d = self.dim() - 1; d >= 0; --d) {
        if (d == broadcast_dim) continue;
        if (self.size(d) == 1) continue;
        if (src.stride(d) != expected) return false;
        expected *= self.size(d);
    }
    int64_t inner = 1;
    for (int64_t d = broadcast_dim + 1; d < self.dim(); ++d) inner *= self.size(d);
    int64_t outer = 1;
    for (int64_t d = 0; d < broadcast_dim; ++d) outer *= self.size(d);
    out.inner = inner;
    out.outer = outer;
    out.repeats = self.size(broadcast_dim);
    return out.outer > 1 && out.inner > 0 && out.repeats > 1;
}

// One block row at a time, sixteen bytes per move.
__global__ void repeat_rows_vec16_kernel(uint4* __restrict__ dst,
                                         const uint4* __restrict__ src,
                                         int64_t inner_vec, int repeats) {
    const int64_t out_row = blockIdx.y;
    const uint4* from = src + (out_row / repeats) * inner_vec;
    uint4* to = dst + out_row * inner_vec;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < inner_vec; c += step) {
        to[c] = from[c];
    }
}

// A copy of whole runs: the trailing axes are packed on both sides, so the
// work is one contiguous run per outer position, and each axis ahead of the run
// keeps a uniform step.  That covers a slice out of a wider buffer and a
// permutation of the two outermost axes — a join along a middle axis, a
// batch/sequence swap — while the strided walker below issues one element-sized
// access per step for the same layouts.
constexpr int kRunRank = 2;

struct RunBlockShape {
    int rank = 0;
    int64_t size[kRunRank] = {};      // outer axes, fastest first
    int64_t dst_step[kRunRank] = {};  // steps in sixteen-byte lanes
    int64_t src_step[kRunRank] = {};
};

// Reads the layout as a run length in lanes plus the outer axes that index the
// runs.  Returns false when the trailing block is not packed on both sides, an
// outer step is not a whole number of lanes, or a run or an axis is too short
// or too long for the launch.
bool run_block_layout(const Tensor& dst, const Tensor& src, RunBlockShape& out,
                      int64_t& lanes, int64_t& runs) {
    const int64_t rank = dst.dim();
    if (rank < 1 || dst.numel() == 0) return false;
    if (src.shape() != dst.shape() || src.dtype() != dst.dtype()) return false;
    const int64_t itemsize = dst.itemsize();
    int64_t inner = 1;
    int64_t d = rank - 1;
    for (; d >= 0; --d) {
        if (dst.stride(d) != inner || src.stride(d) != inner) break;
        inner *= dst.size(d);
    }
    if (d >= rank - 1) return false;  // not even the innermost dimension runs
    if (d < 0) return false;          // both sides are already packed
    if (d + 1 > kRunRank) return false;
    if ((inner * itemsize) % 16 != 0) return false;
    lanes = inner * itemsize / 16;
    // One lane per thread means a block would have a single member working;
    // short runs are better served by the elementwise walker.
    if (lanes < 4) return false;
    out.rank = static_cast<int>(d + 1);
    runs = 1;
    for (int k = 0; k < kRunRank; ++k) {
        if (k >= out.rank) {
            out.size[k] = 1;
            out.dst_step[k] = 0;
            out.src_step[k] = 0;
            continue;
        }
        const int64_t axis = d - k;
        const int64_t dst_bytes = dst.stride(axis) * itemsize;
        const int64_t src_bytes = src.stride(axis) * itemsize;
        if (dst_bytes % 16 != 0 || src_bytes % 16 != 0) return false;
        if (dst.size(axis) > 65535) return false;
        out.size[k] = dst.size(axis);
        out.dst_step[k] = dst_bytes / 16;
        out.src_step[k] = src_bytes / 16;
        runs *= out.size[k];
    }
    const uintptr_t dst_base = reinterpret_cast<uintptr_t>(dst.data_ptr());
    const uintptr_t src_base = reinterpret_cast<uintptr_t>(src.data_ptr());
    return ((dst_base | src_base) & 15u) == 0;
}

// One block walks one run, sixteen bytes per move.  The two outer axes ride in
// the grid, so a run start is a pair of multiplies with no division and no
// table in memory: the kernel stays a streaming load and store.
__global__ void copy_run_blocks_vec16_kernel(uint4* __restrict__ dst,
                                             const uint4* __restrict__ src,
                                             int64_t lanes, int64_t dst_step0,
                                             int64_t dst_step1,
                                             int64_t src_step0,
                                             int64_t src_step1) {
    const int64_t lane_start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane_start >= lanes) return;
    const uint4* from =
        src + static_cast<int64_t>(blockIdx.z) * src_step1 +
        static_cast<int64_t>(blockIdx.y) * src_step0;
    uint4* to = dst + static_cast<int64_t>(blockIdx.z) * dst_step1 +
                static_cast<int64_t>(blockIdx.y) * dst_step0;
    const int64_t lane_step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t c = lane_start; c < lanes; c += lane_step) {
        to[c] = from[c];
    }
}

// Launch the run-block copy, or report that the layout is not one.
bool try_copy_run_blocks(Tensor& self, const Tensor& src, cudaStream_t stream) {
    RunBlockShape shape;
    int64_t lanes = 0, runs = 0;
    if (!run_block_layout(self, src, shape, lanes, runs)) return false;
    constexpr int kThreads = 256;
    const int64_t lane_blocks = (lanes + kThreads - 1) / kThreads;
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(lane_blocks, 65535)),
                    static_cast<unsigned>(shape.size[0]),
                    static_cast<unsigned>(shape.size[1]));
    copy_run_blocks_vec16_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<uint4*>(self.data_ptr()),
        static_cast<const uint4*>(src.data_ptr()), lanes, shape.dst_step[0],
        shape.dst_step[1], shape.src_step[0], shape.src_step[1]);
    checkCuda(cudaGetLastError(), "CUDA run-block copy");
    return true;
}

}  // namespace

Tensor& copy_kernel(Tensor& self, const Tensor& src_in, bool non_blocking) {
    if (self.impl()->quantizer() && src_in.impl()->quantizer()) {
        TP_CHECK(self.dtype()==src_in.dtype() && self.impl()->quantizer()->qscheme()==src_in.impl()->quantizer()->qscheme(),
            "Quantized copy requires matching dtype and quantization scheme");
        self.impl()->set_quantizer(src_in.impl()->quantizer());
    }
    // The source broadcasts to the destination's shape; a source that does
    // not is refused rather than copied in some flattened order.
    const Tensor src = src_in.shape() == self.shape()
        ? src_in : src_in.expand(static_cast<std::vector<int64_t>>(self.shape()));
    
    Device dst_dev = self.device();
    Device src_dev = src.device();
    
    if (!dst_dev.is_cuda()) {
         TP_THROW(RuntimeError, "copy_kernel dispatched to CUDA but dst is CPU?");
    }

    bool src_cuda = src_dev.is_cuda();
    auto stream = getCurrentCUDAStream(static_cast<int>(dst_dev.index()));

    if (subByteElementPerByte(self.dtype())>1 || subByteElementPerByte(src.dtype())>1) {
        const auto strides=static_cast<std::vector<int64_t>>(self.strides());
        TP_CHECK(self.dtype()==src.dtype() && src_in.shape()==self.shape()
            && SizesAndStrides::is_non_overlapping_and_dense(self.shape(),strides)
            && static_cast<std::vector<int64_t>>(src.strides())==strides,
            "Packed quantized copy requires matching dtype, shape and dense layout");
    }

    // Optimize: Contiguous copy (both src and dst must be contiguous AND same dtype)
    if (self.dtype() == src.dtype() && ((self.is_contiguous() && src.is_contiguous()) || subByteElementPerByte(self.dtype())>1)) {
        const int64_t pack=subByteElementPerByte(self.dtype());
        size_t nbytes = ((self.numel()+pack-1)/pack) * self.itemsize();
        if (src_cuda && src_dev.index() != dst_dev.index()) {
            // Establish both directions of the lifetime/order relationship:
            // destination work waits for prior source work, and the source
            // stream waits for the copy before its allocator may recycle src.
            auto src_stream = getCurrentCUDAStream(static_cast<int>(src_dev.index()));
            CUDAEvent source_ready;
            source_ready.record(src_stream);
            source_ready.block(stream);
            checkCuda(cudaMemcpyPeerAsync(
                          self.data_ptr(), static_cast<int>(dst_dev.index()),
                          src.data_ptr(), static_cast<int>(src_dev.index()),
                          nbytes, stream.stream()),
                      "cudaMemcpyPeerAsync");
            CUDAEvent copy_complete;
            copy_complete.record(stream);
            copy_complete.block(src_stream);
        } else {
            const cudaMemcpyKind kind = src_cuda
                ? cudaMemcpyDeviceToDevice
                : cudaMemcpyHostToDevice;
            checkCuda(cudaMemcpyAsync(self.data_ptr(), src.data_ptr(), nbytes, kind, stream.stream()),
                      "cudaMemcpyAsync");
            if (!src_cuda) {
                if (non_blocking && src.is_pinned()) {
                    recordPinnedStream(
                        const_cast<void*>(src.unsafeGetTensorImpl()->storage().data()), stream);
                } else {
                    // Pageable host storage cannot safely outlive the call and
                    // cudaMemcpyAsync may stage it synchronously anyway.
                    stream.synchronize();
                }
            }
        }
        return self;
    }

    // A broadcast source that repeats one contiguous block: the destination
    // is that block written over and over, so it goes out in sixteen-byte
    // stores instead of the strided walker's scalar ones.
    if (src_cuda && self.dtype() == src.dtype() && self.is_contiguous()) {
        const int64_t block = broadcast_block_repeat(self, src);
        const int64_t block_bytes = block * self.itemsize();
        if (block > 0 && self.numel() > 0 && block_bytes % 16 == 0 &&
            ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
              reinterpret_cast<uintptr_t>(src.data_ptr())) & 15u) == 0) {
            const int64_t nvec = self.numel() * self.itemsize() / 16;
            const int64_t block_vec = block_bytes / 16;
            constexpr int kThreads = 256;
            int64_t grid = (nvec + kThreads - 1) / kThreads;
            if (grid > 65535) grid = 65535;
            repeat_block_vec16_kernel<<<static_cast<unsigned>(grid), kThreads,
                                        0, stream.stream()>>>(
                static_cast<uint4*>(self.data_ptr()),
                static_cast<const uint4*>(src.data_ptr()), nvec, block_vec);
            checkCuda(cudaGetLastError(), "CUDA repeat-block broadcast copy");
            return self;
        }
    }

    // The same idea with the zero stride inside the shape: whole rows repeat,
    // so one block row leaves in a single pass of sixteen-byte moves instead of
    // the strided walker's element-at-a-time stores.
    if (src_cuda && self.dtype() == src.dtype() && self.is_contiguous()) {
        RowRepeat rows;
        if (repeat_rows_layout(self, src, rows)) {
            const int64_t row_bytes = rows.inner * self.itemsize();
            const int64_t out_rows = rows.outer * rows.repeats;
            if (row_bytes % 16 == 0 && out_rows <= 65535 &&
                ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
                  reinterpret_cast<uintptr_t>(src.data_ptr())) & 15u) == 0) {
                constexpr int kThreads = 256;
                const int64_t inner_vec = row_bytes / 16;
                const int64_t chunks = (inner_vec + kThreads - 1) / kThreads;
                const dim3 grid(static_cast<unsigned>(std::min<int64_t>(chunks, 65535)),
                                static_cast<unsigned>(out_rows), 1);
                repeat_rows_vec16_kernel<<<grid, kThreads, 0, stream.stream()>>>(
                    static_cast<uint4*>(self.data_ptr()),
                    static_cast<const uint4*>(src.data_ptr()), inner_vec,
                    static_cast<int>(rows.repeats));
                checkCuda(cudaGetLastError(), "CUDA repeat-rows copy");
                return self;
            }
        }
    }

    // The repeated dimension innermost instead of in the middle: every element
    // of the source is written `reps` times in a row, so the whole buffer is a
    // single flat run and a thread fills one packet from copies of the few
    // source elements it covers.
    if (src_cuda && self.dtype() == src.dtype() && self.is_contiguous()) {
        const int64_t reps = repeat_element_layout(self, src);
        const int64_t es = self.itemsize();
        const int64_t packet = 16 / es;
        if ((reps == 2 || reps == 4) && es >= 1 && es <= 8 &&
            (es & (es - 1)) == 0 && packet % reps == 0 &&
            self.numel() % packet == 0 &&
            ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
              reinterpret_cast<uintptr_t>(src.data_ptr())) & 15u) == 0) {
            constexpr int kThreads = 256;
            const int64_t nvec = self.numel() / packet;
            const int grid = packet_blocks(nvec, kThreads);
            uint4* dst_packets = static_cast<uint4*>(self.data_ptr());
            const void* src_elems = src.data_ptr();
#define TP_COPY_REPEAT_ELEMENTS(ctype, reps_) \
            repeat_element_kernel<ctype, reps_><<<grid, kThreads, 0, stream.stream()>>>( \
                dst_packets, static_cast<const ctype*>(src_elems), nvec)
            if (es == 1) {
                if (reps == 2) TP_COPY_REPEAT_ELEMENTS(uint8_t, 2);
                else TP_COPY_REPEAT_ELEMENTS(uint8_t, 4);
            } else if (es == 2) {
                if (reps == 2) TP_COPY_REPEAT_ELEMENTS(uint16_t, 2);
                else TP_COPY_REPEAT_ELEMENTS(uint16_t, 4);
            } else if (es == 4) {
                if (reps == 2) TP_COPY_REPEAT_ELEMENTS(uint32_t, 2);
                else TP_COPY_REPEAT_ELEMENTS(uint32_t, 4);
            } else if (reps == 2) {
                TP_COPY_REPEAT_ELEMENTS(uint64_t, 2);
            }
#undef TP_COPY_REPEAT_ELEMENTS
            checkCuda(cudaGetLastError(), "CUDA repeat-element broadcast copy");
            return self;
        }
    }

    // Contiguous runs on both sides: the copy is a list of runs whose starts
    // are uniform along each outer axis.  One pass of sixteen-byte moves per
    // run replaces the iterator's element-wide schedule, which is what makes a
    // middle-axis pad copy (fill plus interior) and an outer-axis permutation
    // land near the bus ceiling.
    if (src_cuda && self.dtype() == src.dtype() &&
        try_copy_run_blocks(self, src, stream.stream())) {
        return self;
    }

    // Transposed 2-D views: a column-major destination over a row-major
    // source (or the reverse) is either an identity re-labelling or a full
    // tile transpose; both beat the generic per-element strided walker.
    if (src_cuda && self.dtype() == src.dtype() &&
        transpose_layout_is_identity(self, src)) {
        const size_t nbytes = self.numel() * self.itemsize();
        checkCuda(cudaMemcpyAsync(self.data_ptr(), src.data_ptr(), nbytes,
                                  cudaMemcpyDeviceToDevice, stream.stream()),
                  "cudaMemcpyAsync (transposed identity)");
        return self;
    }
    if (src_cuda && transpose_layout_is_strided_outer_4d(self, src)) {
        const int64_t rows = self.size(2);
        const int64_t cols = self.size(3);
        const int64_t outer_count = self.size(0) * self.size(1);
        dim3 block(kTransTile, kTransBlockRows, 1);
        dim3 grid(static_cast<unsigned>((rows + kTransTile - 1) / kTransTile),
                  static_cast<unsigned>((cols + kTransTile - 1) / kTransTile),
                  static_cast<unsigned>(outer_count));
        switch (self.itemsize()) {
            case 2:
                transpose_strided_outer_kernel<uint16_t><<<grid, block, 0, stream.stream()>>>(
                    static_cast<uint16_t*>(self.data_ptr()),
                    static_cast<const uint16_t*>(src.data_ptr()),
                    rows, cols, outer_count, self.size(1),
                    src.stride(0), src.stride(1), src.stride(3),
                    self.size(1) * rows * cols, rows * cols);
                break;
            case 4:
                transpose_strided_outer_kernel<float><<<grid, block, 0, stream.stream()>>>(
                    static_cast<float*>(self.data_ptr()),
                    static_cast<const float*>(src.data_ptr()),
                    rows, cols, outer_count, self.size(1),
                    src.stride(0), src.stride(1), src.stride(3),
                    self.size(1) * rows * cols, rows * cols);
                break;
            case 8:
                transpose_strided_outer_kernel<double><<<grid, block, 0, stream.stream()>>>(
                    static_cast<double*>(self.data_ptr()),
                    static_cast<const double*>(src.data_ptr()),
                    rows, cols, outer_count, self.size(1),
                    src.stride(0), src.stride(1), src.stride(3),
                    self.size(1) * rows * cols, rows * cols);
                break;
            default:
                break;
        }
        if (self.itemsize() == 2 || self.itemsize() == 4 || self.itemsize() == 8) {
            checkCuda(cudaGetLastError(), "CUDA strided outer transpose copy");
            return self;
        }
    }
    if (src_cuda && transpose_layout_is_tiled_copy_vec(self, src)) {
        const int64_t rows = self.size(0);
        const int64_t cols = self.size(1);
        dim3 block(kTransVecTile / 4, kTransVecTile / 4);
        dim3 grid(static_cast<unsigned>((rows + kTransVecTile - 1) / kTransVecTile),
                  static_cast<unsigned>((cols + kTransVecTile - 1) / kTransVecTile));
        transpose_tiled_vec4_kernel<<<grid, block, 0, stream.stream()>>>(
            static_cast<float*>(self.data_ptr()),
            static_cast<const float*>(src.data_ptr()), rows, cols);
        checkCuda(cudaGetLastError(), "CUDA vectorized tiled transpose copy");
        return self;
    }
    if (src_cuda && transpose_layout_is_tiled_copy_vec3(self, src)) {
        const int64_t batch = self.size(0);
        const int64_t rows = self.size(1);
        const int64_t cols = self.size(2);
        dim3 block(kTransVecTile / 4, kTransVecTile / 4, 1);
        dim3 grid(static_cast<unsigned>((rows + kTransVecTile - 1) / kTransVecTile),
                  static_cast<unsigned>((cols + kTransVecTile - 1) / kTransVecTile),
                  static_cast<unsigned>(batch));
        transpose_tiled_vec4_batched_kernel<<<grid, block, 0, stream.stream()>>>(
            static_cast<float*>(self.data_ptr()),
            static_cast<const float*>(src.data_ptr()), rows, cols, batch);
        checkCuda(cudaGetLastError(), "CUDA batched vectorized tiled transpose copy");
        return self;
    }
    if (src_cuda && transpose_layout_is_tiled_copy_vec2_half(self, src)) {
        const int64_t batch = (self.dim() == 3) ? self.size(0) : 1;
        const int64_t rows = (self.dim() == 3) ? self.size(1) : self.size(0);
        const int64_t cols = (self.dim() == 3) ? self.size(2) : self.size(1);
        dim3 block(kTransHalfTile / 4, kTransHalfTile / 4);
        dim3 grid(static_cast<unsigned>((rows + kTransHalfTile - 1) / kTransHalfTile),
                  static_cast<unsigned>((cols + kTransHalfTile - 1) / kTransHalfTile),
                  static_cast<unsigned>(batch));
        transpose_tiled_vec2_halfpack_kernel<<<grid, block, 0, stream.stream()>>>(
            static_cast<uint16_t*>(self.data_ptr()),
            static_cast<const uint16_t*>(src.data_ptr()), rows, cols);
        checkCuda(cudaGetLastError(), "CUDA vectorized two-byte tiled transpose copy");
        return self;
    }
    if (src_cuda && transpose_layout_is_tiled_copy(self, src)) {
        const int64_t batch = (self.dim() == 3) ? self.size(0) : 1;
        const int64_t rows = (self.dim() == 3) ? self.size(1) : self.size(0);
        const int64_t cols = (self.dim() == 3) ? self.size(2) : self.size(1);
        dim3 block(kTransTile, kTransBlockRows);
        dim3 grid(static_cast<unsigned>((rows + kTransTile - 1) / kTransTile),
                  static_cast<unsigned>((cols + kTransTile - 1) / kTransTile),
                  static_cast<unsigned>(batch));
        switch (src.itemsize()) {
            case 1:
                transpose_tiled_kernel<uint8_t><<<grid, block, 0, stream.stream()>>>(
                    static_cast<uint8_t*>(self.data_ptr()),
                    static_cast<const uint8_t*>(src.data_ptr()), rows, cols);
                break;
            case 2:
                transpose_tiled_kernel<uint16_t><<<grid, block, 0, stream.stream()>>>(
                    static_cast<uint16_t*>(self.data_ptr()),
                    static_cast<const uint16_t*>(src.data_ptr()), rows, cols);
                break;
            case 4:
                transpose_tiled_kernel<uint32_t><<<grid, block, 0, stream.stream()>>>(
                    static_cast<uint32_t*>(self.data_ptr()),
                    static_cast<const uint32_t*>(src.data_ptr()), rows, cols);
                break;
            case 8:
                transpose_tiled_kernel<uint64_t><<<grid, block, 0, stream.stream()>>>(
                    static_cast<uint64_t*>(self.data_ptr()),
                    static_cast<const uint64_t*>(src.data_ptr()), rows, cols);
                break;
            default:
                break;
        }
        checkCuda(cudaGetLastError(), "CUDA tiled transpose copy");
        return self;
    }

    // Strided copy or Casting copy
    // If src is CPU, we must move it to CUDA first (to a contiguous buffer)
    Tensor src_cuda_tensor = src;
    if (!src_cuda) {
        // Create a contiguous CUDA tensor
        // Note: we can't easily use "empty" then copy because we might recurse.
        // We manually allocate and copy from host.
        
        // 1. Ensure src is contiguous on host
        Tensor src_contig = src.is_contiguous() ? src : src.contiguous();
        
        // 2. Allocate temp CUDA memory
        src_cuda_tensor = Tensor(static_cast<std::vector<int64_t>>(src.shape()), src.dtype(), self.device());
        
        // 3. Copy H2D (contiguous)
        checkCuda(cudaMemcpyAsync(
                      src_cuda_tensor.data_ptr(), src_contig.data_ptr(),
                      src_contig.numel() * src_contig.itemsize(),
                      cudaMemcpyHostToDevice, stream.stream()),
                  "cudaMemcpyAsync (strided H2D staging)");
        if (non_blocking && src_contig.is_pinned()) {
            recordPinnedStream(
                const_cast<void*>(src_contig.unsafeGetTensorImpl()->storage().data()), stream);
        } else {
            stream.synchronize();
        }
    }
    
    // Now src_cuda_tensor is on CUDA. 
    // self is on CUDA.
    
    int64_t numel = self.numel();
    if (numel == 0) return self;

    int threads = 256;
    int blocks = (numel + threads - 1) / threads;

    // Same-dtype copies run through the iterator elementwise lane: the
    // iterator coalesces and reorders dimensions, picks the vectorized or
    // unrolled schedule, and splits 64-bit indexing, so strided layouts move
    // 4-8 elements per thread instead of one.  Complex destinations are
    // served here too — the iterator's dynamic-cast machinery carries
    // complex values through the same identity functor.
    if (self.dtype() == src_cuda_tensor.dtype()) {
        TensorIterator iter = TensorIteratorConfig()
                                  .check_all_same_dtype(true)
                                  .add_output(self)
                                  .add_input(src_cuda_tensor)
                                  .build();
        switch (self.dtype()) {
            // The quantized storage width is known, so no numerical cast is
            // needed when moving codes between strided views.
            case DType::QInt8:
                gpu_kernel_nocast(iter, [] __host__ __device__(int8_t v) { return v; });
                break;
            case DType::QUInt8:
            case DType::Float8_e4m3fn:
            case DType::Float8_e5m2:
            case DType::Float8_e4m3fnuz:
            case DType::Float8_e5m2fnuz:
            case DType::Float8_e8m0fnu:
                gpu_kernel_nocast(iter, [] __host__ __device__(uint8_t v) { return v; });
                break;
            case DType::QInt32:
                gpu_kernel_nocast(iter, [] __host__ __device__(int32_t v) { return v; });
                break;
            case DType::ComplexHalf:
                gpu_kernel(iter, [] __host__ __device__(
                                     tensorplay::complex<Half> v) { return v; });
                break;
            case DType::ComplexFloat:
                gpu_kernel(iter, [] __host__ __device__(
                                     tensorplay::complex<float> v) { return v; });
                break;
            case DType::ComplexDouble:
                gpu_kernel(iter, [] __host__ __device__(
                                     tensorplay::complex<double> v) { return v; });
                break;
            case DType::BComplex32:
                gpu_kernel(iter, [] __host__ __device__(
                                     tensorplay::complex<BFloat16> v) { return v; });
                break;
#define TP_COPY_ITER_CASE(ctype, name)                                   \
            case DType::name:                                                \
                gpu_kernel(iter, [] __host__ __device__(ctype v) { return v; });      \
                break;
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_COPY_ITER_CASE)
#undef TP_COPY_ITER_CASE
            default:
                TP_THROW(NotImplementedError, "Unsupported dtype for copy");
        }
        checkCuda(cudaGetLastError(), "CUDA iterator copy kernel");
        return self;
    }

    // Cross-dtype casts follow the unified elementwise lane as well: one
    // identity functor per destination dtype, with the source operand
    // converted on load through the dynamic-cast machinery.  This carries
    // every real/complex combination, including the reduced complex widths,
    // without per-pair kernels.
    TensorIterator iter = TensorIteratorConfig()
                              .check_all_same_dtype(false)
                              .add_output(self)
                              .add_input(src_cuda_tensor)
                              .build();

    if (self.dtype() == DType::Float16 &&
        src_cuda_tensor.dtype() == DType::Float32) {
        gpu_kernel_nocast(iter, [] __host__ __device__(float value) {
            return Half(value);
        });
        checkCuda(cudaGetLastError(), "CUDA float-to-half copy kernel");
        return self;
    }
    if (self.dtype() == DType::BFloat16 &&
        src_cuda_tensor.dtype() == DType::Float32) {
        gpu_kernel_nocast(iter, [] __host__ __device__(float value) {
            return BFloat16(value);
        });
        checkCuda(cudaGetLastError(), "CUDA float-to-bfloat16 copy kernel");
        return self;
    }
    if (self.dtype() == DType::Float32 &&
        src_cuda_tensor.dtype() == DType::Float16) {
        gpu_kernel_nocast(iter, [] __host__ __device__(Half value) {
            return static_cast<float>(value);
        });
        checkCuda(cudaGetLastError(), "CUDA half-to-float copy kernel");
        return self;
    }
    if (self.dtype() == DType::Float32 &&
        src_cuda_tensor.dtype() == DType::BFloat16) {
        gpu_kernel_nocast(iter, [] __host__ __device__(BFloat16 value) {
            return static_cast<float>(value);
        });
        checkCuda(cudaGetLastError(), "CUDA bfloat16-to-float copy kernel");
        return self;
    }

    switch (self.dtype()) {
#define TP_COPY_CAST_CASE(ctype, name)                                     \
        case DType::name:                                                  \
            gpu_kernel(iter, [] __host__ __device__(ctype v) { return v; });        \
            break;
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_COPY_CAST_CASE)
        // The narrow float formats are not part of the scalar list above; the
        // elementwise lane already converts through them on load and store, so
        // the identity functor covers the conversion in either direction.
        TENSORPLAY_FORALL_FP8_TYPES(TP_COPY_CAST_CASE)
#undef TP_COPY_CAST_CASE
        default:
            TP_THROW(NotImplementedError, "Unsupported dst dtype for casting");
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
         TP_THROW(RuntimeError, std::string("CUDA Copy Kernel Error: ") + cudaGetErrorString(err));
    }

    return self;
}

// Extract the single element of a 1-element device tensor.  The value is
// staged through a synchronous device-to-host copy so the result reflects all
// work queued on the current stream.
Scalar item_cuda(const Tensor& self) {
    if (!self.defined()) {
        TP_THROW(RuntimeError, "Tensor not defined");
    }
    intrusive_ptr<TensorImpl> impl = self.unsafeGetTensorImpl();
    if (impl->is_sparse()) {
        TP_THROW(RuntimeError, "item() is not supported for sparse tensors");
    }
    if (impl->numel() != 1) {
        TP_THROW(ValueError, "item() only supported for 1-element tensors");
    }
    if (!impl->device().is_cuda()) {
        TP_THROW(RuntimeError, "item(): expected a CUDA tensor but got ",
                 impl->device().toString());
    }

    const void* src = self.data_ptr();
    // A 1-element tensor addresses its only element directly; strides are
    // irrelevant and data_ptr() already includes the storage offset.
    switch (impl->dtype()) {
        case DType::Float32: {
            float v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<double>(v));
        }
        case DType::Float64: {
            double v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(v);
        }
        case DType::Float16: {
            Half v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::BFloat16: {
            BFloat16 v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Float8_e4m3fn: {
            Float8_e4m3fn v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Float8_e5m2: {
            Float8_e5m2 v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Float8_e4m3fnuz: {
            Float8_e4m3fnuz v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Float8_e5m2fnuz: {
            Float8_e5m2fnuz v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Float8_e8m0fnu: {
            Float8_e8m0fnu v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<float>(v));
        }
        case DType::Int8: {
            int8_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<int64_t>(v));
        }
        case DType::Int16: {
            int16_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<int64_t>(v));
        }
        case DType::Int32: {
            int32_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<int64_t>(v));
        }
        case DType::Int64: {
            int64_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(v);
        }
        case DType::UInt8: {
            uint8_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<uint64_t>(v));
        }
        case DType::UInt16: {
            uint16_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<uint64_t>(v));
        }
        case DType::UInt32: {
            uint32_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(static_cast<uint64_t>(v));
        }
        case DType::UInt64: {
            uint64_t v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(v);
        }
        case DType::Bool: {
            bool v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(v);
        }
        case DType::ComplexHalf: {
            tensorplay::complex<Half> v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(tensorplay::complex<float>(static_cast<float>(v.real()),
                                                     static_cast<float>(v.imag())));
        }
        case DType::ComplexFloat: {
            tensorplay::complex<float> v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(tensorplay::complex<float>(v.real(), v.imag()));
        }
        case DType::ComplexDouble: {
            tensorplay::complex<double> v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(tensorplay::complex<double>(v.real(), v.imag()));
        }
        case DType::BComplex32: {
            tensorplay::complex<BFloat16> v; checkCuda(cudaMemcpy(&v, src, sizeof(v), cudaMemcpyDeviceToHost), "item D2H");
            return Scalar(tensorplay::complex<float>(static_cast<float>(v.real()),
                                                     static_cast<float>(v.imag())));
        }
        default:
            TP_THROW(NotImplementedError, "item() not implemented for this dtype");
    }
}

TENSORPLAY_LIBRARY_IMPL(CUDA, CopyKernels) {
    m.impl("copy_", copy_kernel);
    m.impl("item", item_cuda);
    m.impl("spdiags", spdiags_cuda);
}

} // namespace cuda
} // namespace tensorplay
