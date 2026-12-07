// Pointwise CUDA kernels: the triangular masks.
#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Scalar.h"
#include "CUDARuntime.h"
#include "GPUPrimitives.cuh"
#include "CUDALoops.cuh"
#include "OutWrite.h"

#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>

#include <cassert>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

constexpr int kThreads = 256;

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

// Shape and strides of one operand, carried in the parameter block: the kernel
// walks a flat index and needs both to turn it into an offset.
struct TriTensorInfo {
    static constexpr int kMaxDims = 12;
    int ndim = 0;
    int64_t sizes[kMaxDims]{};
    int64_t strides[kMaxDims]{};
};

TriTensorInfo make_tri_info(const Tensor& tensor) {
    TriTensorInfo info;
    info.ndim = static_cast<int>(tensor.dim());
    if (info.ndim > TriTensorInfo::kMaxDims) {
        TP_THROW(RuntimeError, "tril/triu: tensor rank exceeds ",
                 TriTensorInfo::kMaxDims, " dimensions on CUDA");
    }
    for (int d = 0; d < info.ndim; ++d) {
        info.sizes[d] = tensor.size(d);
        info.strides[d] = tensor.stride(d);
    }
    return info;
}

constexpr int kTriBlockSize = 128;

// The grid walks the tensor as one flat run.  A thread takes a group of
// consecutive elements along the last axis, so one round of index arithmetic
// covers the whole group, and a group that falls entirely on one side of the
// diagonal is filled without ever touching the input.
template <typename T, typename IndexT, bool Upper, int ElementsPerThread>
__global__ void __launch_bounds__(kTriBlockSize) triangular_mask_kernel(
    TriTensorInfo result_info, const TriTensorInfo self_info, const T* self_data,
    T* result_data, const int64_t k, const int64_t N_padded,
    const IndexT last_dim_padded) {
    const int64_t dims = self_info.ndim;
    int64_t linear_idx =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) *
        ElementsPerThread;
    if (linear_idx >= N_padded) return;

    // Column and row of the group's first element.
    IndexT col = static_cast<IndexT>(linear_idx % last_dim_padded);
    linear_idx /= last_dim_padded;
    IndexT row = static_cast<IndexT>(linear_idx % self_info.sizes[dims - 2]);

    int64_t self_offset = 0, result_offset = 0;
    self_offset += self_info.strides[dims - 1] * col;
    result_offset += result_info.strides[dims - 1] * col;
    linear_idx /= self_info.sizes[dims - 2];
    self_offset += self_info.strides[dims - 2] * row;
    result_offset += result_info.strides[dims - 2] * row;

    IndexT running_index;
#pragma unroll
    for (IndexT i = dims - 3; i >= 0; --i) {
        running_index = static_cast<IndexT>(linear_idx % self_info.sizes[i]);
        linear_idx /= self_info.sizes[i];
        self_offset += running_index * self_info.strides[i];
        result_offset += running_index * result_info.strides[i];
    }

    const int64_t last = self_info.sizes[dims - 1];
    T frag[ElementsPerThread] = {};
    // True when at least one element of the group survives the mask, which is
    // when the input has to be read at all.
    const bool has_mask =
        (Upper && col + ElementsPerThread - row >= k) ||
        (!Upper && col - row <= k);
    if (has_mask) {
#pragma unroll
        for (int i = 0; i < ElementsPerThread && col + i < last; ++i) {
            frag[i] = self_data[self_offset + i * self_info.strides[dims - 1]];
        }
#pragma unroll
        for (int i = 0; i < ElementsPerThread; ++i) {
            const bool mask =
                Upper ? (col + i - row >= k) : (col + i - row <= k);
            frag[i] = mask ? frag[i] : static_cast<T>(0);
        }
    }
#pragma unroll
    for (int i = 0; i < ElementsPerThread && col + i < last; ++i) {
        result_data[result_offset + i * result_info.strides[dims - 1]] = frag[i];
    }
}

template <bool Lower>
Tensor triangular_mask_entry(const Tensor& self, int64_t diagonal) {
    const int64_t ndim = self.dim();
    if (ndim < 2) {
        TP_THROW(RuntimeError, "tril/triu requires tensor with at least 2 dimensions");
    }
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                  self.dtype(), self.device());
    const int64_t numel = self.numel();
    if (numel == 0) return result;
    const TriTensorInfo self_info = make_tri_info(self);
    const TriTensorInfo result_info = make_tri_info(result);
    // A group of consecutive elements can reach past the end of a row, so the
    // row length is rounded up to a whole number of groups and the grid covers
    // that padded extent; the tail beyond the row is never written.
    constexpr int64_t kGroupBytes = 8;
    auto stream = getCurrentCUDAStream().stream();
    const dim3 block(kTriBlockSize);
#define TP_TRI_CASE(ctype, name)                                                  \
    case DType::name: {                                                            \
        constexpr int kEpt =                                                       \
            sizeof(ctype) < kGroupBytes ? kGroupBytes / sizeof(ctype) : 1;         \
        const int64_t last_dim_padded =                                             \
            ((self.size(ndim - 1) + kEpt - 1) / kEpt) * kEpt;                     \
        const int64_t n_padded = (numel / self.size(ndim - 1)) * last_dim_padded;   \
        const dim3 grid(static_cast<unsigned>(                                      \
            (n_padded / kEpt + block.x - 1) / block.x));                           \
        if (numel <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {   \
            triangular_mask_kernel<ctype, int32_t, !Lower, kEpt>                    \
                <<<grid, block, 0, stream>>>(result_info, self_info,                 \
                                              self.data_ptr<ctype>(),               \
                                              result.data_ptr<ctype>(), diagonal,   \
                                              n_padded,                             \
                                              static_cast<int32_t>(last_dim_padded));\
        } else {                                                                    \
            triangular_mask_kernel<ctype, int64_t, !Lower, kEpt>                    \
                <<<grid, block, 0, stream>>>(result_info, self_info,                 \
                                              self.data_ptr<ctype>(),               \
                                              result.data_ptr<ctype>(), diagonal,   \
                                              n_padded, last_dim_padded);            \
        }                                                                           \
        break;                                                                      \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_TRI_CASE)
        default: TP_THROW(TypeError, "tril/triu: unsupported dtype");
    }
#undef TP_TRI_CASE
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor tril_cuda(const Tensor& self, int64_t diagonal) {
    return triangular_mask_entry<true>(self, diagonal);
}

Tensor triu_cuda(const Tensor& self, int64_t diagonal) {
    return triangular_mask_entry<false>(self, diagonal);
}

Tensor& interop_tril_out_cuda(const Tensor& self, int64_t diagonal, Tensor& out) {
    write_out(out, tril_cuda(self, diagonal));
    return out;
}

Tensor& interop_triu_out_cuda(const Tensor& self, int64_t diagonal, Tensor& out) {
    write_out(out, triu_cuda(self, diagonal));
    return out;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, MaskedKernels) {
    m.impl("tril", tril_cuda);
    m.impl("triu", triu_cuda);
    m.impl("tril.out", interop_tril_out_cuda);
    m.impl("triu.out", interop_triu_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
