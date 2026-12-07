#include "QuantTensorOperators.h"
// Advanced index selection operator - CUDA kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "CUDARuntime.h"
#include "OffsetCalculator.cuh"
#include "Macros.h"
#include "AdvancedIndex.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace tensorplay {
namespace cuda {

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

namespace {

constexpr int kAdvancedIndexMaxDims = 16;
constexpr int kIndexThreads = 256;

// Opaque element storage keyed by byte width: gather only moves bytes, so
// types of equal width share one kernel instantiation.
template <int Bytes> struct IndexStorage;
template <> struct IndexStorage<1> { using type = uint8_t; };
template <> struct IndexStorage<2> { using type = uint16_t; };
template <> struct IndexStorage<4> { using type = uint32_t; };
template <> struct IndexStorage<8> { using type = uint64_t; };
struct alignas(16) IndexStorage16 { uint64_t lo, hi; };
template <> struct IndexStorage<16> { using type = IndexStorage16; };

template <typename storage_t>
__global__ void index_fast1_kernel(
        int64_t numel,
        OffsetCalculator<2, uint32_t> offsets,
        const char* __restrict__ source_ptr,
        const char* __restrict__ index_ptr,
        int64_t indexed_size,
        int64_t indexed_stride,
        storage_t* __restrict__ out_ptr) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < numel; i += step) {
        const auto byte_offsets = offsets.get(static_cast<uint32_t>(i));
        int64_t index = *reinterpret_cast<const int64_t*>(
            index_ptr + byte_offsets[1]);
#if defined(__ILUVATAR__)
        if (index < -indexed_size || index >= indexed_size) __trap();
#else
        assert(index >= -indexed_size && index < indexed_size);
#endif
        if (index < 0) index += indexed_size;
        const int64_t source_offset =
            static_cast<int64_t>(byte_offsets[0]) + index * indexed_stride;
        out_ptr[i] = *reinterpret_cast<const storage_t*>(source_ptr + source_offset);
    }
}

struct IndexGeometry {
    int rank;
    int num_indices;
    int64_t shape[kAdvancedIndexMaxDims];
    int64_t source_strides[kAdvancedIndexMaxDims];
    int64_t index_strides[kAdvancedIndexMaxDims][kAdvancedIndexMaxDims];
    const char* index_ptrs[kAdvancedIndexMaxDims];
    int64_t indexed_sizes[kAdvancedIndexMaxDims];
    int64_t indexed_strides[kAdvancedIndexMaxDims];
};

template <typename storage_t>
__global__ void index_general_kernel(
        int64_t numel,
        IndexGeometry g,
        const char* __restrict__ source_ptr,
        storage_t* __restrict__ out_ptr) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < numel; i += step) {
        int64_t remainder = i;
        int64_t source_offset = 0;
        int64_t index_offsets[kAdvancedIndexMaxDims] = {};
        for (int d = g.rank - 1; d >= 0; --d) {
            const int64_t coordinate = remainder % g.shape[d];
            remainder /= g.shape[d];
            source_offset += coordinate * g.source_strides[d];
            for (int k = 0; k < g.num_indices; ++k) {
                index_offsets[k] += coordinate * g.index_strides[k][d];
            }
        }
        for (int k = 0; k < g.num_indices; ++k) {
            int64_t index = *reinterpret_cast<const int64_t*>(
                g.index_ptrs[k] + index_offsets[k]);
#if defined(__ILUVATAR__)
            if (index < -g.indexed_sizes[k] || index >= g.indexed_sizes[k]) __trap();
#else
            assert(index >= -g.indexed_sizes[k] && index < g.indexed_sizes[k]);
#endif
            if (index < 0) index += g.indexed_sizes[k];
            source_offset += index * g.indexed_strides[k];
        }
        out_ptr[i] = *reinterpret_cast<const storage_t*>(source_ptr + source_offset);
    }
}

void launch_advanced_index(const indexing::native::AdvancedIndex& info, Tensor& output) {
    const int num_indices = static_cast<int>(info.indices.size());
    TP_CHECK(num_indices > 0 && num_indices <= kAdvancedIndexMaxDims,
             "index: too many advanced index tensors");
    const int64_t rank = output.dim();
    TP_CHECK(rank <= kAdvancedIndexMaxDims,
             "index: tensor rank exceeds CUDA indexing limit");

    const int64_t elem_size = static_cast<int64_t>(elementSize(info.source.dtype()));
    const int64_t numel = output.numel();
    const int64_t blocks = std::min<int64_t>((numel + kIndexThreads - 1) / kIndexThreads, 65535);
    auto stream = getCurrentCUDAStream().stream();
    const char* source_ptr = static_cast<const char*>(info.source.data_ptr());
    void* out_raw = output.data_ptr();

    const auto output_shape = static_cast<std::vector<int64_t>>(output.shape());

    if (num_indices == 1 &&
        numel <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        std::vector<int64_t> src_byte_strides(static_cast<size_t>(rank));
        std::vector<int64_t> idx_byte_strides(static_cast<size_t>(rank));
        const Tensor& index = info.indices[0];
        bool fast_offsets = true;
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t ss = info.source.stride(d) * elem_size;
            const int64_t is = index.size(d) == 1
                ? 0
                : index.stride(d) * static_cast<int64_t>(sizeof(int64_t));
            src_byte_strides[static_cast<size_t>(d)] = ss;
            idx_byte_strides[static_cast<size_t>(d)] = is;
            if (ss < 0 || ss > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                is < 0 || is > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                fast_offsets = false;
            }
        }
        if (fast_offsets) {
            std::vector<int64_t> rev_shape(output_shape.rbegin(), output_shape.rend());
            std::vector<int64_t> rev_src(src_byte_strides.rbegin(), src_byte_strides.rend());
            std::vector<int64_t> rev_idx(idx_byte_strides.rbegin(), idx_byte_strides.rend());
            const int64_t* rev_ptrs[2] = {rev_src.data(), rev_idx.data()};
            OffsetCalculator<2, uint32_t> offsets(
                static_cast<int>(rank), rev_shape.data(), rev_ptrs);
            const char* index_ptr = reinterpret_cast<const char*>(index.data_ptr<int64_t>());
            switch (elem_size) {
#define TP_INDEX_FAST1(BYTES) \
                case BYTES: { \
                    using st_t = typename IndexStorage<BYTES>::type; \
                    index_fast1_kernel<st_t><<<blocks, kIndexThreads, 0, stream>>>( \
                        numel, offsets, source_ptr, index_ptr, \
                        info.indexed_sizes[0], info.indexed_strides[0], \
                        static_cast<st_t*>(out_raw)); \
                    break; \
                }
                TP_INDEX_FAST1(1)
                TP_INDEX_FAST1(2)
                TP_INDEX_FAST1(4)
                TP_INDEX_FAST1(8)
                TP_INDEX_FAST1(16)
#undef TP_INDEX_FAST1
                default:
                    TP_THROW(TypeError, "index: unsupported element size");
            }
            return;
        }
    }

    IndexGeometry g{};
    g.rank = static_cast<int>(rank);
    g.num_indices = num_indices;
    for (int64_t d = 0; d < rank; ++d) {
        g.shape[d] = output_shape[static_cast<size_t>(d)];
        g.source_strides[d] = info.source.stride(d) * elem_size;
    }
    for (int k = 0; k < num_indices; ++k) {
        const Tensor& index = info.indices[static_cast<size_t>(k)];
        for (int64_t d = 0; d < rank; ++d) {
            g.index_strides[k][d] = index.size(d) == 1
                ? 0
                : index.stride(d) * static_cast<int64_t>(sizeof(int64_t));
        }
        g.index_ptrs[k] = reinterpret_cast<const char*>(index.data_ptr<int64_t>());
        g.indexed_sizes[k] = info.indexed_sizes[static_cast<size_t>(k)];
        g.indexed_strides[k] = info.indexed_strides[static_cast<size_t>(k)];
    }

    switch (elem_size) {
#define TP_INDEX_GEN(BYTES) \
        case BYTES: { \
            using st_t = typename IndexStorage<BYTES>::type; \
            index_general_kernel<st_t><<<blocks, kIndexThreads, 0, stream>>>( \
                numel, g, source_ptr, static_cast<st_t*>(out_raw)); \
            break; \
        }
        TP_INDEX_GEN(1)
        TP_INDEX_GEN(2)
        TP_INDEX_GEN(4)
        TP_INDEX_GEN(8)
        TP_INDEX_GEN(16)
#undef TP_INDEX_GEN
        default:
            TP_THROW(TypeError, "index: unsupported element size");
    }
}

Tensor index_cuda(const Tensor& self,
                  const std::vector<std::optional<Tensor>>& indices) {
    if (isQuantizedType(self.dtype())) {
        quantized::q_scale(self);
        return quantized::with_quantizer(index_cuda(quantized::storage_view(self), indices), self);
    }

    if (indices.empty()) {
        TP_THROW(IndexError, "index: at least one index must be provided");
    }
    indexing::native::AdvancedIndex info(self, indices);
    if (info.indices.empty()) return self;
    Tensor output = Tensor::empty(
        static_cast<std::vector<int64_t>>(info.source.shape()), self.dtype(),
        self.device());
    if (output.numel() == 0) return output;
    launch_advanced_index(info, output);
    CUDA_CHECK(cudaGetLastError());
    return output;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, TensorAdvancedIndexingKernels) {
    m.impl("index.Tensor", index_cuda);
}

} // namespace cuda
} // namespace tensorplay
