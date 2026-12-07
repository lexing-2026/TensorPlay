#include "QuantTensorOperators.h"
// Advanced index_put_ operator - CUDA kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "CUDARuntime.h"
#include "Macros.h"
#include "AdvancedIndex.h"
#include "Context.h"
#include "OpMathType.h"
#include "Atomic.cuh"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cuda_runtime.h>

#include <algorithm>
#if !defined(__ILUVATAR__)
#include <cassert>
#endif
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {

__device__ __forceinline__ void index_put_check_bounds(int64_t index, int64_t size) {
#if defined(__ILUVATAR__)
    if (index < -size || index >= size) {
        __trap();
    }
#else
    assert(index >= -size && index < size && "index out of bounds");
#endif
}

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

namespace {

constexpr int kAdvancedIndexMaxDims = 16;
constexpr int kThreads = 256;

// Element storage of a given width: plain writes move bytes, so the dtype
// only matters through its size.
template <int Bytes> struct PutStorage;
template <> struct PutStorage<1> { using type = uint8_t; };
template <> struct PutStorage<2> { using type = uint16_t; };
template <> struct PutStorage<4> { using type = uint32_t; };
template <> struct PutStorage<8> { using type = uint64_t; };
struct alignas(16) PutStorage16 { uint64_t lo, hi; };
template <> struct PutStorage<16> { using type = PutStorage16; };

struct PutGeometry {
    int rank;
    int num_indices;
    int64_t shape[kAdvancedIndexMaxDims];
    int64_t dst_strides[kAdvancedIndexMaxDims];     // bytes
    int64_t value_strides[kAdvancedIndexMaxDims];   // bytes
    int64_t index_strides[kAdvancedIndexMaxDims][kAdvancedIndexMaxDims];  // bytes
    const char* index_ptrs[kAdvancedIndexMaxDims];
    int64_t indexed_sizes[kAdvancedIndexMaxDims];
    int64_t indexed_strides[kAdvancedIndexMaxDims]; // bytes
};

template <typename storage_t>
__global__ void index_put_direct_kernel(int64_t numel,
                                        PutGeometry g,
                                        char* dst, const char* value) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < numel; i += step) {
        int64_t remainder = i;
        int64_t dst_offset = 0;
        int64_t value_offset = 0;
        int64_t index_offsets[kAdvancedIndexMaxDims] = {};
        for (int d = g.rank - 1; d >= 0; --d) {
            const int64_t coordinate = remainder % g.shape[d];
            remainder /= g.shape[d];
            dst_offset += coordinate * g.dst_strides[d];
            value_offset += coordinate * g.value_strides[d];
            for (int k = 0; k < g.num_indices; ++k) {
                index_offsets[k] += coordinate * g.index_strides[k][d];
            }
        }
        for (int k = 0; k < g.num_indices; ++k) {
            int64_t index = *reinterpret_cast<const int64_t*>(
                g.index_ptrs[k] + index_offsets[k]);
            index_put_check_bounds(index, g.indexed_sizes[k]);
            if (index < 0) index += g.indexed_sizes[k];
            dst_offset += index * g.indexed_strides[k];
        }
        *reinterpret_cast<storage_t*>(dst + dst_offset) =
            *reinterpret_cast<const storage_t*>(value + value_offset);
    }
}

// One index covering only the leading dimension: every destination row comes
// from one source row, so the index is loaded once per row and the row moves
// as contiguous 16-byte cells instead of being decoded element by element.
__global__ void index_put_rows_kernel(int64_t row_cells, int64_t indexed_size,
                                      char* __restrict__ dst,
                                      const char* __restrict__ src,
                                      const int64_t* __restrict__ ip) {
    const int64_t row = blockIdx.y;
    int64_t index = ip[row];
    if (index < 0) index += indexed_size;
    char* out = dst + index * row_cells * 16;
    const char* in = src + row * row_cells * 16;
    for (int64_t cell = blockIdx.x * blockDim.x + threadIdx.x; cell < row_cells;
         cell += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        reinterpret_cast<PutStorage16*>(out)[cell] =
            reinterpret_cast<const PutStorage16*>(in)[cell];
    }
}

__global__ void index_put_rows_kernel_i32(int64_t row_cells, int64_t indexed_size,
                                          char* __restrict__ dst,
                                          const char* __restrict__ src,
                                          const int32_t* __restrict__ ip) {
    const int64_t row = blockIdx.y;
    int64_t index = ip[row];
    if (index < 0) index += indexed_size;
    char* out = dst + index * row_cells * 16;
    const char* in = src + row * row_cells * 16;
    for (int64_t cell = blockIdx.x * blockDim.x + threadIdx.x; cell < row_cells;
         cell += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        reinterpret_cast<PutStorage16*>(out)[cell] =
            reinterpret_cast<const PutStorage16*>(in)[cell];
    }
}

bool try_index_put_rows(Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                        const Tensor& value) {
    if (indices.size() != 1 || !indices[0].has_value()) return false;
    const Tensor& index = *indices[0];
    if (index.dim() != 1 || self.dim() < 2 || !self.is_contiguous()) return false;
    if (!index.is_contiguous()) return false;
    if (index.dtype() != DType::Int64 && index.dtype() != DType::Int32) return false;
    if (index.size(0) == 0 || index.size(0) != self.size(0)) return false;
    if (index.size(0) > 65535) return false;
    if (value.dim() != self.dim() || !value.is_contiguous() ||
        value.sizes() != self.sizes()) {
        return false;
    }
    const int64_t row_bytes =
        (self.numel() / self.size(0)) * static_cast<int64_t>(elementSize(self.dtype()));
    if (row_bytes <= 0 || row_bytes % 16 != 0) return false;
    const int64_t row_cells = row_bytes / 16;
    const dim3 grid(static_cast<unsigned>((row_cells + kThreads - 1) / kThreads),
                    static_cast<unsigned>(index.size(0)));
    auto stream = getCurrentCUDAStream().stream();
    if (index.dtype() == DType::Int32) {
        index_put_rows_kernel_i32<<<grid, kThreads, 0, stream>>>(
            row_cells, self.size(0), static_cast<char*>(self.data_ptr()),
            static_cast<const char*>(value.data_ptr()),
            static_cast<const int32_t*>(index.data_ptr()));
    } else {
        index_put_rows_kernel<<<grid, kThreads, 0, stream>>>(
            row_cells, self.size(0), static_cast<char*>(self.data_ptr()),
            static_cast<const char*>(value.data_ptr()),
            static_cast<const int64_t*>(index.data_ptr()));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Fast non-deterministic row-wise atomic accumulate for 1D index on dim 0:
// avoids host-device syncs (min/max) and sorting when determinism is not requested.
template <typename scalar_t, typename index_t>
__global__ void index_put_accumulate_rows_atomic_kernel(
    int64_t num_rows, int64_t row_elems, int64_t indexed_size,
    scalar_t* __restrict__ dst, const scalar_t* __restrict__ src,
    const index_t* __restrict__ ip, bool check_bounds) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= num_rows) return;
    int64_t index = static_cast<int64_t>(ip[row]);
    if (check_bounds) {
        index_put_check_bounds(index, indexed_size);
    }
    if (index < 0) index += indexed_size;
    scalar_t* out = dst + index * row_elems;
    const scalar_t* in = src + row * row_elems;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < row_elems; c += step) {
        atomicAdd(out + c, in[c]);
    }
}

bool try_index_put_accumulate_rows_atomic(
    Tensor& self, const std::vector<std::optional<Tensor>>& indices,
    const Tensor& value, bool unsafe) {
    if (indices.size() != 1 || !indices[0].has_value()) return false;
    const Tensor& index = *indices[0];
    if (index.dim() != 1 || !self.is_contiguous() || !index.is_contiguous()) {
        return false;
    }
    if (index.dtype() != DType::Int64 && index.dtype() != DType::Int32) {
        return false;
    }
    const int64_t num_rows = index.size(0);
    if (num_rows == 0) return true;
    if (num_rows > 65535) return false;
    if (self.size(0) <= 0) return false;
    // Value must match (num_rows, self.size(1), ...) and be contiguous.
    if (value.dim() != self.dim() || !value.is_contiguous() ||
        value.size(0) != num_rows) {
        return false;
    }
    for (int64_t d = 1; d < self.dim(); ++d) {
        if (value.size(d) != self.size(d)) return false;
    }
    const int64_t row_elems = self.numel() / self.size(0);
    if (row_elems <= 0) return true;
    const int threads =
        row_elems >= 256 ? 256 : (row_elems >= 128 ? 128 : 64);
    const unsigned x_blocks = static_cast<unsigned>(
        std::min<int64_t>((row_elems + threads - 1) / threads, 65535));
    const dim3 grid(x_blocks, static_cast<unsigned>(num_rows));
    auto stream = getCurrentCUDAStream().stream();

#define TP_LAUNCH_ACCUM_ROWS(ctype, idx_t)                                     \
    index_put_accumulate_rows_atomic_kernel<ctype, idx_t>                      \
        <<<grid, threads, 0, stream>>>(                                        \
            num_rows, row_elems, self.size(0), self.data_ptr<ctype>(),         \
            value.data_ptr<ctype>(), index.data_ptr<idx_t>(), !unsafe)

    auto dispatch_index = [&](auto tag) -> bool {
        using ctype = decltype(tag);
        if (index.dtype() == DType::Int32) {
            TP_LAUNCH_ACCUM_ROWS(ctype, int32_t);
        } else {
            TP_LAUNCH_ACCUM_ROWS(ctype, int64_t);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    };
#undef TP_LAUNCH_ACCUM_ROWS

    switch (self.dtype()) {
        case DType::Float32: return dispatch_index(float{});
        case DType::Float64: return dispatch_index(double{});
        case DType::Float16: return dispatch_index(tensorplay::Half{});
        case DType::BFloat16: return dispatch_index(tensorplay::BFloat16{});
        case DType::Int32: return dispatch_index(int32_t{});
        case DType::Int64: return dispatch_index(int64_t{});
        default: return false;
    }
}

void index_put_direct(const indexing::native::AdvancedIndex& info,
                      const Tensor& value) {
    const int num_indices = static_cast<int>(info.indices.size());
    TP_CHECK(num_indices > 0 && num_indices <= kAdvancedIndexMaxDims,
             "index_put: too many advanced index tensors");
    const Tensor& dst = info.source;
    const int64_t rank = dst.dim();
    TP_CHECK(rank <= kAdvancedIndexMaxDims,
             "index_put: tensor rank exceeds CUDA indexing limit");
    const int64_t element_size = static_cast<int64_t>(elementSize(dst.dtype()));
    const Tensor expanded_value =
        value.expand(static_cast<std::vector<int64_t>>(dst.shape()));
    PutGeometry g{};
    g.rank = static_cast<int>(rank);
    g.num_indices = num_indices;
    for (int64_t d = 0; d < rank; ++d) {
        g.shape[d] = dst.size(d);
        g.dst_strides[d] = dst.stride(d) * element_size;
        g.value_strides[d] = expanded_value.stride(d) * element_size;
    }
    for (int k = 0; k < num_indices; ++k) {
        const Tensor& index = info.indices[static_cast<size_t>(k)];
        const int64_t pad = rank - index.dim();
        for (int64_t d = 0; d < rank; ++d) {
            g.index_strides[k][d] = d < pad
                ? 0
                : (index.size(d - pad) == 1 ? 0 : index.stride(d - pad)) *
                      static_cast<int64_t>(sizeof(int64_t));
        }
        g.index_ptrs[k] = static_cast<const char*>(index.data_ptr());
        g.indexed_sizes[k] = info.indexed_sizes[static_cast<size_t>(k)];
        g.indexed_strides[k] = info.indexed_strides[static_cast<size_t>(k)];
    }
    const int64_t numel = dst.numel();
    const int64_t blocks = std::min<int64_t>((numel + kThreads - 1) / kThreads, 65535);
    auto stream = getCurrentCUDAStream().stream();
    char* dst_ptr = static_cast<char*>(dst.data_ptr());
    const char* value_ptr = static_cast<const char*>(expanded_value.data_ptr());
    switch (element_size) {
#define TP_PUT_WIDTH(BYTES) \
        case BYTES: \
            index_put_direct_kernel<typename PutStorage<BYTES>::type> \
                <<<blocks, kThreads, 0, stream>>>(numel, g, dst_ptr, value_ptr); \
            break;
        TP_PUT_WIDTH(1)
        TP_PUT_WIDTH(2)
        TP_PUT_WIDTH(4)
        TP_PUT_WIDTH(8)
        TP_PUT_WIDTH(16)
#undef TP_PUT_WIDTH
        default:
            TP_THROW(TypeError, "index_put: unsupported element size");
    }
    CUDA_CHECK(cudaGetLastError());
}

// Accumulator of the sorted fold: reduced-width floating types widen to
// float, reduced-width complex to complex<float>.
template <typename T> struct PutAccumulate { using type = typename OpMathType<T>::type; };
template <> struct PutAccumulate<tensorplay::complex<Half>> { using type = tensorplay::complex<float>; };
template <> struct PutAccumulate<tensorplay::complex<BFloat16>> { using type = tensorplay::complex<float>; };

// One thread per (duplicate run start, leading element, slice element): the
// run's values fold in their original order, so the result does not depend
// on scheduling.  Value layout is (before, index position, slice).
template <typename scalar_t>
__global__ void index_put_sorted_kernel(int64_t num_indices,
                                        int64_t elements_before,
                                        int64_t slice_size,
                                        int64_t indexed_numel,
                                        const int64_t* sorted_keys,
                                        const int64_t* original_positions,
                                        const scalar_t* value,
                                        scalar_t* dst, bool accumulate) {
    using acc_t = typename PutAccumulate<scalar_t>::type;
    const int64_t total = num_indices * elements_before * slice_size;
    int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; t < total; t += step) {
        const int64_t s = t % slice_size;
        const int64_t rest = t / slice_size;
        const int64_t b = rest % elements_before;
        const int64_t i = rest / elements_before;
        const int64_t key = sorted_keys[i];
        if (i > 0 && sorted_keys[i - 1] == key) continue;
        scalar_t* out = dst + (b * indexed_numel + key) * slice_size + s;
        if (accumulate) {
            acc_t acc = static_cast<acc_t>(*out);
            for (int64_t j = i; j < num_indices && sorted_keys[j] == key; ++j) {
                const acc_t v = static_cast<acc_t>(
                    value[(b * num_indices + original_positions[j]) * slice_size + s]);
                if constexpr (std::is_same_v<acc_t, bool>) {
                    acc = acc || v;
                } else {
                    acc += v;
                }
            }
            *out = static_cast<scalar_t>(acc);
        } else {
            int64_t last = i;
            while (last + 1 < num_indices && sorted_keys[last + 1] == key) ++last;
            *out = value[(b * num_indices + original_positions[last]) * slice_size + s];
        }
    }
}

// Validates index ranges against the axis and wraps negative entries.
Tensor wrap_index_once(const Tensor& index, int64_t dim, int64_t dim_size,
                       bool check_range) {
    if (index.numel() != 0 && check_range) {
        const int64_t max_index = tpx::ops::max(index).item<int64_t>();
        const int64_t min_index = tpx::ops::min(index).item<int64_t>();
        TP_CHECK_INDEX(max_index < dim_size, "index ", max_index,
                       " is out of bounds for dimension ", dim, " with size ",
                       dim_size);
        TP_CHECK_INDEX(min_index >= -dim_size, "index ", min_index,
                       " is out of bounds for dimension ", dim, " with size ",
                       dim_size);
    }
    return tpx::ops::remainder(index, Scalar(dim_size));
}

void index_put_with_sort(Tensor& self,
                         const std::vector<std::optional<Tensor>>& indices,
                         const Tensor& value, bool accumulate, bool unsafe) {
    const bool self_contiguous = self.is_contiguous();
    Tensor self_ = self_contiguous ? self : self.contiguous();
    auto [src, expanded] =
        indexing::native::prepare_indices(self_, indices, /*ensure_same_device=*/true);

    int64_t elements_before = 1;
    int64_t slice_size = 1;
    int64_t indexed_numel = 1;
    int64_t dims_before = 0;
    int64_t dims_indexed = 0;
    bool seen = false;
    for (int64_t d = 0; d < src.dim(); ++d) {
        if (expanded[static_cast<size_t>(d)].defined()) {
            seen = true;
            ++dims_indexed;
            indexed_numel *= src.size(d);
        } else if (seen) {
            slice_size *= src.size(d);
        } else {
            elements_before *= src.size(d);
            ++dims_before;
        }
    }
    if (!seen) {
        tpx::ops::copy_(self, accumulate ? tpx::ops::add(self, value) : value);
        return;
    }
    Tensor linear;
    int64_t key_stride = indexed_numel;
    for (int64_t d = dims_before; d < dims_before + dims_indexed; ++d) {
        key_stride /= src.size(d);
        Tensor term = tpx::ops::mul(
            wrap_index_once(expanded[static_cast<size_t>(d)], d, src.size(d),
                            !unsafe),
            Scalar(key_stride));
        linear = linear.defined() ? tpx::ops::add(linear, term) : term;
    }

    std::vector<int64_t> values_shape =
        static_cast<std::vector<int64_t>>(src.shape());
    const auto index_shape = static_cast<std::vector<int64_t>>(linear.shape());
    values_shape.erase(values_shape.begin() + dims_before,
                       values_shape.begin() + dims_before + dims_indexed);
    values_shape.insert(values_shape.begin() + dims_before, index_shape.begin(),
                        index_shape.end());
    const Tensor expanded_value =
        tpx::ops::contiguous(value.expand(values_shape));
    const int64_t num_indices = linear.numel();

    if (num_indices > 0 && slice_size > 0 && elements_before > 0) {
        const bool permuted = !src.is_contiguous();
        Tensor src_ = permuted ? tpx::ops::contiguous(src) : src;
        const Tensor flat = tpx::ops::reshape(linear, {-1});
        auto [sorted_keys, original_positions] =
            tpx::ops::sort(flat, /*stable=*/true, 0, false);
        const int64_t total = num_indices * elements_before * slice_size;
        const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 65535);
        auto stream = getCurrentCUDAStream().stream();
#define TP_PUT_SORTED(ctype, name) \
        case DType::name: \
            index_put_sorted_kernel<ctype><<<blocks, kThreads, 0, stream>>>( \
                num_indices, elements_before, slice_size, indexed_numel, \
                sorted_keys.data_ptr<int64_t>(), \
                original_positions.data_ptr<int64_t>(), \
                static_cast<const ctype*>(expanded_value.data_ptr()), \
                static_cast<ctype*>(src_.data_ptr()), accumulate); \
            break;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_PUT_SORTED)
            TENSORPLAY_FORALL_FP8_TYPES(TP_PUT_SORTED)
            TP_PUT_SORTED(tensorplay::complex<Half>, ComplexHalf)
            TP_PUT_SORTED(tensorplay::complex<float>, ComplexFloat)
            TP_PUT_SORTED(tensorplay::complex<double>, ComplexDouble)
            TP_PUT_SORTED(tensorplay::complex<BFloat16>, BComplex32)
            default:
                TP_THROW(TypeError, "index_put: unsupported dtype");
        }
#undef TP_PUT_SORTED
        CUDA_CHECK(cudaGetLastError());
        if (permuted) tpx::ops::copy_(src, src_);
    }
    if (!self_contiguous) tpx::ops::copy_(self, self_);
}

Tensor& index_put_impl_cuda(Tensor& self,
                            const std::vector<std::optional<Tensor>>& indices,
                            const Tensor& values, bool accumulate, bool unsafe) {
    if (isQuantizedType(self.dtype())) return quantized::index_put(self, indices, values, accumulate, unsafe);

    TP_CHECK_INDEX(indices.size() <= static_cast<size_t>(self.dim()),
                   "too many indices for tensor of dimension ", self.dim(),
                   " (got ", indices.size(), ")");
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.size(d) > 1 && self.stride(d) == 0) {
            TP_WARN("Use of index_put_ on expanded tensors is deprecated. "
                    "Please clone() the tensor before performing this operation. "
                    "This also applies to advanced indexing e.g. tensor[indices] = tensor");
            break;
        }
    }
    if (!accumulate) {
        if (auto mask = indexing::native::can_dispatch_to_masked_fill(
                self, indices, values)) {
            return tpx::ops::masked_fill_(self, *mask, values.item());
        }
    }
    Tensor value = values;
    if (value.device() != self.device() && value.numel() == 1 && value.dim() == 0) {
        value = value.to(self.device());
    }
    TP_CHECK(value.device() == self.device(), "expected device ",
             self.device().toString(), " but got device ",
             value.device().toString(), " for value tensor");
    TP_CHECK(value.dtype() == self.dtype(),
             "Index put requires the source and destination dtypes match, got ",
             toString(self.dtype()), " for the destination and ",
             toString(value.dtype()), " for the source.");
    if (accumulate && !globalContext().deterministicAlgorithms()) {
        if (try_index_put_accumulate_rows_atomic(self, indices, value, unsafe)) {
            return self;
        }
    }
    if (accumulate ||
        (globalContext().deterministicAlgorithms() && value.numel() > 1)) {
        index_put_with_sort(self, indices, value, accumulate, unsafe);
        return self;
    }
    if (try_index_put_rows(self, indices, value)) return self;
    indexing::native::AdvancedIndex info(self, indices);
    const auto shape = static_cast<std::vector<int64_t>>(info.source.shape());
    TP_CHECK(value.dim() <= static_cast<int64_t>(shape.size()),
             "shape mismatch: value tensor cannot be broadcast to indexing result");
    for (int64_t d = 0; d < value.dim(); ++d) {
        const auto target_dim = shape.size() - value.dim() + d;
        TP_CHECK(value.size(d) == 1 || value.size(d) == shape[target_dim],
                 "shape mismatch: value tensor cannot be broadcast to indexing result");
    }
    if (info.indices.empty()) {
        tpx::ops::copy_(self, value);
        return self;
    }
    if (info.source.numel() == 0) return self;
    index_put_direct(info, value);
    return self;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, IndexPutKernels) {
    m.impl("_index_put_impl_", index_put_impl_cuda);
}

} // namespace cuda
} // namespace tensorplay
