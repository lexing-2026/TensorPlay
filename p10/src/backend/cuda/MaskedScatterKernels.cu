// Pointwise CUDA kernels: scattering a source tensor through a mask.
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

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

template <typename T>
inline void run_masked_scatter_iter(TensorIteratorBase& iter,
                                    const T* source) {
    gpu_kernel(iter, [source] __host__ __device__(
        T self_value, bool mask_value, int64_t source_offset) -> T {
        return mask_value ? source[source_offset] : self_value;
    });
}

// The rank of a set mask entry among the set entries ahead of it is what the
// scan answers; counting a bool as one reads the mask where it sits, so the
// pass does not have to stage a wider copy of it first.
struct mask_entry_weight {
    __host__ __device__ int64_t operator()(bool value) const {
        return value ? int64_t(1) : int64_t(0);
    }
};

__global__ void masked_scatter_size_check(
    const int64_t* source_offsets, const bool* mask, int64_t last,
    int64_t source_size) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int64_t selected =
            source_offsets[last] + (mask[last] ? int64_t(1) : int64_t(0));
#if defined(__ILUVATAR__)
        if (selected > source_size) __trap();
#else
        assert(selected <= source_size);
#endif
        (void)selected;
    }
}

// Core scatter: `result` must be contiguous with self's shape, dtype and
// device; the pass reads it for the passthrough elements while writing it.
void masked_scatter_into_cuda(const Tensor& self, const Tensor& mask,
                              const Tensor& source, Tensor& result) {
    if (source.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "masked_scatter: self and source must have the same dtype");
    }
    if (mask.dtype() != DType::Bool) {
        TP_THROW(TypeError, "masked_scatter: mask must be bool");
    }
    if (mask.device() != self.device() || source.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "masked_scatter: self, mask, and source must be on the same device");
    }
    Tensor self_iter = self.dim() == 0 ? self.unsqueeze(0) : self;
    Tensor mask_temp = mask.dim() == 0 ? mask.unsqueeze(0) : mask;
    Tensor m_full = mask_temp.expand(
        static_cast<std::vector<int64_t>>(self_iter.shape())).contiguous();
    Tensor src = source.contiguous();
    Tensor result_iter = result.dim() == 0 ? result.unsqueeze(0) : result;
    const int64_t n = result_iter.numel();
    if (n == 0) return;
    TP_CHECK(n <= static_cast<int64_t>(std::numeric_limits<int>::max()),
             "masked_scatter: input is too large for device scan");
    Tensor source_offsets = Tensor::empty({n}, DType::Int64, self.device());
    const cudaStream_t stream = getCurrentCUDAStream().stream();
    using mask_iter_t = thrust::transform_iterator<
        mask_entry_weight, thrust::device_ptr<const bool>>;
    mask_iter_t mask_ranks(
        thrust::device_pointer_cast(
            static_cast<const bool*>(m_full.data_ptr<bool>())),
        mask_entry_weight{});
    size_t scan_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_bytes, mask_ranks,
        source_offsets.data_ptr<int64_t>(), static_cast<int>(n), stream));
    Tensor scan_storage = Tensor::empty(
        {static_cast<int64_t>(scan_bytes == 0 ? 1 : scan_bytes)},
        DType::UInt8, self.device());
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        scan_storage.data_ptr(), scan_bytes, mask_ranks,
        source_offsets.data_ptr<int64_t>(), static_cast<int>(n), stream));
    masked_scatter_size_check<<<1, 1, 0, stream>>>(
        source_offsets.data_ptr<int64_t>(), m_full.data_ptr<bool>(), n - 1,
        src.numel());
    CUDA_CHECK(cudaGetLastError());
    Tensor source_offsets_view = source_offsets.reshape(
        static_cast<std::vector<int64_t>>(result_iter.shape()));
    // The passthrough value comes from self, so a destination that does not
    // already hold self's values is filled correctly too.
    TensorIterator iter = TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .check_all_same_dtype(false)
        .resize_outputs(false)
        .add_output(result_iter)
        .add_const_input(self_iter)
        .add_const_input(m_full)
        .add_input(source_offsets_view)
        .build();
#define TP_MS_CASE(ctype, name) \
    case DType::name: \
        run_masked_scatter_iter<ctype>(iter, src.data_ptr<ctype>()); \
        break;
    switch (result.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_MS_CASE)
        TENSORPLAY_FORALL_FP8_TYPES(TP_MS_CASE)
        case DType::ComplexHalf:
            run_masked_scatter_iter<tensorplay::complex<Half>>(
                iter, static_cast<const tensorplay::complex<Half>*>(src.data_ptr()));
            break;
        case DType::ComplexFloat:
            run_masked_scatter_iter<tensorplay::complex<float>>(
                iter, static_cast<const tensorplay::complex<float>*>(src.data_ptr()));
            break;
        case DType::ComplexDouble:
            run_masked_scatter_iter<tensorplay::complex<double>>(
                iter, static_cast<const tensorplay::complex<double>*>(src.data_ptr()));
            break;
        case DType::BComplex32:
            run_masked_scatter_iter<tensorplay::complex<BFloat16>>(
                iter, static_cast<const tensorplay::complex<BFloat16>*>(src.data_ptr()));
            break;
        default: TP_THROW(TypeError, "masked_scatter: unsupported dtype");
    }
#undef TP_MS_CASE
    CUDA_CHECK(cudaGetLastError());
}

Tensor masked_scatter_cuda(const Tensor& self, const Tensor& mask, const Tensor& source) {
    Tensor result = ::tensorplay::detail::contiguous_clone(self);
    masked_scatter_into_cuda(self, mask, source, result);
    return result;
}

// out= entry: a matching destination takes the scatter pass straight into its
// buffer (the pass reads each passthrough element before writing it), so the
// in-place call keeps self without a compute-then-copy round trip.
Tensor& masked_scatter_out_cuda(const Tensor& self, const Tensor& mask,
                                const Tensor& source, Tensor& out) {
    if (self.is_contiguous() && out.is_contiguous() &&
        destination_takes(out, self.device(), self.dtype(),
                          static_cast<std::vector<int64_t>>(self.shape())) &&
        read_while_write_is_safe(self, out)) {
        masked_scatter_into_cuda(self, mask, source, out);
        return out;
    }
    return write_out(out, masked_scatter_cuda(self, mask, source));
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, MaskedKernels) {
    m.impl("masked_scatter", masked_scatter_cuda);
    m.impl("masked_scatter.out", masked_scatter_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
