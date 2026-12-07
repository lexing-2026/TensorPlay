// Pointwise CUDA kernels: masked selection by compaction.
#include "PointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <thrust/iterator/counting_iterator.h>

namespace tensorplay {
namespace cuda {


Tensor abs_kernel_cuda(const Tensor& self);
Tensor neg_kernel_cuda(const Tensor& self);
Tensor sqrt_kernel_cuda(const Tensor& self);
Tensor rsqrt_kernel_cuda(const Tensor& self);
Tensor square_kernel_cuda(const Tensor& self);
Tensor pow_kernel_cuda(const Tensor& self, const Tensor& other);

// --- Masked Select ---
// The gather reads the input through the compacted position list, so the
// input is touched twice with no per-element flag or prefix array.  The count
// is read from device memory so every launch is issued before the host looks
// at the result, and the returned tensor aliases the prefix the count selects.
template <typename T, typename IndexT>
__global__ void masked_select_gather_kernel(
    const int64_t* count_ptr, const T* input, const IndexT* selected,
    T* output) {
    const int64_t count = *count_ptr;
    int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; m < count; m += stride) {
        output[m] = input[selected[m]];
    }
}

Tensor masked_select_kernel_cuda(const Tensor& self, const Tensor& mask) {
    if (mask.dtype() != DType::Bool) {
        TP_THROW(TypeError, "CUDA masked_select: mask must be bool");
    }
    if (mask.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "CUDA masked_select: self and mask must be on the same device");
    }

    Tensor mask_temp = mask.dim() == 0 ? mask.unsqueeze(0) : mask;
    Tensor self_temp = self.dim() == 0 ? self.unsqueeze(0) : self;
    const std::vector<int64_t> select_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self_temp.shape()),
        static_cast<std::vector<int64_t>>(mask_temp.shape()));
    Tensor mask_c = mask_temp.expand(select_shape).contiguous();
    Tensor self_c = self_temp.expand(select_shape).contiguous();
    const int64_t n = self_c.numel();
    if (n == 0) return Tensor::empty({0}, self.dtype(), self.device());
    TP_CHECK(n <= static_cast<int64_t>(std::numeric_limits<int>::max()),
             "CUDA masked_select: input is too large for device scan");

    const cudaStream_t stream = getCurrentCUDAStream().stream();
    // The selection compacts the flat positions of the set mask entries; the
    // counting iterator supplies the candidate positions in order, so the
    // output keeps the row-major order without a flag or prefix array.
    Tensor selected = Tensor::empty({n}, DType::Int32, self.device());
    Tensor num_selected = Tensor::zeros({1}, DType::Int64, self.device());
    thrust::counting_iterator<int32_t> counting(0);
    size_t select_bytes = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(
        nullptr, select_bytes, counting, mask_c.data_ptr<bool>(),
        selected.data_ptr<int32_t>(), num_selected.data_ptr<int64_t>(),
        static_cast<int>(n), stream));
    Tensor select_storage = Tensor::empty(
        {static_cast<int64_t>(select_bytes == 0 ? 1 : select_bytes)},
        DType::UInt8, self.device());
    CUDA_CHECK(cub::DeviceSelect::Flagged(
        select_storage.data_ptr(), select_bytes, counting,
        mask_c.data_ptr<bool>(), selected.data_ptr<int32_t>(),
        num_selected.data_ptr<int64_t>(), static_cast<int>(n), stream));

    // The gather covers the whole input while the count is still only on the
    // device; every launch is issued before the host reads the count back, so
    // all of the device work shares one wait and the host only has metadata
    // left to do afterwards.
    Tensor gathered = Tensor::empty({n}, self.dtype(), self.device());
    const int kSelectBlock = 256;
    const unsigned select_blocks = static_cast<unsigned>(std::min<int64_t>(
        (n + kSelectBlock - 1) / kSelectBlock, 1048576));
#define SEL_CASE(ctype, name) \
    case DType::name: { \
        masked_select_gather_kernel<ctype, int32_t><<<select_blocks, kSelectBlock, 0, stream>>>( \
            num_selected.data_ptr<int64_t>(), self_c.data_ptr<ctype>(), \
            selected.data_ptr<int32_t>(), gathered.data_ptr<ctype>()); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(SEL_CASE)
        TENSORPLAY_FORALL_FP8_TYPES(SEL_CASE)
        case DType::ComplexHalf:
            masked_select_gather_kernel<tensorplay::complex<Half>, int32_t><<<
                select_blocks, kSelectBlock, 0, stream>>>(
                num_selected.data_ptr<int64_t>(),
                static_cast<const tensorplay::complex<Half>*>(self_c.data_ptr()),
                selected.data_ptr<int32_t>(),
                static_cast<tensorplay::complex<Half>*>(gathered.data_ptr()));
            break;
        case DType::ComplexFloat:
            masked_select_gather_kernel<tensorplay::complex<float>, int32_t><<<
                select_blocks, kSelectBlock, 0, stream>>>(
                num_selected.data_ptr<int64_t>(),
                static_cast<const tensorplay::complex<float>*>(self_c.data_ptr()),
                selected.data_ptr<int32_t>(),
                static_cast<tensorplay::complex<float>*>(gathered.data_ptr()));
            break;
        case DType::ComplexDouble:
            masked_select_gather_kernel<tensorplay::complex<double>, int32_t><<<
                select_blocks, kSelectBlock, 0, stream>>>(
                num_selected.data_ptr<int64_t>(),
                static_cast<const tensorplay::complex<double>*>(self_c.data_ptr()),
                selected.data_ptr<int32_t>(),
                static_cast<tensorplay::complex<double>*>(gathered.data_ptr()));
            break;
        case DType::BComplex32:
            masked_select_gather_kernel<tensorplay::complex<BFloat16>, int32_t><<<
                select_blocks, kSelectBlock, 0, stream>>>(
                num_selected.data_ptr<int64_t>(),
                static_cast<const tensorplay::complex<BFloat16>*>(self_c.data_ptr()),
                selected.data_ptr<int32_t>(),
                static_cast<tensorplay::complex<BFloat16>*>(gathered.data_ptr()));
            break;
        default: TP_THROW(TypeError, "CUDA masked_select: unsupported dtype");
    }
#undef SEL_CASE

    int64_t count = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &count, num_selected.data_ptr<int64_t>(), sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());

    return Tensor(gathered.impl()->storage(), {count}, {1}, self.dtype(), 0);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("masked_select", masked_select_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
