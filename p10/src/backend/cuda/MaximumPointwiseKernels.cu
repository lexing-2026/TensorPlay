// Pointwise CUDA kernels: element-wise maximum and minimum, which propagate
// a NaN operand instead of treating it as a comparison miss.
#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

template <bool Maximum, typename T>
__device__ inline T maximum_minimum_elem(T a, T b) {
    if (a != a) return a;
    if (b != b) return b;
    if constexpr (Maximum) {
        return a < b ? b : a;
    } else {
        return a < b ? a : b;
    }
}

template <bool Maximum>
Tensor maximum_minimum_cuda_impl(const Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType common_dtype = promoteTypes(self.dtype(), other.dtype());
    if (isComplexType(common_dtype)) {
        TP_THROW(RuntimeError, "maximum/minimum is not implemented for complex tensors");
    }
    Tensor result = Tensor::empty(out_shape, common_dtype, self.device());
    if (result.numel() == 0) return result;
    Tensor a = self.dtype() == common_dtype ? self : self.to(common_dtype);
    Tensor b = other.dtype() == common_dtype ? other : other.to(common_dtype);
    if (packed_pointwise_destination(a, b, result)) {
        #define MAXMIN_PACKED(ctype, name) \
            case DType::name: \
                launch_packed_binary(a, b, result, \
                    [] __host__ __device__(ctype lhs, ctype rhs) -> ctype { \
                        return maximum_minimum_elem<Maximum>(lhs, rhs); \
                    }); \
                return result;
        switch (common_dtype) {
            TENSORPLAY_FORALL_SCALAR_TYPES(MAXMIN_PACKED)
            default: break;
        }
        #undef MAXMIN_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(a)
        .add_input(b)
        .build();

    #define MAXMIN_CASE(ctype, name) \
        case DType::name: \
            gpu_kernel(iter, [] __host__ __device__(ctype lhs, ctype rhs) -> ctype { \
                return maximum_minimum_elem<Maximum>(lhs, rhs); \
            }); \
            break;
    switch (common_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(MAXMIN_CASE)
        default: TP_THROW(NotImplementedError, "CUDA maximum/minimum: unsupported dtype");
    }
    #undef MAXMIN_CASE
    return result;
}

Tensor maximum_cuda(const Tensor& self, const Tensor& other) {
    return maximum_minimum_cuda_impl<true>(self, other);
}

Tensor minimum_cuda(const Tensor& self, const Tensor& other) {
    return maximum_minimum_cuda_impl<false>(self, other);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("maximum", maximum_cuda);
    m.impl("minimum", minimum_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
