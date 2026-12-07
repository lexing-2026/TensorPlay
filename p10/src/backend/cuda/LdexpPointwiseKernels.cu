// Pointwise CUDA kernels: multiplication by a power of two, with the
// integral pair evaluated in single precision.
#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor ldexp_cuda(const Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType common_dtype = promoteTypes(self.dtype(), other.dtype());
    // An integral result would evaluate the power of two in integer
    // arithmetic, where a negative exponent has no meaning; the product is
    // evaluated in single precision instead, which is the type an integral
    // pair promotes to.
    if (!isFloatingType(common_dtype)) {
        common_dtype = DType::Float32;
    }
    Tensor result = Tensor::empty(out_shape, common_dtype, self.device());
    const int64_t n = result.numel();
    if (n == 0) return result;
    Tensor a = self.dtype() == common_dtype ? self : self.to(common_dtype);
    Tensor b = other.dtype() == common_dtype ? other : other.to(common_dtype);
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_const_input(a)
        .add_const_input(b)
        .build();

    #define LDEXP_CASE(ctype, name) \
        case DType::name: \
            gpu_kernel(iter, [] __host__ __device__(ctype x, ctype exponent) -> ctype { \
                return ldexp_element(x, exponent); \
            }); \
            break;
    switch (common_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(LDEXP_CASE)
        default: TP_THROW(NotImplementedError, "CUDA ldexp: unsupported dtype");
    }
    #undef LDEXP_CASE
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor& ldexp__cuda(Tensor& self, const Tensor& other) {
    // The CUDA key must own the in-place form: the composite fallback
    // dereferences device pointers on the host.
    self.copy_(ldexp_cuda(self, other));
    return self;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("ldexp", ldexp_cuda);
    m.impl("ldexp_", ldexp__cuda);
}

}  // namespace cuda
}  // namespace tensorplay
