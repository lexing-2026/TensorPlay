// Selection (where) - CUDA kernels.
#include "ComparisonPointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

template <typename T>
void where_loop(TensorIterator& iter) {
    gpu_kernel(iter, [] __host__ __device__(bool condition, T self_value, T other_value) -> T {
        return condition ? self_value : other_value;
    });
}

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

Tensor where_cuda(const Tensor& condition, const Tensor& self, const Tensor& other) {
    if (condition.dtype() != DType::Bool) {
        TP_THROW(TypeError, "where condition must be a boolean tensor");
    }
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(condition.shape()),
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    DType common_dtype = promoteTypes(self.dtype(), other.dtype());
    Tensor result = Tensor::empty(out_shape, common_dtype, self.device());
    if (result.numel() == 0) return result;
    Tensor self_casted = self.dtype() == common_dtype ? self : self.to(common_dtype);
    Tensor other_casted = other.dtype() == common_dtype ? other : other.to(common_dtype);
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(result)
        .add_const_input(condition)
        .add_const_input(self_casted)
        .add_const_input(other_casted)
        .build();

#define WHERE_CASE(ctype, name) \
    case DType::name: where_loop<ctype>(iter); break;
    switch (common_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(WHERE_CASE)
        case DType::ComplexHalf:
            where_loop<tensorplay::complex<Half>>(iter);
            break;
        case DType::ComplexFloat:
            where_loop<tensorplay::complex<float>>(iter);
            break;
        case DType::ComplexDouble:
            where_loop<tensorplay::complex<double>>(iter);
            break;
        case DType::BComplex32:
            where_loop<tensorplay::complex<BFloat16>>(iter);
            break;
        default: TP_THROW(NotImplementedError, "CUDA where: unsupported dtype");
    }
    #undef WHERE_CASE
    return result;
}

Tensor where_scalar_self_cuda(const Tensor& condition, const Scalar& self, const Tensor& other) {
    DType common_dtype = result_type(self, other.dtype());
    return where_cuda(condition, Tensor::full({}, self, common_dtype, other.device()), other);
}

Tensor where_scalar_other_cuda(const Tensor& condition, const Tensor& self, const Scalar& other) {
    DType common_dtype = result_type(other, self.dtype());
    return where_cuda(condition, self, Tensor::full({}, other, common_dtype, self.device()));
}

static DType where_scalar_dtype(const Scalar& self, const Scalar& other) {
    if (self.isComplex() || other.isComplex()) {
        return promoteTypes(self.dtype(), other.dtype());
    }
    if (self.isFloatingPoint() || other.isFloatingPoint()) {
        return self.dtype() == DType::Float64 || other.dtype() == DType::Float64
            ? DType::Float64 : DType::Float32;
    }
    return DType::Int64;
}

Tensor where_scalar_scalar_cuda(const Tensor& condition, const Scalar& self, const Scalar& other) {
    DType common_dtype = where_scalar_dtype(self, other);
    return where_cuda(
        condition,
        Tensor::full({}, self, common_dtype, condition.device()),
        Tensor::full({}, other, common_dtype, condition.device()));
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("where.self", where_cuda);
    m.impl("where.ScalarSelf", where_scalar_self_cuda);
    m.impl("where.ScalarOther", where_scalar_other_cuda);
    m.impl("where.Scalar", where_scalar_scalar_cuda);
}

} // namespace cuda
} // namespace tensorplay
