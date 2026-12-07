// Pointwise CUDA kernels: the clamp family over scalar and tensor bounds.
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

// clamp.Tensor: each optional bound is a broadcastable input evaluated per
// element. NaNs in the value or either present bound take precedence.
template <typename T>
void clamp_tensor_loop(TensorIterator& iter, bool has_min, bool has_max) {
    gpu_kernel(iter, [has_min, has_max] __host__ __device__(T value, T lower, T upper) -> T {
        T result = has_min && value < lower ? lower : value;
        result = has_max && upper < result ? upper : result;
        if constexpr (std::numeric_limits<T>::has_quiet_NaN) {
            if (has_max && upper != upper) result = upper;
            if (has_min && lower != lower) result = lower;
            if (value != value) result = value;
        }
        return result;
    });
}

Tensor clamp_tensor_cuda(const Tensor& self, const std::optional<Tensor>& min,
                         const std::optional<Tensor>& max);

// clamp.Tensor plan: the promoted width and the broadcast answer shape the
// allocating form produces.
static std::pair<DType, std::vector<int64_t>> clamp_tensor_plan(
        const Tensor& self, const std::optional<Tensor>& min, const std::optional<Tensor>& max) {
    DType common_dtype = self.dtype();
    if (min.has_value()) common_dtype = promoteTypes(common_dtype, min->dtype());
    if (max.has_value()) common_dtype = promoteTypes(common_dtype, max->dtype());
    if (isComplexType(common_dtype)) {
        TP_THROW(RuntimeError, "clamp is not implemented for complex tensors");
    }
    std::vector<int64_t> out_shape = static_cast<std::vector<int64_t>>(self.shape());
    if (min.has_value()) {
        out_shape = broadcast_shapes(out_shape,
            static_cast<std::vector<int64_t>>(min->shape()));
    }
    if (max.has_value()) {
        out_shape = broadcast_shapes(out_shape,
            static_cast<std::vector<int64_t>>(max->shape()));
    }
    return {common_dtype, out_shape};
}

// Destination form: the buffer already carries the planned dtype and shape.
void clamp_tensor_into_cuda(const Tensor& self, const std::optional<Tensor>& min,
                            const std::optional<Tensor>& max, Tensor& result) {
    if (result.numel() == 0) return;
    DType common_dtype = result.dtype();
    Tensor a = self.dtype() == common_dtype ? self : self.to(common_dtype);
    Tensor lo = a;
    Tensor hi = a;
    if (min.has_value()) {
        lo = min->dtype() == common_dtype ? *min : min->to(common_dtype);
    }
    if (max.has_value()) {
        hi = max->dtype() == common_dtype ? *max : max->to(common_dtype);
    }
    const bool has_min = min.has_value();
    const bool has_max = max.has_value();
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_const_input(a)
        .add_const_input(lo)
        .add_const_input(hi)
        .build();

#define CLAMP_T_CASE(ctype, name) \
    case DType::name: clamp_tensor_loop<ctype>(iter, has_min, has_max); break;
    switch (common_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(CLAMP_T_CASE)
        default: TP_THROW(NotImplementedError, "CUDA clamp.Tensor: unsupported dtype");
    }
    #undef CLAMP_T_CASE
}

Tensor clamp_tensor_cuda(const Tensor& self, const std::optional<Tensor>& min,
                         const std::optional<Tensor>& max) {
    if (!min.has_value() && !max.has_value()) {
        return self;
    }
    auto [common_dtype, out_shape] = clamp_tensor_plan(self, min, max);
    Tensor result = Tensor::empty(out_shape, common_dtype, self.device());
    clamp_tensor_into_cuda(self, min, max, result);
    return result;
}

// The bounds are read-only inputs; aliasing with self only blocks the direct
// pass when an element could be rewritten before it is read.
static bool clamp_bounds_safe(const std::optional<Tensor>& min,
                              const std::optional<Tensor>& max, const Tensor& out) {
    return (!min.has_value() || read_while_write_is_safe(*min, out)) &&
           (!max.has_value() || read_while_write_is_safe(*max, out));
}

Tensor& clamp_tensor__cuda(Tensor& self, const std::optional<Tensor>& min,
                           const std::optional<Tensor>& max) {
    NoGradGuard __tp_nograd;
    if (!min.has_value() && !max.has_value()) return self;
    auto [common_dtype, out_shape] = clamp_tensor_plan(self, min, max);
    if (common_dtype == self.dtype() && out_shape == static_cast<std::vector<int64_t>>(self.shape()) &&
        clamp_bounds_safe(min, max, self)) {
        clamp_tensor_into_cuda(self, min, max, self);
        return self;
    }
    self.copy_(clamp_tensor_cuda(self, min, max));
    return self;
}

Tensor& clamp_tensor_out_cuda(const Tensor& self, const std::optional<Tensor>& min,
                              const std::optional<Tensor>& max, Tensor& out) {
    if (!min.has_value() && !max.has_value()) return write_out(out, self);
    auto [common_dtype, out_shape] = clamp_tensor_plan(self, min, max);
    if (destination_takes(out, self.device(), common_dtype, out_shape) &&
        read_while_write_is_safe(self, out) && clamp_bounds_safe(min, max, out)) {
        clamp_tensor_into_cuda(self, min, max, out);
        return out;
    }
    return write_out(out, clamp_tensor_cuda(self, min, max));
}


Tensor clamp_kernel_cuda(const Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    clamp_kernel_into_cuda(self, result, min, max);
    return result;
}

Tensor& clamp_out_kernel_cuda(const Tensor& self, const std::optional<Scalar>& min,
                              const std::optional<Scalar>& max, Tensor& out) {
    if (destination_takes(out, self.device(), self.dtype(),
                          static_cast<std::vector<int64_t>>(self.shape())) &&
        read_while_write_is_safe(self, out)) {
        clamp_kernel_into_cuda(self, out, min, max);
        return out;
    }
    return write_out(out, clamp_kernel_cuda(self, min, max));
}

Tensor clamp_backward_kernel_cuda(const Tensor& grad_output, const Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()), grad_output.dtype(), grad_output.device());
    int64_t n = grad_output.numel();
    if (n == 0) return result;

    TensorIterator iter = TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .check_all_same_dtype(true)
        .resize_outputs(false)
        .add_output(result)
        .add_const_input(self)
        .add_const_input(grad_output)
        .build();
    const bool has_min = min.has_value();
    const bool has_max = max.has_value();

    #define CLAMP_BW_CASE(ctype, name) \
    case DType::name: { \
        ctype min_val = min.has_value() ? min->to<ctype>() : ctype(0); \
        ctype max_val = max.has_value() ? max->to<ctype>() : ctype(0); \
        gpu_kernel(iter, [=] __host__ __device__(ctype input_value, ctype grad_value) -> ctype { \
            if ((has_min && input_value < min_val) || \
                (has_max && input_value > max_val)) { \
                return ctype(0); \
            } \
            return grad_value; \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(CLAMP_BW_CASE)
        default: TP_THROW(TypeError, "CUDA clamp_backward: Unsupported dtype");
    }
    #undef CLAMP_BW_CASE
    return result;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("clamp", clamp_kernel_cuda);
    m.impl("clamp.out", clamp_out_kernel_cuda);
    m.impl("clamp_backward", clamp_backward_kernel_cuda);
    m.impl("clamp.Tensor", clamp_tensor_cuda);
    m.impl("clamp_.Tensor", clamp_tensor__cuda);
    m.impl("clamp.Tensor_out", clamp_tensor_out_cuda);
    m.impl("clip_.Tensor", clamp_tensor__cuda);
    m.impl("clip.Tensor_out", clamp_tensor_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
