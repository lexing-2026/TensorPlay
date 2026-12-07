// Pointwise CUDA kernels: true division, rounding-mode division and floor divide.
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

Tensor true_divide_tensor_cuda(const Tensor& self, const Tensor& other) {
    // The float loop only addresses real buffers, so a complex operand takes
    // the canonical division path instead.
    if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
        return div_kernel(self, other);
    }
    return binary_float_cuda(self, other,
                             HFn1{}, "true_divide");
}

Tensor true_divide_scalar_cuda(const Tensor& self, const Scalar& other) {
    // A Float32 stand-in would widen Half/BFloat16 inputs.
    const DType dt = scalar_promote(self.dtype(), other);
    return true_divide_tensor_cuda(self, Tensor::full({}, other, dt, self.device()));
}

Tensor divide_tensor_cuda(const Tensor& self, const Tensor& other) {
    return true_divide_tensor_cuda(self, other);
}

Tensor divide_scalar_cuda(const Tensor& self, const Scalar& other) {
    return true_divide_scalar_cuda(self, other);
}

// ---------------------------------------------------------------------------
// Division with an explicit rounding mode
// ---------------------------------------------------------------------------

Tensor div_rounded_core(const Tensor& a, const Tensor& b, DivRounding rounding) {
    if (rounding == DivRounding::kTrue) return true_divide_tensor_cuda(a, b);
    // Rounded division stays in the input dtype: an integral pair must come
    // back integral, which the float promotion of true division loses.
    const bool floor_mode = (rounding == DivRounding::kFloor);
    return binary_same_cuda(a, b, HFn8{floor_mode}, "div");
}

Tensor div_rounded_scalar(const Tensor& self, Scalar other, DivRounding rounding) {
    if (rounding == DivRounding::kTrue) return true_divide_scalar_cuda(self, other);
    const DType dt = scalar_promote(self.dtype(), other);
    return div_rounded_core(self.to(dt), Tensor::full({}, other, dt, self.device()),
                            rounding);
}


Tensor div_mode_tensor_cuda(const Tensor& self, const Tensor& other,
                            const std::optional<std::string>& rounding_mode) {
    return div_rounded_core(self, other, parse_div_rounding(rounding_mode));
}

Tensor div_mode_scalar_cuda(const Tensor& self, const Scalar& other,
                            const std::optional<std::string>& rounding_mode) {
    return div_rounded_scalar(self, other, parse_div_rounding(rounding_mode));
}

Tensor floor_divide_cuda(const Tensor& self, const Tensor& other) {
    return div_rounded_core(self, other, DivRounding::kFloor);
}

Tensor floor_divide_scalar_cuda(const Tensor& self, const Scalar& other) {
    return div_rounded_scalar(self, other, DivRounding::kFloor);
}

// out= entry points for the tensor-tensor spellings: the generic promoted-dtype
// and floating-compute bodies write into the caller's buffer when it already
// carries the shape and width the allocating form produces, and hand the value
// over otherwise.  The complex divide has a dedicated body, so it keeps the
// allocating kernel and copies.
Tensor& true_divide_tensor_out_cuda(const Tensor& self, const Tensor& other,
                                    Tensor& out) {
    if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
        return write_out(out, div_kernel(self, other));
    }
    return binary_float_cuda_out(self, other, out, HFn1{}, "true_divide");
}

Tensor& floor_divide_out_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    return binary_same_cuda_out(self, other, out, HFn8{true}, "floor_divide");
}

Tensor& floor_divide__cuda(Tensor& self, const Tensor& other) {
    return floor_divide_out_cuda(self, other, self);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryPointwiseKernels) {
    m.impl("true_divide.Tensor", true_divide_tensor_cuda);
    m.impl("true_divide.Scalar", true_divide_scalar_cuda);
    m.impl("true_divide.out", true_divide_tensor_out_cuda);
    m.impl("divide.Tensor", divide_tensor_cuda);
    m.impl("divide.Scalar", divide_scalar_cuda);
    m.impl("div.Tensor_mode", div_mode_tensor_cuda);
    m.impl("div.Scalar_mode", div_mode_scalar_cuda);
    m.impl("divide.Tensor_mode", div_mode_tensor_cuda);
    m.impl("divide.Scalar_mode", div_mode_scalar_cuda);
    m.impl("floor_divide", floor_divide_cuda);
    m.impl("floor_divide.Scalar", floor_divide_scalar_cuda);
    m.impl("floor_divide.out", floor_divide_out_cuda);
    m.impl("floor_divide_.Tensor", floor_divide__cuda);
}

}  // namespace cuda
}  // namespace tensorplay
