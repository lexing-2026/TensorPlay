// Unary Heaviside step and logit gradient - CUDA kernels.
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

Tensor heaviside_apply(const Tensor& a, const Tensor& values, const Tensor& out) {
    TP_CHECK_NOT_IMPLEMENTED(
        !isComplexType(a.dtype()) && !isComplexType(values.dtype()) &&
            (!out.defined() || !isComplexType(out.dtype())),
        "heaviside does not support complex tensors");
    TP_CHECK(a.dtype() == values.dtype() && (!out.defined() || out.dtype() == a.dtype()),
             "heaviside requires all tensors to have the same dtype");
    auto iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .allow_cpu_scalars(true)
        .add_output(out)
        .add_const_input(a)
        .add_const_input(values)
        .build();
    if (iter.numel() == 0) return iter.output();
#define TP_HEAVISIDE(ctype, name) \
    case DType::name: \
        gpu_kernel_with_scalars(iter, [] __host__ __device__(ctype x, ctype value) -> ctype { \
            const auto zero = static_cast<ctype>(0); \
            return x == zero ? value : static_cast<ctype>(x > zero); \
        }); \
        break;
    switch (a.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_HEAVISIDE)
        default: TP_THROW(TypeError, "heaviside: unsupported dtype");
    }
#undef TP_HEAVISIDE
    CUDA_CHECK(cudaGetLastError());
    return iter.output();
}

Tensor heaviside_cuda(const Tensor& a, const Tensor& values) {
    return heaviside_apply(a, values, Tensor());
}

Tensor& heaviside_out_cuda(const Tensor& a, const Tensor& values, Tensor& out) {
    out = heaviside_apply(a, values, out);
    return out;
}

// ===========================================================================
// Clamp family
// ===========================================================================

Tensor logit_backward_cuda(const Tensor& grad_output, const Tensor& self, const std::optional<Scalar>& eps) {
    double e = eps.has_value() ? eps->toDouble() : -1.0;
    return binary_same_cuda(grad_output, self,
                            HFn60{e},
                            "logit_backward");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("heaviside", heaviside_cuda);
    m.impl("heaviside.out", heaviside_out_cuda);
    m.impl("logit_backward", logit_backward_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
