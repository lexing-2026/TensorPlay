// Floating-point predicate operators - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <limits>

namespace tensorplay {
namespace cuda {
namespace {

enum class FloatPredOp : int {
    SIGNBIT = 0,
    ISFINITE = 1,
    ISINF = 2,
    ISNAN = 3,
    ISNEGINF = 4,
    ISPOSINF = 5,
};

// The predicate is a compile-time parameter so each instantiation carries a
// single branch instead of the full switch.
template <FloatPredOp Op>
struct FloatPredFunctor {
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(T x) const {
        const double d = static_cast<double>(x);
        const double inf = std::numeric_limits<double>::infinity();
        if constexpr (Op == FloatPredOp::SIGNBIT) {
            return ::signbit(d) != 0;
        } else if constexpr (Op == FloatPredOp::ISFINITE) {
            return d == d && d != inf && d != -inf;
        } else if constexpr (Op == FloatPredOp::ISINF) {
            return d == inf || d == -inf;
        } else if constexpr (Op == FloatPredOp::ISNAN) {
            return d != d;
        } else if constexpr (Op == FloatPredOp::ISNEGINF) {
            return d == -inf;
        } else {
            return d == inf;
        }
    }
};

Tensor signbit_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::SIGNBIT>{}, "signbit");
}

Tensor isfinite_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISFINITE>{}, "isfinite");
}

Tensor isinf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISINF>{}, "isinf");
}

Tensor isnan_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISNAN>{}, "isnan");
}

Tensor isneginf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISNEGINF>{}, "isneginf");
}

Tensor isposinf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISPOSINF>{}, "isposinf");
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, FloatPredicateKernels) {
    m.impl("signbit", signbit_cuda);
    m.impl("isfinite", isfinite_cuda);
    m.impl("isinf", isinf_cuda);
    m.impl("isnan", isnan_cuda);
    m.impl("isneginf", isneginf_cuda);
    m.impl("isposinf", isposinf_cuda);
}

} // namespace cuda
} // namespace tensorplay
