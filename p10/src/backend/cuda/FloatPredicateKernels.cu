// Floating-point predicate operators - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"

#include <cuda_runtime.h>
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

struct FloatPredFunctor {
    FloatPredOp op;
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(T x) const {
        const double d = static_cast<double>(x);
        const double inf = std::numeric_limits<double>::infinity();
        switch (op) {
            case FloatPredOp::SIGNBIT:
                return d < 0.0 || (d == 0.0 && 1.0 / d < 0.0);
            case FloatPredOp::ISFINITE:
                return d == d && d != inf && d != -inf;
            case FloatPredOp::ISINF:
                return d == inf || d == -inf;
            case FloatPredOp::ISNAN:
                return d != d;
            case FloatPredOp::ISNEGINF:
                return d == -inf;
            case FloatPredOp::ISPOSINF:
                return d == inf;
        }
        return false;
    }
};

Tensor signbit_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::SIGNBIT}, "signbit");
}

Tensor isfinite_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::ISFINITE}, "isfinite");
}

Tensor isinf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::ISINF}, "isinf");
}

Tensor isnan_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::ISNAN}, "isnan");
}

Tensor isneginf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::ISNEGINF}, "isneginf");
}

Tensor isposinf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor{FloatPredOp::ISPOSINF}, "isposinf");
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
