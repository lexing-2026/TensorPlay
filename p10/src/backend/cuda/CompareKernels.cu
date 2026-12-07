// Comparison operators - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"

#include <cuda_runtime.h>

namespace tensorplay {
namespace cuda {
namespace {

enum class CompareOp : int { GT = 0, GE = 1, LT = 2, LE = 3, NE = 4 };

struct CompareOpFunctor {
    CompareOp op;
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(T x, T y) const {
        switch (op) {
            case CompareOp::GT: return x > y;
            case CompareOp::GE: return x >= y;
            case CompareOp::LT: return x < y;
            case CompareOp::LE: return x <= y;
            case CompareOp::NE: return x != y;
        }
        return false;
    }
};

Tensor greater_cuda(const Tensor& a, const Tensor& b) {
    return binary_bool_cuda(a, b, CompareOpFunctor{CompareOp::GT}, "greater");
}

Tensor greater_equal_cuda(const Tensor& a, const Tensor& b) {
    return binary_bool_cuda(a, b, CompareOpFunctor{CompareOp::GE}, "greater_equal");
}

Tensor less_cuda(const Tensor& a, const Tensor& b) {
    return binary_bool_cuda(a, b, CompareOpFunctor{CompareOp::LT}, "less");
}

Tensor less_equal_cuda(const Tensor& a, const Tensor& b) {
    return binary_bool_cuda(a, b, CompareOpFunctor{CompareOp::LE}, "less_equal");
}

Tensor not_equal_cuda(const Tensor& a, const Tensor& b) {
    return binary_bool_cuda(a, b, CompareOpFunctor{CompareOp::NE}, "not_equal");
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, CompareKernels) {
    m.impl("greater", greater_cuda);
    m.impl("greater_equal", greater_equal_cuda);
    m.impl("less", less_cuda);
    m.impl("less_equal", less_equal_cuda);
    m.impl("not_equal", not_equal_cuda);
}

} // namespace cuda
} // namespace tensorplay
