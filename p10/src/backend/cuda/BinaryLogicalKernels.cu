// Logical connective operators - CUDA kernels.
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

enum class LogicalBinaryOp : int { AND = 0, OR = 1, XOR = 2 };

struct LogicalNotBoolFn {
    __host__ __device__ __forceinline__ bool operator()(bool x) const {
        return !x;
    }
};

struct LogicalNotDtypeFn {
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(T value) const {
        return value == T(0) ? T(1) : T(0);
    }
};

struct LogicalBinaryBoolFn {
    LogicalBinaryOp op;
    __host__ __device__ __forceinline__ bool operator()(bool a, bool b) const {
        switch (op) {
            case LogicalBinaryOp::AND: return a && b;
            case LogicalBinaryOp::OR:  return a || b;
            case LogicalBinaryOp::XOR: return a != b;
        }
        return false;
    }
};

struct LogicalBinaryDtypeFn {
    LogicalBinaryOp op;
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(T a, T b) const {
        const bool ta = (a != T(0));
        const bool tb = (b != T(0));
        bool truth = false;
        switch (op) {
            case LogicalBinaryOp::AND: truth = ta && tb; break;
            case LogicalBinaryOp::OR:  truth = ta || tb; break;
            case LogicalBinaryOp::XOR: truth = ta != tb; break;
        }
        return truth ? T(1) : T(0);
    }
};

Tensor logical_not_cuda(const Tensor& self) {
    return logical_unary_cuda(self, LogicalNotBoolFn{}, "logical_not");
}

Tensor& logical_not_out_cuda(const Tensor& self, Tensor& out) {
    return logical_unary_out(self, out, LogicalNotBoolFn{}, "logical_not");
}

Tensor& logical_not__cuda(Tensor& self) {
    dtype_unary_into(self, self, LogicalNotDtypeFn{}, "logical_not_");
    return self;
}

Tensor& logical_binary_dtype_into(Tensor& self, const Tensor& other,
                                  LogicalBinaryOp op, const char* name) {
    if (self.numel() == 0) return self;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(self)
        .add_const_input(self)
        .add_const_input(other)
        .build();
    const LogicalBinaryDtypeFn f{op};
#define TP_LOGICAL_BIN_INPLACE(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [f] __host__ __device__(ctype a, ctype b) -> ctype { \
            return f(a, b); \
        }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_BIN_INPLACE)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_LOGICAL_BIN_INPLACE
    CUDA_CHECK(cudaGetLastError());
    return self;
}

Tensor& logical_and__cuda(Tensor& self, const Tensor& other) {
    const Tensor& rhs = other.dtype() != self.dtype() ? other.to(self.dtype()) : other;
    return logical_binary_dtype_into(self, rhs, LogicalBinaryOp::AND, "logical_and_");
}

Tensor& logical_or__cuda(Tensor& self, const Tensor& other) {
    const Tensor& rhs = other.dtype() != self.dtype() ? other.to(self.dtype()) : other;
    return logical_binary_dtype_into(self, rhs, LogicalBinaryOp::OR, "logical_or_");
}

Tensor& logical_xor__cuda(Tensor& self, const Tensor& other) {
    const Tensor& rhs = other.dtype() != self.dtype() ? other.to(self.dtype()) : other;
    return logical_binary_dtype_into(self, rhs, LogicalBinaryOp::XOR, "logical_xor_");
}

Tensor logical_and_cuda(const Tensor& a, const Tensor& b) {
    return logical_binary_cuda(a, b, LogicalBinaryBoolFn{LogicalBinaryOp::AND}, "logical_and");
}

Tensor logical_or_cuda(const Tensor& a, const Tensor& b) {
    return logical_binary_cuda(a, b, LogicalBinaryBoolFn{LogicalBinaryOp::OR}, "logical_or");
}

Tensor logical_xor_cuda(const Tensor& a, const Tensor& b) {
    return logical_binary_cuda(a, b, LogicalBinaryBoolFn{LogicalBinaryOp::XOR}, "logical_xor");
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryLogicalKernels) {
    m.impl("logical_not", logical_not_cuda);
    m.impl("logical_not.out", logical_not_out_cuda);
    m.impl("logical_not_", logical_not__cuda);
    m.impl("logical_and", logical_and_cuda);
    m.impl("logical_or", logical_or_cuda);
    m.impl("logical_xor", logical_xor_cuda);
    m.impl("logical_and_", logical_and__cuda);
    m.impl("logical_or_", logical_or__cuda);
    m.impl("logical_xor_", logical_xor__cuda);
}

} // namespace cuda
} // namespace tensorplay
