// Bitwise not / and / or / xor operators - CUDA kernels.
#include "Tensor.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "DType.h"
#include "Utils.h"
#include "Exception.h"
#include "OutWrite.h"
#include "TypePromotion.h"
#include "TypeProperties.h"
#include "CUDALoops.cuh"

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {
namespace {

inline std::vector<int64_t> shape_of(const Tensor& t) {
    return static_cast<std::vector<int64_t>>(t.shape());
}

#define TENSORPLAY_FORALL_INT_TYPES_CUDA(_) \
    _(uint8_t, UInt8)                       \
    _(int8_t, Int8)                         \
    _(int16_t, Int16)                       \
    _(int32_t, Int32)                       \
    _(int64_t, Int64)                       \
    _(uint16_t, UInt16)                     \
    _(uint32_t, UInt32)                     \
    _(uint64_t, UInt64)

enum class BitwiseBinOp : int { AND = 0, OR = 1, XOR = 2 };

template <typename T>
struct BitwiseBinFunctor {
    BitwiseBinOp op;
    __host__ __device__ __forceinline__ T operator()(T lhs, T rhs) const {
        switch (op) {
            case BitwiseBinOp::AND: return static_cast<T>(lhs & rhs);
            case BitwiseBinOp::OR:  return static_cast<T>(lhs | rhs);
            case BitwiseBinOp::XOR: return static_cast<T>(lhs ^ rhs);
        }
        return T(0);
    }
};

template <>
struct BitwiseBinFunctor<bool> {
    BitwiseBinOp op;
    __host__ __device__ __forceinline__ bool operator()(bool lhs, bool rhs) const {
        switch (op) {
            case BitwiseBinOp::AND: return lhs && rhs;
            case BitwiseBinOp::OR:  return lhs || rhs;
            case BitwiseBinOp::XOR: return lhs != rhs;
        }
        return false;
    }
};

inline void bitwise_check_cuda(const Tensor& t, const char* name) {
    if (t.unsafeGetTensorImpl() && t.unsafeGetTensorImpl()->is_batched()) {
        TP_THROW(NotImplementedError, name,
                 " is not supported for tensors inside an active transform "
                 "(vmap/grad) layer");
    }
    DType d = t.dtype();
    if (d == DType::Bool || isIntegralType(d)) return;
    TP_THROW(TypeError, name, ": only integral and boolean types are supported");
}

inline void bitwise_scalar_check_cuda(Scalar self, const char* name) {
    if (self.isBoolean() || self.isIntegral()) return;
    TP_THROW(TypeError, name,
             ": only integral and boolean scalar operands are supported");
}

void launch_bitwise_binary_iter(TensorIterator& iter, DType dt,
                                BitwiseBinOp op, const char* name) {
    if (dt == DType::Bool) {
        gpu_kernel_with_scalars(iter, BitwiseBinFunctor<bool>{op});
        return;
    }
#define TP_BIT_BIN(ctype, name_) \
    case DType::name_: \
        gpu_kernel_with_scalars(iter, BitwiseBinFunctor<ctype>{op}); \
        break;
    switch (dt) {
        TENSORPLAY_FORALL_INT_TYPES_CUDA(TP_BIT_BIN)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BIT_BIN
}

Tensor bitwise_binary_cuda(const Tensor& a_in, const Tensor& b_in,
                           BitwiseBinOp op, const char* name) {
    bitwise_check_cuda(a_in, name);
    bitwise_check_cuda(b_in, name);
    std::vector<int64_t> out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    DType dt = native::result_type(a_in, b_in);
    if (dt != DType::Bool && !isIntegralType(dt)) {
        TP_THROW(TypeError, name, ": only integral and boolean types are supported");
    }
    Tensor ac = a_in.dtype() == dt ? a_in : a_in.to(dt);
    Tensor bc = b_in.dtype() == dt ? b_in : b_in.to(dt);
    Tensor out = Tensor::empty(out_shape, dt, a_in.device());
    if (out.numel() == 0) return out;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_input(ac)
        .add_input(bc)
        .build();
    launch_bitwise_binary_iter(iter, dt, op, name);
    return out;
}

Tensor bitwise_scalar_cuda(const Tensor& self_in, Scalar other,
                           BitwiseBinOp op, const char* name) {
    const DType dt = result_type(other, self_in.dtype());
    if (dt != self_in.dtype()) return bitwise_scalar_cuda(self_in.to(dt), other, op, name);
    bitwise_check_cuda(self_in, name);
    Tensor out = Tensor::empty(shape_of(self_in), self_in.dtype(), self_in.device());
    if (out.numel() == 0) return out;
    Tensor scalar_tensor = Tensor::full(
        {}, other, self_in.dtype(), Device(DeviceType::CPU));
    TensorIterator iter = TensorIteratorConfig()
        .allow_cpu_scalars(true)
        .check_all_same_dtype(true)
        .add_output(out)
        .add_input(self_in)
        .add_input(scalar_tensor)
        .build();
    launch_bitwise_binary_iter(iter, self_in.dtype(), op, name);
    return out;
}

Tensor& bitwise_binary_inplace_cuda(Tensor& self, const Tensor& other_in,
                                    BitwiseBinOp op, const char* name) {
    bitwise_check_cuda(self, name);
    bitwise_check_cuda(other_in, name);
    std::vector<int64_t> out_shape = broadcast_shapes(shape_of(self), shape_of(other_in));
    if (out_shape != static_cast<std::vector<int64_t>>(self.shape())) {
        TP_THROW(RuntimeError, name,
                 ": output shape must match self for in-place");
    }
    if (self.numel() == 0) return self;
    Tensor bc = other_in.dtype() == self.dtype() ? other_in : other_in.to(self.dtype());
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(self)
        .add_const_input(self)
        .add_const_input(bc)
        .build();
    launch_bitwise_binary_iter(iter, self.dtype(), op, name);
    return self;
}

void bitwise_not_into_cuda(const Tensor& self, Tensor& out) {
    if (out.numel() == 0) return;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_input(self)
        .build();
    if (self.dtype() == DType::Bool) {
        gpu_kernel(iter, [] __host__ __device__ (bool value) -> bool {
            return !value;
        });
        return;
    }
#define TP_BNOT(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [] __host__ __device__ (ctype value) -> ctype { \
            return static_cast<ctype>(~value); \
        }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_INT_TYPES_CUDA(TP_BNOT)
        default: TP_THROW(TypeError, "bitwise_not: unsupported dtype");
    }
#undef TP_BNOT
}

Tensor bitwise_not_cuda(const Tensor& self) {
    bitwise_check_cuda(self, "bitwise_not");
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    bitwise_not_into_cuda(self, out);
    return out;
}

Tensor& bitwise_assign_out_cuda(Tensor& out, const Tensor& result) {
    if (static_cast<std::vector<int64_t>>(out.shape()) ==
        static_cast<std::vector<int64_t>>(result.shape())) {
        out.copy_(result);
    } else {
        out.unsafeGetTensorImpl()->copy_metadata_from(*result.unsafeGetTensorImpl());
    }
    return out;
}

Tensor& bitwise_not_out_cuda(const Tensor& self, Tensor& out) {
    bitwise_check_cuda(self, "bitwise_not");
    if (destination_takes(out, self.device(), self.dtype(), shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        bitwise_not_into_cuda(self, out);
        return out;
    }
    return bitwise_assign_out_cuda(out, bitwise_not_cuda(self));
}

Tensor bitwise_and_tensor_cuda(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cuda(a, b, BitwiseBinOp::AND, "bitwise_and");
}
Tensor bitwise_or_tensor_cuda(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cuda(a, b, BitwiseBinOp::OR, "bitwise_or");
}
Tensor bitwise_xor_tensor_cuda(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cuda(a, b, BitwiseBinOp::XOR, "bitwise_xor");
}
Tensor bitwise_and_scalar_cuda(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cuda(a, b, BitwiseBinOp::AND, "bitwise_and");
}
Tensor bitwise_or_scalar_cuda(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cuda(a, b, BitwiseBinOp::OR, "bitwise_or");
}
Tensor bitwise_xor_scalar_cuda(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cuda(a, b, BitwiseBinOp::XOR, "bitwise_xor");
}

Tensor bitwise_and_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    bitwise_check_cuda(other, "bitwise_and");
    bitwise_scalar_check_cuda(self, "bitwise_and");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cuda(wrapped, other, BitwiseBinOp::AND, "bitwise_and");
}
Tensor bitwise_or_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    bitwise_check_cuda(other, "bitwise_or");
    bitwise_scalar_check_cuda(self, "bitwise_or");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cuda(wrapped, other, BitwiseBinOp::OR, "bitwise_or");
}
Tensor bitwise_xor_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    bitwise_check_cuda(other, "bitwise_xor");
    bitwise_scalar_check_cuda(self, "bitwise_xor");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cuda(wrapped, other, BitwiseBinOp::XOR, "bitwise_xor");
}

Tensor& bitwise_and_tensor_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_and_tensor_cuda(a, b));
}
Tensor& bitwise_or_tensor_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_or_tensor_cuda(a, b));
}
Tensor& bitwise_xor_tensor_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_xor_tensor_cuda(a, b));
}
Tensor& bitwise_and_scalar_out_cuda(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_and_scalar_cuda(a, b));
}
Tensor& bitwise_or_scalar_out_cuda(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_or_scalar_cuda(a, b));
}
Tensor& bitwise_xor_scalar_out_cuda(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_xor_scalar_cuda(a, b));
}

Tensor& iand_tensor_inplace_cuda(Tensor& self, const Tensor& other) {
    return bitwise_binary_inplace_cuda(self, other, BitwiseBinOp::AND, "__iand__");
}
Tensor& iand_scalar_inplace_cuda(Tensor& self, const Scalar& other) {
    return bitwise_and_scalar_out_cuda(self, other, self);
}
Tensor& ior_tensor_inplace_cuda(Tensor& self, const Tensor& other) {
    return bitwise_binary_inplace_cuda(self, other, BitwiseBinOp::OR, "__ior__");
}
Tensor& ior_scalar_inplace_cuda(Tensor& self, const Scalar& other) {
    return bitwise_or_scalar_out_cuda(self, other, self);
}
Tensor& ixor_tensor_inplace_cuda(Tensor& self, const Tensor& other) {
    return bitwise_binary_inplace_cuda(self, other, BitwiseBinOp::XOR, "__ixor__");
}
Tensor& ixor_scalar_inplace_cuda(Tensor& self, const Scalar& other) {
    return bitwise_xor_scalar_out_cuda(self, other, self);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryBitwiseKernels) {
    m.impl("bitwise_not", bitwise_not_cuda);
    m.impl("bitwise_not.out", bitwise_not_out_cuda);
    m.impl("bitwise_and.Tensor", bitwise_and_tensor_cuda);
    m.impl("bitwise_or.Tensor", bitwise_or_tensor_cuda);
    m.impl("bitwise_xor.Tensor", bitwise_xor_tensor_cuda);
    m.impl("bitwise_and.Scalar", bitwise_and_scalar_cuda);
    m.impl("bitwise_or.Scalar", bitwise_or_scalar_cuda);
    m.impl("bitwise_xor.Scalar", bitwise_xor_scalar_cuda);
    m.impl("bitwise_and.Scalar_Tensor", bitwise_and_scalar_tensor_cuda);
    m.impl("bitwise_or.Scalar_Tensor", bitwise_or_scalar_tensor_cuda);
    m.impl("bitwise_xor.Scalar_Tensor", bitwise_xor_scalar_tensor_cuda);
    m.impl("__iand__", iand_tensor_inplace_cuda);
    m.impl("__iand__.Tensor", iand_tensor_inplace_cuda);
    m.impl("__iand__.Scalar", iand_scalar_inplace_cuda);
    m.impl("__ior__", ior_tensor_inplace_cuda);
    m.impl("__ior__.Tensor", ior_tensor_inplace_cuda);
    m.impl("__ior__.Scalar", ior_scalar_inplace_cuda);
    m.impl("__ixor__", ixor_tensor_inplace_cuda);
    m.impl("__ixor__.Tensor", ixor_tensor_inplace_cuda);
    m.impl("__ixor__.Scalar", ixor_scalar_inplace_cuda);
    m.impl("bitwise_and.Tensor_out", bitwise_and_tensor_out_cuda);
    m.impl("bitwise_or.Tensor_out", bitwise_or_tensor_out_cuda);
    m.impl("bitwise_xor.Tensor_out", bitwise_xor_tensor_out_cuda);
    m.impl("bitwise_and.Scalar_out", bitwise_and_scalar_out_cuda);
    m.impl("bitwise_or.Scalar_out", bitwise_or_scalar_out_cuda);
    m.impl("bitwise_xor.Scalar_out", bitwise_xor_scalar_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
