// Bitwise shift operators - CUDA kernels.
#include "Tensor.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "DType.h"
#include "Utils.h"
#include "Exception.h"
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

template <typename T>
struct BitwiseShiftFunctor {
    bool is_left;
    __host__ __device__ __forceinline__ T operator()(T value, T shift) const {
        using S = typename std::make_signed<T>::type;
        using U = typename std::make_unsigned<T>::type;
        constexpr U kBits = static_cast<U>(sizeof(T) * 8);
        const bool invalid = static_cast<S>(shift) < 0 || static_cast<U>(shift) >= kBits;
        if (is_left) {
            if (invalid) return T(0);
            return static_cast<T>(static_cast<U>(value) << static_cast<U>(shift));
        }
        if (invalid) {
            if constexpr (std::is_signed_v<T>) return value < 0 ? T(-1) : T(0);
            return T(0);
        }
        return static_cast<T>(value >> static_cast<U>(shift));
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

void launch_bitwise_shift_iter(TensorIterator& iter, DType dt,
                               bool is_left, const char* name) {
#define TP_SHIFT_BIN(ctype, name_) \
    case DType::name_: \
        gpu_kernel_with_scalars(iter, BitwiseShiftFunctor<ctype>{is_left}); \
        break;
    switch (dt) {
        TENSORPLAY_FORALL_INT_TYPES_CUDA(TP_SHIFT_BIN)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_SHIFT_BIN
}

Tensor bitwise_shift_tensor_cuda_impl(const Tensor& a_in, const Tensor& b_in,
                                      bool is_left, const char* name) {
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
    launch_bitwise_shift_iter(iter, dt, is_left, name);
    return out;
}

Tensor bitwise_shift_scalar_cuda_impl(const Tensor& a_in, Scalar other,
                                      bool is_left, const char* name) {
    const DType dt = result_type(other, a_in.dtype());
    if (dt != a_in.dtype()) return bitwise_shift_scalar_cuda_impl(a_in.to(dt), other, is_left, name);
    bitwise_check_cuda(a_in, name);
    Tensor out = Tensor::empty(shape_of(a_in), a_in.dtype(), a_in.device());
    if (out.numel() == 0) return out;
    Tensor scalar_tensor = Tensor::full(
        {}, other, a_in.dtype(), Device(DeviceType::CPU));
    TensorIterator iter = TensorIteratorConfig()
        .allow_cpu_scalars(true)
        .check_all_same_dtype(true)
        .add_output(out)
        .add_input(a_in)
        .add_input(scalar_tensor)
        .build();
    launch_bitwise_shift_iter(iter, a_in.dtype(), is_left, name);
    return out;
}

Tensor& bitwise_shift_inplace_cuda_impl(Tensor& self, const Tensor& other_in,
                                        bool is_left, const char* name) {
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
    launch_bitwise_shift_iter(iter, self.dtype(), is_left, name);
    return self;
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

Tensor bitwise_lshift_tensor_cuda(const Tensor& a, const Tensor& b) {
    return bitwise_shift_tensor_cuda_impl(a, b, true, "bitwise_left_shift");
}
Tensor bitwise_rshift_tensor_cuda(const Tensor& a, const Tensor& b) {
    return bitwise_shift_tensor_cuda_impl(a, b, false, "bitwise_right_shift");
}
Tensor bitwise_lshift_scalar_cuda(const Tensor& a, const Scalar& b) {
    return bitwise_shift_scalar_cuda_impl(a, b, true, "bitwise_left_shift");
}
Tensor bitwise_rshift_scalar_cuda(const Tensor& a, const Scalar& b) {
    return bitwise_shift_scalar_cuda_impl(a, b, false, "bitwise_right_shift");
}

Tensor bitwise_lshift_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    bitwise_check_cuda(other, "bitwise_left_shift");
    bitwise_scalar_check_cuda(self, "bitwise_left_shift");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_shift_tensor_cuda_impl(wrapped, other, true, "bitwise_left_shift");
}
Tensor bitwise_rshift_scalar_tensor_cuda(const Scalar& self, const Tensor& other) {
    bitwise_check_cuda(other, "bitwise_right_shift");
    bitwise_scalar_check_cuda(self, "bitwise_right_shift");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_shift_tensor_cuda_impl(wrapped, other, false, "bitwise_right_shift");
}

Tensor& bitwise_lshift_tensor_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_lshift_tensor_cuda(a, b));
}
Tensor& bitwise_rshift_tensor_out_cuda(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_rshift_tensor_cuda(a, b));
}
Tensor& bitwise_lshift_scalar_out_cuda(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_lshift_scalar_cuda(a, b));
}
Tensor& bitwise_rshift_scalar_out_cuda(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cuda(out, bitwise_rshift_scalar_cuda(a, b));
}

Tensor& ilshift_tensor_inplace_cuda(Tensor& self, const Tensor& other) {
    return bitwise_shift_inplace_cuda_impl(self, other, true, "__ilshift__");
}
Tensor& ilshift_scalar_inplace_cuda(Tensor& self, const Scalar& other) {
    return bitwise_lshift_scalar_out_cuda(self, other, self);
}
Tensor& irshift_tensor_inplace_cuda(Tensor& self, const Tensor& other) {
    return bitwise_shift_inplace_cuda_impl(self, other, false, "__irshift__");
}
Tensor& irshift_scalar_inplace_cuda(Tensor& self, const Scalar& other) {
    return bitwise_rshift_scalar_out_cuda(self, other, self);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryShiftKernels) {
    m.impl("bitwise_left_shift.Tensor", bitwise_lshift_tensor_cuda);
    m.impl("bitwise_right_shift.Tensor", bitwise_rshift_tensor_cuda);
    m.impl("bitwise_left_shift.Tensor_Scalar", bitwise_lshift_scalar_cuda);
    m.impl("bitwise_right_shift.Tensor_Scalar", bitwise_rshift_scalar_cuda);
    m.impl("bitwise_left_shift.Scalar_Tensor", bitwise_lshift_scalar_tensor_cuda);
    m.impl("bitwise_right_shift.Scalar_Tensor", bitwise_rshift_scalar_tensor_cuda);
    m.impl("__ilshift__", ilshift_tensor_inplace_cuda);
    m.impl("__ilshift__.Tensor", ilshift_tensor_inplace_cuda);
    m.impl("__ilshift__.Scalar", ilshift_scalar_inplace_cuda);
    m.impl("__irshift__", irshift_tensor_inplace_cuda);
    m.impl("__irshift__.Tensor", irshift_tensor_inplace_cuda);
    m.impl("__irshift__.Scalar", irshift_scalar_inplace_cuda);
    m.impl("bitwise_left_shift.Tensor_out", bitwise_lshift_tensor_out_cuda);
    m.impl("bitwise_right_shift.Tensor_out", bitwise_rshift_tensor_out_cuda);
    m.impl("bitwise_left_shift.Tensor_Scalar_out", bitwise_lshift_scalar_out_cuda);
    m.impl("bitwise_right_shift.Tensor_Scalar_out", bitwise_rshift_scalar_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
