#include "ArithmeticKernelsCommon.cuh"

namespace tensorplay {
namespace cuda {

template <typename T>
__global__ void sub_broadcast_kernel(int64_t n, 
                                     const T* a, TensorDesc a_desc,
                                     const T* b, TensorDesc b_desc,
                                     T* y, TensorDesc y_desc, typename BinaryOpMath<T>::type alpha) {
    using M = typename BinaryOpMath<T>::type;
    TP_CUDA_GRIDSTRIDE(i) {
        int64_t a_off = get_offset(i, a_desc, y_desc);
        int64_t b_off = get_offset(i, b_desc, y_desc);
        y[i] = static_cast<T>(static_cast<M>(a[a_off]) - alpha * static_cast<M>(b[b_off]));
    }
}


Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    std::vector<int64_t> out_shape = broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()), static_cast<std::vector<int64_t>>(other.shape()));
    DType result_dtype = native::result_type(self, other);
    Tensor result = Tensor::empty(out_shape, result_dtype,
                                  common_result_device(self, other));
    int64_t n = result.numel();
    if (n == 0) return result;

    if (self.device().type() == DeviceType::CUDA &&
        other.device().type() == DeviceType::CUDA) {
        if (alpha.to<double>() == 1.0 &&
            try_binary_channel_broadcast(
                self, other, result, alpha.to<float>(), BinarySubVecOp{})) {
            return result;
        }
        Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);
        if (try_binary_vectorized(n, a, b, result, alpha, BinarySubVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        if (try_row_broadcast(n, a, b, result, alpha, BinarySubVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        switch (result_dtype) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(a, b, result,
                                       cuda::cplx::SubAlphaOp<float>{s2c<float>(alpha)});
                return result;
            case DType::ComplexDouble:
                run_cplx_binary<double>(a, b, result,
                                        cuda::cplx::SubAlphaOp<double>{s2c<double>(alpha)});
                return result;
            case DType::Bool:
                TP_THROW(RuntimeError,
                         "Subtraction, the `-` operator, with two bool tensors is "
                         "not supported. Use the `^` or `logical_xor()` operator instead.");
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(result, self, other);
        run_binary_iter<IterSubFunctor>(iter, alpha);
        CUDA_CHECK(cudaGetLastError());
    }
    return result;
}

Tensor& sub_inplace_kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    int64_t n = self.numel();
    if (n == 0) return self;

    if (other.device().type() == DeviceType::CUDA) {
        if (alpha.to<double>() == 1.0 &&
            try_binary_channel_broadcast(
                self, other, self, alpha.to<float>(), BinarySubVecOp{})) {
            return self;
        }
        Tensor b = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
        if (try_binary_vectorized(n, self, b, self, alpha, BinarySubVecOp{})) {
            return self;
        }
        if (try_row_broadcast(n, self, b, self, alpha, BinarySubVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return self;
        }
        switch (self.dtype()) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(self, b, self,
                                       cuda::cplx::SubAlphaOp<float>{s2c<float>(alpha)});
                return self;
            case DType::ComplexDouble:
                run_cplx_binary<double>(self, b, self,
                                        cuda::cplx::SubAlphaOp<double>{s2c<double>(alpha)});
                return self;
            case DType::Bool:
                TP_THROW(RuntimeError,
                         "Subtraction, the `-` operator, with two bool tensors is "
                         "not supported. Use the `^` or `logical_xor()` operator instead.");
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(self, self, other);
        run_binary_iter<IterSubFunctor>(iter, alpha);
        CUDA_CHECK(cudaGetLastError());
    }
    return self;
}


Tensor& sub_out_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha,
                       Tensor& out) {
    if (alpha.to<double>() == 1.0 &&
        try_binary_channel_broadcast(
            self, other, out, alpha.to<float>(), BinarySubVecOp{})) {
        return out;
    }
    if (try_arithmetic_out<IterSubFunctor>(self, other, alpha, out,
                                           native::result_type(self, other),
                                           BinarySubVecOp{})) {
        return out;
    }
    return write_out(out, sub_kernel(self, other, alpha));
}


Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    DType result_dtype = cuda::cplx::scalar_result_dtype(
        self.dtype(), other, &alpha);

    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), result_dtype, self.device());
    if (self.numel() == 0) return result;

    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    if (result_dtype == DType::ComplexFloat || result_dtype == DType::ComplexDouble) {
        Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
        if (result_dtype == DType::ComplexFloat) {
            run_cplx_sub_scalar<float>(a_contig, other, alpha, result);
        } else {
            run_cplx_sub_scalar<double>(a_contig, other, alpha, result);
        }
        return result;
    }

    switch (result_dtype) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
        case DType::UInt8:
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            break;
        default:
            TP_THROW(NotImplementedError, "CUDA sub_scalar: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(result, a, other);
    run_binary_iter<IterSubFunctor>(iter, alpha);
    CUDA_CHECK(cudaGetLastError());
    return result;
}

// other - alpha * self.  The scalar rides in the functor at compute precision,
// so the answer costs one pass over the tensor; staging the scalar into a
// buffer of the tensor's own extent would only add two more.
Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other,
                          const Scalar& alpha) {
    const DType dt = isFloatingType(other.dtype())
                         ? (isFloatingType(self.dtype()) ? self.dtype()
                                                         : DType::Float32)
                         : self.dtype();
    const bool folded = dt == DType::Float32 || dt == DType::Float64 ||
                        dt == DType::Float16 || dt == DType::BFloat16 ||
                        dt == DType::UInt8 || dt == DType::Int8 ||
                        dt == DType::Int16 || dt == DType::Int32 ||
                        dt == DType::Int64;
    if (folded) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                      dt, self.device());
        if (self.numel() == 0) return result;
        Tensor a = (self.dtype() == dt) ? self : self.to(dt);
        Tensor scalar_tensor({}, other, Device(DeviceType::CPU));
        TensorIterator iter = TensorIteratorConfig()
            .allow_cpu_scalars(true)
            .check_all_same_dtype(false)
            .add_output(result)
            .add_input(scalar_tensor)
            .add_input(a)
            .build();
        run_binary_iter<IterSubFunctor>(iter, alpha);
        CUDA_CHECK(cudaGetLastError());
        return result;
    }
    Tensor sc = self.to(dt).contiguous();
    Tensor full = Tensor::full({}, other, dt, self.device())
                      .expand(static_cast<std::vector<int64_t>>(sc.shape()))
                      .contiguous();
    return sub_kernel(full, sc, alpha);
}

Tensor& sub_scalar_inplace_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (self.numel() == 0) return self;

    if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        if (!self.is_contiguous()) {
            Tensor tmp = self.contiguous();
            if (self.dtype() == DType::ComplexFloat) {
                run_cplx_sub_scalar<float>(tmp, other, alpha, tmp);
            } else {
                run_cplx_sub_scalar<double>(tmp, other, alpha, tmp);
            }
            self.copy_(tmp);
        } else if (self.dtype() == DType::ComplexFloat) {
            run_cplx_sub_scalar<float>(self, other, alpha, self);
        } else {
            run_cplx_sub_scalar<double>(self, other, alpha, self);
        }
        return self;
    }

    switch (self.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
        case DType::UInt8:
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            break;
        default:
            TP_THROW(NotImplementedError, "CUDA sub_scalar_: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(self, self, other);
    run_binary_iter<IterSubFunctor>(iter, alpha);
    CUDA_CHECK(cudaGetLastError());
    return self;
}


TENSORPLAY_LIBRARY_IMPL(CUDA, BinarySubKernels) {
    m.impl("sub.Tensor", sub_kernel);
    m.impl("sub.out", sub_out_kernel);
    m.impl("subtract.out", sub_out_kernel);
    m.impl("sub_.Tensor", sub_inplace_kernel);
    m.impl("sub.Scalar", sub_scalar_kernel);
    m.impl("sub_.Scalar", sub_scalar_inplace_kernel);
}

} // namespace cuda
} // namespace tensorplay
