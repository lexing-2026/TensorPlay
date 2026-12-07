#include "ArithmeticKernelsCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);

template <typename T>
__global__ void mul_broadcast_kernel(int64_t n, 
                                     const T* a, TensorDesc a_desc,
                                     const T* b, TensorDesc b_desc,
                                     T* y, TensorDesc y_desc) {
    using M = typename BinaryOpMath<T>::type;
    TP_CUDA_GRIDSTRIDE(i) {
        int64_t a_off = get_offset(i, a_desc, y_desc);
        int64_t b_off = get_offset(i, b_desc, y_desc);
        y[i] = static_cast<T>(static_cast<M>(a[a_off]) * static_cast<M>(b[b_off]));
    }
}

template <typename T>
__global__ void fused_mul_add_kernel_cuda_impl(int64_t n,
                                               const T* a,
                                               const T* b,
                                               const T* c,
                                               T* y) {
    using M = typename BinaryOpMath<T>::type;
    TP_CUDA_GRIDSTRIDE(i) {
        y[i] = static_cast<T>(static_cast<M>(a[i]) * static_cast<M>(b[i]) + static_cast<M>(c[i]));
    }
}

__global__ void fused_mul_add_scalar_kernel_cuda_impl(int64_t n,
                                                       const float* a,
                                                       float b,
                                                       float c,
                                                       float* y) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] * b + c;
}


Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()), static_cast<std::vector<int64_t>>(other.shape()));
    DType result_dtype = native::result_type(self, other);
    Tensor result = Tensor::empty(out_shape, result_dtype,
                                  common_result_device(self, other));
    int64_t n = result.numel();
    if (n == 0) return result;

    if (self.device().type() == DeviceType::CUDA &&
        other.device().type() == DeviceType::CUDA) {
        if (try_binary_channel_broadcast(
                self, other, result, 1.0f, BinaryMulVecOp{})) {
            return result;
        }
        Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);
        if (try_binary_vectorized(n, a, b, result, Scalar(1), BinaryMulVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        if (try_row_broadcast(n, a, b, result, Scalar(1), BinaryMulVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        switch (result_dtype) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(a, b, result, cuda::cplx::MulOp{});
                return result;
            case DType::ComplexDouble:
                run_cplx_binary<double>(a, b, result, cuda::cplx::MulOp{});
                return result;
            case DType::Bool:
                try_bool_binary_op<BoolBinOp::And>(a, b, result, result_dtype, out_shape);
                return result;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(result, self, other);
        run_binary_iter<IterMulFunctor>(iter, Scalar(1));
        CUDA_CHECK(cudaGetLastError());
    }
    return result;
}

Tensor& mul_inplace_kernel(Tensor& self, const Tensor& other) {
    int64_t n = self.numel();
    if (n == 0) return self;

    if (other.device().type() == DeviceType::CUDA) {
        Tensor b = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
        if (try_binary_vectorized(n, self, b, self, Scalar(1), BinaryMulVecOp{})) {
            return self;
        }
        if (try_row_broadcast(n, self, b, self, Scalar(1), BinaryMulVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return self;
        }
        switch (self.dtype()) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(self, b, self, cuda::cplx::MulOp{});
                return self;
            case DType::ComplexDouble:
                run_cplx_binary<double>(self, b, self, cuda::cplx::MulOp{});
                return self;
            case DType::Bool:
                try_bool_binary_op<BoolBinOp::And>(self, b, self, self.dtype(), static_cast<std::vector<int64_t>>(self.shape()));
                return self;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(self, self, other);
        run_binary_iter<IterMulFunctor>(iter, Scalar(1));
        CUDA_CHECK(cudaGetLastError());
    }
    return self;
}

Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other, const Tensor& addend) {
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        addend.dtype() == DType::Float32 && self.is_contiguous() &&
        other.is_contiguous() && addend.is_contiguous() &&
        self.shape() == other.shape() && self.shape() == addend.shape()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32, self.device());
        int64_t n = self.numel();
        if (n == 0) return result;
        dim3 grid, block;
        get_grid_block(n, grid, block);
        fused_mul_add_kernel_cuda_impl<float><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            n, self.data_ptr<float>(), other.data_ptr<float>(), addend.data_ptr<float>(),
            result.data_ptr<float>());
        CUDA_CHECK(cudaGetLastError());
        return result;
    }

    return add_kernel(mul_kernel(self, other), addend, Scalar(1));
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& addend) {
    if (self.dtype() == DType::Float32 && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32, self.device());
        const int64_t n = self.numel();
        if (n == 0) return result;
        dim3 grid, block;
        get_grid_block(n, grid, block);
        fused_mul_add_scalar_kernel_cuda_impl<<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            n, self.data_ptr<float>(), static_cast<float>(other.toDouble()),
            static_cast<float>(addend.toDouble()), result.data_ptr<float>());
        CUDA_CHECK(cudaGetLastError());
        return result;
    }

    return add_scalar_kernel(mul_scalar_kernel(self, other), addend, Scalar(1));
}


// out= entry points: the direct path writes into the caller's buffer, the
// allocating kernel is the fallback when the buffer cannot be taken.
Tensor& mul_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
    if (try_arithmetic_out<IterMulFunctor>(self, other, Scalar(1), out,
                                           native::result_type(self, other),
                                           BinaryMulVecOp{})) {
        return out;
    }
    return write_out(out, mul_kernel(self, other));
}


Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    DType result_dtype = cuda::cplx::scalar_result_dtype(self.dtype(), other);

    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), result_dtype, self.device());
    if (self.numel() == 0) return result;
    if (result_dtype == DType::Bool) {
        // Truths multiply as "and": multiplied as whole numbers, then read
        // back as whether each product is nonzero.
        result.copy_(mul_scalar_kernel(self.to(DType::Int64), other));
        return result;
    }

    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    if (result_dtype == DType::ComplexFloat || result_dtype == DType::ComplexDouble) {
        Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
        if (result_dtype == DType::ComplexFloat) {
            run_cplx_mul_scalar<float>(a_contig, other, result);
        } else {
            run_cplx_mul_scalar<double>(a_contig, other, result);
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
            TP_THROW(NotImplementedError, "CUDA mul_scalar: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(result, a, other);
    run_binary_iter<IterMulFunctor>(iter, Scalar(1));
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor& mul_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
    if (self.numel() == 0) return self;

    if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        if (!self.is_contiguous()) {
            Tensor tmp = self.contiguous();
            if (self.dtype() == DType::ComplexFloat) {
                run_cplx_mul_scalar<float>(tmp, other, tmp);
            } else {
                run_cplx_mul_scalar<double>(tmp, other, tmp);
            }
            self.copy_(tmp);
        } else if (self.dtype() == DType::ComplexFloat) {
            run_cplx_mul_scalar<float>(self, other, self);
        } else {
            run_cplx_mul_scalar<double>(self, other, self);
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
            TP_THROW(NotImplementedError, "CUDA mul_scalar_: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(self, self, other);
    run_binary_iter<IterMulFunctor>(iter, Scalar(1));
    CUDA_CHECK(cudaGetLastError());
    return self;
}


TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryMulKernels) {
    m.impl("mul.Tensor", mul_kernel);
    m.impl("mul.out", mul_out_kernel);
    m.impl("multiply.out", mul_out_kernel);
    m.impl("fused_mul_add", fused_mul_add_kernel);
    m.impl("fused_mul_add.Scalar", fused_mul_add_scalar_kernel);
    m.impl("mul_.Tensor", mul_inplace_kernel);
    m.impl("mul.Scalar", mul_scalar_kernel);
    m.impl("mul_.Scalar", mul_scalar_inplace_kernel);
}

} // namespace cuda
} // namespace tensorplay
