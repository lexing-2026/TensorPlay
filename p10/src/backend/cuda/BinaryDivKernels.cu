#include "ArithmeticKernelsCommon.cuh"

namespace tensorplay {
namespace cuda {

// DIV Kernel with broadcasting
template <typename T>
__global__ void div_broadcast_kernel(int64_t n, 
                                     const T* a, TensorDesc a_desc,
                                     const T* b, TensorDesc b_desc,
                                     T* y, TensorDesc y_desc) {
    using M = typename BinaryOpMath<T>::type;
    TP_CUDA_GRIDSTRIDE(i) {
        int64_t a_off = get_offset(i, a_desc, y_desc);
        int64_t b_off = get_offset(i, b_desc, y_desc);
        y[i] = static_cast<T>(static_cast<M>(a[a_off]) / static_cast<M>(b[b_off]));
    }
}


Tensor div_kernel(const Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()), static_cast<std::vector<int64_t>>(other.shape()));
    DType result_dtype = native::result_type(self, other);
    if (isIntegralType(result_dtype)) result_dtype = DType::Float32; // Div promotes to float

    Tensor result = Tensor::empty(out_shape, result_dtype,
                                  common_result_device(self, other));
    int64_t n = result.numel();
    if (n == 0) return result;

    if (self.device().type() == DeviceType::CUDA &&
        other.device().type() == DeviceType::CUDA) {
        if (try_binary_channel_broadcast(
                self, other, result, 1.0f, BinaryDivVecOp{})) {
            return result;
        }
        Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);
        if (try_binary_vectorized(n, a, b, result, Scalar(1), BinaryDivVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        if (try_row_broadcast(n, a, b, result, Scalar(1), BinaryDivVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        switch (result_dtype) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(a, b, result, cuda::cplx::DivOp{});
                return result;
            case DType::ComplexDouble:
                run_cplx_binary<double>(a, b, result, cuda::cplx::DivOp{});
                return result;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(result, self, other);
        run_binary_iter<IterDivFunctor>(iter, Scalar(1));
        CUDA_CHECK(cudaGetLastError());
    }
    return result;
}


Tensor& div_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
    DType result_dtype = native::result_type(self, other);
    if (isIntegralType(result_dtype)) result_dtype = DType::Float32;  // Div promotes to float
    if (try_binary_channel_broadcast(self, other, out, 1.0f, BinaryDivVecOp{})) {
        return out;
    }
    if (try_arithmetic_out<IterDivFunctor>(self, other, Scalar(1), out, result_dtype,
                                           BinaryDivVecOp{})) {
        return out;
    }
    return write_out(out, div_kernel(self, other));
}

Tensor& div_inplace_kernel(Tensor& self, const Tensor& other) {
    int64_t n = self.numel();
    if (n == 0) return self;

    if (other.device().type() == DeviceType::CUDA) {
        if (try_binary_channel_broadcast(
                self, other, self, 1.0f, BinaryDivVecOp{})) {
            return self;
        }
        Tensor b = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
        if (try_binary_vectorized(n, self, b, self, Scalar(1), BinaryDivVecOp{})) {
            return self;
        }
        if (try_row_broadcast(n, self, b, self, Scalar(1), BinaryDivVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return self;
        }
        switch (self.dtype()) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(self, b, self, cuda::cplx::DivOp{});
                return self;
            case DType::ComplexDouble:
                run_cplx_binary<double>(self, b, self, cuda::cplx::DivOp{});
                return self;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(self, self, other);
        run_binary_iter<IterDivFunctor>(iter, Scalar(1));
        CUDA_CHECK(cudaGetLastError());
    }
    return self;
}


Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    DType result_dtype = self.dtype();
    // True division promotes integral tensors to Float32 (ComplexFloat for a
    if (!isFloatingOrComplexType(result_dtype)) {
        result_dtype = other.isComplex() ? globalContext().defaultComplexDType()
                                         : globalContext().defaultDType();
    } else if (!isComplexType(result_dtype) && other.isComplex()) {
        result_dtype = promoteTypes(toComplexType(result_dtype), other.dtype());
    }

    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), result_dtype, self.device());
    if (self.numel() == 0) return result;

    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    if (result_dtype == DType::ComplexFloat || result_dtype == DType::ComplexDouble) {
        Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
        if (result_dtype == DType::ComplexFloat) {
            run_cplx_div_scalar<float>(a_contig, other, result);
        } else {
            run_cplx_div_scalar<double>(a_contig, other, result);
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
            TP_THROW(NotImplementedError, "CUDA div_scalar: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(result, a, other);
    run_binary_iter<IterDivFunctor>(iter, Scalar(1));
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor& div_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
    if (self.numel() == 0) return self;

    if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        if (!self.is_contiguous()) {
            Tensor tmp = self.contiguous();
            if (self.dtype() == DType::ComplexFloat) {
                run_cplx_div_scalar<float>(tmp, other, tmp);
            } else {
                run_cplx_div_scalar<double>(tmp, other, tmp);
            }
            self.copy_(tmp);
        } else if (self.dtype() == DType::ComplexFloat) {
            run_cplx_div_scalar<float>(self, other, self);
        } else {
            run_cplx_div_scalar<double>(self, other, self);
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
            TP_THROW(NotImplementedError, "CUDA div_scalar_: unsupported dtype");
    }
    TensorIterator iter = make_scalar_iter(self, self, other);
    run_binary_iter<IterDivFunctor>(iter, Scalar(1));
    CUDA_CHECK(cudaGetLastError());
    return self;
}



TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryDivKernels) {
    m.impl("div.Tensor", div_kernel);
    m.impl("div.out", div_out_kernel);
    m.impl("divide.out", div_out_kernel);
    m.impl("div_.Tensor", div_inplace_kernel);
    m.impl("div.Scalar", div_scalar_kernel);
    m.impl("div_.Scalar", div_scalar_inplace_kernel);
}

} // namespace cuda
} // namespace tensorplay
