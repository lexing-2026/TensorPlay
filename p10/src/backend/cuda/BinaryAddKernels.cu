#include "ArithmeticKernelsCommon.cuh"

namespace tensorplay {
namespace cuda {

template <typename T>
__global__ void add_broadcast_kernel(int64_t n, 
                                     const T* a, TensorDesc a_desc,
                                     const T* b, TensorDesc b_desc,
                                     T* y, TensorDesc y_desc, typename BinaryOpMath<T>::type alpha) {
    using M = typename BinaryOpMath<T>::type;
    TP_CUDA_GRIDSTRIDE(i) {
        int64_t a_off = get_offset(i, a_desc, y_desc);
        int64_t b_off = get_offset(i, b_desc, y_desc);
        y[i] = static_cast<T>(static_cast<M>(a[a_off]) + alpha * static_cast<M>(b[b_off]));
    }
}


bool try_add_out_direct(const Tensor& self, const Tensor& other, Scalar alpha,
                        const std::vector<int64_t>& out_shape,
                        DType result_dtype, Tensor& out) {
    if (static_cast<std::vector<int64_t>>(out.shape()) != out_shape ||
        !out.is_contiguous() || has_output_alias(out, self) ||
        has_output_alias(out, other)) {
        return false;
    }

    const int64_t n = out.numel();
    if (n == 0) return true;

    dim3 grid, block;
    get_grid_block(n, grid, block);
    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);

    if (try_binary_vectorized(n, a, b, out, alpha, BinaryAddVecOp{})) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (try_row_broadcast(n, a, b, out, alpha, BinaryAddVecOp{})) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    TensorDesc a_desc = make_desc(a, out_shape.size());
    TensorDesc b_desc = make_desc(b, out_shape.size());
    TensorDesc out_desc = make_desc(out, out_shape.size());
    auto stream = getCurrentCUDAStream().stream();
    switch (result_dtype) {
        case DType::Float32:
            add_broadcast_kernel<float><<<grid, block, 0, stream>>>(
                n, a.data_ptr<float>(), a_desc, b.data_ptr<float>(), b_desc,
                out.data_ptr<float>(), out_desc, alpha.to<float>());
            break;
        case DType::Int32:
            add_broadcast_kernel<int><<<grid, block, 0, stream>>>(
                n, a.data_ptr<int>(), a_desc, b.data_ptr<int>(), b_desc,
                out.data_ptr<int>(), out_desc, alpha.to<int>());
            break;
        case DType::Int64:
            add_broadcast_kernel<int64_t><<<grid, block, 0, stream>>>(
                n, a.data_ptr<int64_t>(), a_desc, b.data_ptr<int64_t>(), b_desc,
                out.data_ptr<int64_t>(), out_desc, alpha.to<int64_t>());
            break;
        case DType::Float16:
            add_broadcast_kernel<tensorplay::Half><<<grid, block, 0, stream>>>(
                n, a.data_ptr<tensorplay::Half>(), a_desc,
                b.data_ptr<tensorplay::Half>(), b_desc,
                out.data_ptr<tensorplay::Half>(), out_desc, alpha.to<float>());
            break;
        case DType::BFloat16:
            add_broadcast_kernel<tensorplay::BFloat16><<<grid, block, 0, stream>>>(
                n, a.data_ptr<tensorplay::BFloat16>(), a_desc,
                b.data_ptr<tensorplay::BFloat16>(), b_desc,
                out.data_ptr<tensorplay::BFloat16>(), out_desc, alpha.to<float>());
            break;
        case DType::Float64:
            add_broadcast_kernel<double><<<grid, block, 0, stream>>>(
                n, a.data_ptr<double>(), a_desc, b.data_ptr<double>(), b_desc,
                out.data_ptr<double>(), out_desc, alpha.to<double>());
            break;
        case DType::ComplexFloat:
            run_cplx_binary<float>(a, b, out,
                                   cuda::cplx::AddAlphaOp<float>{s2c<float>(alpha)});
            break;
        case DType::ComplexDouble:
            run_cplx_binary<double>(a, b, out,
                                    cuda::cplx::AddAlphaOp<double>{s2c<double>(alpha)});
            break;
        case DType::Bool:
            try_bool_binary_op<BoolBinOp::Or>(a, b, out, result_dtype, out_shape);
            break;
        default:
            TP_THROW(NotImplementedError, "CUDA add: unsupported dtype");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    std::vector<int64_t> out_shape = broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()), static_cast<std::vector<int64_t>>(other.shape()));
    DType result_dtype = native::result_type(self, other);
    if (alpha.isFloatingPoint() && !isFloatingType(result_dtype)) {
        result_dtype = promoteTypes(result_dtype, DType::Float32);
    }
    Tensor result = Tensor::empty(out_shape, result_dtype,
                                  common_result_device(self, other));
    // An add of two channel-last operands stays channel-last, so the result
    // feeds the next operator in the order it already reads.
    if (is_channels_last_4d(self, out_shape) &&
        is_channels_last_4d(other, out_shape)) {
        result = empty_channels_last_4d(out_shape, result_dtype,
                                        common_result_device(self, other));
    }
    int64_t n = result.numel();
    if (n == 0) return result;

    if (self.device().type() == DeviceType::CUDA &&
        other.device().type() == DeviceType::CUDA) {
        if (alpha.to<double>() == 1.0 &&
            try_binary_channel_broadcast(
                self, other, result, alpha.to<float>(), BinaryAddVecOp{})) {
            return result;
        }
        Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);
        if (try_binary_vectorized(n, a, b, result, alpha, BinaryAddVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        if (try_row_broadcast(n, a, b, result, alpha, BinaryAddVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return result;
        }
        switch (result_dtype) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(a, b, result,
                                       cuda::cplx::AddAlphaOp<float>{s2c<float>(alpha)});
                return result;
            case DType::ComplexDouble:
                run_cplx_binary<double>(a, b, result,
                                        cuda::cplx::AddAlphaOp<double>{s2c<double>(alpha)});
                return result;
            case DType::Bool:
                try_bool_binary_op<BoolBinOp::Or>(a, b, result, result_dtype, out_shape);
                return result;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(result, self, other);
        run_binary_iter<IterAddFunctor>(iter, alpha);
        CUDA_CHECK(cudaGetLastError());
    }
    return result;
}

Tensor& add_out_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha,
                       Tensor& out) {
    if (self.device() != other.device() || self.device() != out.device()) {
        TP_THROW(DeviceMismatchError,
                 "add.out: all tensors must be on the same device");
    }
    if (GradMode::is_enabled() &&
        (self.requires_grad() || other.requires_grad() || out.requires_grad())) {
        TP_THROW(RuntimeError,
                 "add.out: functions with out arguments do not support automatic differentiation");
    }

    DType result_dtype = promoteTypes(self.dtype(), other.dtype());
    if (alpha.isFloatingPoint() && !isFloatingType(result_dtype)) {
        result_dtype = promoteTypes(result_dtype, DType::Float32);
    }
    if (out.dtype() != result_dtype) {
        TP_THROW(RuntimeError,
                 "add.out: expected output dtype ",
                 static_cast<int>(result_dtype), ", but got ",
                 static_cast<int>(out.dtype()));
    }

    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    if (alpha.to<double>() == 1.0 &&
        try_binary_channel_broadcast(
            self, other, out, alpha.to<float>(), BinaryAddVecOp{})) {
        return out;
    }
    if (try_add_out_direct(self, other, alpha, out_shape, result_dtype, out)) {
        return out;
    }

    Tensor result = add_kernel(self, other, alpha);
    if (out.shape() == result.shape()) {
        out.copy_(result);
    } else {
        out.unsafeGetTensorImpl()->copy_metadata_from(
            *result.unsafeGetTensorImpl());
    }
    return out;
}

__global__ void add_relu_same_shape_kernel(
    int64_t n, const float* self, const float* other, float* result) {
    const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = self[i] + other[i];
        result[i] = value < 0.0f ? 0.0f : value;
    }
}

// to the final output, including when the add operands broadcast.
__global__ void add_relu_broadcast_kernel(
    int64_t n,
    const float* self,
    TensorDesc self_desc,
    const float* other,
    TensorDesc other_desc,
    float* result,
    TensorDesc result_desc) {
    TP_CUDA_GRIDSTRIDE(i) {
        const int64_t self_offset = get_offset(i, self_desc, result_desc);
        const int64_t other_offset = get_offset(i, other_desc, result_desc);
        const float value = self[self_offset] + other[other_offset];
        const int64_t result_offset = get_output_offset(i, result_desc);
        result[result_offset] = value < 0.0f ? 0.0f : value;
    }
}

Tensor add_relu_cuda(const Tensor& self, const Tensor& other) {
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        self.shape() == other.shape() && self.is_contiguous() &&
        other.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32, self.device());
        const int64_t n = result.numel();
        if (n == 0) return result;
        dim3 grid, block;
        get_grid_block(n, grid, block);
        add_relu_same_shape_kernel<<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            n, self.data_ptr<float>(), other.data_ptr<float>(), result.data_ptr<float>());
        CUDA_CHECK(cudaGetLastError());
        return result;
    }

    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32) {
        const std::vector<int64_t> output_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(self.shape()),
            static_cast<std::vector<int64_t>>(other.shape()));
        const bool output_channels_last =
            is_channels_last_4d(self, output_shape) ||
            is_channels_last_4d(other, output_shape);
        Tensor result = output_channels_last
            ? empty_channels_last_4d(output_shape, DType::Float32, self.device())
            : Tensor::empty(output_shape, DType::Float32, self.device());
        const int64_t n = result.numel();
        if (n == 0) return result;
        dim3 grid, block;
        get_grid_block(n, grid, block);
        const TensorDesc self_desc = make_desc(self, output_shape.size());
        const TensorDesc other_desc = make_desc(other, output_shape.size());
        const TensorDesc result_desc = make_desc(result, output_shape.size());
        add_relu_broadcast_kernel<<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            n,
            self.data_ptr<float>(),
            self_desc,
            other.data_ptr<float>(),
            other_desc,
            result.data_ptr<float>(),
            result_desc);
        CUDA_CHECK(cudaGetLastError());
        return result;
    }

    Tensor result = add_kernel(self, other, Scalar(1));
#ifdef USE_CUDNN
    return relu_inplace_kernel_cudnn(result);
#else
    return relu_kernel_cuda(result);
#endif
}

Tensor& add_inplace_kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (other.is_sparse()) {
        return add_sparse_to_dense_cuda(self, other, alpha);
    }
    int64_t n = self.numel();
    if (n == 0) return self;

    if (other.device().type() == DeviceType::CUDA) {
        if (alpha.to<double>() == 1.0 &&
            try_binary_channel_broadcast(
                self, other, self, alpha.to<float>(), BinaryAddVecOp{})) {
            return self;
        }
        // For inplace, we cast other to self.dtype()
        Tensor b = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());

        // the out-of-place add); the broadcast machinery below is only needed
        // when shapes/strides actually differ.
        if (try_binary_vectorized(n, self, b, self, alpha, BinaryAddVecOp{})) {
            return self;
        }
        if (try_row_broadcast(n, self, b, self, alpha, BinaryAddVecOp{})) {
            CUDA_CHECK(cudaGetLastError());
            return self;
        }
        switch (self.dtype()) {
            case DType::ComplexFloat:
                run_cplx_binary<float>(self, b, self,
                                       cuda::cplx::AddAlphaOp<float>{s2c<float>(alpha)});
                return self;
            case DType::ComplexDouble:
                run_cplx_binary<double>(self, b, self,
                                        cuda::cplx::AddAlphaOp<double>{s2c<double>(alpha)});
                return self;
            case DType::Bool:
                try_bool_binary_op<BoolBinOp::Or>(self, b, self, self.dtype(), static_cast<std::vector<int64_t>>(self.shape()));
                return self;
            default:
                break;
        }
    }

    {
        TensorIterator iter = make_binary_iter(self, self, other);
        run_binary_iter<IterAddFunctor>(iter, alpha);
        CUDA_CHECK(cudaGetLastError());
    }
    return self;
}

bool add_channel_broadcast_inplace_cuda(Tensor& self, const Tensor& other) {
    return self.device().is_cuda() && other.device().is_cuda() &&
           try_binary_channel_broadcast(
               self, other, self, 1.0f, BinaryAddVecOp{});
}


Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    DType result_dtype = cuda::cplx::scalar_result_dtype(
        self.dtype(), other, &alpha);

    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), result_dtype, self.device());
    if (self.numel() == 0) return result;
    if (result_dtype == DType::Bool) {
        // Truths add as "or": summed as whole numbers, then read back as
        // whether each sum is nonzero.
        result.copy_(add_scalar_kernel(self.to(DType::Int64), other, alpha));
        return result;
    }

    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    if (result_dtype == DType::ComplexFloat || result_dtype == DType::ComplexDouble) {
        Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
        if (result_dtype == DType::ComplexFloat) {
            run_cplx_add_scalar<float>(a_contig, other, alpha, result);
        } else {
            run_cplx_add_scalar<double>(a_contig, other, alpha, result);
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
            TP_THROW(NotImplementedError, "CUDA add_scalar: unsupported dtype");
    }
    if (try_binary_value(result.numel(), a, result, alpha, other,
                         BinaryAddVecOp{})) {
        CUDA_CHECK(cudaGetLastError());
        return result;
    }
    TensorIterator iter = make_scalar_iter(result, a, other);
    run_binary_iter<IterAddFunctor>(iter, alpha);
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor& add_scalar_inplace_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (self.numel() == 0) return self;

    if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        if (!self.is_contiguous()) {
            Tensor tmp = self.contiguous();
            if (self.dtype() == DType::ComplexFloat) {
                run_cplx_add_scalar<float>(tmp, other, alpha, tmp);
            } else {
                run_cplx_add_scalar<double>(tmp, other, alpha, tmp);
            }
            self.copy_(tmp);
        } else if (self.dtype() == DType::ComplexFloat) {
            run_cplx_add_scalar<float>(self, other, alpha, self);
        } else {
            run_cplx_add_scalar<double>(self, other, alpha, self);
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
            TP_THROW(NotImplementedError, "CUDA add_scalar_: unsupported dtype");
    }
    if (try_binary_value(self.numel(), self, self, alpha, other,
                         BinaryAddVecOp{})) {
        CUDA_CHECK(cudaGetLastError());
        return self;
    }
    TensorIterator iter = make_scalar_iter(self, self, other);
    run_binary_iter<IterAddFunctor>(iter, alpha);
    CUDA_CHECK(cudaGetLastError());
    return self;
}


TENSORPLAY_LIBRARY_IMPL(CUDA, BinaryAddKernels) {
    m.impl("add.Tensor", add_kernel);
    m.impl("add.out", add_out_kernel);
    m.impl("add_relu", add_relu_cuda);
    m.impl("add_.Tensor", add_inplace_kernel);
    m.impl("add.Scalar", add_scalar_kernel);
    m.impl("add_.Scalar", add_scalar_inplace_kernel);
}

} // namespace cuda
} // namespace tensorplay
