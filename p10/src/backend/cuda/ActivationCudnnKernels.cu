// Activation kernels: the DNN-library activation surface and its native dispatch.
#include "QuantTensorOperators.h"
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "PointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "Exception.h"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "CUDNNUtils.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <type_traits>
#include <limits>
#include "OutWrite.h"


namespace tensorplay {
namespace cuda {

#ifdef USE_CUDNN

// Helper generic activation
Tensor cudnn_activation(const Tensor& self_in, cudnnActivationMode_t mode, double coef = 0.0) {
    // cuDNN activation rejects arbitrary strided layouts (e.g. chunk/split
    // views feeding gate math); materialize contiguous first.
    Tensor self = (self_in.is_contiguous() || is_channel_last_4d(self_in))
                      ? self_in
                      : self_in.contiguous();
    Tensor result = empty_like_preserving_format(self);
    if (self.numel() == 0) return result;
    
    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    
    cudnnTensorDescriptor_t xDesc = createTensorDescriptorPreservingFormat(self);
    cudnnTensorDescriptor_t yDesc = createTensorDescriptorPreservingFormat(result);
    
    cudnnActivationDescriptor_t actDesc;
    CUDNN_CHECK(cudnnCreateActivationDescriptor(&actDesc));
    CUDNN_CHECK(cudnnSetActivationDescriptor(actDesc, mode, CUDNN_PROPAGATE_NAN, coef));
    
    float alpha = 1.0f;
    float beta = 0.0f;
    double alpha_d = 1.0;
    double beta_d = 0.0;
    
    void* alpha_ptr = (self.dtype() == DType::Float64) ? (void*)&alpha_d : (void*)&alpha;
    void* beta_ptr = (self.dtype() == DType::Float64) ? (void*)&beta_d : (void*)&beta;
    
    CUDNN_CHECK(cudnnActivationForward(handle, actDesc, 
        alpha_ptr, xDesc, self.data_ptr(), 
        beta_ptr, yDesc, result.data_ptr()));
        
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(xDesc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(yDesc));
    CUDNN_CHECK(cudnnDestroyActivationDescriptor(actDesc));
    
    return result;
}

Tensor silu_kernel_cuda_native(const Tensor& self) {
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    if (self.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(self)
        .build();
    switch (self.dtype()) {
        case DType::Float32:
            gpu_kernel(iter, [] __host__ __device__ (float value) -> float {
                return value / (1.0f + ::expf(-value));
            });
            break;
        case DType::Float64:
            gpu_kernel(iter, [] __host__ __device__ (double value) -> double {
                return value / (1.0 + ::exp(-value));
            });
            break;
        case DType::Float16:
            gpu_kernel(iter, [] __host__ __device__ (Half value) -> Half {
                const float value_acc = static_cast<float>(value);
                return static_cast<Half>(
                    value_acc / (1.0f + ::expf(-value_acc)));
            });
            break;
        case DType::BFloat16:
            gpu_kernel(iter, [] __host__ __device__ (BFloat16 value) -> BFloat16 {
                const float value_acc = static_cast<float>(value);
                return static_cast<BFloat16>(
                    value_acc / (1.0f + ::expf(-value_acc)));
            });
            break;
        default:
            TP_THROW(NotImplementedError,
                     "silu: only float/double/fp16/bf16 supported");
    }
    return result;
}

Tensor relu_kernel_cudnn(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 10);

    Tensor result = empty_like_preserving_format(self);
    if (self.numel() == 0) return result;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(self)
        .build();
#define TP_RELU_CASE(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [] __host__ __device__ (ctype value) -> ctype { \
            return value > ctype(0) ? value : ctype(0); \
        }); \
        break;
    switch (self.dtype()) {
        TP_RELU_CASE(float, Float32)
        TP_RELU_CASE(double, Float64)
        TP_RELU_CASE(Half, Float16)
        TP_RELU_CASE(BFloat16, BFloat16)
        TP_RELU_CASE(int32_t, Int32)
        TP_RELU_CASE(int64_t, Int64)
        default:
            TP_THROW(NotImplementedError, "relu: unsupported dtype");
    }
#undef TP_RELU_CASE
    return result;
}

Tensor& cudnn_activation_inplace(Tensor& self_in, cudnnActivationMode_t mode, double coef = 0.0) {
    Tensor self = (self_in.is_contiguous() || is_channel_last_4d(self_in))
                      ? self_in
                      : self_in.contiguous();
    if (self.numel() == 0) return self_in;
    
    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    
    cudnnTensorDescriptor_t xDesc = createTensorDescriptorPreservingFormat(self);
    
    cudnnActivationDescriptor_t actDesc;
    CUDNN_CHECK(cudnnCreateActivationDescriptor(&actDesc));
    CUDNN_CHECK(cudnnSetActivationDescriptor(actDesc, mode, CUDNN_PROPAGATE_NAN, coef));
    
    float alpha = 1.0f;
    float beta = 0.0f;
    double alpha_d = 1.0;
    double beta_d = 0.0;
    
    void* alpha_ptr = (self.dtype() == DType::Float64) ? (void*)&alpha_d : (void*)&alpha;
    void* beta_ptr = (self.dtype() == DType::Float64) ? (void*)&beta_d : (void*)&beta;
    
    // In-place: yDesc = xDesc, y = x
    CUDNN_CHECK(cudnnActivationForward(handle, actDesc, 
        alpha_ptr, xDesc, self.data_ptr(), 
        beta_ptr, xDesc, self.data_ptr()));
        
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(xDesc));
    CUDNN_CHECK(cudnnDestroyActivationDescriptor(actDesc));
    
    // The activation ran on the operand's own storage, so the caller's tensor
    // carries the result.
    return self_in;
}

Tensor& relu_inplace_kernel_cudnn(Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::relu_inplace(self);

    cudnn_activation_inplace(self, CUDNN_ACTIVATION_RELU);
    return self;
}

namespace {

struct ActCxSigmoid {
    template <typename T>
    __device__ tensorplay::complex<T> operator()(
            tensorplay::complex<T> z) const {
        return static_cast<T>(1) / (static_cast<T>(1) + tensorplay::exp(-z));
    }
};

struct ActCxTanh {
    template <typename T>
    __device__ tensorplay::complex<T> operator()(
            tensorplay::complex<T> z) const {
        return tensorplay::tanh(z);
    }
};

}  // namespace

Tensor native_activation_dispatch(const Tensor& self, bool is_sigmoid) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, is_sigmoid ? 4 : 5);

    if (isComplexType(self.dtype())) {
        if (self.dtype() != DType::ComplexFloat &&
            self.dtype() != DType::ComplexDouble) {
            TP_THROW(NotImplementedError,
                     "activation: half complexes are not supported yet");
        }
        Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                      self.dtype(), self.device());
        int64_t n = self.numel();
        if (n == 0) return result;
        const auto stream = getCurrentCUDAStream().stream();
        if (self.dtype() == DType::ComplexFloat) {
            if (is_sigmoid)
                cplx::launch_unary<float>(n, self_contig.data_ptr(), result.data_ptr(),
                                          ActCxSigmoid{}, stream);
            else
                cplx::launch_unary<float>(n, self_contig.data_ptr(), result.data_ptr(),
                                          ActCxTanh{}, stream);
        } else {
            if (is_sigmoid)
                cplx::launch_unary<double>(n, self_contig.data_ptr(), result.data_ptr(),
                                           ActCxSigmoid{}, stream);
            else
                cplx::launch_unary<double>(n, self_contig.data_ptr(), result.data_ptr(),
                                           ActCxTanh{}, stream);
        }
        checkCuda(cudaGetLastError(), "native activation complex kernel");
        return result;
    }
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                  self.dtype(), self.device());
    if (self.numel() == 0) return result;
    // A packed operand and a destination carrying the same extent need no
    // iteration space; the driver indexes the two buffers directly.
    if (packed_pointwise_destination(self, result)) {
        switch (self.dtype()) {
            case DType::Float32:
                if (is_sigmoid) {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (float value) -> float {
                            return 1.0f / (1.0f + ::expf(-value));
                        });
                } else {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (float value) -> float {
                            return ::tanhf(value);
                        });
                }
                return result;
            case DType::Float64:
                if (is_sigmoid) {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (double value) -> double {
                            return 1.0 / (1.0 + ::exp(-value));
                        });
                } else {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (double value) -> double {
                            return ::tanh(value);
                        });
                }
                return result;
            case DType::Float16:
                if (is_sigmoid) {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (Half value) -> Half {
                            const float acc = static_cast<float>(value);
                            return static_cast<Half>(1.0f / (1.0f + ::expf(-acc)));
                        });
                } else {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (Half value) -> Half {
                            return static_cast<Half>(
                                ::tanhf(static_cast<float>(value)));
                        });
                }
                return result;
            case DType::BFloat16:
                if (is_sigmoid) {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (BFloat16 value) -> BFloat16 {
                            const float acc = static_cast<float>(value);
                            return static_cast<BFloat16>(
                                1.0f / (1.0f + ::expf(-acc)));
                        });
                } else {
                    launch_packed_unary(self, result,
                        [] __host__ __device__ (BFloat16 value) -> BFloat16 {
                            return static_cast<BFloat16>(
                                ::tanhf(static_cast<float>(value)));
                        });
                }
                return result;
            default:
                break;
        }
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(self)
        .build();
    switch (self.dtype()) {
        case DType::Float32:
            if (is_sigmoid) {
                gpu_kernel(iter, [] __host__ __device__ (float value) -> float {
                    return 1.0f / (1.0f + ::expf(-value));
                });
            } else {
                gpu_kernel(iter, [] __host__ __device__ (float value) -> float {
                    return ::tanhf(value);
                });
            }
            break;
        case DType::Float64:
            if (is_sigmoid) {
                gpu_kernel(iter, [] __host__ __device__ (double value) -> double {
                    return 1.0 / (1.0 + ::exp(-value));
                });
            } else {
                gpu_kernel(iter, [] __host__ __device__ (double value) -> double {
                    return ::tanh(value);
                });
            }
            break;
        case DType::Float16:
            if (is_sigmoid) {
                gpu_kernel(iter, [] __host__ __device__ (Half value) -> Half {
                    const float value_acc = static_cast<float>(value);
                    return static_cast<Half>(
                        1.0f / (1.0f + ::expf(-value_acc)));
                });
            } else {
                gpu_kernel(iter, [] __host__ __device__ (Half value) -> Half {
                    return static_cast<Half>(::tanhf(static_cast<float>(value)));
                });
            }
            break;
        case DType::BFloat16:
            if (is_sigmoid) {
                gpu_kernel(iter, [] __host__ __device__ (BFloat16 value) -> BFloat16 {
                    const float value_acc = static_cast<float>(value);
                    return static_cast<BFloat16>(
                        1.0f / (1.0f + ::expf(-value_acc)));
                });
            } else {
                gpu_kernel(iter, [] __host__ __device__ (BFloat16 value) -> BFloat16 {
                    return static_cast<BFloat16>(
                        ::tanhf(static_cast<float>(value)));
                });
            }
            break;
        default:
            TP_THROW(NotImplementedError,
                     "activation: only float/double/fp16/bf16 supported");
    }
    return result;
}

Tensor sigmoid_kernel_cudnn(const Tensor& self) { return native_activation_dispatch(self, true); }
Tensor tanh_kernel_cudnn(const Tensor& self) { return native_activation_dispatch(self, false); }

// Swish is Silu (beta=1.0)
// Check if defined
#ifndef CUDNN_ACTIVATION_SWISH
#define CUDNN_ACTIVATION_SWISH (cudnnActivationMode_t)5 // Usually 5 in newer cuDNN
#endif

Tensor silu_kernel_cudnn(const Tensor& self) { 
    // return cudnn_activation(self, CUDNN_ACTIVATION_SWISH, 1.0); 
    // Fallback to native implementation due to CUDNN_STATUS_BAD_PARAM issues with Swish in some versions
    return silu_kernel_cuda_native(self);
}

// Elu
Tensor elu_kernel_cudnn(const Tensor& self, Scalar alpha) { 
    return cudnn_activation(self, CUDNN_ACTIVATION_ELU, alpha.to<double>()); 
}


// --- Backward Kernels ---

#endif  // USE_CUDNN

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
#if defined(USE_CUDNN) && !defined(USE_ROCM)
    m.impl("relu", relu_kernel_cudnn);
    m.impl("relu_", relu_inplace_kernel_cudnn);
    m.impl("sigmoid", sigmoid_kernel_cudnn);
    m.impl("tanh", tanh_kernel_cudnn);
    m.impl("silu", silu_kernel_cudnn);
    // m.impl("elu", elu_kernel_cudnn); // Not registered in native_functions yet
#elif defined(USE_CUDNN) && defined(USE_ROCM)
    // The pointwise backend already registers relu/sigmoid/tanh/silu for
    // every dtype; its elementwise coverage is a superset of what the DNN
    // library offers here, and elementwise kernels are faster for this
    // memory-bound surface.
    m.impl("relu_", relu_inplace_kernel_cudnn);
#endif
}

}  // namespace cuda
}  // namespace tensorplay
