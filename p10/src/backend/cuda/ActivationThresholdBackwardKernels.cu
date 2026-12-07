// Activation kernels: the threshold gradient.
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

template <typename T>
inline void run_threshold_backward_iter(TensorIteratorBase& iter, T threshold) {
    gpu_kernel(iter, [threshold] __host__ __device__(T output_value, T grad_value) -> T {
        return output_value > threshold ? grad_value : T(0);
    });
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& output, const Scalar& threshold) {
    if (grad_output.numel() != output.numel()) {
        TP_THROW(RuntimeError, "threshold_backward: grad_output and output must have same size");
    }

    if (grad_output.dtype() != DType::Float32 &&
        grad_output.dtype() != DType::Float64 &&
        grad_output.dtype() != DType::Float16 &&
        grad_output.dtype() != DType::BFloat16) {
        TP_THROW(NotImplementedError,
                 "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    Tensor grad_input = Tensor::empty_like(
        grad_output, DType::Undefined, grad_output.device());
    if (grad_input.numel() == 0) return grad_input;
    Tensor output_cast = output.dtype() == grad_output.dtype()
        ? output
        : output.to(grad_output.dtype());
    TensorIterator iter = TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .check_all_same_dtype(true)
        .resize_outputs(false)
        .add_output(grad_input)
        .add_const_input(output_cast)
        .add_const_input(grad_output)
        .build();

    switch (grad_output.dtype()) {
        case DType::Float32:
            run_threshold_backward_iter<float>(iter, threshold.to<float>());
            break;
        case DType::Float64:
            run_threshold_backward_iter<double>(iter, threshold.to<double>());
            break;
        case DType::Float16:
            run_threshold_backward_iter<Half>(iter, threshold.to<Half>());
            break;
        case DType::BFloat16:
            run_threshold_backward_iter<BFloat16>(iter, threshold.to<BFloat16>());
            break;
        default:
            TP_THROW(NotImplementedError,
                     "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    return grad_input;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("threshold_backward", threshold_backward_kernel);
}

}  // namespace cuda
}  // namespace tensorplay
