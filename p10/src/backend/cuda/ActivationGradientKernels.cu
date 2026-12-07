// Activation kernels: the sigmoid and tanh gradients.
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

Tensor sigmoid_backward_cuda(const Tensor& grad_output, const Tensor& output) {
    return binary_same_cuda(grad_output, output,
                            HFn58{},
                            "sigmoid_backward");
}
Tensor tanh_backward_cuda(const Tensor& grad_output, const Tensor& output) {
    return binary_same_cuda(grad_output, output,
                            HFn59{},
                            "tanh_backward");
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("sigmoid_backward", sigmoid_backward_cuda);
    m.impl("tanh_backward", tanh_backward_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
