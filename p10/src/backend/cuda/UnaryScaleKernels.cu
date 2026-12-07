// Unary scaling and angle helpers - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

Tensor exp2_cuda(const Tensor& self) {
    return float_math_cuda(self, HFn27{}, "exp2");
}

Tensor sinc_cuda(const Tensor& self) {
    return float_math_cuda(self, HFn28{}, "sinc");
}

Tensor deg2rad_cuda(const Tensor& self) {
    return float_math_cuda(self, HFn29{}, "deg2rad");
}

Tensor rad2deg_cuda(const Tensor& self) {
    return float_math_cuda(self, HFn30{}, "rad2deg");
}

Tensor erfinv_cuda(const Tensor& self) {
    // The functor picks the CUDA math library's inverse error function on the
    // device and the rational + Newton fallback on the host.
    return float_math_cuda(self, HFn32{}, "erfinv");
}

// out= entries: run the same bodies straight into a matching destination;
// complex inputs and destinations needing a resize or cast go back through
// the allocating form.

Tensor& exp2_out_cuda(const Tensor& self, Tensor& out) {
    return float_math_out(self, out, HFn27{}, "exp2");
}

Tensor& sinc_out_cuda(const Tensor& self, Tensor& out) {
    return float_math_out(self, out, HFn28{}, "sinc");
}

Tensor& deg2rad_out_cuda(const Tensor& self, Tensor& out) {
    return float_math_out(self, out, HFn29{}, "deg2rad");
}

Tensor& rad2deg_out_cuda(const Tensor& self, Tensor& out) {
    return float_math_out(self, out, HFn30{}, "rad2deg");
}

Tensor& erfinv_out_cuda(const Tensor& self, Tensor& out) {
    return float_math_out(self, out, HFn32{}, "erfinv");
}

Tensor logit_cuda(const Tensor& self, const std::optional<Scalar>& eps) {
    double e = eps.has_value() ? eps->toDouble() : -1.0;
    return float_math_cuda(self,
                           HFn33{e},
                           "logit");
}

Tensor& logit_out_cuda(const Tensor& self, std::optional<double> eps, Tensor& out) {
    double e = eps.value_or(-1.0);
    return float_math_out(self, out, HFn33{e}, "logit");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("exp2", exp2_cuda);
    m.impl("sinc", sinc_cuda);
    m.impl("deg2rad", deg2rad_cuda);
    m.impl("rad2deg", rad2deg_cuda);
    m.impl("erfinv", erfinv_cuda);
    m.impl("exp2.out", exp2_out_cuda);
    m.impl("sinc.out", sinc_out_cuda);
    m.impl("deg2rad.out", deg2rad_out_cuda);
    m.impl("rad2deg.out", rad2deg_out_cuda);
    m.impl("erfinv.out", erfinv_out_cuda);
    m.impl("logit", logit_cuda);
    m.impl("logit.out", logit_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
