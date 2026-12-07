// Special unary CUDA kernels: the Gaussian distribution functions and the
// entropy term.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>

namespace tensorplay::cuda {
namespace {

using special_detail::typed_math_cuda;
using tensorplay::special_math::airy_ai_forward;
using tensorplay::special_math::bessel_j0_forward;
using tensorplay::special_math::bessel_j1_forward;
using tensorplay::special_math::bessel_y0_forward;
using tensorplay::special_math::bessel_y1_forward;
using tensorplay::special_math::calc_entr;
using tensorplay::special_math::calc_erfcx;
using tensorplay::special_math::calc_i0e;
using tensorplay::special_math::calc_i1e;
using tensorplay::special_math::calc_log_ndtr;
using tensorplay::special_math::calc_ndtr;
using tensorplay::special_math::calc_ndtri;
using tensorplay::special_math::calc_polygamma;
using tensorplay::special_math::modified_bessel_i0_forward;
using tensorplay::special_math::modified_bessel_i1_forward;
using tensorplay::special_math::modified_bessel_k0_forward;
using tensorplay::special_math::modified_bessel_k1_forward;
using tensorplay::special_math::scaled_modified_bessel_k0_forward;
using tensorplay::special_math::scaled_modified_bessel_k1_forward;
using tensorplay::special_math::spherical_bessel_j0_forward;

struct ErfcxFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_erfcx(x); }
    // Single precision answers through the device erfcx: the shared rational
    // walks its coefficients in the wide type, which costs more than the
    // element pass it feeds.
    __device__ float operator()(float x) const {
#ifdef __CUDA_ARCH__
        return ::erfcxf(x);
#else
        return calc_erfcx(x);
#endif
    }
};
struct NdtrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_ndtr(x); }
};
struct NdtriFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_ndtri(x); }
};
struct LogNdtrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_log_ndtr(x); }
    // The same split as the wide form, with the single-precision device
    // functions for both tails; the far left keeps its relative digits
    // because erfcx is evaluated before the square is subtracted.
    __device__ float operator()(float x) const {
#ifdef __CUDA_ARCH__
        const float t = x * 0.70710678118654752440f;
        if (x < -1.0f) {
            return ::logf(::erfcxf(-t) * 0.5f) - t * t;
        }
        return ::log1pf(-::erfcf(t) * 0.5f);
#else
        return calc_log_ndtr(x);
#endif
    }
};
struct EntrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_entr(x); }
};

Tensor erfcx_cuda(const Tensor& self) {
    return typed_math_cuda(self, ErfcxFn{});
}
Tensor ndtr_cuda(const Tensor& self) {
    return typed_math_cuda(self, NdtrFn{});
}
Tensor ndtri_cuda(const Tensor& self) {
    return typed_math_cuda(self, NdtriFn{});
}
Tensor log_ndtr_cuda(const Tensor& self) {
    return typed_math_cuda(self, LogNdtrFn{});
}
Tensor entr_cuda(const Tensor& self) {
    return typed_math_cuda(self, EntrFn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("erfcx", erfcx_cuda);
    m.impl("ndtr", ndtr_cuda);
    m.impl("ndtri", ndtri_cuda);
    m.impl("log_ndtr", log_ndtr_cuda);
    m.impl("entr", entr_cuda);
}

}  // namespace tensorplay::cuda
