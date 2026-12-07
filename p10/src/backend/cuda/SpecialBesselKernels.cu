// Special unary CUDA kernels: the ordinary and spherical Bessel functions.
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

struct BesselJ0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_j0_forward(x); }
};
struct BesselJ1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_j1_forward(x); }
};
struct BesselY0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_y0_forward(x); }
};
struct BesselY1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_y1_forward(x); }
};
struct SphericalBesselJ0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return spherical_bessel_j0_forward(x); }
};

Tensor bessel_j0_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselJ0Fn{});
}
Tensor bessel_j1_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselJ1Fn{});
}
Tensor bessel_y0_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselY0Fn{});
}
Tensor bessel_y1_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselY1Fn{});
}
Tensor spherical_bessel_j0_cuda(const Tensor& self) {
    return typed_math_cuda(self, SphericalBesselJ0Fn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("bessel_j0", bessel_j0_cuda);
    m.impl("bessel_j1", bessel_j1_cuda);
    m.impl("bessel_y0", bessel_y0_cuda);
    m.impl("bessel_y1", bessel_y1_cuda);
    m.impl("spherical_bessel_j0", spherical_bessel_j0_cuda);
}

}  // namespace tensorplay::cuda
