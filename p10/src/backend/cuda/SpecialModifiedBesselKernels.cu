// Special unary CUDA kernels: the modified Bessel functions and their
// scaled and exponentially weighted forms.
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

struct ModifiedBesselI0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i0_forward(x); }
};
struct ModifiedBesselI1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i1_forward(x); }
};
struct ModifiedBesselK0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_k0_forward(x); }
};
struct ModifiedBesselK1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_k1_forward(x); }
};
struct ScaledModifiedBesselK0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return scaled_modified_bessel_k0_forward(x); }
};
struct ScaledModifiedBesselK1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return scaled_modified_bessel_k1_forward(x); }
};
struct I0eFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_i0e(x); }
};
struct I1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i1_forward(x); }
};
struct I1eFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_i1e(x); }
};

Tensor modified_bessel_i0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselI0Fn{});
}
Tensor modified_bessel_i1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselI1Fn{});
}
Tensor modified_bessel_k0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselK0Fn{});
}
Tensor modified_bessel_k1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselK1Fn{});
}
Tensor scaled_modified_bessel_k0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ScaledModifiedBesselK0Fn{});
}
Tensor scaled_modified_bessel_k1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ScaledModifiedBesselK1Fn{});
}
Tensor i0e_cuda(const Tensor& self) {
    return typed_math_cuda(self, I0eFn{});
}
Tensor i1_cuda(const Tensor& self) {
    return typed_math_cuda(self, I1Fn{});
}
Tensor i1e_cuda(const Tensor& self) {
    return typed_math_cuda(self, I1eFn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("modified_bessel_i0", modified_bessel_i0_cuda);
    m.impl("modified_bessel_i1", modified_bessel_i1_cuda);
    m.impl("modified_bessel_k0", modified_bessel_k0_cuda);
    m.impl("modified_bessel_k1", modified_bessel_k1_cuda);
    m.impl("scaled_modified_bessel_k0", scaled_modified_bessel_k0_cuda);
    m.impl("scaled_modified_bessel_k1", scaled_modified_bessel_k1_cuda);
    m.impl("i0e", i0e_cuda);
    m.impl("i1", i1_cuda);
    m.impl("i1e", i1e_cuda);
}

}  // namespace tensorplay::cuda
