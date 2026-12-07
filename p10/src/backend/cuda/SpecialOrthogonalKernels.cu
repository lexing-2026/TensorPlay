// Special binary CUDA kernels: the Hermite, Laguerre and Legendre
// polynomials.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>
#include "OutWrite.h"

namespace tensorplay::cuda {
namespace {

using special_detail::binary_float_cuda;
using special_detail::shape_of;
using special_detail::typed_binary_cuda;
using special_detail::TypedMathBinary;
using tensorplay::special_math::calc_xlog1py;
using tensorplay::special_math::calc_xlogy;
using tensorplay::special_math::chebyshev_polynomial_t_forward;
using tensorplay::special_math::chebyshev_polynomial_u_forward;
using tensorplay::special_math::chebyshev_polynomial_v_forward;
using tensorplay::special_math::chebyshev_polynomial_w_forward;
using tensorplay::special_math::hermite_polynomial_h_forward;
using tensorplay::special_math::hermite_polynomial_he_forward;
using tensorplay::special_math::laguerre_polynomial_l_forward;
using tensorplay::special_math::legendre_polynomial_p_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_t_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_u_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_v_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_w_forward;
using tensorplay::special_math::zeta;
using tensorplay::special_math::zeta_scalar;

Tensor hermite_polynomial_h_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, [] __host__ __device__ (double a, double b) {
        return hermite_polynomial_h_forward(a, b);
    }, "hermite_polynomial_h");
}
Tensor hermite_polynomial_he_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, [] __host__ __device__ (double a, double b) {
        return hermite_polynomial_he_forward(a, b);
    }, "hermite_polynomial_he");
}
Tensor laguerre_polynomial_l_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, [] __host__ __device__ (double a, double b) {
        return laguerre_polynomial_l_forward(a, b);
    }, "laguerre_polynomial_l");
}
Tensor legendre_polynomial_p_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, [] __host__ __device__ (double a, double b) {
        return legendre_polynomial_p_forward(a, b);
    }, "legendre_polynomial_p");
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialBinaryKernels) {
    m.impl("hermite_polynomial_h", hermite_polynomial_h_cuda);
    m.impl("hermite_polynomial_he", hermite_polynomial_he_cuda);
    m.impl("laguerre_polynomial_l", laguerre_polynomial_l_cuda);
    m.impl("legendre_polynomial_p", legendre_polynomial_p_cuda);
}

}  // namespace tensorplay::cuda
