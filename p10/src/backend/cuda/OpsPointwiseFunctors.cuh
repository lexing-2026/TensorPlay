#pragma once

// Elementwise math functors used by the pointwise operator families.
// Kept apart from the launch helpers so units that only need the launch
// machinery do not parse the full functor table.

#include "Tensor.h"
#include "Complex.h"
#include "CUDAComplex.cuh"
#include "Scalar.h"
#include "Exception.h"
#include "OutWrite.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include "PackedPointwise.cuh"
#include "SpecialMath.h"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <tuple>
#include <utility>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

template <typename Derived>
struct GenFnBase {
    template <typename... Args>
    __host__ __device__ auto operator()(Args... args) const {
        return static_cast<const Derived*>(this)->run(args...);
    }
};

struct HFn1 : GenFnBase<HFn1> {
    __host__ __device__ auto run(double x, double y) const {
 return x / y; 
    }
};

struct HFn2 : GenFnBase<HFn2> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const -> decltype(x) {
                                using T = decltype(x);
                                T r;
                                if constexpr (std::is_integral_v<T>)
                                    r = static_cast<T>(x % y);
                                else  // Half/BFloat16/float/double via fmod
                                    r = static_cast<T>(::fmod(static_cast<double>(x), static_cast<double>(y)));
                                if (r != T(0) && ((r < static_cast<T>(0)) != (y < static_cast<T>(0)))) r = static_cast<T>(r + y);
                                return r;
                            
    }
};

struct HFn3 : GenFnBase<HFn3> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const -> decltype(x) {
                                if constexpr (std::is_integral_v<decltype(x)>)
                                    return static_cast<decltype(x)>(x % y);
                                else
                                    return static_cast<decltype(x)>(::fmod(static_cast<double>(x), static_cast<double>(y)));
                            
    }
};

struct HFn4 : GenFnBase<HFn4> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const -> decltype(x) {
 return x - y; 
    }
};

struct HFn5 : GenFnBase<HFn5> {
    double al;
    __host__ __device__ HFn5(double a_al) : al(a_al) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
                                using T = decltype(x);
                                return static_cast<T>(x - y * al);
                            
    }
};

struct HFn6 : GenFnBase<HFn6> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x * y; 
    }
};

struct HFn7 : GenFnBase<HFn7> {
    double ov;
    __host__ __device__ HFn7(double a_ov) : ov(a_ov) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
                                using T = decltype(x);
                                return static_cast<T>(static_cast<double>(x) * ov);
                            
    }
};

struct HFn8 : GenFnBase<HFn8> {
    bool floor_mode;
    __host__ __device__ HFn8(bool a_floor_mode) : floor_mode(a_floor_mode) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
        using T = decltype(x);
        if constexpr (std::is_integral_v<T>) {
            if (y == T(0)) return T(0);
            T q = static_cast<T>(x / y);
            if (floor_mode) {
                // The quotient truncates toward zero, so a remainder whose
                // sign disagrees with the divisor sits one step above the
                // floor.
                T r = static_cast<T>(x - q * y);
                if (r != T(0) && ((r < T(0)) != (y < T(0)))) q = static_cast<T>(q - T(1));
            }
            return q;
        } else {
            // Half/BFloat16 round through Float32, the width their arithmetic
            // is defined at; float and double keep their own.
            using C = std::conditional_t<std::is_same_v<T, double>, double, float>;
            const C q = static_cast<C>(x) / static_cast<C>(y);
            return static_cast<T>(floor_mode ? ::floor(q) : ::trunc(q));
        }
    
    }
};

struct HFn9 : GenFnBase<HFn9> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
 return static_cast<decltype(x)>(-x); 
    }
};

struct HFn10 : GenFnBase<HFn10> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x > y; 
    }
};

struct HFn11 : GenFnBase<HFn11> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x >= y; 
    }
};

struct HFn12 : GenFnBase<HFn12> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x < y; 
    }
};

struct HFn13 : GenFnBase<HFn13> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x <= y; 
    }
};

struct HFn14 : GenFnBase<HFn14> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
 return x != y; 
    }
};

struct HFn15 : GenFnBase<HFn15> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        return static_cast<double>(x) < 0.0 ||
               (static_cast<double>(x) == 0.0 && 1.0 / static_cast<double>(x) < 0.0);
    
    }
};

struct HFn16 : GenFnBase<HFn16> {
    __host__ __device__ auto run(bool x) const {
 return !x; 
    }
};

struct HFn17 : GenFnBase<HFn17> {
    __host__ __device__ auto run(bool x, bool y) const {
        return x && y;
    
    }
};

struct HFn18 : GenFnBase<HFn18> {
    __host__ __device__ auto run(bool x, bool y) const {
        return x || y;
    
    }
};

struct HFn19 : GenFnBase<HFn19> {
    __host__ __device__ auto run(bool x, bool y) const {
        return x != y;
    
    }
};

struct HFn20 : GenFnBase<HFn20> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        double d = static_cast<double>(x);
        return d == d && d != std::numeric_limits<double>::infinity() &&
               d != -std::numeric_limits<double>::infinity();
    
    }
};

struct HFn21 : GenFnBase<HFn21> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        double d = static_cast<double>(x);
        return d == std::numeric_limits<double>::infinity() ||
               d == -std::numeric_limits<double>::infinity();
    
    }
};

struct HFn22 : GenFnBase<HFn22> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        double d = static_cast<double>(x);
        return d != d;
    
    }
};

struct HFn23 : GenFnBase<HFn23> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        return static_cast<double>(x) == -std::numeric_limits<double>::infinity();
    
    }
};

struct HFn24 : GenFnBase<HFn24> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const -> decltype(x) {
        return static_cast<double>(x) == std::numeric_limits<double>::infinity();
    
    }
};

struct HFn25 : GenFnBase<HFn25> {
    __host__ __device__ auto run(double x) const {
 return 1.0 / x;
    }
    __host__ __device__ float runf(float x) const { return 1.0f / x; }
};

struct HFn26 : GenFnBase<HFn26> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                double d = static_cast<double>(x);
                                if (d != d) return static_cast<T>(x);
                                if (d > 0) return static_cast<T>(1);
                                if (d < 0) return static_cast<T>(-1);
                                return static_cast<T>(0);
                            
    }
};

struct HFn27 : GenFnBase<HFn27> {
    __host__ __device__ auto run(double x) const {
 return ::exp2(x);
    }
    __host__ __device__ float runf(float x) const { return ::exp2f(x); }
};

struct HFn28 : GenFnBase<HFn28> {
    __host__ __device__ auto run(double x) const {
        double px = M_PI * x;
        return ::fabs(px) < 1e-30 ? 1.0 : ::sin(px) / px;

    }
    __host__ __device__ float runf(float x) const {
        float px = static_cast<float>(M_PI) * x;
        return ::fabsf(px) < 1e-30f ? 1.0f : ::sinf(px) / px;
    }
};

struct HFn29 : GenFnBase<HFn29> {
    __host__ __device__ auto run(double x) const {
 return x * (M_PI / 180.0);
    }
    __host__ __device__ float runf(float x) const { return x * static_cast<float>(M_PI / 180.0); }
};

struct HFn30 : GenFnBase<HFn30> {
    __host__ __device__ auto run(double x) const {
 return x * (180.0 / M_PI);
    }
    __host__ __device__ float runf(float x) const { return x * static_cast<float>(180.0 / M_PI); }
};

struct HFn31 : GenFnBase<HFn31> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                if constexpr (std::is_floating_point_v<decltype(x)>)
                                    return static_cast<decltype(x)>(::trunc(static_cast<double>(x)));
                                else
                                    return x;
                            
    }
};

struct HFn32 : GenFnBase<HFn32> {
    __host__ __device__ auto run(double x) const {
#ifdef __CUDA_ARCH__
        // The CUDA math library's inverse error function beats the rational
        // + Newton fallback and matches it bit-for-bit on the same input.
        return ::erfinv(x);
#else
        return tensorplay::special_math::calc_erfinv(x);
#endif
    }
    __host__ __device__ float runf(float x) const {
#ifdef __CUDA_ARCH__
        return ::erfinvf(x);
#else
        return tensorplay::special_math::calc_erfinv(x);
#endif
    }
};

struct HFn33 : GenFnBase<HFn33> {
    double e;
    __host__ __device__ HFn33(double a_e) : e(a_e) {}
    __host__ __device__ auto run(double p) const {
                               if (e >= 0) p = ::fmin(::fmax(p, e), 1.0 - e);
                               return ::log(p / (1.0 - p));

    }
    __host__ __device__ float runf(float p) const {
        if (e >= 0) {
            float ef = static_cast<float>(e);
            p = ::fminf(::fmaxf(p, ef), 1.0f - ef);
        }
        return ::logf(p / (1.0f - p));
    }
};

struct HFn34 : GenFnBase<HFn34> {
    __host__ __device__ auto run(double v) const {
        // At the pole the one-sided limit keeps its sign: +0 answers -inf and
        // -0 answers +inf, while any other non-positive integer has no finite
        // value.
        if (v == 0.0) {
            return ::copysign(std::numeric_limits<double>::infinity(), -v);
        }
        if (v < 0.0 && v == ::floor(v)) return ::nan("");
        // Negative arguments reflect through psi(1 - v) - pi / tan(pi * frac):
        // O(1) instead of walking the recurrence one step per unit of |v|.
        if (v < 0.0) {
            double whole;
            const double frac = ::modf(v, &whole);
            constexpr double kPi = 3.14159265358979323846;
            return run(1.0 - v) - kPi / ::tan(kPi * frac);
        }
        double r = 0;
        while (v < 6.0) { r -= 1.0 / v; v += 1.0; }
        double inv = 1.0 / v, inv2 = inv * inv;
        r += ::log(v) - 0.5 * inv
             - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 * (1.0/252.0 - inv2 * (1.0/240.0 - inv2 / 132.0))));
        return r;
    
    }
    // The recurrence and the asymptotic series in single precision: the result
    // lands in a float, so widening every element only pays the narrower
    // instruction rate for nothing.
    __host__ __device__ float runf(float v) const {
        if (v == 0.0f) {
            return ::copysignf(std::numeric_limits<float>::infinity(), -v);
        }
        if (v < 0.0f && v == ::floorf(v)) return ::nanf("");
        if (v < 0.0f) {
            float whole;
            const float frac = ::modff(v, &whole);
            constexpr float kPiF = 3.14159265358979323846f;
            return runf(1.0f - v) - kPiF / ::tanf(kPiF * frac);
        }
        float r = 0.0f;
        while (v < 6.0f) { r -= 1.0f / v; v += 1.0f; }
        float inv = 1.0f / v, inv2 = inv * inv;
        r += ::logf(v) - 0.5f * inv
             - inv2 * (1.0f/12.0f - inv2 * (1.0f/120.0f - inv2 * (1.0f/252.0f - inv2 * (1.0f/240.0f - inv2 / 132.0f))));
        return r;
    }
};

struct HFn35 : GenFnBase<HFn35> {
    // Cephes i0e Chebyshev coefficients, exp(-x) * I0(x) over [0,8] and the
    // asymptotic form beyond.  Evaluating them directly (rather than through
    // the generic modified-Bessel helper) keeps the kernel to two fused
    // loops with constant-space coefficients.
    __host__ __device__ static float chbevl(float x, const float* array,
                                            int len) {
        float b0 = array[0];
        float b1 = 0.0f;
        float b2;
        for (int i = 1; i < len; ++i) {
            b2 = b1;
            b1 = b0;
            b0 = x * b1 - b2 + array[i];
        }
        return 0.5f * (b0 - b2);
    }
    __host__ __device__ auto run(double v) const {
        return tensorplay::special_math::modified_bessel_i0_forward(v);

    }
    __host__ __device__ float runf(float v) const {
        const float x = ::fabsf(v);
        if (x <= 8.0f) {
            static const float A[30] = {
                -4.41534164647933937950e-18f, +3.33079451882223809783e-17f,
                -2.43127984654795469359e-16f, +1.71539128555513303061e-15f,
                -1.16853328779934516808e-14f, +7.67618549860493561688e-14f,
                -4.85644678311192946090e-13f, +2.95505266312963983461e-12f,
                -1.72682629144155570723e-11f, +9.67580903537323691224e-11f,
                -5.18979560163526290666e-10f, +2.65982372468238665035e-09f,
                -1.30002500998624804212e-08f, +6.04699502254191894932e-08f,
                -2.67079385394061173391e-07f, +1.11738753912010371815e-06f,
                -4.41673835845875056359e-06f, +1.64484480707288970893e-05f,
                -5.75419501008210370398e-05f, +1.88502885095841655729e-04f,
                -5.76375574538582365885e-04f, +1.63947561694133579842e-03f,
                -4.32430999505057594430e-03f, +1.05464603945949983183e-02f,
                -2.37374148058994688156e-02f, +4.93052842396707084878e-02f,
                -9.49010970480476444210e-02f, +1.71620901522208775349e-01f,
                -3.04682672343198398683e-01f, +6.76795274409476084995e-01f,
            };
            const float y = (x / 2.0f) - 2.0f;
            return ::expf(x) * chbevl(y, A, 30);
        }
        static const float B[25] = {
            -7.23318048787475395456e-18f, -4.83050448594418207126e-18f,
            +4.46562142029675999901e-17f, +3.46122286769746109310e-17f,
            -2.82762398051658348494e-16f, -3.42548561967721913462e-16f,
            +1.77256013305652638360e-15f, +3.81168066935262242075e-15f,
            -9.55484669882830764870e-15f, -4.15056934728722208663e-14f,
            +1.54008621752140982691e-14f, +3.85277838274214270114e-13f,
            +7.18012445138366623367e-13f, -1.79417853150680611778e-12f,
            -1.32158118404477131188e-11f, -3.14991652796324136454e-11f,
            +1.18891471078464383424e-11f, +4.94060238822496958910e-10f,
            +3.39623202570838634515e-09f, +2.26666899049817806459e-08f,
            +2.04891858946906374183e-07f, +2.89137052083475648297e-06f,
            +6.88975834691682398426e-05f, +3.36911647825569408990e-03f,
            +8.04490411014108831608e-01f,
        };
        return ::expf(x) * chbevl(32.0f / x - 2.0f, B, 25) / ::sqrtf(x);
    }
};

struct HFn39 : GenFnBase<HFn39> {
    __host__ __device__ auto run(double x, double y) const {
        return tensorplay::special_math::calc_xlogy(x, y);
    
    }
};

struct HFn40 : GenFnBase<HFn40> {
    __host__ __device__ auto run(double x, double y) const {
        double m = ::fmax(x, y);
        if (m == -std::numeric_limits<double>::infinity() || m != m) return m;
        return m + ::log1p(::exp(-::fabs(x - y)));

    }
    __host__ __device__ float runf(float x, float y) const {
        float m = ::fmaxf(x, y);
        if (m == -std::numeric_limits<float>::infinity() || m != m) return m;
        return m + ::log1pf(::expf(-::fabsf(x - y)));
    }
};

struct HFn41 : GenFnBase<HFn41> {
    __host__ __device__ auto run(double x, double y) const {
        double m = ::fmax(x, y);
        if (m == -std::numeric_limits<double>::infinity() || m != m) return m;
        return m + ::log1p(::exp2(-::fabs(x - y))) / M_LN2;

    }
    __host__ __device__ float runf(float x, float y) const {
        float m = ::fmaxf(x, y);
        if (m == -std::numeric_limits<float>::infinity() || m != m) return m;
        return m + ::log1pf(::exp2f(-::fabsf(x - y))) / static_cast<float>(M_LN2);
    }
};

struct HFn42 : GenFnBase<HFn42> {
    __host__ __device__ auto run(double x, double y) const {
#if defined(USE_ROCM)
        // A sign test rather than ::copysign: with Half or bfloat16 operands
        // LLVM narrows the widened copysign back to the operand types, and
        // the ROCm 7.2 AMDGPU backend cannot select an f16 copysign whose
        // sign comes from a bf16 value.
        return std::signbit(y) ? -::fabs(x) : ::fabs(x);
#else
        return ::copysign(x, y);
#endif

    }
};

struct HFn43 : GenFnBase<HFn43> {
    __host__ __device__ auto run(double x, double y) const {
        return ::hypot(x, y);
    
    }
};

struct HFn44 : GenFnBase<HFn44> {
    __host__ __device__ auto run(double x, double y) const {
        return ::nextafter(x, y);
    
    }
    // A double step from an exactly representable single is far below the
    // single's own spacing, so widening the elements would answer the input
    // unchanged; the step has to be taken at the result width.
    __host__ __device__ float runf(float x, float y) const {
        return ::nextafterf(x, y);
    }
};

struct HFn45 : GenFnBase<HFn45> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
                                using T = decltype(x);
                                long long ux = static_cast<long long>(x < static_cast<T>(0) ? -x : x);
                                long long uy = static_cast<long long>(y < static_cast<T>(0) ? -y : y);
                                while (uy) { long long t = ux % uy; ux = uy; uy = t; }
                                return static_cast<T>(ux);
                            
    }
};

struct HFn46 : GenFnBase<HFn46> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto y) const {
                                using T = decltype(x);
                                long long ux = static_cast<long long>(x < static_cast<T>(0) ? -x : x);
                                long long uy = static_cast<long long>(y < static_cast<T>(0) ? -y : y);
                                long long g = ux, t2 = uy;
                                while (t2) { long long t3 = g % t2; g = t2; t2 = t3; }
                                if (g == 0) return static_cast<T>(0);
                                return static_cast<T>(ux / g * uy);
                            
    }
};

struct HFn47 : GenFnBase<HFn47> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto v) const {
                                using T = decltype(x);
                                double xd = static_cast<double>(x);
                                if (xd < 0.0) return static_cast<T>(0);
                                if (xd == 0.0) return static_cast<T>(v);
                                return static_cast<T>(1);
                            
    }
};

struct HFn48 : GenFnBase<HFn48> {
    double lo;
    __host__ __device__ HFn48(double a_lo) : lo(a_lo) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                return static_cast<double>(x) < lo ? static_cast<T>(lo)
                                                                   : static_cast<T>(x);
                            
    }
};

struct HFn49 : GenFnBase<HFn49> {
    double hi;
    __host__ __device__ HFn49(double a_hi) : hi(a_hi) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                return static_cast<double>(x) > hi ? static_cast<T>(hi)
                                                                   : static_cast<T>(x);
                            
    }
};

struct HFn50 : GenFnBase<HFn50> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto m) const {
                                using T = decltype(x);
                                return static_cast<double>(m) > static_cast<double>(x)
                                           ? static_cast<T>(m) : static_cast<T>(x);
                            
    }
};

struct HFn51 : GenFnBase<HFn51> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto x, auto m) const {
                                using T = decltype(x);
                                return static_cast<double>(m) < static_cast<double>(x)
                                           ? static_cast<T>(m) : static_cast<T>(x);
                            
    }
};

struct HFn52 : GenFnBase<HFn52> {
    double kAlpha;
    double kScale;
    __host__ __device__ HFn52(double a_kAlpha, double a_kScale) : kAlpha(a_kAlpha), kScale(a_kScale) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                double v = static_cast<double>(x);
                                return static_cast<T>(v > 0 ? kScale * v
                                                            : kScale * kAlpha * (::exp(v) - 1.0));
    }
};

struct HFn53 : GenFnBase<HFn53> {
    double a;
    __host__ __device__ HFn53(double a_a) : a(a_a) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                double v = static_cast<double>(x);
                                return static_cast<T>(v > 0 ? v : a * (::exp(v / a) - 1.0));
                            
    }
};

struct HFn54 : GenFnBase<HFn54> {
    double l;
    __host__ __device__ HFn54(double a_l) : l(a_l) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                const double lt = static_cast<double>(static_cast<T>(l));
                                double v = static_cast<double>(x);
                                return (v >= -lt && v <= lt) ? static_cast<T>(0) : x;
                            
    }
};

struct HFn55 : GenFnBase<HFn55> {
    double l;
    __host__ __device__ HFn55(double a_l) : l(a_l) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                const double lt = static_cast<double>(static_cast<T>(l));
                                double v = static_cast<double>(x);
                                if (v > lt) return static_cast<T>(v - lt);
                                if (v < -lt) return static_cast<T>(v + lt);
                                return static_cast<T>(v * 0.0);
                            
    }
};

struct HFn56 : GenFnBase<HFn56> {
    double l;
    __host__ __device__ HFn56(double a_l) : l(a_l) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto g, auto s) const {
                                using T = decltype(g);
                                const double lt = static_cast<double>(static_cast<T>(l));
                                double v = static_cast<double>(s);
                                return (v >= -lt && v <= lt) ? static_cast<T>(0) : g;
                            
    }
};

struct HFn57 : GenFnBase<HFn57> {
    double l;
    __host__ __device__ HFn57(double a_l) : l(a_l) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto g, auto s) const {
                                using T = decltype(g);
                                const double lt = static_cast<double>(static_cast<T>(l));
                                double v = static_cast<double>(s);
                                return (v >= -lt && v <= lt) ? static_cast<T>(0) : g;
                            
    }
};

struct HFn58 : GenFnBase<HFn58> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto g, auto o) const {
                                using T = decltype(o);
                                return g * o * (static_cast<T>(1) - o);
                            
    }
};

struct HFn59 : GenFnBase<HFn59> {
    template <typename... TP_A>
    __host__ __device__ auto run(auto g, auto o) const {
                                using T = decltype(o);
                                return g * (static_cast<T>(1) - o * o);
                            
    }
};

struct HFn60 : GenFnBase<HFn60> {
    double e;
    __host__ __device__ HFn60(double a_e) : e(a_e) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto g, auto s) const -> decltype(s) {
                                using T = decltype(s);
                                const T zero = static_cast<T>(0);
                                const T one = static_cast<T>(1);
                                if (e < 0) {
                                    if (s < zero || s > one) return std::numeric_limits<T>::quiet_NaN();
                                    return static_cast<T>(g / (s * (one - s)));
                                }
                                const T lo = static_cast<T>(e);
                                const T hi = one - lo;
                                if (s < lo || s > hi) return zero;
                                return static_cast<T>(g / (s * (one - s)));
    }
};

struct HFn61 : GenFnBase<HFn61> {
    double t;
    double val;
    __host__ __device__ HFn61(double a_t, double a_val) : t(a_t), val(a_val) {}
    template <typename... TP_A>
    __host__ __device__ auto run(auto x) const {
                                using T = decltype(x);
                                return static_cast<double>(x) <= t ? static_cast<T>(val)
                                                                   : static_cast<T>(x);
                            
    }
};

}  // namespace
}  // namespace cuda
}  // namespace tensorplay
