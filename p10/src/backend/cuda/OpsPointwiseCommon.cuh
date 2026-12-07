#pragma once

// Pointwise plumbing shared by the operator families: the functor table for
// the math kernels, the launch helper and the grid-stride drivers that back
// the binary, comparison, unary-math and clamp families.  The helpers keep
// internal linkage, matching the file-local scope they had while the families
// shared one translation unit.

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

// Canonical division and subtraction from the arithmetic unit; the
// pointwise families below call them instead of restating the promotion
// tables.
Tensor div_kernel(const Tensor& self, const Tensor& other);
Tensor sub_kernel(const Tensor& self, const Tensor& other,
                   const Scalar& alpha);
Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other,
                          const Scalar& alpha);

namespace {

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

// Canonical division from the arithmetic unit.  The complex branch of
// true_divide reuses it instead of restating the promotion table.




// Weak scalar participation: a scalar only promotes the tensor dtype when it
// carries a floating type of its own.

inline DType scalar_promote(DType t, const Scalar& s) {
    if (!isFloatingType(s.dtype())) return t;
    if (isFloatingType(t)) return t;
    return DType::Float32;
}

constexpr int kThreads = 256;

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
        TP_THROW(RuntimeError, "Dimension out of range (expected to be in range of [",
                 -ndim, ", ", ndim - 1, "], but got ", dim - ndim, ")");
    }
    return dim;
}

inline void outer_inner(const std::vector<int64_t>& shape, int64_t dim,
                        int64_t& outer, int64_t& inner) {
    outer = 1; inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    for (int64_t i = dim + 1; i < static_cast<int64_t>(shape.size()); ++i) inner *= shape[i];
}

inline std::vector<int64_t> shape_of(const Tensor& t) {
    return static_cast<std::vector<int64_t>>(t.shape());
}

// ---------------------------------------------------------------------------
// Generic elementwise device kernels
// ---------------------------------------------------------------------------

template <typename T>
__host__ __device__ bool logical_truth_cuda(const T& value) {
    return static_cast<bool>(value != T(0));
}

template <typename T>
__host__ __device__ bool logical_truth_cuda(const tensorplay::complex<T>& value) {
    return value.real() != T(0) || value.imag() != T(0);
}

template <typename T>
__host__ __device__ T nan_to_num_replace_cuda(
        T value, T nan_replacement, T posinf_replacement,
        T neginf_replacement) {
    return value != value
        ? nan_replacement
        : (value == std::numeric_limits<T>::infinity()
            ? posinf_replacement
            : (value == -std::numeric_limits<T>::infinity()
                ? neginf_replacement
                : value));
}

void launch_ew(dim3& grid, dim3& block, int64_t n) {
    block = dim3(kThreads);
    grid = dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads));
}

// Binary on common promoted dtype.

// Runs the promoted-dtype elementwise body into a destination whose shape and
// width the caller has already matched to the allocating form.
template <typename Op>
void binary_same_into(const Tensor& ac, const Tensor& bc, const Tensor& out,
                      Op op, const char* name) {
    if (out.numel() == 0) return;
    if (out.dtype() == ac.dtype() && out.dtype() == bc.dtype() &&
        packed_pointwise_destination(ac, bc, out)) {
#define TP_BIN_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_binary(ac, bc, out, \
                [op] __host__ __device__(ctype lhs, ctype rhs) -> ctype { \
                    return op(lhs, rhs); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return;
        switch (out.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_BIN_PACKED)
            default: break;
        }
#undef TP_BIN_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(ac)
        .add_const_input(bc)
        .build();
#define TP_BIN_INTO(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [op] __host__ __device__(ctype lhs, ctype rhs) -> ctype { \
            return op(lhs, rhs); \
        }); \
        break;
    switch (out.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_BIN_INTO)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BIN_INTO
}

template <typename Op>
Tensor binary_same_cuda(const Tensor& a_in, const Tensor& b_in, Op op, const char* name) {
    std::vector<int64_t> out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    Tensor ac = a_in.to(dt).expand(out_shape);
    Tensor bc = b_in.to(dt).expand(out_shape);
    Tensor out = Tensor::empty(out_shape, dt, a_in.device());
    binary_same_into(ac, bc, out, op, name);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

// out= entry: computes into the caller's buffer when it already carries the
// shape and width the allocating form produces and nothing that is read is
// overwritten first; hands the value over otherwise.
template <typename Op>
Tensor& binary_same_cuda_out(const Tensor& a_in, const Tensor& b_in, Tensor& out,
                             Op op, const char* name) {
    const std::vector<int64_t> out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    const DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    if (destination_takes(out, a_in.device(), dt, out_shape) &&
        read_while_write_is_safe(a_in, out) && read_while_write_is_safe(b_in, out)) {
        Tensor ac = a_in.to(dt).expand(out_shape);
        Tensor bc = b_in.to(dt).expand(out_shape);
        binary_same_into(ac, bc, out, op, name);
        CUDA_CHECK(cudaGetLastError());
        return out;
    }
    return write_out(out, binary_same_cuda(a_in, b_in, op, name));
}

template <typename Pred>
Tensor binary_bool_cuda(const Tensor& a_in, const Tensor& b_in, Pred pred, const char* name) {
    std::vector<int64_t> out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    Tensor ac = a_in.to(dt).expand(out_shape);
    Tensor bc = b_in.to(dt).expand(out_shape);
    Tensor out = Tensor::empty(out_shape, DType::Bool, a_in.device());
    if (out.numel() == 0) return out;
    if (dt == ac.dtype() && dt == bc.dtype() &&
        packed_pointwise_destination(ac, bc, out)) {
#define TP_BBIN_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_binary(ac, bc, out, \
                [pred] __host__ __device__(ctype lhs, ctype rhs) -> bool { \
                    return pred(lhs, rhs); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return out;
        switch (dt) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_BBIN_PACKED)
            default: break;
        }
#undef TP_BBIN_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(ac)
        .add_const_input(bc)
        .build();
#define TP_BBIN(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [pred] __host__ __device__(ctype lhs, ctype rhs) -> bool { \
            return pred(lhs, rhs); \
        }); \
        break;
    switch (dt) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_BBIN)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BBIN
    CUDA_CHECK(cudaGetLastError());
    return out;
}

template <typename Pred>
Tensor bool_unary_cuda(const Tensor& self, Pred pred, const char* name) {
    Tensor out = Tensor::empty(shape_of(self), DType::Bool, self.device());
    if (self.numel() == 0) return out;
    if (packed_pointwise_destination(self, out)) {
#define TP_BU_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_unary(self, out, \
                [pred] __host__ __device__(ctype value) -> bool { \
                    return pred(value); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return out;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_BU_PACKED)
            default: break;
        }
#undef TP_BU_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(self)
        .build();
#define TP_BU(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [pred] __host__ __device__(ctype value) -> bool { \
            return pred(value); \
        }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_BU)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BU
    CUDA_CHECK(cudaGetLastError());
    return out;
}

template <typename Pred>
Tensor logical_binary_cuda(const Tensor& a_in, const Tensor& b_in, Pred pred,
                          const char* name) {
    std::vector<int64_t> out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    Tensor ac = a_in.to(dt).expand(out_shape);
    Tensor bc = b_in.to(dt).expand(out_shape);
    Tensor out = Tensor::empty(out_shape, DType::Bool, a_in.device());
    if (out.numel() == 0) return out;
    if (dt == ac.dtype() && dt == bc.dtype() &&
        packed_pointwise_destination(ac, bc, out)) {
#define TP_LOGICAL_BIN_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_binary(ac, bc, out, \
                [pred] __host__ __device__(ctype lhs, ctype rhs) -> bool { \
                    return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs)); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return out;
        switch (dt) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_BIN_PACKED)
            case DType::ComplexFloat:
                launch_packed_binary(ac, bc, out,
                    [pred] __host__ __device__(tensorplay::complex<float> lhs,
                                               tensorplay::complex<float> rhs) -> bool {
                        return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs));
                    });
                CUDA_CHECK(cudaGetLastError());
                return out;
            case DType::ComplexDouble:
                launch_packed_binary(ac, bc, out,
                    [pred] __host__ __device__(tensorplay::complex<double> lhs,
                                               tensorplay::complex<double> rhs) -> bool {
                        return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs));
                    });
                CUDA_CHECK(cudaGetLastError());
                return out;
            default: break;
        }
#undef TP_LOGICAL_BIN_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(ac)
        .add_const_input(bc)
        .build();
#define TP_LOGICAL_BIN(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [pred] __host__ __device__(ctype lhs, ctype rhs) -> bool { \
            return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs)); \
        }); \
        break;
    switch (dt) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_BIN)
        case DType::ComplexFloat:
            gpu_kernel(iter, [pred] __host__ __device__(tensorplay::complex<float> lhs,
                                                tensorplay::complex<float> rhs) -> bool {
                return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs));
            });
            break;
        case DType::ComplexDouble:
            gpu_kernel(iter, [pred] __host__ __device__(tensorplay::complex<double> lhs,
                                                tensorplay::complex<double> rhs) -> bool {
                return pred(logical_truth_cuda(lhs), logical_truth_cuda(rhs));
            });
            break;
        case DType::ComplexHalf:
        case DType::BComplex32:
            TP_THROW(NotImplementedError, name,
                     ": reduced complex types are not supported on CUDA");
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_LOGICAL_BIN
    CUDA_CHECK(cudaGetLastError());
    return out;
}

template <typename Pred>
void logical_unary_into(const Tensor& self, Tensor& out, Pred pred, const char* name) {
    if (out.numel() == 0) return;
    if (packed_pointwise_destination(self, out)) {
#define TP_LOGICAL_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_unary(self, out, \
                [pred] __host__ __device__(ctype value) -> bool { \
                    return pred(logical_truth_cuda(value)); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_PACKED)
            case DType::ComplexFloat:
                launch_packed_unary(self, out,
                    [pred] __host__ __device__(tensorplay::complex<float> value) -> bool {
                        return pred(logical_truth_cuda(value));
                    });
                CUDA_CHECK(cudaGetLastError());
                return;
            case DType::ComplexDouble:
                launch_packed_unary(self, out,
                    [pred] __host__ __device__(tensorplay::complex<double> value) -> bool {
                        return pred(logical_truth_cuda(value));
                    });
                CUDA_CHECK(cudaGetLastError());
                return;
            default:
                break;
        }
#undef TP_LOGICAL_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(self)
        .build();
#define TP_LOGICAL_UNARY(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [pred] __host__ __device__(ctype value) -> bool { \
            return pred(logical_truth_cuda(value)); \
        }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_UNARY)
        case DType::ComplexFloat:
            gpu_kernel(iter, [pred] __host__ __device__(tensorplay::complex<float> value) -> bool {
                return pred(logical_truth_cuda(value));
            });
            break;
        case DType::ComplexDouble:
            gpu_kernel(iter, [pred] __host__ __device__(tensorplay::complex<double> value) -> bool {
                return pred(logical_truth_cuda(value));
            });
            break;
        case DType::ComplexHalf:
        case DType::BComplex32:
            TP_THROW(NotImplementedError, name,
                     ": reduced complex types are not supported on CUDA");
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_LOGICAL_UNARY
    CUDA_CHECK(cudaGetLastError());
}

template <typename Pred>
Tensor logical_unary_cuda(const Tensor& self, Pred pred, const char* name) {
    Tensor out = Tensor::empty(shape_of(self), DType::Bool, self.device());
    logical_unary_into(self, out, pred, name);
    return out;
}

// out= entry for the boolean unary family; the destination has to carry the
// bool width the allocating form produces.
template <typename Pred>
Tensor& logical_unary_out(const Tensor& self, Tensor& out, Pred pred, const char* name) {
    if (destination_takes(out, self.device(), DType::Bool, shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        logical_unary_into(self, out, pred, name);
        return out;
    }
    return write_out(out, logical_unary_cuda(self, pred, name));
}

// Dtype-preserving unary.

// Dtype-preserving unary, destination form: the caller supplies a buffer
// already matching the allocating shape and width.
template <typename F>
void dtype_unary_into(const Tensor& self, Tensor& out, F f, const char* name) {
    if (self.numel() == 0) return;
    if (self.dtype() == out.dtype() && packed_pointwise_destination(self, out)) {
#define TP_DU_PACKED(ctype, name_) \
        case DType::name_: \
            launch_packed_unary(self, out, \
                [f] __host__ __device__(ctype value) -> ctype { \
                    return f(value); \
                }); \
            CUDA_CHECK(cudaGetLastError()); \
            return;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_DU_PACKED)
            default: break;
        }
#undef TP_DU_PACKED
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(self)
        .build();
#define TP_DU(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [f] __host__ __device__(ctype value) -> ctype { \
            return f(value); \
        }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_DU)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_DU
    CUDA_CHECK(cudaGetLastError());
}

template <typename F>
Tensor dtype_unary_cuda(const Tensor& self, F f, const char* name) {
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    dtype_unary_into(self, out, f, name);
    return out;
}

// out= entry: write straight into a buffer that already matches the
// allocating form; anything needing a resize, a cast or an unsafe overlap
// keeps the compute-and-hand-over route.
template <typename F>
Tensor& dtype_unary_out(const Tensor& self, Tensor& out, F f, const char* name) {
    if (destination_takes(out, self.device(), self.dtype(), shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        dtype_unary_into(self, out, f, name);
        return out;
    }
    return write_out(out, dtype_unary_cuda(self, f, name));
}

// Scalar-bounded clamp, destination form: one pass applies the floor, the
// ceiling or both; absent bounds leave their side open.
inline void clamp_kernel_into_cuda(const Tensor& self, Tensor& result,
                                   const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    if (result.numel() == 0) return;
    const bool has_min = min.has_value();
    const bool has_max = max.has_value();
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(result)
        .add_input(self)
        .build();

    #define TP_CLAMP_CASE(ctype, name) \
    case DType::name: { \
        const ctype min_val = has_min ? min->to<ctype>() : ctype(0); \
        const ctype max_val = has_max ? max->to<ctype>() : ctype(0); \
        gpu_kernel(iter, [=] __host__ __device__(ctype value) -> ctype { \
            if (has_min && value < min_val) value = min_val; \
            if (has_max && value > max_val) value = max_val; \
            return value; \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_CLAMP_CASE)
        default: TP_THROW(TypeError, "CUDA clamp: Unsupported dtype");
    }
    #undef TP_CLAMP_CASE
    CUDA_CHECK(cudaGetLastError());
}

// Math unary: f: double->double. Integral->Float32; Half/BF16 compute in
// float and keep dtype; Float32/Float64 preserved.

// Single-precision hook: functors that carry runf(float) evaluate the
// 32-bit element directly. Without it the launch widens every element to
// double, and the transcendental instructions then run at the reduced
// double throughput consumer cards expose, several times slower than the
// equivalent float instructions.
template <typename F, typename... Args>
struct has_runf_n {
    template <typename G, typename = decltype(std::declval<const G&>().runf(std::declval<Args>()...))>
    static std::true_type test(int);
    template <typename G>
    static std::false_type test(...);
    static constexpr bool value = decltype(test<F>(0))::value;
};

template <typename F>
struct has_runf : std::bool_constant<has_runf_n<F, float>::value> {};

template <typename F>
struct has_runf2 : std::bool_constant<has_runf_n<F, float, float>::value> {};

// Destination form of the math unary: the caller supplies a buffer already
// sized to the allocating form's width.  Half and bfloat16 widen and narrow
// inside the single launch; integral inputs are staged through the float
// compute width first.
template <typename F>
void float_math_into(const Tensor& self, Tensor& out, F f) {
    if (out.numel() == 0) return;
    DType in = self.dtype();
    DType compute_dt = (in == DType::Float64) ? DType::Float64 : DType::Float32;
    if (out.dtype() != compute_dt) {
        if (packed_pointwise_destination(self, out)) {
            if (out.dtype() == DType::Float16) {
                launch_packed_unary(self, out, [f] __host__ __device__(Half x) -> Half {
                    if constexpr (has_runf<F>::value)
                        return static_cast<Half>(f.runf(static_cast<float>(x)));
                    else
                        return static_cast<Half>(f(static_cast<float>(x)));
                });
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (out.dtype() == DType::BFloat16) {
                launch_packed_unary(self, out, [f] __host__ __device__(BFloat16 x) -> BFloat16 {
                    if constexpr (has_runf<F>::value)
                        return static_cast<BFloat16>(f.runf(static_cast<float>(x)));
                    else
                        return static_cast<BFloat16>(f(static_cast<float>(x)));
                });
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        TensorIterator iter = TensorIteratorConfig()
            .check_all_same_dtype(true)
            .add_output(out)
            .add_const_input(self)
            .build();
        if (out.dtype() == DType::Float16) {
            gpu_kernel(iter, [f] __host__ __device__(Half x) -> Half {
                if constexpr (has_runf<F>::value)
                    return static_cast<Half>(f.runf(static_cast<float>(x)));
                else
                    return static_cast<Half>(f(static_cast<float>(x)));
            });
        } else {
            gpu_kernel(iter, [f] __host__ __device__(BFloat16 x) -> BFloat16 {
                if constexpr (has_runf<F>::value)
                    return static_cast<BFloat16>(f.runf(static_cast<float>(x)));
                else
                    return static_cast<BFloat16>(f(static_cast<float>(x)));
            });
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    Tensor w = (in == compute_dt) ? self : self.to(compute_dt);
    if (w.dtype() == out.dtype() && packed_pointwise_destination(w, out)) {
        if (compute_dt == DType::Float64) {
            launch_packed_unary(w, out, [f] __host__ __device__(double x) -> double {
                return f(x);
            });
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if constexpr (has_runf<F>::value) {
            launch_packed_unary(w, out, [f] __host__ __device__(float x) -> float {
                return f.runf(x);
            });
        } else {
            launch_packed_unary(w, out, [f] __host__ __device__(float x) -> float {
                return static_cast<float>(f(static_cast<double>(x)));
            });
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(w)
        .build();
    if (compute_dt == DType::Float64) {
        gpu_kernel(iter, [f] __host__ __device__(double x) -> double {
            return f(x);
        });
    } else if constexpr (has_runf<F>::value) {
        gpu_kernel(iter, [f] __host__ __device__(float x) -> float {
            return f.runf(x);
        });
    } else {
        gpu_kernel(iter, [f] __host__ __device__(float x) -> float {
            return static_cast<float>(f(static_cast<double>(x)));
        });
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename F>
Tensor float_math_cuda(const Tensor& self, F f, const char* name) {
    DType in = self.dtype();
    DType out_dt = isFloatingType(in) ? in : DType::Float32;
    Tensor out = Tensor::empty(shape_of(self), out_dt, self.device());
    float_math_into(self, out, f);
    return out;
}

// out= entry for the math unary family: same promotion and width rules as
// the allocating form, with the result written straight into a buffer that
// already matches it.  A destination needing a resize, a cast, or that
// overlaps the operand in an unsafe way keeps the compute-and-hand-over
// route.
template <typename F>
Tensor& float_math_out(const Tensor& self, Tensor& out, F f, const char* name) {
    DType in = self.dtype();
    DType out_dt = isFloatingType(in) ? in : DType::Float32;
    if (destination_takes(out, self.device(), out_dt, shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        float_math_into(self, out, f);
        return out;
    }
    return write_out(out, float_math_cuda(self, f, name));
}

// Math binary with floating promotion.

// The elementwise value for one position.  Single precision stays single
// precision when the operation offers a float form, while the narrow formats
// widen to float and narrow once on the way back.
template <typename T, typename F>
__host__ __device__ inline T binary_float_value(F f, T x, T y) {
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (has_runf2<F>::value) {
            return f.runf(x, y);
        } else {
            return static_cast<float>(f(static_cast<double>(x),
                                        static_cast<double>(y)));
        }
    } else if constexpr (std::is_same_v<T, double>) {
        return f(x, y);
    } else if constexpr (has_runf2<F>::value) {
        return static_cast<T>(f.runf(static_cast<float>(x),
                                     static_cast<float>(y)));
    } else {
        return static_cast<T>(f(static_cast<float>(x),
                                static_cast<float>(y)));
    }
}

// Equal extents, every operand contiguous: the element index is the offset, so
// the per-element offset walk of the general body has nothing to compute.  One
// packed load per operand keeps that case to a single launch.  Alignment and
// the pack-divisible length are checked by the caller.
template <typename T, typename F>
__global__ void binary_float_pack_kernel(
        int64_t n, const T* __restrict__ a, const T* __restrict__ b,
        T* __restrict__ y, F f) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    static_assert(sizeof(T) * Vec == 16, "pack width must fill one 16-byte load");
    struct alignas(16) Pack {
        T v[Vec];
    };
    const int64_t packs = n / Vec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packs; i += stride) {
        const Pack pa = *reinterpret_cast<const Pack*>(a + i * Vec);
        const Pack pb = *reinterpret_cast<const Pack*>(b + i * Vec);
        Pack py;
        #pragma unroll
        for (int j = 0; j < Vec; ++j) {
            py.v[j] = binary_float_value<T>(f, pa.v[j], pb.v[j]);
        }
        *reinterpret_cast<Pack*>(y + i * Vec) = py;
    }
}

constexpr int64_t kBinaryPackMinElems = 256;

template <typename T, typename F>
inline bool binary_float_pack(
        const Tensor& a, const Tensor& b, const Tensor& y, F f) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    const int64_t n = y.numel();
    if (n < kBinaryPackMinElems || n % Vec != 0) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()) {
        return false;
    }
    if (a.numel() != n || b.numel() != n) return false;
    const uintptr_t align_mask = sizeof(T) * Vec - 1;
    if ((reinterpret_cast<uintptr_t>(a.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(b.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(y.const_data_ptr<T>())) & align_mask) {
        return false;
    }
    const int threads = 128;
    const int64_t packs = n / Vec;
    const int64_t blocks = (packs + threads - 1) / threads;
    binary_float_pack_kernel<T, F>
        <<<static_cast<unsigned>(blocks < 1 ? 1 : blocks), threads, 0,
           getCurrentCUDAStream().stream()>>>(
            n, a.const_data_ptr<T>(), b.const_data_ptr<T>(), y.data_ptr<T>(), f);
    return true;
}

// Runs the floating-compute elementwise body into a destination whose shape
// and width the caller has already matched to the allocating form.  The width
// the answer comes back in is `dt`; the half and bfloat16 widths widen and
// narrow inside the single launch.
template <typename F>
void binary_float_into(const Tensor& a_in, const Tensor& b_in, const Tensor& out,
                       DType dt, F f) {
    if (out.numel() == 0) return;
    const Tensor ac = a_in.dtype() == dt ? a_in : a_in.to(dt);
    const Tensor bc = b_in.dtype() == dt ? b_in : b_in.to(dt);
    switch (dt) {
        case DType::Float32:
            if (binary_float_pack<float>(ac, bc, out, f)) return;
            break;
        case DType::Float64:
            if (binary_float_pack<double>(ac, bc, out, f)) return;
            break;
        case DType::Float16:
            if (binary_float_pack<tensorplay::Half>(ac, bc, out, f)) return;
            break;
        case DType::BFloat16:
            if (binary_float_pack<tensorplay::BFloat16>(ac, bc, out, f)) return;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(ac)
        .add_const_input(bc)
        .build();
    if (dt == DType::Float16) {
        gpu_kernel(iter, [f] __host__ __device__(Half x, Half y) -> Half {
            if constexpr (has_runf2<F>::value)
                return static_cast<Half>(f.runf(static_cast<float>(x), static_cast<float>(y)));
            else
                return static_cast<Half>(f(static_cast<float>(x), static_cast<float>(y)));
        });
    } else if (dt == DType::BFloat16) {
        gpu_kernel(iter, [f] __host__ __device__(BFloat16 x, BFloat16 y) -> BFloat16 {
            if constexpr (has_runf2<F>::value)
                return static_cast<BFloat16>(f.runf(static_cast<float>(x), static_cast<float>(y)));
            else
                return static_cast<BFloat16>(f(static_cast<float>(x), static_cast<float>(y)));
        });
    } else if (dt == DType::Float64) {
        gpu_kernel(iter, [f] __host__ __device__(double x, double y) -> double {
            return f(x, y);
        });
    } else if constexpr (has_runf2<F>::value) {
        gpu_kernel(iter, [f] __host__ __device__(float x, float y) -> float {
            return f.runf(x, y);
        });
    } else {
        gpu_kernel(iter, [f] __host__ __device__(float x, float y) -> float {
            return static_cast<float>(f(static_cast<double>(x),
                                        static_cast<double>(y)));
        });
    }
}

template <typename F>
Tensor binary_float_cuda(const Tensor& a_in, const Tensor& b_in, F f, const char* name) {
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    if (!isFloatingType(dt)) dt = DType::Float32;
    // Equal extents need no broadcast walk: the result takes the operands'
    // layout, so one copy of their extent replaces the element-wise merge of
    // two freshly materialized shape vectors.
    std::vector<int64_t> out_shape;
    if (a_in.sizes() == b_in.sizes()) {
        out_shape.assign(a_in.sizes().begin(), a_in.sizes().end());
    } else {
        out_shape = broadcast_shapes(shape_of(a_in), shape_of(b_in));
    }
    Tensor out = Tensor::empty(out_shape, dt, a_in.device());
    binary_float_into(a_in, b_in, out, dt, f);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

// out= entry: computes into the caller's buffer when it already carries the
// shape and width the allocating form produces and nothing that is read is
// overwritten first; hands the value over otherwise.
template <typename F>
Tensor& binary_float_cuda_out(const Tensor& a_in, const Tensor& b_in, Tensor& out,
                              F f, const char* name) {
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    if (!isFloatingType(dt)) dt = DType::Float32;
    const std::vector<int64_t> out_shape = broadcast_shapes(
        shape_of(a_in), shape_of(b_in));
    if (destination_takes(out, a_in.device(), dt, out_shape) &&
        read_while_write_is_safe(a_in, out) && read_while_write_is_safe(b_in, out)) {
        binary_float_into(a_in, b_in, out, dt, f);
        CUDA_CHECK(cudaGetLastError());
        return out;
    }
    return write_out(out, binary_float_cuda(a_in, b_in, f, name));
}

// ---------------------------------------------------------------------------
// Single-dim slice reduction: one thread per output slice, sequential along
// the reduced dimension. Accumulates in double.
// ---------------------------------------------------------------------------

template <typename T, class Step>
__global__ void slice_reduce_f64_kernel(int64_t n_slices, int64_t d_size, int64_t inner,
                                        const T* in, double* out, double init, Step step) {
    int64_t si = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; si < n_slices; si += stride) {
        int64_t o = si / inner, in2 = si % inner;
        const T* sp = in + o * d_size * inner + in2;
        double acc = init;
        for (int64_t j = 0; j < d_size; ++j) acc = step(acc, static_cast<double>(sp[j * inner]));
        out[si] = acc;
    }
}


// ===========================================================================
// Arithmetic
// ===========================================================================




enum class DivRounding { kTrue, kTrunc, kFloor };

DivRounding parse_div_rounding(const std::optional<std::string>& mode) {
    if (!mode.has_value()) return DivRounding::kTrue;
    if (*mode == "trunc") return DivRounding::kTrunc;
    if (*mode == "floor") return DivRounding::kFloor;
    TP_THROW(RuntimeError,
             std::string("div expected rounding_mode to be one of None, 'trunc' "
                         "or 'floor' but found '") + *mode + "'");
}


// Arithmetic domain of the PReLU evaluation: single precision stays single
// precision, while half formats widen to float so the slope product rounds
// once.

template <typename T> struct PReluMath { using type = double; };

template <> struct PReluMath<float> { using type = float; };

template <> struct PReluMath<double> { using type = double; };

template <> struct PReluMath<Half> { using type = float; };

template <> struct PReluMath<BFloat16> { using type = float; };

Tensor nansum_cuda2(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim);

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype);



}  // namespace

}  // namespace cuda
}  // namespace tensorplay
