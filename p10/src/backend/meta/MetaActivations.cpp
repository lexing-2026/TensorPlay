// Shape-only kernels for pointwise activations and elementary math on the
// meta device.
//
// Every op here maps elements to elements (or, for `glu`, halves one axis), so
// the result repeats the operand's geometry and -- with the few exceptions
// noted per op -- its dtype.  Nothing reads or writes element data: the result
// is an unbacked tensor carrying only sizes, strides, dtype and device.
// In-place variants return the operand unchanged, because writes would only
// touch element data that a meta tensor does not own.

#include "MetaCommon.h"

#include "Scalar.h"
#include "TypePromotion.h"
#include "TypeProperties.h"

#include <optional>
#include <string>
#include <vector>

namespace tensorplay {
namespace meta {

namespace {

// A unary elementwise op keeps the input's shape and dtype.
Tensor unary_meta(const Tensor& self) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

// A real-number sweep keeps a complex lane of its own: a whole-number or
// boolean operand answers in single precision, an 8-bit float operand has no
// form to run in, and a floating or complex operand keeps its width.
Tensor real_math_meta(const Tensor& self) {
    return empty_meta(shape_of(self), real_math_dtype(self.dtype()),
                      self.device());
}

// A real-only activation has neither a complex lane nor a boolean one:
// integers answer in single precision, every other operand is refused.
Tensor real_only_meta(const Tensor& self) {
    const DType dtype = self.dtype();
    if (dtype == DType::Bool || isComplexType(dtype) || isFloat8Type(dtype)) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
    return empty_meta(shape_of(self),
                      isIntegralType(dtype) ? DType::Float32 : dtype,
                      self.device());
}

// The in-place spelling of a real-number sweep lands the floating answer in
// the operand's own bytes: a whole-number plane cannot hold it, and a boolean
// or 8-bit float plane has no sweep to run in the first place.
void check_real_math_inplace(const Tensor& self) {
    const DType dt = self.dtype();
    if (dt == DType::Bool || isFloat8Type(dt)) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
    if (isIntegralType(dt)) {
        TP_THROW(TypeError,
                 "Attempting to cast from Float32 to out tensor with dtype ",
                 toString(dt),
                 ", but this can't be cast because it is not safe!");
    }
}

// The in-place spelling of a real-only sweep refuses complex planes as well.
void check_real_only_inplace(const Tensor& self) {
    const DType dt = self.dtype();
    if (dt == DType::Bool || isComplexType(dt) || isFloat8Type(dt)) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
    if (isIntegralType(dt)) {
        TP_THROW(TypeError,
                 "Attempting to cast from Float32 to out tensor with dtype ",
                 toString(dt),
                 ", but this can't be cast because it is not safe!");
    }
}

// The in-place spelling that copies the answer back keeps whole-number
// planes: only the operands the sweep itself refuses are turned away.
void check_real_only_operand(const Tensor& self) {
    const DType dt = self.dtype();
    if (dt == DType::Bool || isComplexType(dt) || isFloat8Type(dt)) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
}

// The shrink maps are defined on the half, bfloat16, float and double
// elements.  A reduced-precision float has no band to compare against, and an
// integral, boolean or complex element has none either, so every other element
// is refused.  The check lives here as well as in the running kernels so a
// traced graph is refused where its eager form would be.
void check_shrink_dtype(const Tensor& self, const char* name) {
    const DType dtype = self.dtype();
    if (!isFloatingType(dtype) || isFloat8Type(dtype)) {
        TP_THROW(NotImplementedError, name, " not implemented for '",
                 toString(dtype), "'");
    }
}

// ---------------------------------------------------------------------------
// Activations.
// ---------------------------------------------------------------------------

Tensor relu_kernel(const Tensor& self) {
    // The rectifier maps every real element as it stands and has no complex
    // form.
    if (isComplexType(self.dtype()) || isFloat8Type(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return unary_meta(self);
}

Tensor& relu_inplace_kernel(Tensor& self) {
    if (isComplexType(self.dtype()) || isFloat8Type(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return self;
}

Tensor gelu_kernel(const Tensor& self, const std::string& /*approximate*/) {
    return real_only_meta(self);
}

Tensor& gelu_inplace_kernel(Tensor& self, const std::string& /*approximate*/) {
    check_real_only_operand(self);
    return self;
}

Tensor tanh_kernel(const Tensor& self) {
    return real_math_meta(self);
}

Tensor& tanh_inplace_kernel(Tensor& self) {
    check_real_math_inplace(self);
    return self;
}

Tensor sigmoid_kernel(const Tensor& self) {
    return real_math_meta(self);
}

Tensor& sigmoid_inplace_kernel(Tensor& self) {
    check_real_math_inplace(self);
    return self;
}

Tensor silu_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& silu_inplace_kernel(Tensor& self) {
    check_real_only_inplace(self);
    return self;
}

Tensor mish_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& mish_inplace_kernel(Tensor& self) {
    check_real_only_inplace(self);
    return self;
}

Tensor softplus_kernel(const Tensor& self, const Scalar& /*beta*/,
                       const Scalar& /*threshold*/) {
    return real_only_meta(self);
}

Tensor& softplus_inplace_kernel(Tensor& self, const Scalar& /*beta*/,
                                const Scalar& /*threshold*/) {
    check_real_only_operand(self);
    return self;
}

Tensor elu_kernel(const Tensor& self, const Scalar& /*alpha*/,
                  const Scalar& /*scale*/, const Scalar& /*input_scale*/) {
    return real_only_meta(self);
}

Tensor& elu_inplace_kernel(Tensor& self, const Scalar& /*alpha*/,
                           const Scalar& /*scale*/,
                           const Scalar& /*input_scale*/) {
    check_real_only_operand(self);
    return self;
}

Tensor selu_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& selu_inplace_kernel(Tensor& self) {
    check_real_only_operand(self);
    return self;
}

Tensor celu_kernel(const Tensor& self, const Scalar& /*alpha*/) {
    return real_only_meta(self);
}

Tensor& celu_inplace_kernel(Tensor& self, const Scalar& /*alpha*/) {
    check_real_only_operand(self);
    return self;
}

Tensor leaky_relu_kernel(const Tensor& self, const Scalar& /*negative_slope*/) {
    return real_only_meta(self);
}

Tensor& leaky_relu_inplace_kernel(Tensor& self, const Scalar& /*negative_slope*/) {
    check_real_only_operand(self);
    return self;
}

Tensor hardsigmoid_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& hardsigmoid_inplace_kernel(Tensor& self) {
    check_real_only_inplace(self);
    return self;
}

Tensor hardswish_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& hardswish_inplace_kernel(Tensor& self) {
    check_real_only_inplace(self);
    return self;
}

Tensor hardtanh_kernel(const Tensor& self, const Scalar& /*min_val*/,
                       const Scalar& /*max_val*/) {
    // The band clamp runs on real numbers only: integers answer in single
    // precision, and a boolean, 8-bit float or complex operand is refused.
    return real_only_meta(self);
}

Tensor& hardtanh_inplace_kernel(Tensor& self, const Scalar& /*min_val*/,
                                const Scalar& /*max_val*/) {
    check_real_only_operand(self);
    return self;
}

Tensor tanhshrink_kernel(const Tensor& self) {
    return real_math_meta(self);
}

Tensor softshrink_kernel(const Tensor& self, const Scalar& /*lambd*/) {
    check_shrink_dtype(self, "softshrink");
    return unary_meta(self);
}

Tensor hardshrink_kernel(const Tensor& self, const Scalar& /*lambd*/) {
    check_shrink_dtype(self, "hardshrink");
    return unary_meta(self);
}

Tensor relu6_kernel(const Tensor& self) {
    return real_only_meta(self);
}

Tensor& relu6_inplace_kernel(Tensor& self) {
    check_real_only_operand(self);
    return self;
}

Tensor log_sigmoid_kernel(const Tensor& self) {
    return real_only_meta(self);
}

// ---------------------------------------------------------------------------
// Rounding and sign.
// ---------------------------------------------------------------------------

Tensor floor_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return unary_meta(self);
}

Tensor ceil_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return unary_meta(self);
}

Tensor round_kernel(const Tensor& self) {
    // The rounding sweep keeps every real operand's own width and has no
    // complex form.
    if (isComplexType(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return unary_meta(self);
}

Tensor trunc_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return unary_meta(self);
}

Tensor& trunc_inplace_kernel(Tensor& self) {
    if (isComplexType(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    return self;
}

Tensor frac_kernel(const Tensor& self) {
    const DType dt = self.dtype();
    if (isComplexType(dt)) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    // The fractional part has no whole-number pass to run in.
    if (isIntegralType(dt)) {
        TP_THROW(NotImplementedError, "frac is not implemented for '",
                 toString(dt), "'");
    }
    return unary_meta(self);
}

Tensor& frac_inplace_kernel(Tensor& self) {
    const DType dt = self.dtype();
    if (isComplexType(dt)) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
    if (isIntegralType(dt)) {
        TP_THROW(NotImplementedError, "frac is not implemented for '",
                 toString(dt), "'");
    }
    return self;
}

Tensor sign_kernel(const Tensor& self) {
    // The sign map runs on real lanes and complex lanes alike and answers in
    // the operand's own type.
    return unary_meta(self);
}

Tensor& sign_inplace_kernel(Tensor& self) {
    return self;
}

// sgn is the complex-aware sign: it keeps the input dtype, including for
// complex inputs.
Tensor sgn_kernel(const Tensor& self) {
    return unary_meta(self);
}

Tensor& sgn_inplace_kernel(Tensor& self) {
    return self;
}

// ---------------------------------------------------------------------------
// Clamps.  A scalar bound keeps the input's geometry and type; a tensor
// bound broadcasts like any binary pointwise op and promotes the pair.  The
// band comparison runs on real elements only, so complex planes and 8-bit
// floats are refused.
// ---------------------------------------------------------------------------

void check_clamp_dtype(const Tensor& self) {
    if (isComplexType(self.dtype()) || isFloat8Type(self.dtype())) {
        TP_THROW(TypeError, "Unsupported dtype");
    }
}

Tensor clamp_min_scalar_kernel(const Tensor& self, const Scalar& /*min*/) {
    check_clamp_dtype(self);
    return unary_meta(self);
}

Tensor clamp_max_scalar_kernel(const Tensor& self, const Scalar& /*max*/) {
    check_clamp_dtype(self);
    return unary_meta(self);
}

Tensor clamp_min_tensor_kernel(const Tensor& self, const Tensor& min) {
    check_all_meta(self, min);
    check_clamp_dtype(self);
    return empty_meta(broadcast2(self, min), self.dtype(), self.device());
}

Tensor clamp_max_tensor_kernel(const Tensor& self, const Tensor& max) {
    check_all_meta(self, max);
    check_clamp_dtype(self);
    return empty_meta(broadcast2(self, max), self.dtype(), self.device());
}

// An in-place clamp writes element data a meta tensor does not own, so the
// result is the operand itself: its geometry and type are already the ones
// the write would leave behind.
Tensor& clamp_inplace_kernel(Tensor& self, const std::optional<Scalar>& /*min*/,
                             const std::optional<Scalar>& /*max*/) {
    check_clamp_dtype(self);
    return self;
}

Tensor& clamp_tensor_inplace_kernel(Tensor& self,
                                    const std::optional<Tensor>& /*min*/,
                                    const std::optional<Tensor>& /*max*/) {
    check_clamp_dtype(self);
    return self;
}

Tensor& clamp_min_scalar_inplace_kernel(Tensor& self, const Scalar& /*min*/) {
    check_clamp_dtype(self);
    return self;
}

Tensor& clamp_max_scalar_inplace_kernel(Tensor& self, const Scalar& /*max*/) {
    check_clamp_dtype(self);
    return self;
}

Tensor& clamp_min_tensor_inplace_kernel(Tensor& self, const Tensor& /*min*/) {
    check_clamp_dtype(self);
    return self;
}

Tensor& clamp_max_tensor_inplace_kernel(Tensor& self, const Tensor& /*max*/) {
    check_clamp_dtype(self);
    return self;
}

// ---------------------------------------------------------------------------
// Power.
// ---------------------------------------------------------------------------

DType pow_scalar_result_dtype(const Tensor& self, const Scalar& exponent) {
    if (self.dtype() == DType::Bool) {
        TP_THROW(TypeError, "pow is not supported for bool tensors");
    }
    if (isIntegralType(self.dtype()) && exponent.isIntegral() &&
        exponent.to<int64_t>() < 0) {
        TP_THROW(RuntimeError, "Integers to negative integer powers are not allowed.");
    }
    return result_type(exponent, self.dtype());
}

Tensor pow_tensor_scalar_kernel(const Tensor& self, const Scalar& exponent) {
    return empty_meta(shape_of(self), pow_scalar_result_dtype(self, exponent),
                      self.device());
}

Tensor pow_tensor_tensor_kernel(const Tensor& self, const Tensor& exponent) {
    check_all_meta(self, exponent);
    // A boolean base or exponent takes part in the promotion like any
    // whole-number operand; only the scalar-exponent spellings refuse it.
    return empty_meta(broadcast2(self, exponent),
                      promoteTypes(self.dtype(), exponent.dtype()),
                      self.device());
}

Tensor pow_scalar_tensor_kernel(const Scalar& base, const Tensor& exponent) {
    return empty_meta(shape_of(exponent), result_type(base, exponent.dtype()),
                      exponent.device());
}

// ---------------------------------------------------------------------------
// Gated linear unit: the activation axis is split in half, gated, and the
// two halves are multiplied pointwise, so the result drops half of that
// axis and keeps everything else.
// ---------------------------------------------------------------------------

Tensor glu_kernel(const Tensor& self, int64_t dim) {
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "glu does not support 0-dimensional tensors");
    }
    const int64_t nd = self.dim();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {
        TP_THROW(IndexError, "glu: dimension out of range");
    }
    const int64_t size = self.size(dim);
    if (size % 2 != 0) {
        TP_THROW(RuntimeError, "Halving dimension must be even, but dimension ",
                 dim, " is size ", size);
    }
    std::vector<int64_t> out = shape_of(self);
    out[static_cast<size_t>(dim)] /= 2;
    return empty_meta(out, self.dtype(), self.device());
}

// ---------------------------------------------------------------------------
// Saved-activation backwards.  Every gradient of this family is a per-element
// map over the saved forward plane, and the two pairing styles split the
// family in two.
//
// The pair forms pair the two planes as a broadcast at the promoted width, so
// their answer is that broadcast.
//
// The saved-activation forms read both planes linearly at the gradient's own
// width and answer the gradient's own geometry.  The linear read turns into
// two reachability requirements the sweep imposes: the saved plane must carry
// the gradient's dtype, and it must hold at least as many values as the
// gradient -- anything shorter or differently typed would have the reads run
// past it.  An empty gradient answers before either plane is inspected.
// ---------------------------------------------------------------------------

Tensor binary_same_answer(const Tensor& grad_output, const Tensor& self) {
    check_all_meta(grad_output, self);
    return empty_meta(broadcast2(grad_output, self),
                      promoteTypes(grad_output.dtype(), self.dtype()),
                      grad_output.device());
}

Tensor activation_backward_answer(const char* name, const Tensor& grad_output,
                                  const Tensor& self) {
    check_all_meta(grad_output, self);
    const Tensor result = empty_meta(shape_of(grad_output), grad_output.dtype(),
                                     grad_output.device());
    if (grad_output.numel() == 0) {
        return result;
    }
    if (self.dtype() != grad_output.dtype()) {
        TP_THROW(RuntimeError, name, ": the saved plane is read at the gradient's ",
                 toString(grad_output.dtype()), " width, but carries ",
                 toString(self.dtype()));
    }
    if (self.numel() < grad_output.numel()) {
        TP_THROW(RuntimeError, name, ": the sweep reads ", grad_output.numel(),
                 " values but the saved plane holds ", self.numel());
    }
    return result;
}

Tensor sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    return binary_same_answer(grad_output, output);
}

Tensor tanh_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    return binary_same_answer(grad_output, output);
}

Tensor logit_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& /*eps*/) {
    return binary_same_answer(grad_output, self);
}

Tensor hardshrink_backward_kernel(const Tensor& grad_out, const Tensor& self,
                                  const Scalar& /*lambd*/) {
    check_shrink_dtype(self, "hardshrink_backward");
    return binary_same_answer(grad_out, self);
}

Tensor softshrink_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& /*lambd*/) {
    check_shrink_dtype(self, "softshrink_backward");
    return binary_same_answer(grad_output, self);
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                            const std::string& approximate) {
    if (approximate != "none" && approximate != "tanh") {
        TP_THROW(ValueError, "approximate argument must be either none or tanh, but got ",
                 approximate);
    }
    return activation_backward_answer("gelu_backward", grad_output, self);
}

Tensor hardtanh_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& /*min_val*/, const Scalar& /*max_val*/) {
    return activation_backward_answer("hardtanh_backward", grad_output, self);
}

Tensor hardswish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_answer("hardswish_backward", grad_output, self);
}

Tensor silu_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_answer("silu_backward", grad_output, self);
}

Tensor hardsigmoid_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_answer("hardsigmoid_backward", grad_output, self);
}

Tensor leaky_relu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& /*negative_slope*/,
                                  bool /*self_is_result*/) {
    return activation_backward_answer("leaky_relu_backward", grad_output, self);
}

Tensor elu_backward_kernel(const Tensor& grad_output, const Scalar& /*alpha*/,
                           const Scalar& /*scale*/, const Scalar& /*input_scale*/,
                           bool /*is_result*/, const Tensor& self_or_result) {
    return activation_backward_answer("elu_backward", grad_output, self_or_result);
}

Tensor softplus_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& /*beta*/, const Scalar& /*threshold*/) {
    return activation_backward_answer("softplus_backward", grad_output, self);
}

Tensor mish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    return activation_backward_answer("mish_backward", grad_output, self);
}

Tensor log_sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    check_all_meta(grad_output, self);
    const Tensor result = empty_meta(shape_of(grad_output), grad_output.dtype(),
                                     grad_output.device());
    if (grad_output.numel() == 0) {
        return result;
    }
    const DType dt = grad_output.dtype();
    if (dt != DType::Float32 && dt != DType::Float64 && dt != DType::Float16 &&
        dt != DType::BFloat16) {
        TP_THROW(TypeError, "Unsupported dtype for log_sigmoid_backward");
    }
    if (self.dtype() != grad_output.dtype()) {
        TP_THROW(RuntimeError, "log_sigmoid_backward: the saved plane is read at the gradient's ",
                 toString(grad_output.dtype()), " width, but carries ",
                 toString(self.dtype()));
    }
    if (self.numel() < grad_output.numel()) {
        TP_THROW(RuntimeError, "log_sigmoid_backward: the sweep reads ", grad_output.numel(),
                 " values but the saved plane holds ", self.numel());
    }
    return result;
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const Scalar& /*threshold*/) {
    return activation_backward_answer("threshold_backward", grad_output, self);
}

Tensor rrelu_with_noise_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                        const Tensor& noise, const Scalar& /*lower*/,
                                        const Scalar& /*upper*/, bool training,
                                        bool /*self_is_result*/) {
    check_all_meta(grad_output, self);
    check_all_meta(grad_output, noise);
    if (training) {
        if (shape_of(grad_output) != shape_of(self) ||
            shape_of(grad_output) != shape_of(noise)) {
            TP_THROW(RuntimeError, "rrelu_with_noise_backward: shape mismatch");
        }
    } else if (shape_of(grad_output) != shape_of(self)) {
        TP_THROW(RuntimeError,
                 "rrelu_with_noise: expected noise to have the same shape as input");
    }
    const Tensor result = empty_meta(shape_of(grad_output), grad_output.dtype(),
                                     grad_output.device());
    if (grad_output.numel() == 0) {
        return result;
    }
    if (self.dtype() != grad_output.dtype() ||
        (training && noise.dtype() != grad_output.dtype())) {
        TP_THROW(RuntimeError, "rrelu_with_noise_backward: the saved planes are read at the gradient's ",
                 toString(grad_output.dtype()), " width but carry a different one");
    }
    return result;
}

Tensor glu_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim) {
    check_all_meta(grad_output, self);
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "glu does not support 0-dimensional tensors");
    }
    const int64_t lo = -self.dim(), hi = self.dim() - 1;
    if (dim < lo || dim > hi) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 lo, ", ", hi, "], but got ", dim, ")");
    }
    if (dim < 0) dim += self.dim();
    const int64_t n_in = self.size(dim);
    if (n_in % 2 != 0) {
        TP_THROW(RuntimeError, "Halving dimension must be even, but dimension ",
                 dim, " is size ", n_in);
    }
    const int64_t half = n_in / 2;
    Tensor first_half = self.slice(dim, 0, half);
    Tensor second_half = self.slice(dim, half, n_in);
    Tensor sig_second = second_half.sigmoid();
    Tensor grad_first = grad_output * sig_second;
    Tensor grad_second = grad_output * first_half * sig_second * (1 - sig_second);
    return Tensor::cat({grad_first, grad_second}, dim);
}

// ---------------------------------------------------------------------------
// PReLU: one slope per channel, but the output keeps the input's geometry
// and element type (the weight is cast to the input's dtype when used).
// ---------------------------------------------------------------------------

Tensor prelu_kernel(const Tensor& self, const Tensor& /*weight*/) {
    return unary_meta(self);
}

// ---------------------------------------------------------------------------
// Scans: each slice along `dim` is folded left to right, so the answer keeps
// the input geometry.  An integral input (booleans included) answers in Int64
// unless the caller names a dtype; floating and complex inputs keep their own.
// ---------------------------------------------------------------------------

int64_t wrap_scan_dim(int64_t dim, int64_t ndim) {
    if (ndim == 0) {
        if (dim == -1 || dim == 0) return 0;
        TP_THROW(IndexError,
                 "Dimension out of range for a scalar tensor (expected -1 or "
                 "0, but got ", dim, ")");
    }
    return wrap_dim(dim, ndim);
}

DType scan_out_dtype(const Tensor& self, const std::optional<DType>& dtype) {
    return dtype.value_or(isIntegralType(self.dtype(), true) ? DType::Int64
                                                             : self.dtype());
}

void check_scan_dtype(DType out_dtype, const char* op) {
    if (!is_scalar_dtype(out_dtype) && !isComplexType(out_dtype)) {
        TP_THROW(TypeError, op, ": unsupported dtype");
    }
}

Tensor cumsum_kernel(const Tensor& self, int64_t dim,
                     std::optional<DType> dtype) {
    wrap_scan_dim(dim, self.dim());
    const DType out_dtype = scan_out_dtype(self, dtype);
    check_scan_dtype(out_dtype, "cumsum");
    return empty_meta(shape_of(self), out_dtype, self.device());
}

Tensor& cumsum_inplace_kernel(Tensor& self, int64_t dim,
                              std::optional<DType> dtype) {
    cumsum_kernel(self, dim, dtype);
    return self;
}

Tensor cumprod_kernel(const Tensor& self, int64_t dim,
                      std::optional<DType> dtype) {
    wrap_scan_dim(dim, self.dim());
    const DType out_dtype = scan_out_dtype(self, dtype);
    check_scan_dtype(out_dtype, "cumprod");
    return empty_meta(shape_of(self), out_dtype, self.device());
}

Tensor& cumprod_inplace_kernel(Tensor& self, int64_t dim,
                               std::optional<DType> dtype) {
    cumprod_kernel(self, dim, dtype);
    return self;
}

// ---------------------------------------------------------------------------
// Outer product: two vectors multiply into a matrix whose types promote.
// ---------------------------------------------------------------------------

Tensor outer_kernel(const Tensor& self, const Tensor& vec2) {
    if (self.dim() != 1 || vec2.dim() != 1) {
        TP_THROW(RuntimeError, "1D tensors expected, but got ", self.dim(),
                 "D and ", vec2.dim(), "D tensors");
    }
    return empty_meta({self.numel(), vec2.numel()},
                      promoteTypes(self.dtype(), vec2.dtype()),
                      self.device());
}

} // anonymous namespace

TENSORPLAY_LIBRARY_IMPL(Meta, MetaActivations) {
    // Activations.
    m.impl("relu", relu_kernel);
    m.impl("relu_", relu_inplace_kernel);
    m.impl("gelu", gelu_kernel);
    m.impl("gelu_", gelu_inplace_kernel);
    m.impl("tanh", tanh_kernel);
    m.impl("tanh_", tanh_inplace_kernel);
    m.impl("sigmoid", sigmoid_kernel);
    m.impl("sigmoid_", sigmoid_inplace_kernel);
    m.impl("silu_", silu_inplace_kernel);
    m.impl("mish", mish_kernel);
    m.impl("mish_", mish_inplace_kernel);
    m.impl("softplus", softplus_kernel);
    m.impl("softplus_", softplus_inplace_kernel);
    m.impl("elu", elu_kernel);
    m.impl("elu_", elu_inplace_kernel);
    m.impl("selu", selu_kernel);
    m.impl("selu_", selu_inplace_kernel);
    m.impl("celu", celu_kernel);
    m.impl("celu_", celu_inplace_kernel);
    m.impl("leaky_relu", leaky_relu_kernel);
    m.impl("leaky_relu_", leaky_relu_inplace_kernel);
    m.impl("hardsigmoid", hardsigmoid_kernel);
    m.impl("hardsigmoid_", hardsigmoid_inplace_kernel);
    m.impl("hardswish", hardswish_kernel);
    m.impl("hardswish_", hardswish_inplace_kernel);
    m.impl("hardtanh", hardtanh_kernel);
    m.impl("hardtanh_", hardtanh_inplace_kernel);
    m.impl("tanhshrink", tanhshrink_kernel);
    m.impl("softshrink", softshrink_kernel);
    m.impl("hardshrink", hardshrink_kernel);
    m.impl("relu6", relu6_kernel);
    m.impl("relu6_", relu6_inplace_kernel);
    m.impl("log_sigmoid", log_sigmoid_kernel);

    // Rounding and sign.
    m.impl("floor", floor_kernel);
    m.impl("ceil", ceil_kernel);
    m.impl("round", round_kernel);
    m.impl("trunc", trunc_kernel);
    m.impl("trunc_", trunc_inplace_kernel);
    m.impl("frac", frac_kernel);
    m.impl("frac_", frac_inplace_kernel);
    m.impl("sign", sign_kernel);
    m.impl("sign_", sign_inplace_kernel);
    m.impl("sgn", sgn_kernel);
    m.impl("sgn_", sgn_inplace_kernel);

    // Clamps.  The scalar forms are reachable both through the public
    // `clamp_min`/`clamp_max` functions (which dispatch to the .Scalar
    // keys) and through the C++ Tensor methods (which dispatch to the
    // unsuffixed keys); both spellings are registered.
    m.impl("clamp_min", clamp_min_scalar_kernel);
    m.impl("clamp_min.Scalar", clamp_min_scalar_kernel);
    m.impl("clamp_max", clamp_max_scalar_kernel);
    m.impl("clamp_max.Scalar", clamp_max_scalar_kernel);
    m.impl("clamp_min.Tensor", clamp_min_tensor_kernel);
    m.impl("clamp_max.Tensor", clamp_max_tensor_kernel);
    m.impl("clamp_", clamp_inplace_kernel);
    m.impl("clamp_.Scalar", clamp_inplace_kernel);
    m.impl("clamp_.Tensor", clamp_tensor_inplace_kernel);
    m.impl("clamp_min_", clamp_min_scalar_inplace_kernel);
    m.impl("clamp_min_.Scalar", clamp_min_scalar_inplace_kernel);
    m.impl("clamp_max_", clamp_max_scalar_inplace_kernel);
    m.impl("clamp_max_.Scalar", clamp_max_scalar_inplace_kernel);
    m.impl("clamp_min_.Tensor", clamp_min_tensor_inplace_kernel);
    m.impl("clamp_max_.Tensor", clamp_max_tensor_inplace_kernel);

    // Power.
    m.impl("pow.Tensor_Scalar", pow_tensor_scalar_kernel);
    m.impl("pow.Tensor_Tensor", pow_tensor_tensor_kernel);
    m.impl("pow.Scalar", pow_scalar_tensor_kernel);

    // Gated linear unit and PReLU.
    m.impl("glu", glu_kernel);
    m.impl("glu_backward", glu_backward_kernel);
    m.impl("sigmoid_backward", sigmoid_backward_kernel);
    m.impl("tanh_backward", tanh_backward_kernel);
    m.impl("logit_backward", logit_backward_kernel);
    m.impl("hardshrink_backward", hardshrink_backward_kernel);
    m.impl("softshrink_backward", softshrink_backward_kernel);
    m.impl("gelu_backward", gelu_backward_kernel);
    m.impl("hardtanh_backward", hardtanh_backward_kernel);
    m.impl("hardswish_backward", hardswish_backward_kernel);
    m.impl("silu_backward", silu_backward_kernel);
    m.impl("hardsigmoid_backward", hardsigmoid_backward_kernel);
    m.impl("leaky_relu_backward", leaky_relu_backward_kernel);
    m.impl("elu_backward", elu_backward_kernel);
    m.impl("softplus_backward", softplus_backward_kernel);
    m.impl("mish_backward", mish_backward_kernel);
    m.impl("log_sigmoid_backward", log_sigmoid_backward_kernel);
    m.impl("threshold_backward", threshold_backward_kernel);
    m.impl("rrelu_with_noise_backward", rrelu_with_noise_backward_kernel);
    m.impl("prelu", prelu_kernel);

    // Scans and the outer product.
    m.impl("cumsum", cumsum_kernel);
    m.impl("cumsum_", cumsum_inplace_kernel);
    m.impl("cumprod", cumprod_kernel);
    m.impl("cumprod_", cumprod_inplace_kernel);
    m.impl("outer", outer_kernel);
}

} // namespace meta
} // namespace tensorplay