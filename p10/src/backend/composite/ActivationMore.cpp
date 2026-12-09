// Composite kernels for the extended activation family.  These are thin
// wrappers: the elementwise math already lives in dedicated CPU kernels, so
// each entry here either re-composes the clamp family through the generic
// clamp op (the bounded-side helpers are clamp with one bound omitted) or
// forwards to the functional kernel and lands the result in the
// caller-provided output tensor.
//
//   clamp_max/min(.out|.Tensor_out): clamp with only max/min set.
//   clamp_max_/.Tensor, clamp_min_/.Tensor: in-place flavors; the functional
//       result is computed first and then copied into self, so an input that
//       aliases the bound stays well-defined.
//   *_backward.grad_input / *.out: evaluate the registered functional op and
//       assign the result into the out/grad_input argument.
//   log_sigmoid.out: log_sigmoid output component of the forward pair; the
//       saved buffer is only consumed by the backward pass.
//   logcumsumexp.out: running log-sum-exp scan along dim, result written to
//       the caller's tensor.

#include "CompositeCommon.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

Tensor& write_activation_out(const char* op, Tensor value, Tensor& out) {
    if (!out.defined()) {
        out = std::move(value);
        return out;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match input dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

// clamp_max(self, max) == clamp(self, min=nullopt, max)
Tensor& clamp_max_out_native(const Tensor& self, const Scalar& max, Tensor& out) {
    return write_activation_out("clamp_max", ops::clamp(self, std::nullopt, max),
                                out);
}

Tensor& clamp_max_tensor_out_native(const Tensor& self, const Tensor& max,
                                    Tensor& out) {
    return write_activation_out("clamp_max", ops::clamp_max(self, max), out);
}

Tensor& clamp_max__tensor_native(Tensor& self, const Tensor& max) {
    Tensor result = ops::clamp_max(self, max);
    ops::copy_(self, result);
    return self;
}

// clamp_min(self, min) == clamp(self, min, max=nullopt)
Tensor& clamp_min_out_native(const Tensor& self, const Scalar& min, Tensor& out) {
    return write_activation_out("clamp_min", ops::clamp(self, min, std::nullopt),
                                out);
}

Tensor& clamp_min_tensor_out_native(const Tensor& self, const Tensor& min,
                                    Tensor& out) {
    return write_activation_out("clamp_min", ops::clamp_min(self, min), out);
}

Tensor& clamp_min__tensor_native(Tensor& self, const Tensor& min) {
    Tensor result = ops::clamp_min(self, min);
    ops::copy_(self, result);
    return self;
}

Tensor& gelu_backward_grad_input_native(const Tensor& grad_output,
                                        const Tensor& self,
                                        const std::string& approximate,
                                        Tensor& grad_input) {
    return write_activation_out(
        "gelu_backward", ops::gelu_backward(grad_output, self, std::move(approximate)),
        grad_input);
}

Tensor& silu_backward_grad_input_native(const Tensor& grad_output,
                                        const Tensor& self, Tensor& grad_input) {
    return write_activation_out("silu_backward", ops::silu_backward(grad_output, self),
                                grad_input);
}

Tensor& hardsigmoid_backward_grad_input_native(const Tensor& grad_output,
                                               const Tensor& self,
                                               Tensor& grad_input) {
    return write_activation_out("hardsigmoid_backward",
                                ops::hardsigmoid_backward(grad_output, self),
                                grad_input);
}

Tensor& hardshrink_backward_grad_input_native(const Tensor& grad_out,
                                              const Tensor& self, const Scalar& lambd,
                                              Tensor& grad_input) {
    return write_activation_out("hardshrink_backward",
                                ops::hardshrink_backward(grad_out, self, lambd),
                                grad_input);
}

Tensor& softshrink_backward_grad_input_native(const Tensor& grad_output,
                                              const Tensor& self, const Scalar& lambd,
                                              Tensor& grad_input) {
    return write_activation_out("softshrink_backward",
                                ops::softshrink_backward(grad_output, self, lambd),
                                grad_input);
}

Tensor& softplus_backward_grad_input_native(const Tensor& grad_output,
                                            const Tensor& self, const Scalar& beta,
                                            const Scalar& threshold,
                                            Tensor& grad_input) {
    return write_activation_out(
        "softplus_backward",
        ops::softplus_backward(grad_output, self, beta, threshold), grad_input);
}

Tensor& leaky_relu_backward_grad_input_native(const Tensor& grad_output,
                                              const Tensor& self,
                                              const Scalar& negative_slope,
                                              bool self_is_result,
                                              Tensor& grad_input) {
    return write_activation_out(
        "leaky_relu_backward",
        ops::leaky_relu_backward(grad_output, self, negative_slope, self_is_result),
        grad_input);
}

Tensor& elu_backward_grad_input_native(const Tensor& grad_output, const Scalar& alpha,
                                       const Scalar& scale, const Scalar& input_scale,
                                       bool is_result,
                                       const Tensor& self_or_result,
                                       Tensor& grad_input) {
    return write_activation_out(
        "elu_backward",
        ops::elu_backward(grad_output, alpha, scale, input_scale, is_result,
                          self_or_result),
        grad_input);
}

Tensor& glu_backward_grad_input_native(const Tensor& grad_output,
                                       const Tensor& self, int64_t dim,
                                       Tensor& grad_input) {
    return write_activation_out("glu_backward", ops::glu_backward(grad_output, self, dim),
                                grad_input);
}

// threshold_backward: positions with self <= threshold carry no gradient,
// elsewhere the incoming grad passes through (the functional kernel encodes
// this as threshold() with value = 0).
Tensor& threshold_backward_grad_input_native(const Tensor& grad_output,
                                             const Tensor& self,
                                             const Scalar& threshold,
                                             Tensor& grad_input) {
    return write_activation_out("threshold_backward",
                                ops::threshold_backward(grad_output, self, threshold),
                                grad_input);
}

Tensor& hardsigmoid_out_native(const Tensor& self, Tensor& out) {
    return write_activation_out("hardsigmoid", ops::hardsigmoid(self), out);
}

Tensor& hardswish_out_native(const Tensor& self, Tensor& out) {
    return write_activation_out("hardswish", ops::hardswish(self), out);
}

Tensor& log_sigmoid_out_native(const Tensor& self, Tensor& out) {
    return write_activation_out("log_sigmoid",
                                std::get<0>(ops::log_sigmoid_forward(self)),
                                out);
}

Tensor& logcumsumexp_out_native(const Tensor& self, int64_t dim, Tensor& out) {
    if (out.defined()) {
        if (out.dtype() != self.dtype()) {
            TP_THROW(RuntimeError, "logcumsumexp: output dtype must match input dtype");
        }
        if (out.device() != self.device()) {
            TP_THROW(RuntimeError, "logcumsumexp: output device must match input device");
        }
    }
    const Tensor value = ops::logcumsumexp(self, dim);
    if (!out.defined()) {
        out = value;
        return out;
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

}  // namespace

// The rectifier with a learned slope: a positive lane passes through, every
// other lane is scaled by its slope.  A single-element slope is shared and
// reads against the payload as it is; a per-channel slope is laid along the
// channel axis, which is the second one whenever there is one, and broadcasts
// over the rest.
//
//   prelu            -- the public entry, slope held flat
//   _prelu_kernel    -- the elementwise entry, slope already broadcastable
//   _prelu_kernel_backward -- both gradients over the broadcast geometry
Tensor prelu_slope(const Tensor& self, const Tensor& weight) {
    if (weight.numel() == 1) return weight;
    std::vector<int64_t> shape(static_cast<size_t>(self.dim()), 1);
    if (self.dim() >= 2) {
        shape[1] = weight.numel();
    } else if (self.dim() == 1) {
        shape[0] = weight.numel();
    }
    return ops::reshape(weight, shape);
}

Tensor prelu_native(const Tensor& self, const Tensor& weight) {
    const Tensor slope = weight.dtype() == self.dtype()
        ? weight
        : ops::to(weight, self.dtype());
    return ops::where(ops::gt(self, Scalar(0)), self,
                      ops::mul(self, prelu_slope(self, slope)));
}

Tensor _prelu_kernel_native(const Tensor& self, const Tensor& weight) {
    return ops::where(ops::gt(self, Scalar(0)), self, ops::mul(self, weight));
}

std::tuple<Tensor, Tensor> _prelu_kernel_backward_native(
    const Tensor& grad_output,
    const Tensor& self,
    const Tensor& weight) {
    TP_CHECK(
        self.dtype() == weight.dtype() &&
            self.dtype() == grad_output.dtype(),
        "_prelu_kernel_backward: input, weight and grad_output must share "
        "one dtype");
    // The slope is a constant of the forward pass, so the gradient of the
    // input is the incoming one scaled the same way the forward scaled the
    // lane; the slope's own gradient is the lane times the incoming one,
    // gathered over the geometry the three share.
    const Tensor positive = ops::gt(self, Scalar(0));
    const Tensor grad_input = ops::where(
        positive, grad_output, ops::mul(weight, grad_output));
    const Tensor grad_weight = ops::where(
        positive, ops::zeros_like(self), ops::mul(self, grad_output));
    return {grad_input, grad_weight};
}

TENSORPLAY_LIBRARY_IMPL(Composite, ActivationMoreComposite) {
    m.impl("prelu", prelu_native);
    m.impl("_prelu_kernel", _prelu_kernel_native);
    m.impl("_prelu_kernel_backward", _prelu_kernel_backward_native);
    m.impl("clamp_max.out", clamp_max_out_native);
    m.impl("clamp_max.Tensor_out", clamp_max_tensor_out_native);
    m.impl("clamp_max_.Tensor", clamp_max__tensor_native);
    m.impl("clamp_min.out", clamp_min_out_native);
    m.impl("clamp_min.Tensor_out", clamp_min_tensor_out_native);
    m.impl("clamp_min_.Tensor", clamp_min__tensor_native);
    m.impl("gelu_backward.grad_input", gelu_backward_grad_input_native);
    m.impl("silu_backward.grad_input", silu_backward_grad_input_native);
    m.impl("hardsigmoid_backward.grad_input",
           hardsigmoid_backward_grad_input_native);
    m.impl("hardshrink_backward.grad_input",
           hardshrink_backward_grad_input_native);
    m.impl("softshrink_backward.grad_input",
           softshrink_backward_grad_input_native);
    m.impl("softplus_backward.grad_input", softplus_backward_grad_input_native);
    m.impl("leaky_relu_backward.grad_input",
           leaky_relu_backward_grad_input_native);
    m.impl("elu_backward.grad_input", elu_backward_grad_input_native);
    m.impl("glu_backward.grad_input", glu_backward_grad_input_native);
    m.impl("threshold_backward.grad_input", threshold_backward_grad_input_native);
    m.impl("hardsigmoid.out", hardsigmoid_out_native);
    m.impl("hardswish.out", hardswish_out_native);
    m.impl("log_sigmoid.out", log_sigmoid_out_native);
    m.impl("logcumsumexp.out", logcumsumexp_out_native);
}

}  // namespace composite
}  // namespace tensorplay
