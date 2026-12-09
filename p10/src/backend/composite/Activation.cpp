// Composite kernels: rrelu / rrelu_.
// Both draw into a fresh noise buffer through rrelu_with_noise, which applies
// uniform slopes in training and the midpoint slope otherwise.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cmath>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

void check_rrelu_bounds(const Scalar& lower, const Scalar& upper, bool check_finite) {
    const double l = lower.toDouble();
    const double u = upper.toDouble();
    if (check_finite) {
        if (!std::isfinite(l)) {
            TP_THROW(RuntimeError, "rrelu: lower bound must be finite, got ", l);
        }
        if (!std::isfinite(u)) {
            TP_THROW(RuntimeError, "rrelu: upper bound must be finite, got ", u);
        }
    }
    if (!(l <= u)) {
        TP_THROW(RuntimeError,
                 "Lower bound should be less than or equal to the upper bound");
    }
}

} // anonymous namespace

Tensor rrelu_native(const Tensor& self, const Scalar& lower, const Scalar& upper,
                    bool training, std::optional<Generator> generator) {
    check_rrelu_bounds(lower, upper, true);
    Tensor noise = ops::empty_like(self);
    return ops::rrelu_with_noise(self, noise, lower, upper, training, generator);
}

Tensor& rrelu__native(Tensor& self, const Scalar& lower, const Scalar& upper,
                      bool training, std::optional<Generator> generator) {
    check_rrelu_bounds(lower, upper, false);
    Tensor noise = ops::empty_like(self);
    ops::rrelu_with_noise_(self, noise, lower, upper, training, generator);
    return self;
}

// The randomized form fills the noise plane as it answers: one slope per
// non-positive element, and a unit factor wherever the value already passes
// through.  The eval form draws nothing, so it leaves the plane untouched and
// scales the non-positive side by the midpoint of the bounds.
Tensor rrelu_with_noise_native(const Tensor& self, Tensor& noise,
                               const Scalar& lower, const Scalar& upper,
                               bool training,
                               std::optional<Generator> generator) {
    if (!training) {
        const double slope = (lower.toDouble() + upper.toDouble()) / 2.0;
        return ops::leaky_relu(self, Scalar(slope));
    }
    TP_CHECK(noise.is_contiguous(),
             "rrelu_with_noise: noise tensor must be contiguous");
    TP_CHECK(noise.dtype() == self.dtype(),
             "rrelu_with_noise: noise tensor must have the same dtype as the "
             "input");
    if (self.numel() == 0) {
        return ops::empty_like(self);
    }
    if (noise.dtype() == DType::Float32) {
        ops::uniform_(noise, lower.toDouble(), upper.toDouble(),
                      std::move(generator));
    } else {
        // The draw serves single precision planes; a narrower factor plane is
        // filled from a wide draw and narrowed once.
        Tensor wide = ops::empty_like(self, DType::Float32, self.device());
        ops::uniform_(wide, lower.toDouble(), upper.toDouble(),
                      std::move(generator));
        ops::copy_(noise, wide.to(noise.dtype()));
    }
    const Tensor positive = ops::gt(self, Scalar(0.0));
    Tensor result = ops::where(positive, self, ops::mul(self, noise));
    // A positive element keeps its own value, so its factor is one rather than
    // the slope the draw landed there.
    ops::copy_(noise, ops::where(positive, Scalar(1.0), noise));
    return result;
}

Tensor& rrelu_with_noise__native(Tensor& self, Tensor& noise,
                                 const Scalar& lower, const Scalar& upper,
                                 bool training,
                                 std::optional<Generator> generator) {
    Tensor result = rrelu_with_noise_native(self, noise, lower, upper, training,
                                            std::move(generator));
    ops::copy_(self, result);
    return self;
}

// The forward walk laid the factor beside each element, so the gradient reads
// that plane back when training.  Without a draw the factor is the midpoint
// slope on the non-positive side and one elsewhere.
Tensor rrelu_with_noise_backward_native(const Tensor& grad_output,
                                        const Tensor& self,
                                        const Tensor& noise,
                                        const Scalar& lower,
                                        const Scalar& upper, bool training,
                                        bool self_is_result) {
    (void)self_is_result;
    if (training) {
        TP_CHECK(grad_output.shape() == self.shape() &&
                     grad_output.shape() == noise.shape(),
                 "rrelu_with_noise_backward: shape mismatch");
        return ops::mul(grad_output, noise);
    }
    const double slope = (lower.toDouble() + upper.toDouble()) / 2.0;
    const Tensor factor =
        ops::where(ops::gt(self, Scalar(0.0)), Scalar(1.0), Scalar(slope))
            .to(self.dtype());
    return ops::mul(grad_output, factor);
}

TENSORPLAY_LIBRARY_IMPL(Composite, ActivationComposite) {
    m.impl("rrelu", rrelu_native);
    m.impl("rrelu_", rrelu__native);
    m.impl("rrelu_with_noise", rrelu_with_noise_native);
    m.impl("rrelu_with_noise_", rrelu_with_noise__native);
    m.impl("rrelu_with_noise_backward", rrelu_with_noise_backward_native);
}

} // namespace composite
} // namespace tensorplay
