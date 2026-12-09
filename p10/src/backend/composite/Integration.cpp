// Composite kernels: the trapezoid fold and its backward pass, together with
// the trapz spellings that forward to it.

#include "Tensor.h"
#include "Dispatcher.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

Tensor trapz_x_native(const Tensor& y, const Tensor& x, int64_t dim) {
    return ops::trapezoid(y, std::optional<Tensor>(x), Scalar(1), dim);
}

Tensor trapz_dx_native(const Tensor& y, double dx, int64_t dim) {
    return ops::trapezoid(y, std::nullopt, Scalar(dx), dim);
}

namespace {

int64_t integration_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
        TP_THROW(IndexError, "Dimension out of range");
    }
    return dim;
}

// Half the sum of the two samples that bound a segment, one entry shorter than
// the axis it runs along.
Tensor mean_heights(const Tensor& y, int64_t d) {
    const int64_t n = y.size(d);
    return ops::mul(
        ops::add(ops::narrow(y, d, 0, n - 1), ops::narrow(y, d, 1, n - 1)),
        Scalar(0.5));
}

// The width of every segment, one entry shorter than the axis.
Tensor segment_widths(const Tensor& x, int64_t d) {
    const int64_t n = x.size(d);
    return ops::sub(ops::narrow(x, d, 1, n - 1), ops::narrow(x, d, 0, n - 1));
}

// A coordinate list that is one-dimensional spans the sampling axis of every
// other axis of the payload, so it is laid along `d` before it is read; the
// other axes stay one wide and broadcast.
Tensor span_coordinates(const Tensor& x, int64_t d, int64_t ndim) {
    if (x.dim() != 1 || ndim <= 1) return x;
    std::vector<int64_t> view(static_cast<size_t>(ndim), 1);
    view[static_cast<size_t>(d)] = x.size(0);
    return ops::reshape(x, view);
}

// Half of the two neighbouring segment widths at each sample, with the two end
// samples keeping the single width that touches them.
Tensor point_weights(const Tensor& x, int64_t d) {
    const int64_t n = x.size(d);
    if (n < 2) return x;
    const Tensor segs = segment_widths(x, d);
    if (n == 2) {
        const Tensor half = ops::mul(segs, Scalar(0.5));
        return ops::cat({half, half}, d);
    }
    const Tensor inner = ops::add(
        ops::narrow(segs, d, 0, n - 2), ops::narrow(segs, d, 1, n - 2));
    return ops::mul(
        ops::cat({ops::narrow(segs, d, 0, 1), inner,
                  ops::narrow(segs, d, n - 2, 1)},
                 d),
        Scalar(0.5));
}

// A uniform spacing puts half the width at the two end samples and the whole
// width between them.
Tensor uniform_weights(int64_t n, double dx, const Tensor& like) {
    if (n < 2) {
        return ops::full({n}, Scalar(dx), like.dtype(), like.device());
    }
    return ops::cat(
        {ops::full({1}, Scalar(0.5 * dx), like.dtype(), like.device()),
         ops::full({std::max<int64_t>(n - 2, 0)}, Scalar(dx), like.dtype(),
                   like.device()),
         ops::full({1}, Scalar(0.5 * dx), like.dtype(), like.device())},
        0);
}

// The incoming gradient of a fold along `d`, weighted per sample.  A weight
// list names one entry per sample, so it is laid along the sampling axis with
// every other axis one wide; the gradient gains that axis before the product.
Tensor weighted_gradient(const Tensor& grad, int64_t d, Tensor weights) {
    if (weights.dtype() != grad.dtype()) {
        weights = ops::to(weights, grad.dtype());
    }
    std::vector<int64_t> view(static_cast<size_t>(grad.dim() + 1), 1);
    view[static_cast<size_t>(d)] = weights.numel();
    return ops::mul(
        ops::unsqueeze(grad, d), ops::reshape(weights, view));
}

} // anonymous

Tensor trapezoid_native(
    const Tensor& y,
    const std::optional<Tensor>& x,
    const Scalar& dx,
    int64_t dim) {
    const int64_t d = integration_dim(dim, y.dim());
    const int64_t n = y.size(d);
    if (n < 2) {
        return ops::sum(ops::narrow(y, d, 0, 0), {d}, false);
    }
    Tensor average = mean_heights(y, d);
    if (x.has_value() && x->defined()) {
        const Tensor xb = span_coordinates(*x, d, y.dim());
        average = ops::mul(average, segment_widths(xb, d));
    } else {
        average = ops::mul(average, dx);
    }
    return ops::sum(average, {d}, false);
}

Tensor trapezoid_backward_native(
    const Tensor& grad,
    const std::optional<Tensor>& x,
    const std::vector<int64_t>& ysizes,
    const Scalar& dx,
    int64_t dim) {
    const int64_t ndim = static_cast<int64_t>(ysizes.size());
    const int64_t d = integration_dim(dim, ndim);
    const int64_t n = ysizes[static_cast<size_t>(d)];
    if (n < 2) {
        return ops::zeros(ysizes, grad.dtype(), grad.device());
    }
    if (!x.has_value() || !x->defined()) {
        return weighted_gradient(
            grad, d, uniform_weights(n, dx.toDouble(), grad));
    }
    if (x->dim() == 1) {
        return weighted_gradient(grad, d, point_weights(*x, 0));
    }
    // Coordinates that carry the payload's own shape need no axis laid out;
    // the weights meet the gradient element for element.
    Tensor weights = point_weights(*x, d);
    if (weights.dtype() != grad.dtype()) {
        weights = ops::to(weights, grad.dtype());
    }
    return ops::mul(ops::unsqueeze(grad, d), weights);
}

TENSORPLAY_LIBRARY_IMPL(Composite, IntegrationComposite) {
    m.impl("trapz.x", trapz_x_native);
    m.impl("trapz.dx", trapz_dx_native);
    m.impl("trapezoid", trapezoid_native);
    m.impl("_trapezoid_backward", trapezoid_backward_native);
}

} // namespace composite
} // namespace tensorplay
