// Backend-neutral kernels for the backward-helper operators that the
// generated autograd nodes dispatch through.  Each kernel composes
// dispatched primitives, so a single Composite-key registration serves
// every backend: the inner ops resolve to the caller's device kernels.

#include "CompositeCommon.h"
#include "ManualNodes.h"

#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

// d(tr(A))/dA = I on the two trailing axes.  A batched trace reduces only
// those axes, so the incoming gradient is reshaped to the batch shape with
// 1x1 trailing axes and the identity broadcasts over it.
Tensor trace_backward_impl(const Tensor& grad,
                           const std::vector<int64_t>& sizes) {
    TP_CHECK(sizes.size() >= 2,
             "trace_backward expects an input with at least 2 dimensions");
    const int64_t m = sizes[sizes.size() - 2];
    const int64_t n = sizes[sizes.size() - 1];
    std::vector<int64_t> grad_shape(sizes.begin(), sizes.end() - 2);
    grad_shape.push_back(1);
    grad_shape.push_back(1);
    const Tensor g = ops::reshape(grad, grad_shape);
    return ops::mul(ops::eye(m, n, grad.dtype(), grad.device()), g);
}

// masked_select keeps the true positions of the mask in order; scattering
// the incoming gradient into a zero buffer of the input's shape with the
// same mask inverts it exactly.
Tensor masked_select_backward_impl(const Tensor& grad, const Tensor& input,
                                   const Tensor& mask) {
    return ops::masked_scatter(ops::zeros_like(input), mask, grad);
}

// Route every gradient entry back to its winning position through
// scatter_add, so ties accumulate instead of overwrite.
Tensor cummaxmin_backward_impl(const Tensor& grad, const Tensor& input,
                               const Tensor& indices, int64_t dim) {
    return tensorplay::tpx::cummaxmin_backward(grad, input, indices, dim);
}

Tensor cumprod_backward_impl(const Tensor& grad, const Tensor& input,
                             int64_t dim, const Tensor& output) {
    return tensorplay::tpx::cumprod_backward(grad, input, dim, output);
}

// The five folds a scatter step can apply.  The gradient of each one reads the
// same fold again, so the split here decides which closed form is written.
enum class Fold { Sum, Prod, Mean, Min, Max };

Fold parse_fold(const std::string& reduce) {
    if (reduce == "sum") return Fold::Sum;
    if (reduce == "prod") return Fold::Prod;
    if (reduce == "mean") return Fold::Mean;
    if (reduce == "amin") return Fold::Min;
    if (reduce == "amax") return Fold::Max;
    TP_THROW(ValueError,
             "reduce argument must be one of 'sum', 'prod', 'mean', 'amin', "
             "'amax' but got: " + reduce);
}

Tensor folded(const Tensor& self, int64_t dim, const Tensor& index,
              const Tensor& src, const std::string& reduce,
              bool include_self) {
    return ops::scatter_reduce(self, dim, index, src, reduce, include_self);
}

// How many entries meet at each destination slot: the incoming width of the
// slot itself when it participates, plus one per scattered entry that lands
// there.
Tensor slot_counts(const Tensor& grad, int64_t dim, const Tensor& index,
                   const Tensor& src, bool include_self) {
    Tensor counts = include_self ? ops::ones_like(grad) : ops::zeros_like(grad);
    counts = ops::scatter_add(counts, dim, index, ops::ones_like(src));
    return ops::masked_fill(counts, ops::eq(counts, Scalar(0)), Scalar(1.0));
}

// A sum sends the whole incoming gradient back to its slot; excluding the
// original input zeroes the slots that were written.
Tensor scatter_self_gradient(const Tensor& grad, const Tensor& self,
                             int64_t dim, const Tensor& index,
                             const Tensor& src, const std::string& reduce,
                             bool include_self) {
    switch (parse_fold(reduce)) {
        case Fold::Sum:
            return include_self
                ? grad
                : ops::scatter(grad, dim, index, Scalar(0));
        case Fold::Mean: {
            const Tensor counts =
                slot_counts(grad, dim, index, src, include_self);
            const Tensor share = ops::div(grad, counts);
            return include_self
                ? share
                : ops::scatter(share, dim, index, Scalar(0));
        }
        case Fold::Min:
        case Fold::Max: {
            // The winner takes the gradient; when several entries equal the
            // fold's answer they share it.
            const Tensor result =
                folded(self, dim, index, src, reduce, include_self);
            const Tensor value = ops::gather(result, dim, index);
            const Tensor self_wins =
                ops::to(ops::eq(self, result), self.dtype());
            const Tensor src_wins =
                ops::to(ops::eq(src, value), src.dtype());
            const Tensor winners =
                ops::scatter_add(self_wins, dim, index, src_wins);
            const Tensor share = ops::div(grad, winners);
            const Tensor out = ops::mul(self_wins, share);
            return include_self
                ? out
                : ops::scatter(out, dim, index, Scalar(0));
        }
        case Fold::Prod: {
            // A zero lane carries no product; the fold over the lanes that are
            // left, times the lane itself, is the derivative of the product.
            const Tensor kept = ops::masked_fill(
                self, ops::eq(self, Scalar(0)), Scalar(1.0));
            const Tensor product = folded(
                kept, dim, index, src, reduce, include_self);
            const Tensor out =
                ops::div(ops::mul(grad, product), kept);
            return include_self
                ? out
                : ops::scatter(out, dim, index, Scalar(0));
        }
    }
    return grad;
}

Tensor scatter_src_gradient(const Tensor& grad, const Tensor& self,
                            int64_t dim, const Tensor& index,
                            const Tensor& src, const std::string& reduce,
                            bool include_self) {
    switch (parse_fold(reduce)) {
        case Fold::Sum:
            return ops::gather(grad, dim, index);
        case Fold::Mean: {
            const Tensor counts =
                slot_counts(grad, dim, index, src, include_self);
            return ops::div(
                ops::gather(grad, dim, index),
                ops::gather(counts, dim, index));
        }
        case Fold::Min:
        case Fold::Max: {
            // Excluding the original input only changes the input gradient;
            // every scattered entry still shares the slot's gradient.
            const Tensor result =
                folded(self, dim, index, src, reduce, include_self);
            const Tensor value = ops::gather(result, dim, index);
            const Tensor self_wins =
                ops::to(ops::eq(self, result), self.dtype());
            const Tensor src_wins =
                ops::to(ops::eq(src, value), src.dtype());
            const Tensor winners =
                ops::scatter_add(self_wins, dim, index, src_wins);
            const Tensor share = ops::div(grad, winners);
            return ops::mul(
                src_wins, ops::gather(share, dim, index));
        }
        case Fold::Prod: {
            // A single zero among the scattered lanes is the only place where
            // the product's derivative differs from the plain share: the
            // derivative there is the product of the other lanes.
            const Tensor src_zero = ops::eq(src, Scalar(0));
            const Tensor zeros = ops::scatter_add(
                ops::zeros_like(self), dim, index,
                ops::to(src_zero, self.dtype()));
            const Tensor zeros_here =
                ops::gather(zeros, dim, index);
            const Tensor only_zero =
                ops::logical_and(src_zero, ops::eq(zeros_here, Scalar(1)));
            const Tensor kept = ops::masked_fill(
                src, only_zero, Scalar(1.0));
            const Tensor without_zero =
                folded(self, dim, index, kept, reduce, include_self);
            const Tensor result =
                folded(self, dim, index, src, reduce, include_self);
            const Tensor shared = ops::div(
                ops::gather(ops::mul(grad, result), dim, index),
                ops::masked_fill(src, src_zero, Scalar(1.0)));
            return ops::where(
                only_zero,
                ops::gather(ops::mul(grad, without_zero), dim, index),
                shared);
        }
    }
    return ops::gather(grad, dim, index);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(Composite, BackwardHelperComposites) {
    m.impl("trace_backward", trace_backward_impl);
    m.impl("masked_select_backward", masked_select_backward_impl);
    m.impl("cummaxmin_backward", cummaxmin_backward_impl);
    m.impl("cumprod_backward", cumprod_backward_impl);
    m.impl("_scatter_reduce_backward_self", scatter_self_gradient);
    m.impl("_scatter_reduce_backward_src", scatter_src_gradient);
}

} // namespace composite
} // namespace tensorplay
