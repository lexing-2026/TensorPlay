// Composite kernels for the ranking, embedding and poisson losses.
//
// Each entry point is the plain expression of its definition over elementwise
// and reduction operators, so a backend that carries those blocks serves the
// loss without a dedicated kernel.  The reductions follow the enum the schema
// passes: 0 keeps one number per lane, 1 averages over every lane, 2 adds them.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cmath>
#include <cstdint>
#include <tuple>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

constexpr int64_t kReductionNone = 0;
constexpr int64_t kReductionMean = 1;
constexpr int64_t kReductionSum = 2;

void check_reduction(int64_t reduction) {
    if (reduction != kReductionNone && reduction != kReductionMean &&
        reduction != kReductionSum) {
        TP_THROW(ValueError, "Invalid reduction mode");
    }
}

Tensor reduce_loss(const Tensor& loss, int64_t reduction) {
    if (reduction == kReductionNone) {
        return loss;
    }
    if (reduction == kReductionMean) {
        return ops::mean(loss);
    }
    return ops::sum(loss);
}

// A mean forward shares its element count with every incoming gradient.
double mean_scale(int64_t reduction, int64_t count) {
    return reduction == kReductionMean && count > 0
        ? 1.0 / static_cast<double>(count)
        : 1.0;
}

Tensor zeros_like_of(const Tensor& t) {
    return t * 0;
}

Tensor positive_part(const Tensor& x) {
    return ops::clamp_min(x, Scalar(0.0));
}

} // namespace

// max(0, margin - (x1 - x2) * t): the deviation's sign flips with the target,
// and the walk appends the margin before the clamp.
Tensor margin_ranking_loss_native(
    const Tensor& input1, const Tensor& input2, const Tensor& target,
    double margin, int64_t reduction) {
    check_reduction(reduction);
    const Tensor loss =
        positive_part(ops::neg(input1 - input2) * target + Scalar(margin));
    return reduce_loss(loss, reduction);
}

// Only the lanes whose margin expression stays positive carry slope; the
// second operand answers the negation of the first.
std::tuple<Tensor, Tensor> margin_ranking_loss_backward_native(
    const Tensor& grad_output, const Tensor& input1, const Tensor& input2,
    const Tensor& target, double margin, int64_t reduction) {
    check_reduction(reduction);
    const Tensor active =
        ops::gt(ops::neg(input1 - input2) * target + Scalar(margin), Scalar(0.0))
            .to(input1.dtype());
    Tensor grad = ops::neg(active) * target * grad_output * Scalar(
        mean_scale(reduction, input1.numel()));
    return std::make_tuple(grad, ops::neg(grad));
}

// x for a target of 1, max(0, margin - x) for -1, and their sum otherwise.
Tensor hinge_embedding_loss_native(
    const Tensor& input, const Tensor& target, double margin,
    int64_t reduction) {
    check_reduction(reduction);
    const Tensor zero = zeros_like_of(input);
    const Tensor margin_part = Tensor::where(
        target.ne(Scalar(1)), positive_part(Scalar(margin) - input), zero);
    const Tensor self_part =
        Tensor::where(target.ne(Scalar(-1)), input, zero);
    return reduce_loss(margin_part + self_part, reduction);
}

// The slope is 1 for a target of 1, the margin's activity for -1, and one plus
// that activity otherwise.
Tensor hinge_embedding_loss_backward_native(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    double margin, int64_t reduction) {
    check_reduction(reduction);
    const Tensor ones = Tensor::ones_like(input);
    const Tensor active =
        ops::gt(Scalar(margin) - input, Scalar(0.0)).to(input.dtype());
    const Tensor slope = Tensor::where(
        target.eq(Scalar(1)), ones,
        Tensor::where(
            target.eq(Scalar(-1)), ops::neg(active), ones - active));
    return slope * grad_output * Scalar(mean_scale(reduction, input.numel()));
}

// log(1 + exp(-t * x)), the logistic penalty of the signed score.
Tensor soft_margin_loss_native(
    const Tensor& input, const Tensor& target, int64_t reduction) {
    check_reduction(reduction);
    const Tensor loss =
        ops::log(ops::add(ops::exp(ops::neg(input * target)), Scalar(1.0)));
    return reduce_loss(loss, reduction);
}

// 1 - cos when the target is 1, max(0, cos - margin) when it is -1, and
// nothing for any other lane.  The norms and the dot product share the row
// walk.
Tensor cosine_embedding_loss_native(
    const Tensor& x1, const Tensor& x2, const Tensor& target, double margin,
    int64_t reduction) {
    check_reduction(reduction);
    const Tensor n1 = ops::pow(x1, Scalar(2)).sum(std::vector<int64_t>{1});
    const Tensor n2 = ops::pow(x2, Scalar(2)).sum(std::vector<int64_t>{1});
    const Tensor cos =
        (x1 * x2).sum(std::vector<int64_t>{1}) / ops::sqrt(n1 * n2);
    const Tensor zero = zeros_like_of(cos);
    const Tensor loss = Tensor::where(
        target.eq(Scalar(1)), Scalar(1.0) - cos,
        Tensor::where(
            target.eq(Scalar(-1)), positive_part(cos - Scalar(margin)), zero));
    return reduce_loss(loss, reduction);
}

// The row slope of the loss scales both planes: the partial with respect to an
// operand is the other operand over the norm product, minus the cosine times
// the operand over its own squared norm.
std::tuple<Tensor, Tensor> cosine_embedding_loss_backward_native(
    const Tensor& grad_output, const Tensor& x1, const Tensor& x2,
    const Tensor& target, double margin, int64_t reduction) {
    check_reduction(reduction);
    const int64_t rows = x1.size(0);
    const Tensor n1 = ops::pow(x1, Scalar(2)).sum(std::vector<int64_t>{1});
    const Tensor n2 = ops::pow(x2, Scalar(2)).sum(std::vector<int64_t>{1});
    const Tensor d = ops::clamp_min(ops::sqrt(n1 * n2), Scalar(1e-12));
    const Tensor cos = (x1 * x2).sum(std::vector<int64_t>{1}) / d;

    const Tensor ones = Tensor::ones({rows}, x1.dtype(), x1.device());
    const Tensor zero = zeros_like_of(ones);
    Tensor dl_dcos = Tensor::where(
        target.eq(Scalar(1)), ops::neg(ones),
        Tensor::where(
            target.eq(Scalar(-1)),
            ops::gt(cos - Scalar(margin), Scalar(0.0)).to(x1.dtype()), zero));
    dl_dcos = dl_dcos * Scalar(mean_scale(reduction, rows));

    const Tensor c = cos.unsqueeze(1);
    const Tensor g1 = x2 / d.unsqueeze(1) - c * (x1 / n1.unsqueeze(1));
    const Tensor g2 = x1 / d.unsqueeze(1) - c * (x2 / n2.unsqueeze(1));
    const Tensor scale = (dl_dcos * grad_output).unsqueeze(1);
    return std::make_tuple(g1 * scale, g2 * scale);
}

// exp(x) - t x when the rate is read on a log scale, x - t log(x + eps)
// otherwise, plus the Stirling term for positive targets when requested.
Tensor poisson_nll_loss_native(
    const Tensor& input, const Tensor& target, bool log_input, bool full,
    double eps, int64_t reduction) {
    check_reduction(reduction);
    Tensor loss = log_input
        ? ops::exp(input) - target * input
        : input - target * ops::log(input + Scalar(eps));
    if (full) {
        const Tensor pos = ops::gt(target, Scalar(1));
        const Tensor t_safe = Tensor::where(pos, target, Tensor::ones_like(target));
        // x * log(y) with the zero factor of x answered as zero.
        const Tensor xlogy = Tensor::where(
            target.eq(Scalar(0)), zeros_like_of(target), target * ops::log(t_safe));
        const Tensor stirling =
            (xlogy - target + ops::log(t_safe * Scalar(2.0 * M_PI)) * Scalar(0.5)) *
            pos.to(input.dtype());
        loss = loss + stirling;
    }
    return reduce_loss(loss, reduction);
}

// The Stirling term does not depend on the input, so `full` never reaches the
// gradient: exp(x) - t, or 1 - t / (x + eps).
Tensor poisson_nll_loss_backward_native(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    bool log_input, bool full, double eps, int64_t reduction) {
    check_reduction(reduction);
    (void)full;
    const Tensor slope = log_input ? ops::exp(input) - target
                                   : Scalar(1.0) - target / (input + Scalar(eps));
    return slope * grad_output * Scalar(mean_scale(reduction, input.numel()));
}

} // namespace composite
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Composite, ExtraLoss) {
    using namespace tensorplay::composite;
    m.impl("margin_ranking_loss", margin_ranking_loss_native);
    m.impl("margin_ranking_loss_backward", margin_ranking_loss_backward_native);
    m.impl("hinge_embedding_loss", hinge_embedding_loss_native);
    m.impl("hinge_embedding_loss_backward", hinge_embedding_loss_backward_native);
    m.impl("soft_margin_loss", soft_margin_loss_native);
    m.impl("cosine_embedding_loss", cosine_embedding_loss_native);
    m.impl("cosine_embedding_loss_backward", cosine_embedding_loss_backward_native);
    m.impl("poisson_nll_loss", poisson_nll_loss_native);
    m.impl("poisson_nll_loss_backward", poisson_nll_loss_backward_native);
}
