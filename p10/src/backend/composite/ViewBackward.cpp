// Composite kernels: the adjoints of the view family.
//
// Every one of them is a linear rearrangement of the incoming gradient, so it
// needs no scan of its own: a permutation is undone by the inverse
// permutation, a slice is undone by scattering each kept position back into a
// zero field, and a window unfold is undone by adding every window back into
// the position it read.

#include "CompositeCommon.h"

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

// A count carrying an index list is read one element per word.
constexpr DType kIndexDType = DType::Int32;

std::vector<int64_t> sizes_of(const Tensor& t) {
    // shape() hands back a fresh container, so the copy is taken once instead
    // of pairing iterators from two temporaries.
    const Size shape = t.shape();
    return std::vector<int64_t>(shape.begin(), shape.end());
}

// The kept range of one axis under the Python slice protocol: a negative end
// counts from the tail, and both ends are clamped into the axis.
struct SliceRange {
    int64_t begin;
    int64_t stop;
    int64_t step;
};

SliceRange slice_range(int64_t length, std::optional<int64_t> start,
                       std::optional<int64_t> end, int64_t step) {
    TP_CHECK(step > 0, "slice backward: the step must be positive");
    int64_t begin = start.value_or(0);
    if (begin < 0) begin += length;
    begin = std::clamp(begin, int64_t(0), length);
    int64_t stop = end.value_or(length);
    if (stop < 0) stop += length;
    stop = std::clamp(stop, int64_t(0), length);
    if (stop < begin) stop = begin;
    return SliceRange{begin, stop, step};
}

int64_t range_count(const SliceRange& range) {
    return (range.stop - range.begin + range.step - 1) / range.step;
}

} // namespace

// Undo a permutation: output axis k is read from input axis dims[k], so the
// inverse reorders the gradient by the opposite list.
Tensor permute_backward_native(const Tensor& grad, const Tensor& self,
                               const std::vector<int64_t>& dims) {
    (void)self;
    const int64_t ndim = grad.dim();
    TP_CHECK(
        static_cast<int64_t>(dims.size()) == ndim,
        "permute_backward: dims size mismatch");
    if (ndim == 0) return ops::clone(grad);
    std::vector<int64_t> inverse(static_cast<size_t>(ndim), 0);
    std::vector<bool> seen(static_cast<size_t>(ndim), false);
    for (int64_t i = 0; i < ndim; ++i) {
        const int64_t axis = wrap_dim(dims[static_cast<size_t>(i)], ndim);
        TP_CHECK(
            !seen[static_cast<size_t>(axis)],
            "permute_backward: dims must be a permutation of the axes");
        seen[static_cast<size_t>(axis)] = true;
        inverse[static_cast<size_t>(axis)] = i;
    }
    return ops::permute(grad, inverse);
}

// Undo a slice: the gradient spans the kept positions in order, so each one is
// scattered into a zero field at the position the slice read.
Tensor slice_backward_native(const Tensor& grad, const Tensor& self,
                             int64_t dim, std::optional<int64_t> start,
                             std::optional<int64_t> end, int64_t step) {
    const int64_t d = wrap_dim(dim, self.dim());
    const SliceRange range =
        slice_range(self.size(d), start, end, step);
    TP_CHECK(
        range_count(range) == grad.size(d),
        "slice backward: the gradient extent does not match the slice");
    Tensor out = ops::zeros(sizes_of(self), grad.dtype(), grad.device());
    const Tensor kept = ops::arange(
        Scalar(range.begin), Scalar(range.stop), Scalar(range.step),
        kIndexDType, grad.device());
    return ops::index_add(out, d, kept, grad);
}

// Squeeze every axis of length one, which is what the axis-less spelling asks
// for.
Tensor squeeze_all_native(const Tensor& self) {
    Tensor out = self;
    for (int64_t d = self.dim() - 1; d >= 0; --d) {
        if (self.size(d) == 1) {
            out = ops::squeeze(out, d);
        }
    }
    return out;
}

// A sliding window is one gather per window offset: window slot k holds the
// positions k, k + step, ... of the sampled axis, so each slot is a strided
// slice and the slots join along a new trailing axis.
Tensor unfold_native(const Tensor& self, int64_t dimension, int64_t size,
                     int64_t step) {
    const int64_t dim = wrap_dim(dimension, self.dim());
    const int64_t length = self.size(dim);
    TP_CHECK(size >= 0, "unfold: size must be non-negative");
    TP_CHECK(step > 0, "unfold: step must be positive");
    TP_CHECK(
        size <= length,
        "unfold: size ", size, " is larger than the dimension size ", length);
    const int64_t windows = size == 0 ? 0 : (length - size) / step + 1;
    if (size == 0) {
        std::vector<int64_t> shape = sizes_of(self);
        shape[static_cast<size_t>(dim)] = windows;
        shape.push_back(0);
        return ops::zeros(shape, self.dtype(), self.device());
    }
    std::vector<Tensor> slots;
    slots.reserve(static_cast<size_t>(size));
    for (int64_t k = 0; k < size; ++k) {
        slots.push_back(ops::slice(
            self, dim, k, k + (windows - 1) * step + 1, step));
    }
    return ops::stack(slots, self.dim());
}

// Undo an unfold: every window adds its share back into the positions it read.
Tensor unfold_backward_native(const Tensor& grad,
                              const std::vector<int64_t>& input_sizes,
                              int64_t dim, int64_t size, int64_t step) {
    const int64_t ndim = static_cast<int64_t>(input_sizes.size());
    const int64_t d = wrap_dim(dim, ndim);
    TP_CHECK(step > 0, "unfold backward: the step must be positive");
    TP_CHECK(
        grad.dim() == ndim + 1,
        "unfold backward: the gradient does not carry a window axis");
    TP_CHECK(
        grad.size(ndim) == size,
        "unfold backward: the window axis does not match the size");
    if (size == 0) {
        return ops::zeros(input_sizes, grad.dtype(), grad.device());
    }
    const int64_t windows = grad.size(d);
    Tensor out = ops::zeros(input_sizes, grad.dtype(), grad.device());
    for (int64_t k = 0; k < size; ++k) {
        const Tensor slot = ops::select(grad, ndim, k);
        const Tensor target = ops::arange(
            Scalar(k), Scalar(k + windows * step), Scalar(step),
            kIndexDType, grad.device());
        out = ops::index_add(out, d, target, slot);
    }
    return out;
}

// Undo a constant pad: the pad list is negated, which turns the framing into
// the matching crop of the padded gradient.
Tensor constant_pad_nd_backward_native(const Tensor& grad_output,
                                       const std::vector<int64_t>& pad) {
    std::vector<int64_t> negated = pad;
    for (int64_t& count : negated) {
        count = -count;
    }
    return ops::constant_pad_nd(grad_output, negated, Scalar(0));
}

// The adjoint of a payload is its last two axes swapped; a payload with fewer
// than two axes is unchanged.
Tensor adjoint_native(const Tensor& self) {
    const int64_t ndim = self.dim();
    if (ndim < 2) return ops::clone(self);
    std::vector<int64_t> dims(static_cast<size_t>(ndim));
    std::iota(dims.begin(), dims.end(), int64_t(0));
    std::swap(dims[static_cast<size_t>(ndim - 1)],
              dims[static_cast<size_t>(ndim - 2)]);
    return ops::permute(self, dims);
}

TENSORPLAY_LIBRARY_IMPL(Composite, ViewBackwardComposite) {
    m.impl("permute_backward", permute_backward_native);
    m.impl("slice_backward", slice_backward_native);
    m.impl("squeeze", squeeze_all_native);
    m.impl("unfold", unfold_native);
    m.impl("unfold_backward", unfold_backward_native);
    m.impl("constant_pad_nd_backward", constant_pad_nd_backward_native);
    m.impl("adjoint", adjoint_native);
}

} // namespace composite
} // namespace tensorplay
