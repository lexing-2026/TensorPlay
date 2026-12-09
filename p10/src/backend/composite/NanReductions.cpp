// Composite kernels: reducing folds that skip the lanes which hold no number.
//
// A fold that skips such a lane is the plain fold over a copy where the lane
// reads as zero, and the mean adds the count of the lanes that were read.  Both
// are laid out from entries that read either storage, so a payload in words and
// a payload in texels answer the same way.

#include "CompositeCommon.h"
#include "Exception.h"
#include "Dispatcher.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <limits>
#include <optional>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

// Every axis when the caller names none; the fold entries want the list
// spelled out rather than left empty.
std::vector<int64_t> reduced_axes(
    const Tensor& self,
    const std::vector<int64_t>& axes) {
    if (!axes.empty()) return axes;
    std::vector<int64_t> all;
    for (int64_t d = 0; d < self.dim(); ++d) all.push_back(d);
    return all;
}

// The fold over a copy whose unreadable lanes are zero, in the width the answer
// lands in: a float keeps its own width and every other element widens to a
// whole number of the widest kind, as a count does.
Tensor zeroed_sum(
    const Tensor& self,
    const std::vector<int64_t>& axes,
    bool keepdim) {
    const DType out_dtype =
        isFloatingType(self.dtype()) ? self.dtype() : DType::Int64;
    const Tensor zeroed =
        isFloatingType(self.dtype()) ? ops::nan_to_num(self) : self;
    if (self.dim() == 0) {
        return ops::sum(zeroed, out_dtype);
    }
    return ops::sum(zeroed, reduced_axes(self, axes), keepdim, out_dtype);
}

} // anonymous

Tensor nansum_native(
    const Tensor& self,
    const std::vector<int64_t>& dim,
    bool keepdim) {
    if (isComplexType(self.dtype())) {
        TP_THROW(RuntimeError, "nansum does not support complex inputs");
    }
    return zeroed_sum(self, dim, keepdim);
}

Tensor nanmean_native(
    const Tensor& self,
    std::optional<int64_t> dim,
    bool keepdim,
    std::optional<DType> dtype) {
    const DType accumulate_dtype = dtype.value_or(DType::Undefined);
    if (!isFloatingType(self.dtype()) && !isComplexType(self.dtype())) {
        TP_THROW(
            TypeError,
            "nanmean(): expected input to have floating point or complex dtype but got ",
            toString(self.dtype()));
    }
    if (accumulate_dtype != DType::Undefined &&
        !isFloatingType(accumulate_dtype) &&
        !isComplexType(accumulate_dtype)) {
        TP_THROW(
            TypeError,
            "nanmean(): could not infer output dtype. Optional dtype must be either a floating point or complex dtype. Got: ",
            toString(accumulate_dtype));
    }

    // A narrow float is accumulated in single precision, which is the width the
    // count and the quotient are formed in.
    Tensor x = self;
    if (accumulate_dtype != DType::Undefined && x.dtype() != accumulate_dtype) {
        x = ops::to(x, accumulate_dtype);
    } else if (isReducedFloatingType(x.dtype()) &&
               accumulate_dtype == DType::Undefined) {
        x = ops::to(x, DType::Float32);
    }

    std::vector<int64_t> axes;
    if (dim.has_value()) {
        axes.push_back(*dim);
    }
    const DType total_dtype =
        isFloatingType(x.dtype()) ? x.dtype() : DType::Float32;
    const Tensor total = zeroed_sum(x, axes, keepdim);
    const std::vector<int64_t> read_axes = reduced_axes(x, axes);
    const Tensor readable = ops::logical_not(ops::isnan(x));
    Tensor count = x.dim() == 0
        ? ops::sum(readable, DType::Int64)
        : ops::sum(readable, read_axes, keepdim, DType::Int64);
    const Tensor denominator = ops::to(count, total_dtype);
    const Tensor quotient = ops::div(total, denominator);
    const Tensor missing = ops::eq(count, Scalar(int64_t(0)));
    const Tensor unfolded = ops::where(
        missing,
        ops::full_like(quotient,
                       Scalar(std::numeric_limits<double>::quiet_NaN())),
        quotient);
    return unfolded.to(
        accumulate_dtype != DType::Undefined ? accumulate_dtype : self.dtype());
}

TENSORPLAY_LIBRARY_IMPL(Composite, NanReductionsComposite) {
    m.impl("nansum", nansum_native);
    m.impl("nanmean", nanmean_native);
}

} // namespace composite
} // namespace tensorplay
