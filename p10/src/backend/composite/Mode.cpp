// Composite kernel: mode, the most frequent value along one axis.
//
// Ordering the axis first puts equal values next to each other, so the runs of
// the ordered span are exactly the groups of equal values.  Counting a run is a
// scatter of ones onto the run identifier and a gather back to the elements,
// and the winner is the first run whose length reaches the maximum: because the
// span is ascending, the first run of that length is the smallest winning
// value, and its first element names the original position.  A run of unruly
// values is counted as one run too, so the answer matches a walk that treats
// them as equal to one another.

#include "CompositeCommon.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

bool is_float_payload(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16;
}

// Whether the payload only knows byte-sized states.  Ordering walks need a word
// per element, so such a payload is read through a wider view and the answer
// narrows back once.
bool is_byte_payload(DType dtype) {
    return dtype == DType::Bool || dtype == DType::Int8 ||
           dtype == DType::UInt8;
}

std::tuple<Tensor, Tensor> mode_impl(const Tensor& self, int64_t dim,
                                     bool keepdim) {
    const int64_t ndim = self.dim();
    const Device dev = self.device();
    if (ndim == 0) {
        if (dim != 0 && dim != -1) {
            TP_THROW(IndexError,
                     "Dimension out of range for scalar mode input: ", dim);
        }
        Tensor values = ops::empty({}, self.dtype(), dev);
        ops::copy_(values, self);
        Tensor indices = ops::zeros({}, DType::Int64, dev);
        return {values, indices};
    }
    dim = wrap_dim(dim, ndim);
    const int64_t axis_size = self.size(dim);
    if (axis_size == 0) {
        TP_THROW(RuntimeError, "mode(): Expected reduction dim ", dim,
                 " to have non-zero size");
    }

    const bool byte_coded = is_byte_payload(self.dtype());
    const Tensor operand = byte_coded ? self.to(DType::Int32) : self;
    const bool floating = is_float_payload(operand.dtype());

    std::vector<int64_t> run_shape =
        static_cast<std::vector<int64_t>>(operand.shape());
    run_shape[static_cast<size_t>(dim)] = 1;

    Tensor sorted_values;
    Tensor order;
    std::tie(sorted_values, order) = ops::sort(operand, dim, false);

    const Tensor head = ops::slice(sorted_values, dim, 0, axis_size - 1, 1);
    const Tensor tail =
        ops::slice(sorted_values, dim, 1, std::nullopt, 1);
    // Two neighbours continue the same run when they hold the same value, and
    // two unruly values count as the same value for that purpose.  An integral
    // payload has no such neighbour, so only a measured span pays for the extra
    // comparison.
    Tensor same = ops::eq(head, tail);
    if (floating) {
        same = ops::logical_or(
            same, ops::logical_and(ops::ne(head, head), ops::ne(tail, tail)));
    }
    // The first element always opens a run, and every later boundary is a run
    // start.  The mask stays a word so that the span can cross into a payload
    // the device keeps in words.
    const Tensor starts =
        ops::cat({ops::ones(run_shape, DType::Int32, dev),
                  ops::logical_not(same).to(DType::Int32)},
                 dim);
    const Tensor run_id =
        ops::sub(ops::cumsum(starts, dim, DType::Int64), Scalar(int64_t(1)));

    // Ones scattered onto the run identifiers count each run; gathering those
    // counts back onto the elements repeats a run's length across its span.
    Tensor lengths = ops::zeros_like(sorted_values, DType::Float32);
    ops::scatter_add_(lengths, dim, run_id,
                      ops::ones_like(sorted_values, DType::Float32));
    const Tensor counts = ops::gather(lengths, dim, run_id);
    const Tensor longest = std::get<0>(ops::max(counts, dim, true));
    const Tensor candidates = ops::logical_and(
        ops::ne(starts, Scalar(int64_t(0))), ops::eq(counts, longest));

    // A winning run is named by its first element.  Equal lengths are settled
    // by the earlier candidate, which is the smaller of the two values because
    // the span is ascending.
    const Tensor markers = ops::where(
        candidates, ops::ones_like(sorted_values, DType::Float32),
        ops::zeros_like(sorted_values, DType::Float32));
    const Tensor winner = ops::argmax(markers, dim, true);
    Tensor values = ops::gather(sorted_values, dim, winner);
    Tensor indices = ops::gather(order, dim, winner);
    if (floating) {
        // An unruly winner reports the last of its run rather than the first,
        // which is the position a walk that names the final element of the
        // winning run would hand back.
        const Tensor run_end = ops::add(
            winner, ops::sub(ops::gather(counts, dim, winner).to(DType::Int64),
                             Scalar(int64_t(1))));
        const Tensor last = ops::gather(order, dim, run_end);
        indices = ops::where(ops::ne(values, values), last, indices);
    }
    if (!keepdim) {
        values = ops::squeeze(values, dim);
        indices = ops::squeeze(indices, dim);
    }
    if (byte_coded) {
        // A byte answer comes back through single precision, which carries
        // every such code exactly and is the only route the narrowing walk
        // offers; a two-state answer narrows directly.
        values = self.dtype() == DType::Bool
            ? values.to(self.dtype())
            : values.to(DType::Float32).to(self.dtype());
    }
    return {values, indices};
}

} // anonymous namespace

std::tuple<Tensor, Tensor> mode_native(const Tensor& self, int64_t dim,
                                       bool keepdim) {
    return mode_impl(self, dim, keepdim);
}

TENSORPLAY_LIBRARY_IMPL(Composite, SelectionModeComposite) {
    m.impl("mode", mode_native);
}

} // namespace composite
} // namespace tensorplay
