// Backend-neutral diagonal forms.
//
//   diag_embed     The answer is a zero field whose diagonal band is written by
//                  broadcast: the input is padded along its last axis so it
//                  lines up with the band's row positions, a positional mask
//                  keeps exactly the entries whose column leads the row by the
//                  offset, and the two generated axes are then moved to the
//                  slots the caller named.  Nothing here needs a strided write,
//                  so it runs on a backend that only stores dense payloads.
//
//   fill_diagonal_ A dense tensor walks its diagonal in flat storage order, one
//                  storage step at a time, so the written positions are the
//                  multiples of that step.  The in-place form builds the same
//                  selection as a flat mask and folds the fill through it.

#include "CompositeCommon.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

// The fill writes through the selection form, which would otherwise record
// itself; the caller asked for an in-place write, not for a graph node.
struct NoGradScope {
    NoGradScope() : previous(GradMode::is_enabled()) {
        GradMode::set_enabled(false);
    }
    ~NoGradScope() { GradMode::set_enabled(previous); }
    bool previous;
};

// The extent along the two generated axes: the diagonal length plus whatever
// the offset adds beyond it.
int64_t diagonal_extent(int64_t base, int64_t offset) {
    if (offset == std::numeric_limits<int64_t>::min()) {
        TP_THROW(ValueError, "diag_embed: diagonal offset is too small");
    }
    const int64_t magnitude = offset < 0 ? -offset : offset;
    if (base > std::numeric_limits<int64_t>::max() - magnitude) {
        TP_THROW(ValueError, "diag_embed: diagonal output dimension is too large");
    }
    return base + magnitude;
}

// True where the column leads the row by `offset` on a square plane.
Tensor diagonal_band_mask(int64_t length, int64_t offset,
                          const Device& device) {
    const Tensor index =
        ops::arange(Scalar(0), Scalar(length), Scalar(1), DType::Int32, device);
    const Tensor row = ops::unsqueeze(index, -1);
    const Tensor column = ops::unsqueeze(index, 0);
    return ops::eq(ops::sub(column, row), Scalar(offset));
}

// A linear mask over `count` flat positions that are whole multiples of
// `step`, optionally stopping once `limit` positions have been considered.
Tensor diagonal_position_mask(int64_t count, int64_t step, int64_t limit,
                              const Device& device) {
    const Tensor flat =
        ops::arange(Scalar(0), Scalar(count), Scalar(1), DType::Int32, device);
    Tensor mask = ops::eq(ops::remainder(flat, Scalar(step)), Scalar(0));
    if (limit < count) {
        mask = ops::logical_and(mask, ops::lt(flat, Scalar(limit)));
    }
    return mask;
}

} // namespace

Tensor diag_embed_native(const Tensor& self, int64_t offset, int64_t dim1_in,
                         int64_t dim2_in) {
    const int64_t ndim = self.dim() + 1;
    const int64_t dim1 = wrap_dim(dim1_in, ndim);
    const int64_t dim2 = wrap_dim(dim2_in, ndim);
    if (dim1 == dim2) {
        TP_THROW(RuntimeError, "diagonal dimensions cannot be identical");
    }
    const int64_t length = self.size(-1);
    const int64_t extent = diagonal_extent(length, offset);
    const int64_t magnitude = offset < 0 ? -offset : offset;

    // The output keeps the leading axes in order and grows two of them at the
    // requested slots; inserting the smaller slot first leaves the larger one
    // at the index it names.
    std::vector<int64_t> sizes(
        static_cast<std::vector<int64_t>>(self.shape()));
    sizes.pop_back();
    sizes.insert(sizes.begin() + std::min(dim1, dim2), extent);
    sizes.insert(sizes.begin() + std::max(dim1, dim2), extent);
    if (length == 0) {
        return ops::zeros(sizes, self.dtype(), self.device());
    }

    // Pad the diagonal into its row positions: a positive offset leaves the
    // zeros behind the data, a negative one in front.
    Tensor padded = self;
    if (magnitude > 0) {
        std::vector<int64_t> pad_shape(
            static_cast<std::vector<int64_t>>(self.shape()));
        pad_shape.back() = magnitude;
        const Tensor pad = ops::zeros(pad_shape, self.dtype(), self.device());
        padded = offset >= 0 ? ops::cat({self, pad}, -1)
                             : ops::cat({pad, self}, -1);
    }

    // Row r contributes to the single entry (r, r + offset), so the padded
    // diagonal broadcasts along the column axis and the mask cuts it down.
    const Tensor mask = diagonal_band_mask(extent, offset, self.device());
    const Tensor band = ops::unsqueeze(padded, -1);
    const Tensor value =
        self.dtype() == DType::Bool
            ? ops::logical_and(mask, band)
            : ops::where(mask, band, Scalar(0));

    // Move the generated axes from the tail into the slots the caller named.
    std::vector<int64_t> perm(static_cast<size_t>(ndim), -1);
    int64_t next_leading = 0;
    for (int64_t slot = 0; slot < ndim; ++slot) {
        if (slot == dim1) {
            perm[static_cast<size_t>(slot)] = ndim - 2;
        } else if (slot == dim2) {
            perm[static_cast<size_t>(slot)] = ndim - 1;
        } else {
            perm[static_cast<size_t>(slot)] = next_leading++;
        }
    }
    return ops::permute(value, perm);
}

Tensor& fill_diagonal_native(Tensor& self, const Scalar& fill_value,
                             bool wrap) {
    NoGradScope no_grad;
    const int64_t ndim = self.dim();
    if (ndim < 2) {
        TP_THROW(ValueError,
                 "fill_diagonal_ expects a tensor with at least 2 dimensions");
    }
    const int64_t height = self.size(0);
    const int64_t width = self.size(1);
    if (ndim > 2) {
        for (int64_t axis = 1; axis < ndim; ++axis) {
            if (self.size(axis) != height) {
                TP_THROW(ValueError,
                         "all dimensions of input must be of equal length");
            }
        }
    }
    const int64_t count = self.numel();
    if (count == 0) {
        return self;
    }
    if (count > std::numeric_limits<int32_t>::max()) {
        TP_THROW(NotImplementedError,
                 "fill_diagonal_ over more than 2^31 - 1 elements is not "
                 "supported");
    }

    // One storage step along the diagonal is one element per axis.
    int64_t step = 0;
    for (int64_t axis = 0; axis < ndim; ++axis) {
        step += self.stride(axis);
    }
    const int64_t diagonal = std::min(height, width);
    // A tall matrix with the wrap continuation keeps writing past its column
    // edge, which reaches every further multiple of the step.
    const bool continues = wrap && ndim == 2 && height > width + 1;
    const int64_t limit = continues ? count : diagonal * step;
    Tensor mask = diagonal_position_mask(
        count, step, limit, self.device());
    mask = ops::reshape(mask, static_cast<std::vector<int64_t>>(self.shape()));

    if (self.dtype() == DType::Bool) {
        const Tensor filled =
            fill_value.to<bool>()
                ? ops::logical_or(self, mask)
                : ops::logical_and(self, ops::logical_not(mask));
        self.copy_(filled);
        return self;
    }
    ops::masked_fill_(self, mask, fill_value);
    return self;
}

namespace {

// How many entries a diagonal of a rows x cols plane holds at `offset`.
int64_t diagonal_length(int64_t rows, int64_t cols, int64_t offset) {
    const int64_t span = offset >= 0 ? cols - offset : rows + offset;
    const int64_t limit = std::min(rows, span);
    return limit > 0 ? limit : 0;
}

} // namespace

// The band is read through the same positional rule diag_embed writes it by:
// the source is embedded into a zero field, and the original fills everything
// outside the band.
Tensor diagonal_scatter_native(const Tensor& self, const Tensor& src,
                               int64_t offset, int64_t dim1_in,
                               int64_t dim2_in) {
    const int64_t ndim = self.dim();
    const int64_t dim1 = wrap_dim(dim1_in, ndim);
    const int64_t dim2 = wrap_dim(dim2_in, ndim);
    if (dim1 == dim2) {
        TP_THROW(RuntimeError, "diagonal dimensions cannot be identical");
    }
    std::vector<int64_t> expected;
    expected.reserve(static_cast<size_t>(ndim));
    for (int64_t axis = 0; axis < ndim; ++axis) {
        if (axis != dim1 && axis != dim2) {
            expected.push_back(self.size(axis));
        }
    }
    expected.push_back(
        diagonal_length(self.size(dim1), self.size(dim2), offset));
    const Size src_shape = src.shape();
    const std::vector<int64_t> given(src_shape.begin(), src_shape.end());
    if (given != expected) {
        TP_THROW(RuntimeError,
                 "expected src to have a size equal to the target slice");
    }

    const Tensor embedded = ops::diag_embed(src, offset, dim1, dim2);
    if (self.dtype() == DType::Bool) {
        const Tensor band =
            ops::diag_embed(ops::ones_like(src), offset, dim1, dim2);
        return ops::logical_or(
            ops::logical_and(band, embedded),
            ops::logical_and(ops::logical_not(band), self));
    }
    const Tensor band =
        ops::diag_embed(ops::ones_like(src), offset, dim1, dim2);
    return ops::where(
        band.ne(Scalar(0)), embedded, self);
}

// Undoing a diagonal read is writing the incoming gradient back down the band
// of a zero field.
Tensor diagonal_backward_native(const Tensor& grad_output,
                                const std::vector<int64_t>& input_sizes,
                                int64_t offset, int64_t dim1, int64_t dim2) {
    Tensor blank =
        ops::zeros(input_sizes, grad_output.dtype(), grad_output.device());
    return ops::diagonal_scatter(blank, grad_output, offset, dim1, dim2);
}

TENSORPLAY_LIBRARY_IMPL(Composite, DiagComposite) {
    m.impl("diag_embed", diag_embed_native);
    m.impl("fill_diagonal_", fill_diagonal_native);
    m.impl("diagonal_scatter", diagonal_scatter_native);
    m.impl("diagonal_backward", diagonal_backward_native);
}

} // namespace composite
} // namespace tensorplay
