// Composite kernel: unique_consecutive.
// via adjacent inequality, run ids via cumsum over the run-start mask.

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

std::tuple<Tensor, Tensor, Tensor> unique_consecutive_flat(
        const Tensor& self, bool return_inverse, bool return_counts) {
    const Tensor flat = ops::reshape(self, {-1});
    const int64_t n = flat.numel();
    const Device dev = self.device();
    Tensor inverse = ops::empty({0}, DType::Int64, dev);
    Tensor counts = ops::empty({0}, DType::Int64, dev);
    if (n == 0) {
        Tensor output = ops::empty({0}, self.dtype(), dev);
        if (return_inverse) {
            inverse = ops::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                 DType::Int64, dev);
        }
        return {output, inverse, counts};
    }
    const Tensor neq = ops::ne(ops::slice(flat, 0, 1, std::nullopt, 1),
                               ops::slice(flat, 0, std::nullopt, n - 1, 1));
    // The run-start mask is joined as a 32-bit plane: a byte-coded join is
    // only served while every part keeps its texel form, and the inequality
    // above lands in linear storage.  Comparing the joined plane with zero
    // restores the mask.
    const Tensor starts = ops::cat(
        {ops::ones({1}, DType::Int32, dev), neq.to(DType::Int32)}, 0);
    const Tensor mark = ops::ne(starts, Scalar(int64_t(0)));
    Tensor output = ops::masked_select(flat, mark);
    const Tensor ids = ops::sub(ops::cumsum(mark, 0, DType::Int64),
                                Scalar(int64_t(1)));
    if (return_inverse) {
        inverse = ops::reshape(ids, static_cast<std::vector<int64_t>>(self.shape()));
    }
    if (return_counts) {
        counts = ops::bincount(ids, std::nullopt, output.numel());
    }
    return {output, inverse, counts};
}

std::tuple<Tensor, Tensor, Tensor> unique_consecutive_dim(
        const Tensor& self, int64_t dim, bool return_inverse,
        bool return_counts) {
    const int64_t ndim = self.dim();
    dim = wrap_dim(dim, ndim);
    const int64_t n = self.size(dim);
    const Device dev = self.device();

    const int64_t zero_dims = [&] {
        int64_t c = 0;
        for (int64_t d = 0; d < ndim; ++d) c += self.size(d) == 0;
        return c;
    }();
    if (n == 0) {
        if (zero_dims != 1) {
            TP_THROW(RuntimeError,
                     "unique_consecutive(): Expected exactly one zero-sized dimension");
        }
        return {ops::empty(static_cast<std::vector<int64_t>>(self.shape()),
                           self.dtype(), dev),
                ops::empty({0}, DType::Int64, dev),
                ops::empty({0}, DType::Int64, dev)};
    }
    if (zero_dims != 0) {
        TP_THROW(RuntimeError,
                 "unique_consecutive(): Expected no zero-sized dimensions when the selected dim is non-empty");
    }

    const Tensor front = ops::moveaxis(self, dim, int64_t(0));
    const Tensor flat = ops::reshape(front, {n, -1});
    const Tensor neq_rows = ops::any(
        ops::ne(ops::slice(flat, 0, 1, std::nullopt, 1),
                ops::slice(flat, 0, std::nullopt, n - 1, 1)),
        int64_t(1), false);
    const Tensor starts = ops::cat(
        {ops::ones({1}, DType::Int32, dev), neq_rows.to(DType::Int32)}, 0);
    const Tensor mark = ops::ne(starts, Scalar(int64_t(0)));
    const Tensor kept_idx = ops::reshape(ops::nonzero(mark), {-1});
    const int64_t num_runs = kept_idx.size(0);

    Tensor kept = ops::index_select(flat, 0, kept_idx);
    std::vector<int64_t> front_sizes =
        static_cast<std::vector<int64_t>>(front.shape());
    front_sizes[0] = num_runs;
    kept = ops::reshape(kept, front_sizes);
    Tensor output = ops::moveaxis(kept, int64_t(0), dim);

    Tensor inverse = ops::empty({0}, DType::Int64, dev);
    Tensor counts = ops::empty({0}, DType::Int64, dev);
    const Tensor ids = ops::sub(ops::cumsum(mark, 0, DType::Int64),
                                Scalar(int64_t(1)));
    if (return_inverse) inverse = ids;
    if (return_counts) counts = ops::bincount(ids, std::nullopt, num_runs);
    return {output, inverse, counts};
}

// Sorted grouping: the values are ordered first, so a run is a stretch of
// equal neighbours and every distinct value is the first element of one run.
// The line each sorted position belongs to is the running count of runs,
// which the unsort walk scatters back to the positions the caller sees.
std::tuple<Tensor, Tensor, Tensor> unique_flat(
        const Tensor& self, bool return_inverse, bool return_counts) {
    const Tensor flat = ops::reshape(self, {-1});
    const int64_t n = flat.numel();
    const Device dev = self.device();
    Tensor inverse = ops::empty({0}, DType::Int64, dev);
    Tensor counts = ops::empty({0}, DType::Int64, dev);
    if (n == 0) {
        return {ops::empty({0}, self.dtype(), dev), inverse, counts};
    }
    const std::tuple<Tensor, Tensor> sorted = ops::sort(flat, 0, false);
    const Tensor& ordered = std::get<0>(sorted);
    const Tensor& order = std::get<1>(sorted);
    const Tensor neq = ops::ne(ops::slice(ordered, 0, 1, std::nullopt, 1),
                               ops::slice(ordered, 0, std::nullopt, n - 1, 1));
    const Tensor starts = ops::cat(
        {ops::ones({1}, DType::Int32, dev), neq.to(DType::Int32)}, 0);
    const Tensor mark = ops::ne(starts, Scalar(int64_t(0)));
    const Tensor ids = ops::sub(ops::cumsum(mark, 0, DType::Int64),
                                Scalar(int64_t(1)));
    const Tensor kept = ops::reshape(ops::nonzero(mark), {-1});
    const int64_t runs = kept.size(0);
    Tensor values = ops::index_select(ordered, 0, kept);
    if (return_inverse) {
        Tensor flat_inverse = ops::zeros({n}, DType::Int64, dev);
        ops::index_copy_(flat_inverse, 0, order, ids);
        inverse = ops::reshape(
            flat_inverse, static_cast<std::vector<int64_t>>(self.shape()));
    }
    if (return_counts) {
        counts = ops::bincount(ids, std::nullopt, runs);
    }
    return {values, inverse, counts};
}

// Sorted line grouping: every column is a stable sort key, applied from the
// last column to the first, so the final order compares the lines
// lexicographically.  Equal lines then sit next to each other and collapse the
// same way the flat walk collapses equal elements.
std::tuple<Tensor, Tensor, Tensor> unique_dim_sorted(
        const Tensor& self, int64_t dim, bool return_inverse,
        bool return_counts) {
    const int64_t ndim = self.dim();
    dim = wrap_dim(dim, ndim);
    const int64_t n = self.size(dim);
    const Device dev = self.device();
    const int64_t zero_dims = [&] {
        int64_t c = 0;
        for (int64_t d = 0; d < ndim; ++d) c += self.size(d) == 0;
        return c;
    }();
    if (n == 0) {
        if (zero_dims != 1) {
            TP_THROW(RuntimeError,
                     "unique_dim(): Expected exactly one zero-sized dimension");
        }
        return {ops::empty(static_cast<std::vector<int64_t>>(self.shape()),
                           self.dtype(), dev),
                ops::empty({0}, DType::Int64, dev),
                ops::empty({0}, DType::Int64, dev)};
    }
    if (zero_dims != 0) {
        TP_THROW(RuntimeError,
                 "unique_dim(): Expected no zero-sized dimensions when the "
                 "selected dim is non-empty");
    }

    const Tensor front = ops::moveaxis(self, dim, int64_t(0));
    Tensor lines = ops::reshape(front, {n, -1});
    const int64_t width = lines.size(1);
    // The ramp is built at the widest code the range factory keeps and then
    // widened, which is the order the gather needs: a position list, not a
    // payload of wide measurements.
    Tensor perm = ops::arange(
        Scalar(static_cast<int64_t>(0)), Scalar(n),
        Scalar(static_cast<int64_t>(1)), DType::Int32,
        std::optional<Device>(dev)).to(DType::Int64);
    // A stable sort on one column only breaks ties of the columns below it, so
    // walking the columns right to left leaves the leftmost column deciding.
    for (int64_t column = width - 1; column >= 0; --column) {
        const Tensor key = ops::reshape(
            ops::slice(lines, 1, column, column + 1, 1), {n});
        const Tensor order = std::get<1>(ops::sort(key, 0, false));
        lines = ops::index_select(lines, 0, order);
        perm = ops::index_select(perm, 0, order);
    }

    const Tensor neq_rows = ops::any(
        ops::ne(ops::slice(lines, 0, 1, std::nullopt, 1),
                ops::slice(lines, 0, std::nullopt, n - 1, 1)),
        int64_t(1), false);
    const Tensor starts = ops::cat(
        {ops::ones({1}, DType::Int32, dev), neq_rows.to(DType::Int32)}, 0);
    const Tensor mark = ops::ne(starts, Scalar(int64_t(0)));
    const Tensor kept_idx = ops::reshape(ops::nonzero(mark), {-1});
    const int64_t num_groups = kept_idx.size(0);

    Tensor kept = ops::index_select(lines, 0, kept_idx);
    std::vector<int64_t> front_sizes =
        static_cast<std::vector<int64_t>>(front.shape());
    front_sizes[0] = num_groups;
    kept = ops::reshape(kept, front_sizes);
    Tensor output = ops::moveaxis(kept, int64_t(0), dim);

    Tensor inverse = ops::empty({0}, DType::Int64, dev);
    Tensor counts = ops::empty({0}, DType::Int64, dev);
    const Tensor ids = ops::sub(ops::cumsum(mark, 0, DType::Int64),
                                Scalar(int64_t(1)));
    if (return_inverse) {
        // The permutation names the original line of every sorted position, so
        // scattering the group ids along it answers the caller's own order.
        Tensor flat_inverse = ops::zeros({n}, DType::Int64, dev);
        ops::index_copy_(flat_inverse, 0, perm, ids);
        inverse = flat_inverse;
    }
    if (return_counts) counts = ops::bincount(ids, std::nullopt, num_groups);
    return {output, inverse, counts};
}

} // anonymous namespace

std::tuple<Tensor, Tensor, Tensor> unique_dim_native(
        const Tensor& self, int64_t dim, bool sorted, bool return_inverse,
        bool return_counts) {
    (void)sorted;
    // A byte-coded payload has no ordering walk on every backend.  Its two
    // values are exact in single precision, so the ordering reads that view
    // and the answer narrows back once.
    const bool byte_coded = self.dtype() == DType::Bool;
    const Tensor operand = byte_coded ? self.to(DType::Float32) : self;
    std::tuple<Tensor, Tensor, Tensor> result =
        unique_dim_sorted(operand, dim, return_inverse, return_counts);
    if (byte_coded) {
        std::get<0>(result) = std::get<0>(result).to(self.dtype());
    }
    return result;
}

std::tuple<Tensor, Tensor, Tensor> unique_dim_consecutive_native(
        const Tensor& self, int64_t dim, bool return_inverse,
        bool return_counts) {
    const bool byte_coded = self.dtype() == DType::Bool;
    const Tensor operand = byte_coded ? self.to(DType::Int32) : self;
    std::tuple<Tensor, Tensor, Tensor> result =
        unique_consecutive_dim(operand, dim, return_inverse, return_counts);
    if (byte_coded) {
        std::get<0>(result) = std::get<0>(result).to(self.dtype());
    }
    return result;
}

std::tuple<Tensor, Tensor, Tensor> unique_native(
        const Tensor& self, bool sorted, bool return_inverse,
        bool return_counts) {
    (void)sorted;
    // A byte-coded payload has no ordering walk on every backend.  Its two
    // values are exact in single precision, so the ordering reads that view
    // and the answer narrows back once.
    const bool byte_coded = self.dtype() == DType::Bool;
    const Tensor operand = byte_coded ? self.to(DType::Float32) : self;
    std::tuple<Tensor, Tensor, Tensor> result =
        unique_flat(operand, return_inverse, return_counts);
    if (byte_coded) {
        std::get<0>(result) = std::get<0>(result).to(self.dtype());
    }
    return result;
}

std::tuple<Tensor, Tensor> _unique_native(
        const Tensor& self, bool sorted, bool return_inverse) {
    std::tuple<Tensor, Tensor, Tensor> result =
        unique_native(self, sorted, return_inverse, false);
    return {std::get<0>(result), std::get<1>(result)};
}

std::tuple<Tensor, Tensor, Tensor> _unique2_native(
        const Tensor& self, bool sorted, bool return_inverse,
        bool return_counts) {
    return unique_native(self, sorted, return_inverse, return_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique_consecutive_native(
        const Tensor& self, bool return_inverse, bool return_counts,
        std::optional<int64_t> dim) {
    // A byte-coded payload has no comparison walk on every backend, so the
    // whole walk reads a 32-bit view of it and the answer narrows back once.
    const bool byte_coded = self.dtype() == DType::Bool;
    const Tensor operand = byte_coded ? self.to(DType::Int32) : self;
    std::tuple<Tensor, Tensor, Tensor> result = dim.has_value()
        ? unique_consecutive_dim(operand, *dim, return_inverse, return_counts)
        : unique_consecutive_flat(operand, return_inverse, return_counts);
    if (byte_coded) {
        std::get<0>(result) = std::get<0>(result).to(self.dtype());
    }
    return result;
}

TENSORPLAY_LIBRARY_IMPL(Composite, UniqueComposite) {
    m.impl("unique", unique_native);
    m.impl("_unique", _unique_native);
    m.impl("_unique2", _unique2_native);
    m.impl("unique_consecutive", unique_consecutive_native);
    m.impl("unique_dim", unique_dim_native);
    m.impl("unique_dim_consecutive", unique_dim_consecutive_native);
}

} // namespace composite
} // namespace tensorplay
