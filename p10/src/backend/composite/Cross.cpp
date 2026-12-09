// Composite kernels: the cross product of a pair of three-wide rows.
//
// The product of two three-wide rows is three differences of products of the
// row's other lanes, so it is laid out from the two rows' own selections along
// the axis and joined back into a row of three.  Both payload kinds read the
// same way, so a matrix in words and a matrix in texels answer alike.

#include "CompositeCommon.h"
#include "DTypeNames.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Utils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <mutex>
#include <optional>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

int64_t default_cross_dim(const Tensor& self) {
    static std::once_flag warning_once;
    std::call_once(warning_once, [] {
        TP_WARN(
            "Using cross without specifying the dim arg is deprecated.\n",
            "Please either pass the dim explicitly or use linalg_cross.\n",
            "The default value of dim will change to agree with that of "
            "linalg.cross in a future release.");
    });
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.size(d) == 3) return d;
    }
    TP_THROW(RuntimeError, "no dimension of size 3 in input");
}

Tensor cross_over_dim(
    const Tensor& self,
    const Tensor& other,
    int64_t dim) {
    if (self.dim() != other.dim()) {
        TP_THROW(
            RuntimeError,
            "linalg.cross: inputs must have the same number of dimensions.");
    }
    if (self.dim() == 0) {
        TP_THROW(
            IndexError,
            "Dimension out of range (expected to be in range of [-1, 0], but got -1)");
    }
    const int64_t d = dim < 0 ? dim + self.dim() : dim;
    if (d < 0 || d >= self.dim()) {
        TP_THROW(
            IndexError, "Dimension out of range (expected to be in range of [",
            -self.dim(), ", ", self.dim() - 1, "], but got ", dim, ")");
    }
    if (self.size(d) != 3 || other.size(d) != 3) {
        TP_THROW(
            RuntimeError, "linalg.cross: inputs dimension ", d,
            " must have length 3. Got ", self.size(d), " and ",
            other.size(d));
    }
    if (self.dtype() != other.dtype()) {
        TP_THROW(
            RuntimeError, "expected scalar type ", toString(self.dtype()),
            " but found ", toString(other.dtype()));
    }
    if (self.device() != other.device()) {
        TP_THROW(
            DeviceMismatchError,
            "Expected all tensors to be on the same device, but got ",
            self.device().toString(), " and ", other.device().toString());
    }
    if (self.dtype() == DType::Bool) {
        TP_THROW(NotImplementedError, "\"cross\" not implemented for 'Bool'");
    }

    const std::vector<int64_t> shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    const Tensor a = ops::expand(self, shape);
    const Tensor b = ops::expand(other, shape);
    const Tensor a0 = ops::select(a, d, 0);
    const Tensor a1 = ops::select(a, d, 1);
    const Tensor a2 = ops::select(a, d, 2);
    const Tensor b0 = ops::select(b, d, 0);
    const Tensor b1 = ops::select(b, d, 1);
    const Tensor b2 = ops::select(b, d, 2);
    const Tensor r0 =
        ops::sub(ops::mul(a1, b2), ops::mul(a2, b1));
    const Tensor r1 =
        ops::sub(ops::mul(a2, b0), ops::mul(a0, b2));
    const Tensor r2 =
        ops::sub(ops::mul(a0, b1), ops::mul(a1, b0));
    return ops::stack({r0, r1, r2}, d);
}

} // anonymous

Tensor cross_native(
    const Tensor& self,
    const Tensor& other,
    std::optional<int64_t> dim) {
    const int64_t d = dim.has_value() ? *dim : default_cross_dim(self);
    return cross_over_dim(self, other, d);
}

Tensor linalg_cross_native(
    const Tensor& self,
    const Tensor& other,
    int64_t dim) {
    return cross_over_dim(self, other, dim);
}

TENSORPLAY_LIBRARY_IMPL(Composite, CrossComposite) {
    m.impl("cross", cross_native);
    m.impl("linalg_cross", linalg_cross_native);
}

} // namespace composite
} // namespace tensorplay
