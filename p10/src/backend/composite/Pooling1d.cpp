// Composite kernels: max_pool1d / max_pool1d_with_indices.
//
// A one-dimensional window is a two-dimensional window that is one lane wide,
// so both entry points lift the signal to a one-row image and reuse the
// windowed pool of the plane.  The recorded positions are flat offsets inside
// that image; because it is one lane wide, the offset along the image height
// is exactly the offset along the signal, so the lift changes no answer.
//
// The lift is made of view operations only.  That keeps the signal's history
// intact, so a recorded position still belongs to a result whose gradient walks
// back through the pool, the folds and finally the signal.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <tuple>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

struct LiftedSignal final {
  Tensor signal;
  bool unbatched;
};

LiftedSignal lift_signal(const Tensor& self, const char* name) {
  TP_CHECK(
      self.dim() == 2u || self.dim() == 3u,
      std::string(name) + ": expected a 2D or 3D input");
  const bool unbatched = self.dim() == 2u;
  const Tensor batched = unbatched ? ops::unsqueeze(self, 0) : self;
  // Length becomes the image height, so the window is (kernel, 1).
  return LiftedSignal{ops::unsqueeze(batched, 3), unbatched};
}

std::vector<int64_t> axis_span(
    const std::vector<int64_t>& value,
    int64_t fallback) {
  return {value.empty() ? fallback : value[0], 1};
}

Tensor restore_signal(const Tensor& pooled, bool unbatched) {
  const Tensor squeezed = ops::squeeze(pooled, 3);
  return unbatched ? ops::squeeze(squeezed, 0) : squeezed;
}

} // namespace

Tensor max_pool1d_native(
    const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool ceil_mode) {
  TP_CHECK(
      kernel_size.size() == 1u,
      "max_pool1d: kernel_size must have one element");
  const LiftedSignal lifted = lift_signal(self, "max_pool1d");
  const int64_t kernel = kernel_size[0];
  const Tensor pooled = ops::max_pool2d(
      lifted.signal,
      {kernel, 1},
      axis_span(stride, kernel),
      {padding.empty() ? 0 : padding[0], 0},
      {dilation.empty() ? 1 : dilation[0], 1},
      ceil_mode);
  return restore_signal(pooled, lifted.unbatched);
}

std::tuple<Tensor, Tensor> max_pool1d_with_indices_native(
    const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool ceil_mode) {
  TP_CHECK(
      kernel_size.size() == 1u,
      "max_pool1d_with_indices: kernel_size must have one element");
  const LiftedSignal lifted =
      lift_signal(self, "max_pool1d_with_indices");
  const int64_t kernel = kernel_size[0];
  Tensor values;
  Tensor indices;
  std::tie(values, indices) = ops::max_pool2d_with_indices(
      lifted.signal,
      {kernel, 1},
      axis_span(stride, kernel),
      {padding.empty() ? 0 : padding[0], 0},
      {dilation.empty() ? 1 : dilation[0], 1},
      ceil_mode);
  return std::make_tuple(
      restore_signal(values, lifted.unbatched),
      restore_signal(indices, lifted.unbatched));
}

TENSORPLAY_LIBRARY_IMPL(Composite, Pooling1dComposite) {
  m.impl("max_pool1d", max_pool1d_native);
  m.impl(
      "max_pool1d_with_indices", max_pool1d_with_indices_native);
}

} // namespace composite
} // namespace tensorplay
