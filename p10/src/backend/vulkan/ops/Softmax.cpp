#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"

#include <algorithm>
#include <string>
#include <vector>

namespace tensorplay {
namespace vulkan {
namespace ops {

// Copies a texture-stored payload into a dense buffer vTensor; defined in
// BinaryOp.cpp and shared by every linear path.
api::vTensor to_buffer_storage_dispatch(
    api::Context* context,
    const api::vTensor& src);

namespace {

Tensor softmax_impl(
    const Tensor& input_arg,
    int64_t dim,
    bool log_mode) {
  TP_CHECK(
      input_arg.dtype() == DType::Float32 || input_arg.dtype() == DType::Float16,
      "Vulkan softmax supports Float32 and Float16 tensors only");
  TP_CHECK(
      input_arg.dim() >= 1 && input_arg.dim() <= 4,
      "Vulkan softmax supports 1d to 4d tensors");

  const int64_t ndim = input_arg.dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(
      dim >= 0 && dim < ndim,
      "Vulkan softmax: dim out of range");

  api::Context* const context = api::context();

  // Both passes read and write words in the dense order, so the payload is
  // gathered into linear storage first; a row's positions are then one stride
  // apart whatever the storage the operand arrived in.
  api::vTensor v_input =
      to_buffer_storage_dispatch(context, convert(input_arg));

  const int64_t axis_size = input_arg.size(dim);
  int64_t inner = 1;
  for (int64_t d = dim + 1; d < ndim; ++d) {
    inner *= input_arg.size(d);
  }

  api::vTensor v_output{
      context,
      v_input.sizes(),
      v_input.dtype(),
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  // A normalization unit with no lane has no value to weigh, and an empty
  // payload has no row to normalize.
  if (input_arg.numel() == 0 || axis_size == 0) {
    return convert(v_output);
  }
  const int64_t rows = input_arg.numel() / axis_size;

  // A row is contiguous in memory only when the normalized axis is the
  // innermost one.  Any other axis leaves the rows interleaved with each
  // other, so a lane striding along a single row would touch one cache line
  // per element; the passes then give each lane a whole row instead, which
  // puts neighbouring lanes on neighbouring positions.
  const bool lane_along_inner = inner > 1;
  const uint32_t row_grid =
      static_cast<uint32_t>(lane_along_inner ? rows : rows * 256);

  const struct SoftmaxBlock final {
    int32_t axis_size;
    int32_t inner;
    int32_t rows;
    int32_t lane_along_inner;
  } block{
      static_cast<int32_t>(axis_size),
      static_cast<int32_t>(inner),
      static_cast<int32_t>(rows),
      lane_along_inner ? 1 : 0,
  };
  api::UniformParamsBuffer params(context, block);

  // The maximum and the max-shifted exponential sum are released per row, so
  // the normalizing pass never has to walk the axis again.  The two values are
  // kept in single precision for both payload widths.
  api::vTensor v_stats{
      context,
      {rows * 2},
      DType::Float32,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  const bool is_half = v_input.dtype() == DType::Float16;
  {
    api::PipelineBarrier stats_barrier{};
    // A row is folded either by one workgroup striding along it or by one lane
    // owning it; both mappings put the row index on the x axis, so a row count
    // past the y limit is not truncated.
    context->submit_compute_job(
        is_half ? VK_KERNEL_FROM_STR("softmax_row_stats_half")
                : VK_KERNEL_FROM_STR("softmax_row_stats"),
        stats_barrier,
        {row_grid, 1u, 1u},
        {256u, 1u, 1u},
        VK_NULL_HANDLE,
        v_stats.buffer(
            stats_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_input.buffer(
            stats_barrier, api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
  }

  const std::string shader =
      std::string(log_mode ? "log_softmax_row_apply" : "softmax_row_apply") +
      (is_half ? "_half" : "");
  // A half payload normalizes two elements per output word, and the two can
  // belong to different rows, so one invocation owns one whole word.  A
  // single-precision payload reuses the row mapping of the statistics pass.
  const int64_t grid =
      is_half ? (input_arg.numel() + 1) / 2 : row_grid;
  api::PipelineBarrier apply_barrier{};
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(shader.c_str()),
      apply_barrier,
      {static_cast<uint32_t>(grid), 1u, 1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_output.buffer(
          apply_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.buffer(
          apply_barrier, api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      v_stats.buffer(
          apply_barrier, api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());

  return convert(v_output);
}

} // namespace

Tensor softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
  (void)dtype;
  return softmax_impl(self, dim, /*log_mode=*/false);
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
  (void)dtype;
  return softmax_impl(self, dim, /*log_mode=*/true);
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, SoftmaxKernels) {
  m.impl("softmax", &tensorplay::vulkan::ops::softmax_kernel);
  m.impl("log_softmax", &tensorplay::vulkan::ops::log_softmax_kernel);
}

#endif /* USE_VULKAN */
