#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Utils.h"

#include <limits>
#include <vector>

namespace tensorplay {
namespace vulkan {
namespace ops {

// Copies a texel payload into a dense buffer; defined alongside the linear
// binary path and shared by every walk that indexes elements in row-major
// order.
api::vTensor to_buffer_storage_dispatch(
    api::Context* context,
    const api::vTensor& src);

namespace {

// The walk addresses elements with single word indices, so the element count
// has to fit one.
void check_indexable(int64_t total, const char* op) {
  if (total > std::numeric_limits<int32_t>::max()) {
    TP_THROW(
        ValueError,
        op, ": the element count ", total, " exceeds the addressable range");
  }
}

void check_pair(
    const std::vector<int64_t>& value,
    const char* name,
    const char* op) {
  if (value.size() != 2) {
    TP_THROW(ValueError, op, ": ", name, " must have 2 elements");
  }
}

/*
 * The window and the grid it sweeps: a kernel entry is placed dilation apart,
 * the grid starts inside the padding and advances by whole strides, and its
 * extent is fixed by how many whole windows fit.
 */
struct Window final {
  int64_t kh = 0;
  int64_t kw = 0;
  int64_t dil_h = 1;
  int64_t dil_w = 1;
  int64_t pad_h = 0;
  int64_t pad_w = 0;
  int64_t stride_h = 1;
  int64_t stride_w = 1;
  int64_t out_h = 0;
  int64_t out_w = 0;
};

Window make_window(
    int64_t height,
    int64_t width,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride,
    const char* op) {
  check_pair(kernel_size, "kernel_size", op);
  check_pair(dilation, "dilation", op);
  check_pair(padding, "padding", op);
  check_pair(stride, "stride", op);
  Window window;
  window.kh = kernel_size[0];
  window.kw = kernel_size[1];
  window.dil_h = dilation[0];
  window.dil_w = dilation[1];
  window.pad_h = padding[0];
  window.pad_w = padding[1];
  window.stride_h = stride[0];
  window.stride_w = stride[1];
  if (!(window.kh > 0 && window.kw > 0 && window.dil_h > 0 &&
        window.dil_w > 0 && window.stride_h > 0 && window.stride_w > 0)) {
    TP_THROW(
        ValueError,
        op, ": the window, its spacing and the stride must be positive");
  }
  window.out_h =
      (height + 2 * window.pad_h - (window.dil_h * (window.kh - 1) + 1)) /
          window.stride_h +
      1;
  window.out_w =
      (width + 2 * window.pad_w - (window.dil_w * (window.kw - 1) + 1)) /
          window.stride_w +
      1;
  return window;
}

/*
 * The walk reads and writes single precision words; a narrower payload is
 * widened once here and narrowed on the way out.  The host path also accepts
 * wider floating elements, which have no plane on this device.
 */
DType working_dtype(const Tensor& self, const char* op) {
  if (self.dtype() == DType::Float32) {
    return DType::Float32;
  }
  if (self.dtype() == DType::Float16) {
    return DType::Float32;
  }
  TP_THROW(
      NotImplementedError,
      op, " only supports floating point dtypes, got ", self.dtype());
  return self.dtype();
}

struct Im2ColBlock final {
  int32_t channels;
  int32_t in_h;
  int32_t in_w;
  int32_t kh;
  int32_t kw;
  int32_t out_h;
  int32_t out_w;
  int32_t stride_h;
  int32_t stride_w;
  int32_t pad_h;
  int32_t pad_w;
  int32_t dil_h;
  int32_t dil_w;
  int32_t entries;
  int32_t total;
  int32_t fill;
};

struct Col2ImBlock final {
  int32_t channels;
  int32_t out_h;
  int32_t out_w;
  int32_t in_h;
  int32_t in_w;
  int32_t kh;
  int32_t kw;
  int32_t stride_h;
  int32_t stride_w;
  int32_t pad_h;
  int32_t pad_w;
  int32_t dil_h;
  int32_t dil_w;
  int32_t entries;
  int32_t positions;
  int32_t total;
};

Tensor im2col_impl(
    const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  if (self.dim() != 3 && self.dim() != 4) {
    TP_THROW(
        ValueError,
        "im2col: expected 3D (unbatched) or 4D input, got ", self.dim(), "D");
  }
  const bool batched = self.dim() == 4;
  const int64_t base = batched ? 1 : 0;
  const int64_t batches = batched ? self.size(0) : 1;
  const int64_t channels = self.size(base);
  const int64_t height = self.size(base + 1);
  const int64_t width = self.size(base + 2);
  const Window window = make_window(
      height, width, kernel_size, dilation, padding, stride, "im2col");
  TP_CHECK(
      window.out_h > 0 && window.out_w > 0,
      "im2col: the calculated grid is too small (", window.out_h, "x",
      window.out_w, ")");

  const int64_t patch = channels * window.kh * window.kw;
  const int64_t positions = window.out_h * window.out_w;
  std::vector<int64_t> out_sizes = {batches, patch, positions};
  if (!batched) {
    out_sizes.erase(out_sizes.begin());
  }
  const int64_t total = batches * patch * positions;
  if (total == 0) {
    return Tensor::empty(out_sizes, self.dtype(), self.device());
  }
  check_indexable(total, "im2col");

  const DType work = working_dtype(self, "im2col");
  const Tensor dense = self.contiguous();
  const Tensor operand = work == dense.dtype() ? dense : dense.to(work);

  api::Context* const context = api::context();
  api::vTensor v_input = to_buffer_storage_dispatch(context, convert(operand));
  api::vTensor v_output{
      context,
      out_sizes,
      work,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  const Im2ColBlock block{
      static_cast<int32_t>(channels),
      static_cast<int32_t>(height),
      static_cast<int32_t>(width),
      static_cast<int32_t>(window.kh),
      static_cast<int32_t>(window.kw),
      static_cast<int32_t>(window.out_h),
      static_cast<int32_t>(window.out_w),
      static_cast<int32_t>(window.stride_h),
      static_cast<int32_t>(window.stride_w),
      static_cast<int32_t>(window.pad_h),
      static_cast<int32_t>(window.pad_w),
      static_cast<int32_t>(window.dil_h),
      static_cast<int32_t>(window.dil_w),
      static_cast<int32_t>(patch),
      static_cast<int32_t>(total),
      0,
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(im2col_gather),
      pipeline_barrier,
      {static_cast<uint32_t>(api::utils::div_up(
           static_cast<uint32_t>(total), 4u)),
       1u,
       1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_output.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());

  const Tensor result = convert(v_output);
  return result.dtype() == self.dtype() ? result : result.to(self.dtype());
}

Tensor col2im_impl(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  if (self.dim() != 2 && self.dim() != 3) {
    TP_THROW(
        ValueError,
        "col2im: expected 2D (unbatched) or 3D input, got ", self.dim(), "D");
  }
  check_pair(output_size, "output_size", "col2im");
  const bool batched = self.dim() == 3;
  const int64_t base = batched ? 1 : 0;
  const int64_t batches = batched ? self.size(0) : 1;
  const int64_t entries = self.size(base);
  const int64_t positions = self.size(base + 1);
  const int64_t height = output_size[0];
  const int64_t width = output_size[1];
  const Window window = make_window(
      height, width, kernel_size, dilation, padding, stride, "col2im");
  const int64_t window_area = window.kh * window.kw;
  TP_CHECK(
      entries % window_area == 0,
      "col2im: expected size of input's dimension 1 to be divisible by ",
      window_area, ", but got ", entries);
  const int64_t channels = entries / window_area;
  TP_CHECK(
      positions == window.out_h * window.out_w,
      "col2im: expected size of input's dimension 2 to match the ",
      "calculated number of patches ", window.out_h * window.out_w,
      ", but got ", positions);

  std::vector<int64_t> out_sizes = {batches, channels, height, width};
  if (!batched) {
    out_sizes.erase(out_sizes.begin());
  }
  const int64_t total = batches * channels * height * width;
  if (total == 0) {
    return Tensor::empty(out_sizes, self.dtype(), self.device());
  }
  check_indexable(total, "col2im");

  const DType work = working_dtype(self, "col2im");
  const Tensor dense = self.contiguous();
  const Tensor operand = work == dense.dtype() ? dense : dense.to(work);

  api::Context* const context = api::context();
  api::vTensor v_input = to_buffer_storage_dispatch(context, convert(operand));
  api::vTensor v_output{
      context,
      out_sizes,
      work,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  const Col2ImBlock block{
      static_cast<int32_t>(channels),
      static_cast<int32_t>(window.out_h),
      static_cast<int32_t>(window.out_w),
      static_cast<int32_t>(height),
      static_cast<int32_t>(width),
      static_cast<int32_t>(window.kh),
      static_cast<int32_t>(window.kw),
      static_cast<int32_t>(window.stride_h),
      static_cast<int32_t>(window.stride_w),
      static_cast<int32_t>(window.pad_h),
      static_cast<int32_t>(window.pad_w),
      static_cast<int32_t>(window.dil_h),
      static_cast<int32_t>(window.dil_w),
      static_cast<int32_t>(entries),
      static_cast<int32_t>(positions),
      static_cast<int32_t>(total),
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(col2im_gather),
      pipeline_barrier,
      {static_cast<uint32_t>(api::utils::div_up(
           static_cast<uint32_t>(total), 4u)),
       1u,
       1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_output.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());

  const Tensor result = convert(v_output);
  return result.dtype() == self.dtype() ? result : result.to(self.dtype());
}

Tensor im2col_kernel(
    const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  return im2col_impl(self, kernel_size, dilation, padding, stride);
}

Tensor col2im_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  return col2im_impl(self, output_size, kernel_size, dilation, padding, stride);
}

/*
 * The two adjoints swap the walks: unfolding answers each window slot from one
 * operand element, so the gradient of the unfolding is the folding of the
 * incoming gradient; the other direction is the unfolding of the incoming
 * gradient.
 */
Tensor im2col_backward_kernel(
    const Tensor& grad_output,
    const std::vector<int64_t>& input_size,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  if (input_size.size() != 3 && input_size.size() != 4) {
    TP_THROW(
        ValueError,
        "im2col_backward: expected input_size with 3 (unbatched) or 4 "
        "elements");
  }
  const std::vector<int64_t> output_size{
      input_size[input_size.size() - 2], input_size[input_size.size() - 1]};
  return col2im_impl(
      grad_output, output_size, kernel_size, dilation, padding, stride);
}

Tensor col2im_backward_kernel(
    const Tensor& grad_output,
    const std::vector<int64_t>& input_size,
    const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& dilation,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& stride) {
  (void)input_size;
  (void)output_size;
  return im2col_impl(grad_output, kernel_size, dilation, padding, stride);
}

} // namespace

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, ColImKernels) {
  m.impl("im2col", &tensorplay::vulkan::ops::im2col_kernel);
  m.impl("col2im", &tensorplay::vulkan::ops::col2im_kernel);
  m.impl("im2col_backward", &tensorplay::vulkan::ops::im2col_backward_kernel);
  m.impl("col2im_backward", &tensorplay::vulkan::ops::col2im_backward_kernel);
}

#endif /* USE_VULKAN */
