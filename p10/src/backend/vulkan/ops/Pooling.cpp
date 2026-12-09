#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"

#include <optional>
#include <tuple>

namespace tensorplay {
namespace vulkan {
namespace ops {

namespace {

// A pooling walk samples texels, so an operand whose payload the allocator
// kept in words -- a small plane that reached the pass through a view or a
// reshape -- is drawn as an image first.  An operand already resident as an
// image comes back unchanged.  The staged payload is returned by value so the
// caller keeps its storage alive until the job is recorded.
Tensor image_operand(api::Context* const context, const Tensor& input) {
  return to_image_storage(context, input);
}

void validate_pool_input(const Tensor& input) {
  TP_CHECK(
      input.dtype() == DType::Float32,
      "Vulkan pooling supports Float32 tensors only");
  TP_CHECK(
      input.dim() == 4,
      "Vulkan pooling requires a 4d tensor (use a batch of 1 for 3d input)");
}

// Output extent of a windowed pool on one axis.  A ceil-mode step may reach
// past the padded input, and a window that would start there is dropped, so
// the last window always overlaps the tensor.
int64_t pool_output_extent(
    int64_t in,
    int64_t kernel,
    int64_t padding,
    int64_t stride,
    int64_t dilation,
    bool ceil_mode) {
  TP_CHECK(stride > 0, "Vulkan pooling: the stride must be positive");
  const int64_t span = dilation * (kernel - 1) + 1;
  int64_t out =
      (in + 2 * padding - span + (ceil_mode ? stride - 1 : 0)) / stride + 1;
  if (ceil_mode && (out - 1) * stride >= in + padding) {
    --out;
  }
  return out;
}

Tensor pool2d_impl(
    const Tensor& input_arg,
    const std::vector<int64_t>& kernel_size_arg,
    const std::vector<int64_t>& stride_arg,
    const std::vector<int64_t>& padding_arg,
    const std::vector<int64_t>& dilation_arg,
    bool ceil_mode) {
  validate_pool_input(input_arg);

  // A shape parameter may arrive once for both axes or once per axis.  Empty
  // strides default to the kernel size and empty padding to zero, matching the
  // module-level entry points that normalize before dispatch.
  const std::vector<int64_t> kernel_size =
      expand_axis_pair(kernel_size_arg, "pooling kernel size");
  const std::vector<int64_t> resolved_stride =
      stride_arg.empty() ? kernel_size
                         : expand_axis_pair(stride_arg, "pooling stride");
  const std::vector<int64_t> resolved_padding =
      padding_arg.empty() ? std::vector<int64_t>(2, 0)
                          : expand_axis_pair(padding_arg, "pooling padding");
  const std::vector<int64_t> resolved_dilation =
      dilation_arg.empty() ? std::vector<int64_t>(2, 1)
                           : expand_axis_pair(dilation_arg, "pooling dilation");

  api::Context* const context = api::context();

  const Tensor input_image = image_operand(context, input_arg);
  api::vTensor v_input = convert(input_image);

  const int64_t N = input_arg.size(0);
  const int64_t C = input_arg.size(1);
  const int64_t H = input_arg.size(2);
  const int64_t W = input_arg.size(3);

  const int64_t OH = pool_output_extent(
      H, kernel_size[0], resolved_padding[0], resolved_stride[0],
      resolved_dilation[0], ceil_mode);
  const int64_t OW = pool_output_extent(
      W, kernel_size[1], resolved_padding[1], resolved_stride[1],
      resolved_dilation[1], ceil_mode);

  TP_CHECK(OH > 0 && OW > 0, "Vulkan pooling: computed output size is empty");

  api::vTensor v_output{
      context,
      {N, C, OH, OW},
      input_arg.dtype(),
  };

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_THROW(NotImplementedError, "Vulkan pooling requires texture storage");
  }

  const struct Pool2DBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    ivec2 stride;
    ivec2 padding;
    ivec2 dilation;
    int c_depth;
    int count_include_pad;
    float divisor_override;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      ivec2(
          static_cast<int32_t>(resolved_stride[1]),
          static_cast<int32_t>(resolved_stride[0])),
      ivec2(
          static_cast<int32_t>(resolved_padding[1]),
          static_cast<int32_t>(resolved_padding[0])),
      ivec2(
          static_cast<int32_t>(resolved_dilation[1]),
          static_cast<int32_t>(resolved_dilation[0])),
      c_depth_of(v_input.sizes()),
      1,
      0.0f,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      // shader descriptor
      VK_KERNEL(max_pool2d),
      // pipeline barrier
      pipeline_barrier,
      // global work group size
      v_output.extents(),
      // local work group size
      adaptive_work_group_size(v_output.extents()),
      // fence handle
      VK_NULL_HANDLE,
      // shader arguments
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      // params buffer
      params.buffer());

  return convert(v_output);
}

} // namespace

Tensor avg_pool2d_kernel(
    const Tensor& input,
    const std::vector<int64_t>& kernel_size_arg,
    const std::vector<int64_t>& stride_arg,
    const std::vector<int64_t>& padding_arg,
    bool ceil_mode,
    bool count_include_pad,
    std::optional<int64_t> divisor_override) {
  validate_pool_input(input);

  // A shape parameter may arrive once for both axes or once per axis.  Empty
  // strides default to the kernel size and empty padding to zero.
  const std::vector<int64_t> kernel_size =
      expand_axis_pair(kernel_size_arg, "pooling kernel size");
  const std::vector<int64_t> resolved_stride =
      stride_arg.empty() ? kernel_size
                         : expand_axis_pair(stride_arg, "pooling stride");
  const std::vector<int64_t> resolved_padding =
      padding_arg.empty() ? std::vector<int64_t>(2, 0)
                          : expand_axis_pair(padding_arg, "pooling padding");

  api::Context* const context = api::context();

  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);

  const int64_t OH = pool_output_extent(
      H, kernel_size[0], resolved_padding[0], resolved_stride[0], 1,
      ceil_mode);
  const int64_t OW = pool_output_extent(
      W, kernel_size[1], resolved_padding[1], resolved_stride[1], 1,
      ceil_mode);

  TP_CHECK(OH > 0 && OW > 0, "Vulkan pooling: computed output size is empty");

  api::vTensor v_output{
      context,
      {N, C, OH, OW},
      input.dtype(),
  };

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_THROW(NotImplementedError, "Vulkan pooling requires texture storage");
  }

  const struct Pool2DBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    ivec2 stride;
    ivec2 padding;
    ivec2 dilation;
    int c_depth;
    int count_include_pad;
    float divisor_override;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      ivec2(
          static_cast<int32_t>(resolved_stride[1]),
          static_cast<int32_t>(resolved_stride[0])),
      ivec2(
          static_cast<int32_t>(resolved_padding[1]),
          static_cast<int32_t>(resolved_padding[0])),
      // The average window has no spaced-out taps.
      ivec2(1, 1),
      c_depth_of(v_input.sizes()),
      count_include_pad ? 1 : 0,
      static_cast<float>(
          divisor_override.value_or(0)),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(avg_pool2d), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor max_pool2d_kernel(
    const Tensor& input,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool ceil_mode) {
  const std::vector<int64_t> resolved_dilation =
      expand_axis_pair(dilation, "max_pool2d dilation");
  return pool2d_impl(
      input, kernel_size, stride, padding, resolved_dilation, ceil_mode);
}

Tensor max_pool2d_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const std::vector<int64_t>& kernel_size_arg,
    const std::vector<int64_t>& stride_arg,
    const std::vector<int64_t>& padding_arg,
    const std::vector<int64_t>& dilation,
    bool ceil_mode) {
  const std::vector<int64_t> resolved_dilation =
      expand_axis_pair(dilation, "max_pool2d_backward dilation");
  TP_CHECK(
      resolved_dilation[1] == 1 && resolved_dilation[0] == 1,
      "Vulkan max_pool2d_backward does not support dilation yet");
  validate_pool_input(input);
  TP_CHECK(
      grad_output.dim() == 4,
      "Vulkan max_pool2d_backward requires a 4d grad_output");

  // A shape parameter may arrive once for both axes or once per axis.  Empty
  // strides default to the kernel size and empty padding to zero.
  const std::vector<int64_t> kernel_size =
      expand_axis_pair(kernel_size_arg, "pooling kernel size");
  const std::vector<int64_t> resolved_stride =
      stride_arg.empty() ? kernel_size
                         : expand_axis_pair(stride_arg, "pooling stride");
  const std::vector<int64_t> resolved_padding =
      padding_arg.empty() ? std::vector<int64_t>(2, 0)
                          : expand_axis_pair(padding_arg, "pooling padding");

  api::Context* const context = api::context();

  // The gradient may arrive from a pass whose answer the allocator kept in
  // words (a matrix product feeding a reshape), so it crosses into an image
  // first and stays named until the job is recorded.
  const Tensor grad_image = to_image_storage(context, grad_output);
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);
  api::vTensor v_grad = convert(grad_image);

  api::vTensor v_output{
      context,
      v_input.sizes(),
      input.dtype(),
  };

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_THROW(
        NotImplementedError,
        "Vulkan max_pool2d_backward requires texture storage");
  }

  const struct MaxPool2DBackwardBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    ivec2 stride;
    ivec2 padding;
    int c_depth;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_grad.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      ivec2(
          static_cast<int32_t>(resolved_stride[1]),
          static_cast<int32_t>(resolved_stride[0])),
      ivec2(
          static_cast<int32_t>(resolved_padding[1]),
          static_cast<int32_t>(resolved_padding[0])),
      c_depth_of(v_input.sizes())};

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(max_pool2d_backward),
      pipeline_barrier,
      v_output.extents(),
      adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_grad.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor avg_pool2d_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const std::vector<int64_t>& kernel_size_arg,
    const std::vector<int64_t>& stride_arg,
    const std::vector<int64_t>& padding_arg,
    bool ceil_mode,
    bool count_include_pad,
    std::optional<int64_t> divisor_override) {
  (void)ceil_mode;
  validate_pool_input(input);
  TP_CHECK(
      grad_output.dim() == 4,
      "Vulkan avg_pool2d_backward requires a 4d grad_output");

  // A shape parameter may arrive once for both axes or once per axis.  Empty
  // strides default to the kernel size and empty padding to zero.
  const std::vector<int64_t> kernel_size =
      expand_axis_pair(kernel_size_arg, "pooling kernel size");
  const std::vector<int64_t> resolved_stride =
      stride_arg.empty() ? kernel_size
                         : expand_axis_pair(stride_arg, "pooling stride");
  const std::vector<int64_t> resolved_padding =
      padding_arg.empty() ? std::vector<int64_t>(2, 0)
                          : expand_axis_pair(padding_arg, "pooling padding");

  api::Context* const context = api::context();

  // The gradient may arrive from a pass whose answer the allocator kept in
  // words (a matrix product feeding a reshape), so it crosses into an image
  // first and stays named until the job is recorded.
  const Tensor grad_image = to_image_storage(context, grad_output);
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);
  api::vTensor v_grad = convert(grad_image);

  api::vTensor v_output{
      context,
      v_input.sizes(),
      input.dtype(),
  };

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_THROW(
        NotImplementedError,
        "Vulkan avg_pool2d_backward requires texture storage");
  }

  const struct AvgPool2DBackwardBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    ivec2 stride;
    ivec2 padding;
    int c_depth;
    int count_include_pad;
    float divisor_override;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_grad.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      ivec2(
          static_cast<int32_t>(resolved_stride[1]),
          static_cast<int32_t>(resolved_stride[0])),
      ivec2(
          static_cast<int32_t>(resolved_padding[1]),
          static_cast<int32_t>(resolved_padding[0])),
      c_depth_of(v_input.sizes()),
      count_include_pad ? 1 : 0,
      divisor_override.has_value()
          ? static_cast<float>(*divisor_override)
          : 0.0f};

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(avg_pool2d_backward),
      pipeline_barrier,
      v_output.extents(),
      adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_grad.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor adaptive_avg_pool2d_kernel(
    const Tensor& input,
    const std::vector<int64_t>& output_size_arg) {
  validate_pool_input(input);

  // The output size may arrive once for both axes or once per axis.
  const std::vector<int64_t> output_size =
      expand_axis_pair(output_size_arg, "adaptive_avg_pool2d output size");

  api::Context* const context = api::context();

  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);

  api::vTensor v_output{
      context,
      {input.size(0), input.size(1), output_size[0], output_size[1]},
      input.dtype(),
  };

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_THROW(NotImplementedError, "Vulkan pooling requires texture storage");
  }

  const struct AdaptivePool2DBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    int c_depth;
    int fill0;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      c_depth_of(v_input.sizes()),
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(adaptive_avg_pool2d), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

// Gradient of the adaptive average pool: a position keeps the share of every
// window that covers it, and a window shares its own area among its positions.
Tensor adaptive_avg_pool2d_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input) {
  validate_pool_input(input);
  TP_CHECK(
      grad_output.dim() == 4,
      "Vulkan adaptive_avg_pool2d_backward requires a 4d grad_output");
  TP_CHECK(
      grad_output.dtype() == input.dtype(),
      "Vulkan adaptive_avg_pool2d_backward: the gradient must match the "
      "operand type");
  TP_CHECK(
      grad_output.size(0) == input.size(0) &&
          grad_output.size(1) == input.size(1),
      "Vulkan adaptive_avg_pool2d_backward: the gradient must agree on the "
      "sample and channel axes");

  api::Context* const context = api::context();

  // The walk samples both payloads, so a gradient the allocator kept in words
  // -- a small plane reaches this pass through a reshape -- crosses into an
  // image first, and stays named until the job is recorded.  The answer is
  // reserved as one.
  const Tensor grad_image = to_image_storage(context, grad_output);
  api::vTensor v_grad = convert(grad_image);
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);

  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, v_input.sizes(),
      v_input.dtype());

  const struct AdaptivePool2DBackwardBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    int c_depth;
    int fill0;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_grad.sizes()),
      c_depth_of(v_input.sizes()),
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(adaptive_avg_pool2d_backward), pipeline_barrier,
      v_output.extents(), adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_grad.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

/*
 * Adaptive max pooling answers with the winning value and the flat position
 * it came from.  The values live in an image like the average form, while the
 * positions go to a word payload that is widened afterwards: the sampled
 * output has no 64-bit lane, and every position fits a word.  A three-axis
 * operand is one implicit batch, so the walk always addresses four.
 */
std::tuple<Tensor, Tensor> adaptive_max_pool2d_with_indices_kernel(
    const Tensor& input_arg,
    const std::vector<int64_t>& output_size_arg) {
  TP_CHECK(
      input_arg.dim() == 3u || input_arg.dim() == 4u,
      "Vulkan adaptive_max_pool2d_with_indices expects a 3d or 4d input");
  TP_CHECK(
      input_arg.dtype() == DType::Float32,
      "Vulkan adaptive_max_pool2d_with_indices supports Float32 tensors "
      "only");

  const bool unbatched = input_arg.dim() == 3u;
  const Tensor input = unbatched ? input_arg.unsqueeze(0) : input_arg;
  // The output size may arrive once for both axes or once per axis.
  const std::vector<int64_t> output_size = expand_axis_pair(
      output_size_arg, "adaptive_max_pool2d_with_indices output size");
  TP_CHECK(
      output_size[0] > 0 && output_size[1] > 0,
      "Vulkan adaptive_max_pool2d_with_indices expects a positive output "
      "size");

  const std::vector<int64_t> out_sizes{
      input.size(0), input.size(1), output_size[0], output_size[1]};

  api::Context* const context = api::context();
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, out_sizes, input.dtype());
  TP_CHECK(
      v_output.storage_type() == api::StorageType::TEXTURE_3D,
      "Vulkan adaptive_max_pool2d_with_indices: the answer exceeds the image "
      "extents");
  api::vTensor v_indices = allocate_output(
      context, api::StorageType::BUFFER, out_sizes, DType::Int32);

  const struct AdaptiveMaxPool2DBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    int32_t c_depth;
    int32_t fill;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      c_depth_of(v_input.sizes()),
      0,
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(adaptive_max_pool2d), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      params.buffer());

  Tensor values = convert(v_output);
  Tensor positions = convert(v_indices).to(DType::Int64);
  if (unbatched) {
    values = values.squeeze(0);
    positions = positions.squeeze(0);
  }
  return std::make_tuple(values, positions);
}

/*
 * Windowed max pooling answers with the winning value and the flat position
 * it came from.  The values live in an image, while the positions go to a
 * word payload that is widened afterwards: the sampled output has no 64-bit
 * lane, and every position fits a word.
 */
std::tuple<Tensor, Tensor> max_pool2d_with_indices_kernel(
    const Tensor& input_arg,
    const std::vector<int64_t>& kernel_size_arg,
    const std::vector<int64_t>& stride_arg,
    const std::vector<int64_t>& padding_arg,
    const std::vector<int64_t>& dilation_arg,
    bool ceil_mode) {
  TP_CHECK(
      input_arg.dim() == 3u || input_arg.dim() == 4u,
      "Vulkan max_pool2d_with_indices expects a 3d or 4d input");
  TP_CHECK(
      input_arg.dtype() == DType::Float32,
      "Vulkan max_pool2d_with_indices supports Float32 tensors only");

  const bool unbatched = input_arg.dim() == 3u;
  const Tensor input = unbatched ? input_arg.unsqueeze(0) : input_arg;

  const std::vector<int64_t> kernel_size = expand_axis_pair(
      kernel_size_arg, "max_pool2d_with_indices kernel size");
  const std::vector<int64_t> resolved_stride =
      stride_arg.empty()
      ? kernel_size
      : expand_axis_pair(stride_arg, "max_pool2d_with_indices stride");
  const std::vector<int64_t> resolved_padding =
      padding_arg.empty()
      ? std::vector<int64_t>(2, 0)
      : expand_axis_pair(padding_arg, "max_pool2d_with_indices padding");
  const std::vector<int64_t> resolved_dilation =
      dilation_arg.empty()
      ? std::vector<int64_t>(2, 1)
      : expand_axis_pair(dilation_arg, "max_pool2d_with_indices dilation");

  const int64_t OH = pool_output_extent(
      input.size(2), kernel_size[0], resolved_padding[0],
      resolved_stride[0], resolved_dilation[0], ceil_mode);
  const int64_t OW = pool_output_extent(
      input.size(3), kernel_size[1], resolved_padding[1],
      resolved_stride[1], resolved_dilation[1], ceil_mode);
  TP_CHECK(
      OH > 0 && OW > 0,
      "Vulkan max_pool2d_with_indices: computed output size is empty");

  const std::vector<int64_t> out_sizes{
      input.size(0), input.size(1), OH, OW};
  api::Context* const context = api::context();
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, out_sizes, input.dtype());
  TP_CHECK(
      v_output.storage_type() == api::StorageType::TEXTURE_3D,
      "Vulkan max_pool2d_with_indices: the answer exceeds the image extents");
  api::vTensor v_indices = allocate_output(
      context, api::StorageType::BUFFER, out_sizes, DType::Int32);

  const struct MaxPool2DWithIndicesBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    ivec2 stride;
    ivec2 padding;
    ivec2 dilation;
    int32_t c_depth;
    int32_t fill;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      ivec2(
          static_cast<int32_t>(resolved_stride[1]),
          static_cast<int32_t>(resolved_stride[0])),
      ivec2(
          static_cast<int32_t>(resolved_padding[1]),
          static_cast<int32_t>(resolved_padding[0])),
      ivec2(
          static_cast<int32_t>(resolved_dilation[1]),
          static_cast<int32_t>(resolved_dilation[0])),
      c_depth_of(v_input.sizes()),
      0,
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(max_pool2d_with_indices), pipeline_barrier,
      v_output.extents(), adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      params.buffer());

  Tensor values = convert(v_output);
  Tensor positions = convert(v_indices).to(DType::Int64);
  if (unbatched) {
    values = values.squeeze(0);
    positions = positions.squeeze(0);
  }
  return std::make_tuple(values, positions);
}

// Defined in BinaryOp.cpp; copies a texture payload into a dense buffer.
api::vTensor to_buffer_storage_dispatch(
    api::Context* context,
    const api::vTensor& src);

/*
 * Fractional max pooling walks a fixed window whose origin is drawn from the
 * caller's sample tensor: the planes of one batch share the height and width
 * extent, so a sample pair per (batch, channel) sets the stride between the
 * window origins.  The samples reach the walk through a linear payload because
 * the window origin moves per channel and the walk reads it as a number
 * rather than through the image addressing a texel would impose.
 */
std::tuple<Tensor, Tensor> fractional_max_pool2d_kernel(
    const Tensor& input_arg,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size,
    const Tensor& random_samples) {
  TP_CHECK(
      kernel_size.size() == 2u && output_size.size() == 2u,
      "fractional_max_pool2d: kernel_size and output_size must have 2 "
      "elements");
  TP_CHECK(
      input_arg.dim() == 3u || input_arg.dim() == 4u,
      "fractional_max_pool2d: expected 3D or 4D input");
  TP_CHECK(
      kernel_size[0] > 0 && kernel_size[1] > 0,
      "fractional_max_pool2d: kernel_size must be positive");
  TP_CHECK(
      input_arg.dtype() == DType::Float32,
      "Vulkan fractional_max_pool2d supports Float32 tensors only");

  const bool unbatched = input_arg.dim() == 3u;
  const Tensor input = unbatched ? input_arg.unsqueeze(0) : input_arg;
  const int64_t in_h = input.size(2);
  const int64_t in_w = input.size(3);
  const int64_t out_h = output_size[0];
  const int64_t out_w = output_size[1];
  TP_CHECK(
      out_h + kernel_size[0] - 1 <= in_h &&
          out_w + kernel_size[1] - 1 <= in_w,
      "fractional_max_pool2d: kernel too large relative to input");

  TP_CHECK(
      random_samples.dtype() == input_arg.dtype(),
      "fractional_max_pool2d: expect random_samples to have the same dtype "
      "as input");
  TP_CHECK(
      random_samples.dim() == 3u,
      "fractional_max_pool2d: expect random_samples to have 3 dimensions");
  TP_CHECK(
      random_samples.size(0) >= input.size(0),
      "fractional_max_pool2d: random_samples.size(0) must be >= input batch "
      "size");
  TP_CHECK(
      random_samples.size(1) == input.size(1),
      "fractional_max_pool2d: random_samples.size(1) must equal input "
      "channels");
  TP_CHECK(
      random_samples.size(2) == 2,
      "fractional_max_pool2d: random_samples.size(2) must equal the number "
      "of spatial dims");

  const std::vector<int64_t> out_sizes{
      input.size(0), input.size(1), out_h, out_w};
  if (out_h <= 0 || out_w <= 0) {
    return std::make_tuple(
        Tensor::empty(out_sizes, input.dtype(), input.device()),
        Tensor::empty(out_sizes, DType::Int64, input.device()));
  }

  api::Context* const context = api::context();
  const Tensor dense_samples = dense_payload_of_view(random_samples);
  api::vTensor v_samples = to_buffer_storage_dispatch(
      context, convert(dense_samples));
  TP_CHECK(
      v_samples.storage_type() == api::StorageType::BUFFER,
      "Vulkan fractional_max_pool2d: the samples must reach a linear payload");
  const Tensor input_image = image_operand(context, input);
  api::vTensor v_input = convert(input_image);
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, out_sizes, input.dtype());
  TP_CHECK(
      v_output.storage_type() == api::StorageType::TEXTURE_3D,
      "Vulkan fractional_max_pool2d: the answer exceeds the image extents");
  api::vTensor v_indices = allocate_output(
      context, api::StorageType::BUFFER, out_sizes, DType::Int32);

  const struct FractionalMaxPool2DBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    ivec2 kernel;
    int32_t c_depth;
    int32_t fill;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      ivec2(
          static_cast<int32_t>(kernel_size[1]),
          static_cast<int32_t>(kernel_size[0])),
      c_depth_of(v_input.sizes()),
      0,
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(fractional_max_pool2d), pipeline_barrier,
      v_output.extents(), adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_samples.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());

  Tensor values = convert(v_output);
  Tensor positions = convert(v_indices).to(DType::Int64);
  if (unbatched) {
    values = values.squeeze(0);
    positions = positions.squeeze(0);
  }
  return std::make_tuple(values, positions);
}

/*
 * Unpooling places a value at the position its max index names: the write is
 * a scatter along the flattened spatial plane, so each (batch, channel) row
 * writes only its own positions and nothing crosses rows.  The values and
 * indices are brought to dense payloads first, since the scatter and its
 * bounds check both read them by flat position.
 */
namespace {

std::vector<int64_t> unpool_output_shape(
    const Tensor& self,
    int64_t out_h,
    int64_t out_w) {
  const Size sizes = self.shape();
  std::vector<int64_t> shape(sizes.begin(), sizes.end());
  shape[shape.size() - 2u] = out_h;
  shape[shape.size() - 1u] = out_w;
  return shape;
}

struct UnpoolPlanes final {
  int64_t planes;
  int64_t in_image;
  int64_t out_image;
};

// The value tensor of the backward pass has the unpooled shape; the indices
// name positions inside that plane, so the plane geometry comes from the
// indexed tensor while the read row length comes from the value tensor.
UnpoolPlanes check_unpool_operands(
    const Tensor& indexed,
    const std::vector<int64_t>& output_size,
    const char* name) {
  TP_CHECK(
      output_size.size() == 2u,
      std::string("Vulkan ") + name +
          ": the output size must name height and width");
  TP_CHECK(
      indexed.dim() == 3u || indexed.dim() == 4u,
      std::string("Vulkan ") + name +
          ": the input must have three or four axes");
  TP_CHECK(
      indexed.dtype() == DType::Int64,
      std::string("Vulkan ") + name + ": the indices must be Int64");
  TP_CHECK(
      output_size[0] >= 0 && output_size[1] >= 0,
      std::string("Vulkan ") + name +
          ": the output size must be non-negative");

  const int64_t in_image = indexed.size(-2) * indexed.size(-1);
  TP_CHECK(
      in_image > 0,
      std::string("Vulkan ") + name + ": the spatial extent is empty");
  return UnpoolPlanes{
      indexed.numel() / in_image,
      in_image,
      output_size[0] * output_size[1]};
}

// A max position names one place in the output plane, so a value outside that
// plane would write past the row it belongs to.
void check_max_positions(
    const Tensor& dense_index,
    int64_t out_image,
    const char* name) {
  const int64_t lowest = dense_index.min().item().to<int64_t>();
  const int64_t highest = dense_index.max().item().to<int64_t>();
  TP_CHECK(
      lowest >= 0 && highest < out_image,
      std::string("Vulkan ") + name + ": invalid max index ", highest,
      " for an output plane of ", out_image);
}

/*
 * A windowed max pool may select the same position in more than one window
 * when the windows overlap, so the backward pass accumulates the gradient at
 * every recorded winner instead of overwriting it.
 */
Tensor pool_backward_scatter(
    const Tensor& grad_output,
    const Tensor& input,
    const Tensor& indices,
    const char* name) {
  TP_CHECK(
      input.dim() == 3u || input.dim() == 4u,
      std::string("Vulkan ") + name +
          " expects a 3d or 4d input");
  TP_CHECK(
      grad_output.dim() == input.dim(),
      std::string("Vulkan ") + name +
          ": the gradient and the input must have the same number of axes");
  TP_CHECK(
      grad_output.dtype() == DType::Float32 ||
          grad_output.dtype() == DType::Float16,
      std::string("Vulkan ") + name +
          " supports Float32 and Float16 tensors only");
  TP_CHECK(
      indices.dtype() == DType::Int64,
      std::string("Vulkan ") + name + ": the indices must be Int64");
  TP_CHECK(
      static_cast<std::vector<int64_t>>(indices.shape()) ==
          static_cast<std::vector<int64_t>>(grad_output.shape()),
      std::string("Vulkan ") + name +
          ": the indices must have the gradient shape");
  for (int64_t d = 0; d + 2 < input.dim(); ++d) {
    TP_CHECK(
        grad_output.size(d) == input.size(d),
        std::string("Vulkan ") + name +
            ": the gradient and the input must share their leading axes");
  }

  const int64_t in_plane = input.size(-2) * input.size(-1);
  const int64_t out_plane = grad_output.size(-2) * grad_output.size(-1);
  TP_CHECK(
      in_plane > 0,
      std::string("Vulkan ") + name + ": the input plane is empty");
  const int64_t planes = input.numel() / in_plane;

  const Tensor dense_index = dense_payload_of_view(indices);
  check_max_positions(dense_index, in_plane, name);
  const Tensor dense_grad = dense_payload_of_view(grad_output);

  const Tensor accumulated =
      Tensor::zeros(
          {planes, in_plane}, grad_output.dtype(), grad_output.device())
          .scatter_add(
              1,
              dense_index.reshape({planes, out_plane}),
              dense_grad.reshape({planes, out_plane}));
  const Tensor result = accumulated.reshape(
      static_cast<std::vector<int64_t>>(input.shape()));
  return to_image_storage(api::context(), result);
}

} // namespace

/*
 * The chosen position is the only one carrying a window's gradient, so the
 * backward pass accumulates the incoming gradient at every recorded winner -
 * an index may be picked by more than one window.
 */
Tensor fractional_max_pool2d_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size,
    const Tensor& indices) {
  (void)kernel_size;
  (void)output_size;
  return pool_backward_scatter(
      grad_output, input, indices, "fractional_max_pool2d_backward");
}

Tensor unpool_scatter_impl(
    const Tensor& self,
    const Tensor& indices,
    const std::vector<int64_t>& output_size,
    const char* name) {
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16,
      std::string("Vulkan ") + name +
          " supports Float32 and Float16 tensors only");
  TP_CHECK(
      static_cast<std::vector<int64_t>>(indices.shape()) ==
          static_cast<std::vector<int64_t>>(self.shape()),
      std::string("Vulkan ") + name +
          ": the indices must have the input shape");
  const UnpoolPlanes geometry =
      check_unpool_operands(indices, output_size, name);

  const Tensor dense_index = dense_payload_of_view(indices);
  const Tensor dense_values = dense_payload_of_view(self);
  check_max_positions(dense_index, geometry.out_image, name);
  const std::vector<int64_t> plane_shape{
      geometry.planes, geometry.in_image};

  // The index names a position inside the plane; the scatter writes the value
  // that sat there in the pooled input.
  const Tensor scattered = Tensor::zeros(
                                {geometry.planes, geometry.out_image},
                                self.dtype(), self.device())
                                .scatter(
                                    1,
                                    dense_index.reshape(plane_shape),
                                    dense_values.reshape(plane_shape));
  const Tensor result = scattered.reshape(
      unpool_output_shape(self, output_size[0], output_size[1]));
  // A sampled walk expects an image, so the row-major answer takes that form.
  return to_image_storage(api::context(), result);
}

Tensor max_unpool2d_kernel(
    const Tensor& self,
    const Tensor& indices,
    const std::vector<int64_t>& output_size) {
  return unpool_scatter_impl(self, indices, output_size, "max_unpool2d");
}

Tensor max_unpool2d_backward_kernel(
    const Tensor& grad_output,
    const Tensor& indices,
    const std::vector<int64_t>& output_size) {
  TP_CHECK(
      grad_output.dtype() == DType::Float32 ||
          grad_output.dtype() == DType::Float16,
      "Vulkan max_unpool2d_backward supports Float32 and Float16 tensors "
      "only");
  TP_CHECK(
      grad_output.dim() == indices.dim(),
      "Vulkan max_unpool2d_backward: the gradient and the indices must have "
      "the same number of axes");
  TP_CHECK(
      grad_output.size(-2) == output_size[0] &&
          grad_output.size(-1) == output_size[1],
      "Vulkan max_unpool2d_backward: inconsistent gradient size");
  for (int64_t d = 0; d + 2 < grad_output.dim(); ++d) {
    TP_CHECK(
        grad_output.size(d) == indices.size(d),
        "Vulkan max_unpool2d_backward: the gradient and the indices must "
        "share their leading axes");
  }
  const UnpoolPlanes geometry =
      check_unpool_operands(indices, output_size, "max_unpool2d_backward");

  const Tensor dense_index = dense_payload_of_view(indices);
  check_max_positions(dense_index, geometry.out_image, "max_unpool2d_backward");
  const Tensor dense_grad = dense_payload_of_view(grad_output);
  const std::vector<int64_t> plane_shape{
      geometry.planes, geometry.in_image};

  // Each pooled position reads the gradient its max position names, so the
  // backward pass is the gather matching the forward scatter.
  const Tensor gathered =
      dense_grad.reshape({geometry.planes, geometry.out_image})
          .gather(1, dense_index.reshape(plane_shape))
          .reshape(static_cast<std::vector<int64_t>>(indices.shape()));
  return to_image_storage(api::context(), gathered);
}

/*
 * The adaptive backward pass is the scatter matching the forward selection:
 * each pooled gradient goes to the input position its recorded winner came
 * from, and the input plane is the canvas.
 */
Tensor adaptive_max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const std::vector<int64_t>& output_size_arg,
    const Tensor& indices) {
  const std::vector<int64_t> output_size = expand_axis_pair(
      output_size_arg,
      "adaptive_max_pool2d_with_indices_backward output size");
  TP_CHECK(
      grad_output.size(-2) == output_size[0] &&
          grad_output.size(-1) == output_size[1],
      "Vulkan adaptive_max_pool2d_with_indices_backward: inconsistent "
      "gradient size");

  return pool_backward_scatter(
      grad_output,
      input,
      indices,
      "adaptive_max_pool2d_with_indices_backward");
}

Tensor max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool ceil_mode,
    const std::optional<Tensor>& indices) {
  (void)kernel_size;
  (void)stride;
  (void)padding;
  (void)dilation;
  (void)ceil_mode;
  TP_CHECK(
      indices.has_value() && indices->defined(),
      "Vulkan max_pool2d_with_indices_backward: the indices are required");

  return pool_backward_scatter(
      grad_output,
      input,
      *indices,
      "max_pool2d_with_indices_backward");
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, PoolingKernels) {
  m.impl("avg_pool2d", &tensorplay::vulkan::ops::avg_pool2d_kernel);
  m.impl("max_pool2d", &tensorplay::vulkan::ops::max_pool2d_kernel);
  m.impl(
      "max_pool2d_with_indices",
      &tensorplay::vulkan::ops::max_pool2d_with_indices_kernel);
  m.impl(
      "max_pool2d_with_indices_backward",
      &tensorplay::vulkan::ops::max_pool2d_with_indices_backward_kernel);
  m.impl(
      "fractional_max_pool2d",
      &tensorplay::vulkan::ops::fractional_max_pool2d_kernel);
  m.impl(
      "fractional_max_pool2d_backward",
      &tensorplay::vulkan::ops::fractional_max_pool2d_backward_kernel);
  m.impl("max_pool2d_backward", &tensorplay::vulkan::ops::max_pool2d_backward_kernel);
  m.impl("avg_pool2d_backward", &tensorplay::vulkan::ops::avg_pool2d_backward_kernel);
  m.impl("adaptive_avg_pool2d", &tensorplay::vulkan::ops::adaptive_avg_pool2d_kernel);
  m.impl(
      "adaptive_avg_pool2d_backward",
      &tensorplay::vulkan::ops::adaptive_avg_pool2d_backward_kernel);
  m.impl(
      "adaptive_max_pool2d_with_indices",
      &tensorplay::vulkan::ops::adaptive_max_pool2d_with_indices_kernel);
  m.impl(
      "adaptive_max_pool2d_with_indices_backward",
      &tensorplay::vulkan::ops::
          adaptive_max_pool2d_with_indices_backward_kernel);
  m.impl("max_unpool2d", &tensorplay::vulkan::ops::max_unpool2d_kernel);
  m.impl(
      "max_unpool2d_backward",
      &tensorplay::vulkan::ops::max_unpool2d_backward_kernel);
}

#endif /* USE_VULKAN */
