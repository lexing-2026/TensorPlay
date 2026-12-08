#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"

#include <optional>

namespace tensorplay {
namespace vulkan {
namespace ops {

namespace {

void validate_resample_operand(const Tensor& t, const char* name) {
  TP_CHECK(
      t.dtype() == DType::Float32,
      std::string("Vulkan ") + name + " supports Float32 tensors only");
  TP_CHECK(
      t.dim() == 4, std::string("Vulkan ") + name + " requires a 4d tensor");
}

/*
 * Sampling step from an output position to the matching input position.  An
 * explicit factor is given as output-per-input and is inverted here; without
 * one the extents themselves give the step.  A corner-aligned output spans
 * the first and last input positions, so its step is the ratio of the two
 * spans instead and an output of one position has no step at all.
 */
double sampling_step(
    int64_t in_len,
    int64_t out_len,
    std::optional<double> scale,
    bool align_corners) {
  if (align_corners) {
    return out_len > 1
        ? static_cast<double>(in_len - 1) / static_cast<double>(out_len - 1)
        : 0.0;
  }
  if (scale.has_value() && scale.value() > 0.) {
    return 1.0 / scale.value();
  }
  return static_cast<double>(in_len) / static_cast<double>(out_len);
}

struct Nearest2DBlock final {
  ivec4 in_sizes;
  ivec4 out_sizes;
  float scale_w;
  float scale_h;
  int c_depth;
  // Whether the sampling window is centered on the source pixel.
  int exact;
};

struct BilinearBlock final {
  ivec4 in_sizes;
  ivec4 out_sizes;
  float rwidth;
  float rheight;
  int align_corners;
  int out_c_depth;
};

struct BicubicBlock final {
  ivec4 in_sizes;
  ivec4 out_sizes;
  float rwidth;
  float rheight;
  int align_corners;
  int c_depth;
};

} // namespace

Tensor upsample_nearest2d_impl(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    bool exact,
    const char* name) {
  validate_resample_operand(self, name);
  const std::vector<int64_t> out_size =
      expand_axis_pair(output_size, name);

  api::Context* const context = api::context();

  api::vTensor v_input = convert(self);

  // The output size list is (H, W), matching the CPU convention.
  const int64_t OH = out_size[0];
  const int64_t OW = out_size[1];
  TP_CHECK(OH > 0 && OW > 0, std::string("Vulkan ") + name + ": empty output");

  api::vTensor v_output{context, {self.size(0), self.size(1), OH, OW},
                        self.dtype()};

  const struct Nearest2DBlock block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      static_cast<float>(
          sampling_step(self.size(3), OW, scales_w, /*align_corners=*/false)),
      static_cast<float>(
          sampling_step(self.size(2), OH, scales_h, /*align_corners=*/false)),
      c_depth_of(v_input.sizes()),
      exact ? 1 : 0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(upsample_nearest2d), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor upsample_nearest2d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  return upsample_nearest2d_impl(
      self, output_size, scales_h, scales_w, /*exact=*/false,
      "upsample_nearest2d");
}

Tensor upsample_nearest_exact2d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  return upsample_nearest2d_impl(
      self, output_size, scales_h, scales_w, /*exact=*/true,
      "_upsample_nearest_exact2d");
}

Tensor upsample_bilinear2d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  validate_resample_operand(self, "upsample_bilinear2d");
  const std::vector<int64_t> out_size =
      expand_axis_pair(output_size, "upsample_bilinear2d output size");

  api::Context* const context = api::context();

  api::vTensor v_input = convert(self);

  // The output size list is (H, W), matching the CPU convention.
  const int64_t OH = out_size[0];
  const int64_t OW = out_size[1];
  const int64_t IH = self.size(2);
  const int64_t IW = self.size(3);
  TP_CHECK(OH > 0 && OW > 0, "Vulkan upsample_bilinear2d: empty output");

  const double rwidth = sampling_step(IW, OW, scales_w, align_corners);
  const double rheight = sampling_step(IH, OH, scales_h, align_corners);

  api::vTensor v_output{context, {self.size(0), self.size(1), OH, OW},
                        self.dtype()};

  const struct BilinearBlock block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      static_cast<float>(rwidth),
      static_cast<float>(rheight),
      align_corners ? 1 : 0,
      c_depth_of(v_output.sizes()),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL_FROM_STR(align_corners ? "upsample_bilinear2d"
                                       : "upsample_bilinear2d_half"),
      pipeline_barrier,
      v_output.extents(),
      adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

/*
 * Bicubic resampling reads the four-by-four neighborhood around each source
 * coordinate and blends it with the cubic weights on both spatial axes.  The
 * neighborhood is clamped to the tensor, so the taps past an edge repeat the
 * border element; a corner-aligned output spans the first and last input
 * positions and an output of one position collapses onto the first one.
 */
Tensor upsample_bicubic2d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  validate_resample_operand(self, "upsample_bicubic2d");
  const std::vector<int64_t> out_size =
      expand_axis_pair(output_size, "upsample_bicubic2d output size");

  api::Context* const context = api::context();
  api::vTensor v_input = convert(self);

  const int64_t OH = out_size[0];
  const int64_t OW = out_size[1];
  TP_CHECK(OH > 0 && OW > 0, "Vulkan upsample_bicubic2d: empty output");

  api::vTensor v_output{context, {self.size(0), self.size(1), OH, OW},
                        self.dtype()};

  const struct BicubicBlock block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      static_cast<float>(
          sampling_step(self.size(3), OW, scales_w, align_corners)),
      static_cast<float>(
          sampling_step(self.size(2), OH, scales_h, align_corners)),
      align_corners ? 1 : 0,
      c_depth_of(v_input.sizes()),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      VK_KERNEL(upsample_bicubic2d), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

/*
 * A length axis is the width axis of a one-row image, so the 1d forms lift
 * the operand to four dimensions, resample along width, and drop the row
 * again.  The height factors are absent because the single row maps onto
 * itself whichever alignment is in force.
 */
Tensor upsample_nearest1d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    std::optional<double> scales) {
  TP_CHECK(
      self.dim() == 3, "Vulkan upsample_nearest1d requires a 3d tensor");
  TP_CHECK(
      output_size.size() == 1u,
      "Vulkan upsample_nearest1d expects a one-value output size");
  const Tensor widened = upsample_nearest2d_kernel(
      self.unsqueeze(2),
      {1, output_size[0u]},
      std::nullopt,
      scales);
  return widened.squeeze(2);
}

Tensor upsample_linear1d_kernel(
    const Tensor& self,
    const std::vector<int64_t>& output_size,
    bool align_corners,
    std::optional<double> scales) {
  TP_CHECK(
      self.dim() == 3, "Vulkan upsample_linear1d requires a 3d tensor");
  TP_CHECK(
      output_size.size() == 1u,
      "Vulkan upsample_linear1d expects a one-value output size");
  const Tensor widened = upsample_bilinear2d_kernel(
      self.unsqueeze(2),
      {1, output_size[0u]},
      align_corners,
      std::nullopt,
      scales);
  return widened.squeeze(2);
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, UpsampleKernels) {
  m.impl(
      "upsample_nearest1d",
      &tensorplay::vulkan::ops::upsample_nearest1d_kernel);
  m.impl(
      "upsample_linear1d",
      &tensorplay::vulkan::ops::upsample_linear1d_kernel);
  m.impl(
      "upsample_nearest2d",
      &tensorplay::vulkan::ops::upsample_nearest2d_kernel);
  m.impl(
      "upsample_bilinear2d",
      &tensorplay::vulkan::ops::upsample_bilinear2d_kernel);
  m.impl(
      "_upsample_nearest_exact2d",
      &tensorplay::vulkan::ops::upsample_nearest_exact2d_kernel);
  m.impl(
      "upsample_bicubic2d",
      &tensorplay::vulkan::ops::upsample_bicubic2d_kernel);
}

#endif /* USE_VULKAN */
