#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Utils.h"

#include <string>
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

/*
 * The three non-constant padding modes share one coordinate map: every output
 * position names one source position per padded axis, and the mode decides
 * what the positions beyond an edge name.  The constant mode owns its own
 * fill-and-join walk.
 */
enum class PadMode { kReflect = 0, kReplicate = 1, kCircular = 2 };

const char* pad_mode_tag(PadMode mode) {
  switch (mode) {
    case PadMode::kReflect:
      return "reflect";
    case PadMode::kReplicate:
      return "replicate";
    default:
      return "circular";
  }
}

std::vector<int64_t> shape_vector(const Tensor& t) {
  return std::vector<int64_t>(t.sizes().begin(), t.sizes().end());
}

/*
 * Shapes and pads in the four-slot form the walks read: the axes above the
 * padded ones are folded into one leading slot, and the last three axes keep
 * their own, a shorter rank leaving the unused slots at one.  Slot 0 holds the
 * third axis from the end, slot 2 the last one, so the innermost axis is
 * always the last slot.
 */
struct PadPlan {
  std::vector<int64_t> src_sizes;
  std::vector<int64_t> dst_sizes;
  int64_t outer = 1;
  int64_t src_d[3] = {1, 1, 1};
  int64_t dst_d[3] = {1, 1, 1};
  int64_t left[3] = {0, 0, 0};
  int64_t right[3] = {0, 0, 0};
};

PadPlan plan_pad(const Tensor& self, const std::vector<int64_t>& pad) {
  PadPlan plan;
  const int64_t ndim = self.dim();
  plan.src_sizes = shape_vector(self);
  plan.dst_sizes = plan.src_sizes;
  const int64_t padded = static_cast<int64_t>(pad.size()) / 2;
  for (int64_t axis = 0; axis + 3 < ndim; ++axis) {
    plan.outer *= plan.src_sizes[static_cast<size_t>(axis)];
  }
  for (int64_t slot = 0; slot < 3; ++slot) {
    const int64_t axis = ndim - 3 + slot;
    // The pad list counts from the last axis inwards, so the innermost slot
    // reads the first pair and the third-from-last the final one.
    const int64_t pair = 2 - slot;
    plan.src_d[slot] =
        axis >= 0 ? plan.src_sizes[static_cast<size_t>(axis)] : 1;
    if (pair < padded) {
      plan.left[slot] = pad[static_cast<size_t>(2 * pair)];
      plan.right[slot] = pad[static_cast<size_t>(2 * pair + 1)];
    }
    plan.dst_d[slot] = plan.src_d[slot] + plan.left[slot] + plan.right[slot];
    if (axis >= 0) {
      plan.dst_sizes[static_cast<size_t>(axis)] = plan.dst_d[slot];
    }
  }
  return plan;
}

void check_pad(
    const Tensor& self,
    const std::vector<int64_t>& pad,
    PadMode mode) {
  TP_CHECK(self.dim() >= 1, "Vulkan pad: a scalar has no axis to pad");
  TP_CHECK(
      pad.size() % 2 == 0,
      "Vulkan pad: the pad list must be pairs of counts, got ", pad.size());
  const int64_t padded = static_cast<int64_t>(pad.size()) / 2;
  TP_CHECK(
      padded <= self.dim(),
      "Vulkan pad: the pad list covers ", padded, " axes but the tensor has ",
      self.dim(), " axes");
  TP_CHECK(
      padded <= 3, "Vulkan pad supports at most three padded axes");
  for (int64_t i = 0; i < padded; ++i) {
    const int64_t extent = self.size(self.dim() - 1 - i);
    const int64_t left = pad[static_cast<size_t>(2 * i)];
    const int64_t right = pad[static_cast<size_t>(2 * i + 1)];
    TP_CHECK(
        extent + left + right >= 0,
        "Vulkan pad: an axis of size ", extent, " cannot take ", left,
        " and ", right);
    if (mode == PadMode::kReflect) {
      TP_CHECK(
          left < extent && right < extent,
          "Vulkan reflect pad: padding size should be less than the "
          "corresponding input dimension");
    } else if (mode == PadMode::kCircular) {
      TP_CHECK(
          left <= extent && right <= extent,
          "Vulkan circular pad: padding value causes wrapping around more "
          "than once");
    }
  }
}

/*
 * The walk reads four single-precision cells per invocation, so a payload
 * wider or narrower than a word is carried through one that fills a cell
 * exactly; an element type with no such neighbour is refused rather than
 * guessed at.
 */
DType working_dtype(const Tensor& self) {
  const DType dtype = self.dtype();
  if (dtype == DType::Float32 || dtype == DType::Int32) {
    return dtype;
  }
  if (dtype == DType::Float16) {
    // A half payload packs two lanes per word; walking it as single precision
    // keeps one element per cell and one writer per word.
    return DType::Float32;
  }
  // The byte-wide and 64-bit types have no single-word cell of their own, and
  // the copy path refuses to widen them, so they are refused here instead of
  // failing halfway through a conversion.
  TP_THROW(
      NotImplementedError,
      "Vulkan non-constant padding does not support element type ", dtype);
  return dtype;
}

struct PadBlock final {
  ivec4 src_sizes;
  ivec4 dst_sizes;
  ivec2 pad_d1;
  ivec2 pad_d2;
  ivec2 pad_d3;
  int32_t total;
  int32_t fill;
};

Tensor pad_forward(
    const Tensor& self,
    const std::vector<int64_t>& pad,
    PadMode mode) {
  check_pad(self, pad, mode);
  const PadPlan plan = plan_pad(self, pad);

  if (self.numel() == 0) {
    return Tensor::empty(plan.dst_sizes, self.dtype(), self.device());
  }

  const DType work = working_dtype(self);
  const Tensor operand = work == self.dtype() ? self : self.to(work);

  api::Context* const context = api::context();
  api::vTensor v_input = to_buffer_storage_dispatch(context, convert(operand));

  api::vTensor v_output{
      context,
      plan.dst_sizes,
      work,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  const int64_t total = plan.outer * plan.dst_d[0] * plan.dst_d[1] * plan.dst_d[2];
  const PadBlock block{
      ivec4(
          static_cast<int32_t>(plan.outer),
          static_cast<int32_t>(plan.src_d[0]),
          static_cast<int32_t>(plan.src_d[1]),
          static_cast<int32_t>(plan.src_d[2])),
      ivec4(
          static_cast<int32_t>(plan.outer),
          static_cast<int32_t>(plan.dst_d[0]),
          static_cast<int32_t>(plan.dst_d[1]),
          static_cast<int32_t>(plan.dst_d[2])),
      ivec2(
          static_cast<int32_t>(plan.left[0]),
          static_cast<int32_t>(plan.right[0])),
      ivec2(
          static_cast<int32_t>(plan.left[1]),
          static_cast<int32_t>(plan.right[1])),
      ivec2(
          static_cast<int32_t>(plan.left[2]),
          static_cast<int32_t>(plan.right[2])),
      static_cast<int32_t>(total),
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  const std::string shader = std::string("pad_nd_gather_") +
      pad_mode_tag(mode) + (work == DType::Int32 ? "_i32" : "");
  const api::utils::uvec3 grid = api::utils::uvec3{
      static_cast<uint32_t>(api::utils::div_up(
          static_cast<uint32_t>(total), 4u)),
      1u,
      1u};
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(shader),
      pipeline_barrier,
      grid,
      api::utils::uvec3{256u, 1u, 1u},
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
  return work == self.dtype() ? result : result.to(self.dtype());
}

struct FoldBlock final {
  ivec4 cur_sizes;
  ivec4 new_sizes;
  ivec2 space;
  int32_t axis;
  int32_t src_size;
  int32_t total;
  int32_t fill;
};

/*
 * The adjoint of the pad walk, one padded axis at a time: the mode maps each
 * axis on its own, so the whole map is a product and its adjoint is the
 * product of the per-axis adjoints.  Every step gathers from the gradient it
 * was handed, so no two invocations write one element and the walk needs no
 * accumulation of its own.
 */
Tensor pad_backward(
    const Tensor& grad_output,
    const Tensor& self,
    const std::vector<int64_t>& pad,
    PadMode mode) {
  check_pad(self, pad, mode);
  const PadPlan plan = plan_pad(self, pad);
  TP_CHECK(
      grad_output.dim() == self.dim(),
      "Vulkan pad backward: the gradient has rank ", grad_output.dim(),
      " but the operand has rank ", self.dim());
  for (int64_t axis = 0; axis < self.dim(); ++axis) {
    TP_CHECK(
        grad_output.size(axis) == plan.dst_sizes[static_cast<size_t>(axis)],
        "Vulkan pad backward: the gradient is ", grad_output.size(axis),
        " long on axis ", axis, " but the padded operand is ",
        plan.dst_sizes[static_cast<size_t>(axis)]);
  }

  if (self.numel() == 0) {
    return Tensor::empty(plan.src_sizes, self.dtype(), self.device());
  }

  // A gradient always answers in single precision: a narrower one is widened
  // once here and narrowed back on the way out.
  const Tensor staged = grad_output.dtype() == DType::Float32
      ? grad_output
      : grad_output.to(DType::Float32);

  api::Context* const context = api::context();
  api::vTensor v_cur = to_buffer_storage_dispatch(context, convert(staged));

  std::vector<int64_t> cur_sizes = plan.dst_sizes;
  int64_t cur_d[3] = {plan.dst_d[0], plan.dst_d[1], plan.dst_d[2]};

  for (int64_t slot = 2; slot >= 0; --slot) {
    if (plan.left[slot] == 0 && plan.right[slot] == 0) {
      continue;
    }
    const int64_t axis = self.dim() - 3 + slot;
    int64_t next_d[3] = {cur_d[0], cur_d[1], cur_d[2]};
    next_d[slot] = plan.src_d[slot];
    std::vector<int64_t> next_sizes = cur_sizes;
    if (axis >= 0) {
      next_sizes[static_cast<size_t>(axis)] = plan.src_d[slot];
    }

    const int64_t total =
        plan.outer * next_d[0] * next_d[1] * next_d[2];
    api::vTensor v_next{
        context,
        next_sizes,
        DType::Float32,
        api::StorageType::BUFFER,
        api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

    const FoldBlock block{
        ivec4(
            static_cast<int32_t>(plan.outer),
            static_cast<int32_t>(cur_d[0]),
            static_cast<int32_t>(cur_d[1]),
            static_cast<int32_t>(cur_d[2])),
        ivec4(
            static_cast<int32_t>(plan.outer),
            static_cast<int32_t>(next_d[0]),
            static_cast<int32_t>(next_d[1]),
            static_cast<int32_t>(next_d[2])),
        ivec2(
            static_cast<int32_t>(plan.left[slot]),
            static_cast<int32_t>(plan.right[slot])),
        static_cast<int32_t>(slot + 1),
        static_cast<int32_t>(plan.src_d[slot]),
        static_cast<int32_t>(total),
        0,
    };

    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    const std::string shader =
        std::string("pad_nd_fold_") + pad_mode_tag(mode);
    const api::utils::uvec3 grid = api::utils::uvec3{
        static_cast<uint32_t>(api::utils::div_up(
            static_cast<uint32_t>(total), 4u)),
        1u,
        1u};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(shader),
        pipeline_barrier,
        grid,
        api::utils::uvec3{256u, 1u, 1u},
        VK_NULL_HANDLE,
        v_next.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_cur.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());

    v_cur = v_next;
    cur_sizes = next_sizes;
    cur_d[slot] = plan.src_d[slot];
  }

  const Tensor result = convert(v_cur);
  return result.dtype() == self.dtype() ? result : result.to(self.dtype());
}

Tensor reflection_pad_nd_kernel(
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_forward(self, pad, PadMode::kReflect);
}

Tensor reflection_pad_nd_backward_kernel(
    const Tensor& grad_output,
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_backward(grad_output, self, pad, PadMode::kReflect);
}

Tensor replication_pad_nd_kernel(
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_forward(self, pad, PadMode::kReplicate);
}

Tensor replication_pad_nd_backward_kernel(
    const Tensor& grad_output,
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_backward(grad_output, self, pad, PadMode::kReplicate);
}

Tensor circular_pad_nd_kernel(
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_forward(self, pad, PadMode::kCircular);
}

Tensor circular_pad_nd_backward_kernel(
    const Tensor& grad_output,
    const Tensor& self,
    const std::vector<int64_t>& pad) {
  return pad_backward(grad_output, self, pad, PadMode::kCircular);
}

} // namespace

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, PadKernels) {
  m.impl("reflection_pad_nd", &tensorplay::vulkan::ops::reflection_pad_nd_kernel);
  m.impl(
      "reflection_pad_nd_backward",
      &tensorplay::vulkan::ops::reflection_pad_nd_backward_kernel);
  m.impl("replication_pad_nd", &tensorplay::vulkan::ops::replication_pad_nd_kernel);
  m.impl(
      "replication_pad_nd_backward",
      &tensorplay::vulkan::ops::replication_pad_nd_backward_kernel);
  m.impl("circular_pad_nd", &tensorplay::vulkan::ops::circular_pad_nd_kernel);
  m.impl(
      "circular_pad_nd_backward",
      &tensorplay::vulkan::ops::circular_pad_nd_backward_kernel);
  // The rank-specific spellings are the same walk: the pad list length
  // selects the padded trailing axes.
  m.impl("reflection_pad1d", &tensorplay::vulkan::ops::reflection_pad_nd_kernel);
  m.impl("reflection_pad2d", &tensorplay::vulkan::ops::reflection_pad_nd_kernel);
  m.impl("reflection_pad3d", &tensorplay::vulkan::ops::reflection_pad_nd_kernel);
  m.impl(
      "reflection_pad1d_backward",
      &tensorplay::vulkan::ops::reflection_pad_nd_backward_kernel);
  m.impl(
      "reflection_pad2d_backward",
      &tensorplay::vulkan::ops::reflection_pad_nd_backward_kernel);
  m.impl(
      "reflection_pad3d_backward",
      &tensorplay::vulkan::ops::reflection_pad_nd_backward_kernel);
  m.impl(
      "replication_pad1d", &tensorplay::vulkan::ops::replication_pad_nd_kernel);
  m.impl(
      "replication_pad2d", &tensorplay::vulkan::ops::replication_pad_nd_kernel);
  m.impl(
      "replication_pad3d", &tensorplay::vulkan::ops::replication_pad_nd_kernel);
  m.impl(
      "replication_pad1d_backward",
      &tensorplay::vulkan::ops::replication_pad_nd_backward_kernel);
  m.impl(
      "replication_pad2d_backward",
      &tensorplay::vulkan::ops::replication_pad_nd_backward_kernel);
  m.impl(
      "replication_pad3d_backward",
      &tensorplay::vulkan::ops::replication_pad_nd_backward_kernel);
}

#endif /* USE_VULKAN */
