#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Dispatcher.h"
#include "Factory.h"

#include <string>
#include <utility>

namespace tensorplay {
namespace vulkan {
namespace ops {

namespace {

// Call an op by its registered spelling on this backend, so a formula that
// needs no kernel of its own reaches the entries that already read either
// storage.
template <typename Return, typename... Args>
Return dispatch_vk(const char* op, Args... args) {
  return DispatchStub<Return, Args...>::call(
      std::string(op), DispatchKey::Vulkan, std::forward<Args>(args)...);
}

//
// Pointwise activations.  Parameter-free formulas dispatch through the
// activation template; the parameterized family (leaky_relu, threshold,
// hardshrink) carries its scalars in the block.  Every activation exists in
// out-of-place and in-place form and in an image and a linear-buffer
// variant; the storage kind of the input selects between them.
//

void validate_activation(const Tensor& t, const char* name) {
  TP_CHECK(
      t.dtype() == DType::Float32 || t.dtype() == DType::Float16 ||
          t.dtype() == DType::Int32,
      std::string("Vulkan ") + name +
          " supports Float32, Float16 and Int32 tensors only");
  TP_CHECK(
      t.dim() >= 1 && t.dim() <= 4,
      std::string("Vulkan ") + name + " supports 1d to 4d tensors");
}

// Variant resolution: Int32 payloads need the `_i32` twin of the formula
// (registry-checked so a float-only activation fails with a clear error).
std::string activation_variant(const std::string& base, const Tensor& t) {
  if (t.dtype() != DType::Int32) {
    return base;
  }
  std::string cand = base + "_i32";
  TP_CHECK(
      api::shader_registry().has_shader(cand) &&
          api::shader_registry().has_shader(cand + "inplace"),
      "Vulkan activation " + base +
          " has no Int32 kernel; the op is float-only");
  return cand;
}

// Dispatches one activation formula by shader name, covering both storage
// kinds and both output modes.  The in-place shaders carry the "inplace"
// suffix appended by the code generator and bind a single payload.
Tensor& activation_dispatch(
    const std::string& shader,
    const std::string& buffer_shader,
    Tensor& output,
    const Tensor& input,
    float p0,
    float p1) {
  api::Context* const context = api::context();

  api::vTensor v_input = convert(input);
  api::vTensor v_output = convert(output);
  const bool in_place = (&output == &input) || !input.defined();

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    validate_buffer_elementwise_dtype(v_output, shader.c_str());
    validate_buffer_elementwise_dtype(v_input, shader.c_str());
    const uint32_t n =
        safe_downcast_to_u32(static_cast<int64_t>(v_output.numel()));
    const std::string buffer_name =
        in_place ? buffer_shader + "inplace" : buffer_shader;
    const std::string linear_shader =
        buffer_shader_for_dtype(buffer_name, v_output.dtype());

    if (in_place) {
      const struct Block final {
        uint32_t buf_length;
        float p0;
        float p1;
      } block{n, p0, p1};
      api::UniformParamsBuffer params(context, block);
      api::PipelineBarrier pipeline_barrier{};
      context->submit_compute_job(
          VK_KERNEL_FROM_STR(linear_shader.c_str()),
          pipeline_barrier,
          {buffer_dispatch_count(n, v_output.dtype(), 1u), 1u, 1u},
          {256u, 1u, 1u}, VK_NULL_HANDLE,
          v_output.buffer(
              pipeline_barrier,
              api::PipelineStage::COMPUTE,
              api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
          params.buffer());
      return output;
    }

    const struct Block final {
      uint32_t buf_length;
      float p0;
      float p1;
    } block{n, p0, p1};
    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(linear_shader.c_str()), pipeline_barrier,
        {buffer_dispatch_count(n, v_output.dtype(), 1u), 1u, 1u},
        {256u, 1u, 1u}, VK_NULL_HANDLE,
        v_output.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_input.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());
    return output;
  }

  const struct Block final {
    ivec4 extents;
    float p0;
    float p1;
  } block{
      ivec4(
          v_output.extents()[0u],
          v_output.extents()[1u],
          v_output.extents()[2u],
          0),
      p0,
      p1};
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  if (in_place) {
    context->submit_compute_job(
        VK_KERNEL_FROM_STR((shader + "inplace").c_str()), pipeline_barrier,
        v_output.extents(), adaptive_work_group_size(v_output.extents()),
        VK_NULL_HANDLE,
        v_output.image(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        params.buffer());
    return output;
  }

  context->submit_compute_job(
      VK_KERNEL_FROM_STR(shader.c_str()), pipeline_barrier,
      v_output.extents(), adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());
  return output;
}

Tensor activation_out(
    const std::string& shader,
    const std::string& buffer_shader,
    const Tensor& self,
    float p0,
    float p1) {
  validate_activation(self, shader.c_str());
  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);

  api::vTensor v_output =
      allocate_output_like(context, v_self, v_self.sizes(), v_self.dtype());
  Tensor out = convert(v_output);
  activation_dispatch(
      activation_variant(shader, self),
      activation_variant(buffer_shader, self),
      out, self, p0, p1);
  return out;
}

Tensor& activation_inplace(
    const std::string& shader,
    const std::string& buffer_shader,
    Tensor& self,
    float p0,
    float p1) {
  validate_activation(self, shader.c_str());
  return activation_dispatch(
      activation_variant(shader, self),
      activation_variant(buffer_shader, self),
      self, self, p0, p1);
}

} // namespace

#define TP_VK_ACTIVATION_KERNELS(FUNC, SHADER, BUFFER_SHADER, P0, P1)        \
  Tensor FUNC(const Tensor& self) {                                          \
    return activation_out(SHADER, BUFFER_SHADER, self, P0, P1);              \
  }                                                                          \
  Tensor& FUNC##_inplace(Tensor& self) {                                     \
    return activation_inplace(SHADER, BUFFER_SHADER, self, P0, P1);          \
  }

TP_VK_ACTIVATION_KERNELS(silu_kernel, "silu", "buffer_silu", 0.0f, 0.0f)
TP_VK_ACTIVATION_KERNELS(mish_kernel, "mish", "buffer_mish", 0.0f, 0.0f)
TP_VK_ACTIVATION_KERNELS(relu6_kernel, "relu6", "buffer_relu6", 0.0f, 0.0f)
TP_VK_ACTIVATION_KERNELS(
    hardsigmoid_kernel, "hardsigmoid", "buffer_hardsigmoid", 0.0f, 0.0f)
TP_VK_ACTIVATION_KERNELS(
    hardswish_kernel, "hardswish", "buffer_hardswish", 0.0f, 0.0f)

#undef TP_VK_ACTIVATION_KERNELS

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
  if (approximate == "tanh") {
    return activation_out("gelu_tanh", "buffer_gelu_tanh", self, 0.0f, 0.0f);
  }
  TP_CHECK(
      approximate == "none",
      "Vulkan gelu: approximate must be none or tanh");
  return activation_out("gelu", "buffer_gelu", self, 0.0f, 0.0f);
}

Tensor& gelu_inplace_kernel(Tensor& self, const std::string& approximate) {
  if (approximate == "tanh") {
    return activation_inplace("gelu_tanh", "buffer_gelu_tanh", self, 0.0f, 0.0f);
  }
  TP_CHECK(
      approximate == "none",
      "Vulkan gelu: approximate must be none or tanh");
  return activation_inplace("gelu", "buffer_gelu", self, 0.0f, 0.0f);
}

Tensor leaky_relu_kernel(const Tensor& self, const Scalar& negative_slope) {
  return activation_out(
      "leaky_relu", "buffer_leaky_relu", self,
      static_cast<float>(negative_slope.toDouble()), 0.0f);
}

Tensor& leaky_relu_inplace_kernel(Tensor& self, const Scalar& negative_slope) {
  return activation_inplace(
      "leaky_relu", "buffer_leaky_relu", self,
      static_cast<float>(negative_slope.toDouble()), 0.0f);
}

Tensor threshold_kernel(const Tensor& self, const Scalar& threshold, const Scalar& value) {
  return activation_out(
      "threshold", "buffer_threshold", self,
      static_cast<float>(threshold.toDouble()),
      static_cast<float>(value.toDouble()));
}

Tensor& threshold_inplace_kernel(
    Tensor& self,
    const Scalar& threshold,
    const Scalar& value) {
  return activation_inplace(
      "threshold", "buffer_threshold", self,
      static_cast<float>(threshold.toDouble()),
      static_cast<float>(value.toDouble()));
}

Tensor hardshrink_kernel(const Tensor& self, const Scalar& lambd) {
  return activation_out(
      "hardshrink", "buffer_hardshrink", self,
      static_cast<float>(lambd.toDouble()), 0.0f);
}

Tensor& hardshrink_inplace_kernel(Tensor& self, Scalar lambd) {
  return activation_inplace(
      "hardshrink", "buffer_hardshrink", self,
      static_cast<float>(lambd.toDouble()), 0.0f);
}

// The band is dead: a lane whose value lies inside it receives no gradient,
// while a lane outside it -- and a lane that is not a number, since it compares
// false in both directions -- carries the incoming gradient through.  The two
// mask entries read either storage, and the select takes a condition and two
// operands, so the shape of a matrix payload never meets a texel walk.
Tensor shrink_backward_kernel(
    const Tensor& grad_out,
    const Tensor& self,
    const Scalar& lambd,
    const char* name) {
  TP_CHECK(
      grad_out.dtype() == self.dtype() &&
          (grad_out.dtype() == DType::Float32 ||
           grad_out.dtype() == DType::Float16),
      std::string("Vulkan ") + name +
          " supports Float32 and Float16 tensors only");
  const Tensor above = dispatch_vk<Tensor>(
      "ge.Scalar", self, Scalar(-lambd.toDouble()));
  const Tensor below = dispatch_vk<Tensor>("le.Scalar", self, lambd);
  const Tensor dead = dispatch_vk<Tensor>("logical_and", above, below);
  const Tensor zero = zeros_kernel(
      static_cast<std::vector<int64_t>>(grad_out.sizes()), grad_out.dtype(),
      grad_out.device(), false);
  return dispatch_vk<Tensor>("where.self", dead, zero, grad_out);
}

Tensor hardshrink_backward_kernel(
    const Tensor& grad_out,
    const Tensor& self,
    const Scalar& lambd) {
  return shrink_backward_kernel(
      grad_out, self, lambd, "hardshrink_backward");
}

// The band keeps the value's sign but not its magnitude, so the answer is the
// operand pulled toward zero by the half width of the band.  A lane inside the
// band has no magnitude left, and a lane that is not a number keeps that
// through the subtraction.
Tensor softshrink_kernel(const Tensor& self, const Scalar& lambd) {
  return activation_out(
      "softshrink", "buffer_softshrink", self,
      static_cast<float>(lambd.toDouble()), 0.0f);
}

Tensor& softshrink_inplace_kernel(Tensor& self, Scalar lambd) {
  return activation_inplace(
      "softshrink", "buffer_softshrink", self,
      static_cast<float>(lambd.toDouble()), 0.0f);
}

// The dead band is where the forward pass pulled the value to zero, so the
// gradient carries the incoming one only outside it.
Tensor softshrink_backward_kernel(
    const Tensor& grad_out,
    const Tensor& self,
    const Scalar& lambd) {
  return shrink_backward_kernel(
      grad_out, self, lambd, "softshrink_backward");
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, ActivationKernels) {
  m.impl("silu", &tensorplay::vulkan::ops::silu_kernel);
  m.impl("silu_", &tensorplay::vulkan::ops::silu_kernel_inplace);
  m.impl("mish", &tensorplay::vulkan::ops::mish_kernel);
  m.impl("mish_", &tensorplay::vulkan::ops::mish_kernel_inplace);
  m.impl("relu6", &tensorplay::vulkan::ops::relu6_kernel);
  m.impl("relu6_", &tensorplay::vulkan::ops::relu6_kernel_inplace);
  m.impl("hardsigmoid", &tensorplay::vulkan::ops::hardsigmoid_kernel);
  m.impl("hardsigmoid_", &tensorplay::vulkan::ops::hardsigmoid_kernel_inplace);
  m.impl("hardswish", &tensorplay::vulkan::ops::hardswish_kernel);
  m.impl("hardswish_", &tensorplay::vulkan::ops::hardswish_kernel_inplace);
  m.impl("gelu", &tensorplay::vulkan::ops::gelu_kernel);
  m.impl("gelu_", &tensorplay::vulkan::ops::gelu_inplace_kernel);
  m.impl("leaky_relu", &tensorplay::vulkan::ops::leaky_relu_kernel);
  m.impl("leaky_relu_", &tensorplay::vulkan::ops::leaky_relu_inplace_kernel);
  m.impl("threshold", &tensorplay::vulkan::ops::threshold_kernel);
  m.impl("threshold_", &tensorplay::vulkan::ops::threshold_inplace_kernel);
  m.impl("hardshrink", &tensorplay::vulkan::ops::hardshrink_kernel);
  m.impl("hardshrink_", &tensorplay::vulkan::ops::hardshrink_inplace_kernel);
  m.impl("hardshrink_backward",
         &tensorplay::vulkan::ops::hardshrink_backward_kernel);
  m.impl("softshrink", &tensorplay::vulkan::ops::softshrink_kernel);
  m.impl("softshrink_", &tensorplay::vulkan::ops::softshrink_inplace_kernel);
  m.impl("softshrink_backward",
         &tensorplay::vulkan::ops::softshrink_backward_kernel);
}

#endif /* USE_VULKAN */
