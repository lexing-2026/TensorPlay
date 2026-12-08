#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Factory.h"

#include <optional>
#include <tuple>

namespace tensorplay {
namespace vulkan {
namespace ops {

// Copies a texture-stored payload into a dense buffer vTensor; defined in
// BinaryOp.cpp and shared by every linear path.
api::vTensor to_buffer_storage_dispatch(
    api::Context* context,
    const api::vTensor& src);

// Forward declaration of the element type conversion entry point.
Tensor to_dtype_kernel(
    const Tensor& self,
    DType dtype,
    bool non_blocking,
    bool copy,
    std::optional<int64_t> memory_format);

namespace {

// A payload that counts rather than measures.  Its running total can leave the
// range one element fills, so a count never scans in its own width.
bool is_count_type(const DType dtype) {
  return dtype == DType::Int8 || dtype == DType::UInt8 ||
      dtype == DType::Int32 || dtype == DType::Int64 || dtype == DType::Bool;
}

void validate_scan_target(const Tensor& t, const char* name) {
  TP_CHECK(
      t.dtype() == DType::Float32 || t.dtype() == DType::Float16 ||
          is_count_type(t.dtype()),
      std::string("Vulkan ") + name +
          " supports Float32, Float16, Int8, UInt8, Int32, Int64 and Bool "
          "tensors");
  TP_CHECK(
      t.dim() >= 1 && t.dim() <= 4,
      std::string("Vulkan ") + name + " supports 1d to 4d tensors");
}

// The scan kernels read a flat position per word, so a view has to be laid out
// before it is walked.
Tensor dense_payload(const Tensor& t) {
  if (t.is_contiguous() && t.unsafeGetTensorImpl()->storage_offset() == 0) {
    return t;
  }
  return t.clone();
}

Tensor as_type(const Tensor& t, const DType dtype) {
  if (t.dtype() == dtype) {
    return t;
  }
  return to_dtype_kernel(
      t, dtype, /*non_blocking=*/false, /*copy=*/true, std::nullopt);
}

// Maps a logical dimension index onto the shader's axis numbering, which
// counts from the innermost (width) position of the WHCN order.
int innermost_axis(const Tensor& t, int64_t dim) {
  const int64_t wrapped = dim < 0 ? dim + t.dim() : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < t.dim(),
      "Vulkan cumsum: dimension out of range");
  return static_cast<int>(t.dim() - 1 - wrapped);
}

struct ScanBlock final {
  ivec4 in_sizes; // (W, H, C, N)
  int axis;
  int c_depth;
  int fill;
};

/*
 * Chunked scan over linear storage.  A workgroup owns one scan row and its 256
 * lanes split the axis into four-position segments, so a workgroup folds a
 * whole chunk at a time instead of one lane walking the row serially; the
 * chunk total carries into the next chunk.  The launch names one workgroup per
 * row, so the dispatch call receives the invocation count and divides it by the
 * local size.  A half payload shares one 32-bit word between two neighbouring
 * inner positions, which belong to different rows, so that build runs one pass
 * per word lane; a single-precision word and a 64-bit pair of words are each
 * owned by one position, so they need a single pass.
 */
Tensor cumsum_linear(const Tensor& payload, const int64_t axis) {
  api::Context* const context = api::context();
  api::vTensor v_input = convert(payload);

  const int64_t axis_size = payload.size(axis);
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < payload.dim(); ++d) {
    inner *= payload.size(d);
  }
  api::vTensor v_output{
      context,
      v_input.sizes(),
      payload.dtype(),
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
  // Nothing to walk, and a row count that an empty axis would leave undefined.
  if (payload.numel() == 0) {
    return convert(v_output);
  }
  const int64_t rows = payload.numel() / axis_size;

  const bool is_half = payload.dtype() == DType::Float16;
  const bool is_wide = payload.dtype() == DType::Int64;
  const int32_t passes = is_half ? 2 : 1;
  api::PipelineBarrier pipeline_barrier{};
  for (int32_t pass = 0; pass < passes; ++pass) {
    const struct CumsumBufferBlock final {
      int32_t axis_size;
      int32_t inner;
      int32_t rows;
      int32_t word_lane;
    } block{
        static_cast<int32_t>(axis_size),
        static_cast<int32_t>(inner),
        static_cast<int32_t>(rows),
        is_half ? pass : 0,
    };
    api::UniformParamsBuffer params(context, block);
    context->submit_compute_job(
        is_wide ? VK_KERNEL_FROM_STR("cumsum_buffer_i64")
                : (is_half ? VK_KERNEL_FROM_STR("cumsum_buffer_half")
                           : VK_KERNEL(cumsum_buffer)),
        pipeline_barrier,
        {static_cast<uint32_t>(rows) * 256u, 1u, 1u},
        {256u, 1u, 1u},
        VK_NULL_HANDLE,
        v_output.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            is_half ? (api::MemoryAccessType::READ |
                       api::MemoryAccessType::WRITE)
                    : api::MemoryAccessType::WRITE),
        v_input.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
  }
  return convert(v_output);
}

/*
 * Chunked log-sum-exp scan over linear storage.  A workgroup owns one scan row
 * and its 256 lanes split the axis into four-position segments, so a workgroup
 * folds a whole chunk at a time while the chunk total carries into the next
 * chunk; the launch names one workgroup per row.
 *
 * The walk always takes linear storage: a row's successive positions are then
 * adjacent words, and a payload that lives in a texture is copied into a
 * dense buffer first.  A half payload follows the same two-pass schedule as
 * the sum scan, since its two lanes per word belong to different rows.
 */
Tensor logcumsumexp_linear(const Tensor& payload, const int64_t axis) {
  api::Context* const context = api::context();
  api::vTensor v_input =
      to_buffer_storage_dispatch(context, convert(payload));

  const int64_t axis_size = payload.size(axis);
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < payload.dim(); ++d) {
    inner *= payload.size(d);
  }
  api::vTensor v_output{
      context,
      v_input.sizes(),
      payload.dtype(),
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
  // Nothing to walk, and a row count that an empty axis would leave undefined.
  if (payload.numel() == 0) {
    return convert(v_output);
  }
  const int64_t rows = payload.numel() / axis_size;

  const bool is_half = payload.dtype() == DType::Float16;
  const int32_t passes = is_half ? 2 : 1;
  api::PipelineBarrier pipeline_barrier{};
  for (int32_t pass = 0; pass < passes; ++pass) {
    const struct LogSumExpBufferBlock final {
      int32_t axis_size;
      int32_t inner;
      int32_t rows;
      int32_t word_lane;
    } block{
        static_cast<int32_t>(axis_size),
        static_cast<int32_t>(inner),
        static_cast<int32_t>(rows),
        is_half ? pass : 0,
    };
    api::UniformParamsBuffer params(context, block);
    context->submit_compute_job(
        is_half ? VK_KERNEL_FROM_STR("logcumsumexp_buffer_half")
                : VK_KERNEL_FROM_STR("logcumsumexp_buffer"),
        pipeline_barrier,
        {static_cast<uint32_t>(rows) * 256u, 1u, 1u},
        {256u, 1u, 1u},
        VK_NULL_HANDLE,
        v_output.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            is_half ? (api::MemoryAccessType::READ |
                       api::MemoryAccessType::WRITE)
                    : api::MemoryAccessType::WRITE),
        v_input.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
  }
  return convert(v_output);
}

/*
 * Chunked running extremum over linear storage.  A workgroup owns one scan row
 * and its 256 lanes split the axis into four-position segments, so a workgroup
 * folds a whole chunk at a time; the chunk winner carries into the next chunk
 * and the launch names one workgroup per row.  The values keep the payload's
 * own width; the indices answer in the backend's index width, a single word.
 * A half payload follows the same two-pass schedule as the sum scan, since its
 * two lanes per word belong to different rows.
 */
std::tuple<Tensor, Tensor> cum_extremum_linear(
    const Tensor& payload, const int64_t axis, const bool is_max) {
  api::Context* const context = api::context();
  api::vTensor v_input =
      to_buffer_storage_dispatch(context, convert(payload));

  const int64_t axis_size = payload.size(axis);
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < payload.dim(); ++d) {
    inner *= payload.size(d);
  }
  api::vTensor v_values{
      context,
      v_input.sizes(),
      payload.dtype(),
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
  api::vTensor v_indices{
      context,
      v_input.sizes(),
      DType::Int32,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
  // Nothing to walk, and a row count that an empty axis would leave undefined.
  if (payload.numel() == 0) {
    return {convert(v_values), convert(v_indices)};
  }
  const int64_t rows = payload.numel() / axis_size;

  const bool is_half = payload.dtype() == DType::Float16;
  const char* const shader = payload.dtype() == DType::Float16
      ? "cum_extremum_buffer_half"
      : payload.dtype() == DType::Int64
      ? "cum_extremum_buffer_i64"
      : payload.dtype() == DType::Int32 ? "cum_extremum_buffer_i32"
                                        : "cum_extremum_buffer";
  const int32_t passes = is_half ? 2 : 1;
  api::PipelineBarrier pipeline_barrier{};
  for (int32_t pass = 0; pass < passes; ++pass) {
    const struct CumExtremumBufferBlock final {
      int32_t axis_size;
      int32_t inner;
      int32_t rows;
      int32_t word_lane;
      int32_t is_max;
      int32_t fill;
    } block{
        static_cast<int32_t>(axis_size),
        static_cast<int32_t>(inner),
        static_cast<int32_t>(rows),
        is_half ? pass : 0,
        is_max ? 1 : 0,
        0,
    };
    api::UniformParamsBuffer params(context, block);
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(shader),
        pipeline_barrier,
        {static_cast<uint32_t>(rows) * 256u, 1u, 1u},
        {256u, 1u, 1u},
        VK_NULL_HANDLE,
        v_values.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            is_half ? (api::MemoryAccessType::READ |
                       api::MemoryAccessType::WRITE)
                    : api::MemoryAccessType::WRITE),
        v_indices.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_input.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
  }
  return {convert(v_values), convert(v_indices)};
}

} // namespace

Tensor cumsum_kernel(
    const Tensor& self, int64_t dim, std::optional<DType> dtype) {
  validate_scan_target(self, "cumsum");
  const int64_t axis = dim < 0 ? dim + self.dim() : dim;
  TP_CHECK(
      axis >= 0 && axis < self.dim(), "Vulkan cumsum: dimension out of range");

  // A count answers with the wide code unless the caller names a width: the
  // total of a prefix needs more range than one count.
  const DType out_dtype = dtype.value_or(
      is_count_type(self.dtype()) ? DType::Int64 : self.dtype());
  TP_CHECK(
      out_dtype == DType::Float32 || out_dtype == DType::Float16 ||
          out_dtype == DType::Int32 || out_dtype == DType::Int64,
      "Vulkan cumsum supports Float32, Float16, Int32 and Int64 results");

  const Tensor payload = dense_payload(self);

  if (out_dtype == DType::Int32 || out_dtype == DType::Int64) {
    // Every counted result is scanned in the wide code and narrowed after it.
    // Truncating a prefix equals wrapping the total inside one word at every
    // step, so a 32-bit answer does not depend on the wider carry.  A
    // byte-packed payload and a half one have no direct route to a 64-bit code,
    // and single precision holds each of them exactly, so those widen through
    // the single-precision hub.
    Tensor wide = payload;
    if (wide.dtype() == DType::Bool || wide.dtype() == DType::Int8 ||
        wide.dtype() == DType::UInt8 || wide.dtype() == DType::Float16) {
      wide = as_type(wide, DType::Float32);
    }
    wide = as_type(wide, DType::Int64);
    const Tensor scanned = cumsum_linear(wide, axis);
    return out_dtype == DType::Int64
        ? scanned
        : as_type(scanned, DType::Int32);
  }

  if (payload.dtype() != out_dtype) {
    // The walk runs in the width the result is asked for, so the running total
    // rounds the way that width does rather than the payload's own.
    return cumsum_kernel(as_type(payload, out_dtype), axis, std::nullopt);
  }

  // Buffer-stored payloads (any axis beyond the 3-D image limit) keep the
  // linear walk; an image scans texel by texel instead.
  if (convert(payload).storage_type() == api::StorageType::BUFFER) {
    return cumsum_linear(payload, axis);
  }

  api::Context* const context = api::context();
  api::vTensor v_input = convert(payload);
  // The scan below reads a texel plane and writes one, so the result is
  // reserved as an image even where an unasked allocation would choose words.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, v_input.sizes(), out_dtype);

  const struct ScanBlock block{
      make_whcn_ivec4(v_input.sizes()),
      innermost_axis(payload, axis),
      c_depth_of(v_input.sizes()),
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  // The running total is kept in single precision inside the shader, so a
  // half result only needs the store to name the narrower format.
  context->submit_compute_job(
      kernel_for("cumsum", out_dtype), pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor& cumsum_inplace_kernel(
    Tensor& self, int64_t dim, std::optional<DType> dtype) {
  self.copy_(cumsum_kernel(self, dim, dtype));
  return self;
}

// The running value is the logarithm of the sum of the exponentiated prefix,
// so the payload is read in a width a logarithm can hold.  A scalar has no
// axis to walk and answers with itself, and an empty payload answers with an
// empty result of the requested width.
Tensor logcumsumexp_kernel(
    const Tensor& self, int64_t dim, std::optional<DType> dtype) {
  const DType out_dtype = dtype.value_or(self.dtype());
  TP_CHECK_TYPE(
      out_dtype == DType::Float32 || out_dtype == DType::Float16,
      "Vulkan logcumsumexp supports Float32 and Float16 payloads");
  if (self.dim() == 0) {
    TP_CHECK(
        dim == 0 || dim == -1,
        "Vulkan logcumsumexp: dimension out of range");
    return to_dtype_kernel(
        self, out_dtype, /*non_blocking=*/false, /*copy=*/true, std::nullopt);
  }
  const int64_t axis = dim < 0 ? dim + self.dim() : dim;
  TP_CHECK(
      axis >= 0 && axis < self.dim(),
      "Vulkan logcumsumexp: dimension out of range");
  const Tensor payload = as_type(dense_payload(self), out_dtype);
  return logcumsumexp_linear(payload, axis);
}

// The running extremum keeps the payload's own width.  A byte-packed lane
// widens into single precision, which holds every value it can carry exactly,
// and the winning lane narrows back.  The walk keeps the lane it names in a
// signed word, while a named lane counts lanes and therefore travels on the wide
// count the host answers with.  A scalar has no axis to walk: its value is
// itself and the sole position is zero.
std::tuple<Tensor, Tensor> cum_extremum_kernel(
    const Tensor& self, int64_t dim, bool is_max) {
  const std::string name = is_max ? "cummax" : "cummin";
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
          self.dtype() == DType::Int32 || self.dtype() == DType::Int64 ||
          self.dtype() == DType::Int8 || self.dtype() == DType::UInt8 ||
          self.dtype() == DType::Bool,
      "Vulkan ",
      name,
      " supports Float32, Float16, Int8, UInt8, Int32, Int64 and Bool "
      "tensors");
  if (self.dim() == 0) {
    TP_CHECK(
        dim == 0 || dim == -1, "Vulkan ", name, ": dimension out of range");
    return {
        to_dtype_kernel(self, self.dtype(), false, true, std::nullopt),
        zeros_kernel({}, DType::Int64, self.device(), false)};
  }
  TP_CHECK(
      self.dim() >= 1 && self.dim() <= 4,
      "Vulkan ",
      name,
      " supports 1d to 4d tensors");
  const int64_t axis = dim < 0 ? dim + self.dim() : dim;
  TP_CHECK(
      axis >= 0 && axis < self.dim(),
      "Vulkan ",
      name,
      ": dimension out of range");

  Tensor payload = dense_payload(self);
  const bool byte_packed = payload.dtype() == DType::Int8 ||
      payload.dtype() == DType::UInt8 || payload.dtype() == DType::Bool;
  if (byte_packed) {
    payload = as_type(payload, DType::Float32);
  }
  auto walked = cum_extremum_linear(payload, axis, is_max);
  if (byte_packed) {
    std::get<0>(walked) = as_type(std::get<0>(walked), self.dtype());
  }
  std::get<1>(walked) = std::get<1>(walked).to(DType::Int64);
  return walked;
}

std::tuple<Tensor, Tensor> cummax_kernel(const Tensor& self, int64_t dim) {
  return cum_extremum_kernel(self, dim, /*is_max=*/true);
}

std::tuple<Tensor, Tensor> cummin_kernel(const Tensor& self, int64_t dim) {
  return cum_extremum_kernel(self, dim, /*is_max=*/false);
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, CumsumKernels) {
  m.impl("cumsum", &tensorplay::vulkan::ops::cumsum_kernel);
  m.impl("cumsum_", &tensorplay::vulkan::ops::cumsum_inplace_kernel);
  m.impl("logcumsumexp", &tensorplay::vulkan::ops::logcumsumexp_kernel);
  m.impl("cummax", &tensorplay::vulkan::ops::cummax_kernel);
  m.impl("cummin", &tensorplay::vulkan::ops::cummin_kernel);
}

#endif /* USE_VULKAN */
