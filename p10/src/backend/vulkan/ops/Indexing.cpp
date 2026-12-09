#ifdef USE_VULKAN

#include "AdvancedIndex.h"
#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Factory.h"
#include "SizesAndStrides.h"
#include "Utils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <Utils.h>

#include <algorithm>
#include <limits>
#include <optional>

namespace tensorplay {
namespace vulkan {
namespace ops {

// Copies a texture-stored payload into a dense buffer vTensor; sibling
// kernels use it to bring every operand of a linear path into buffer
// storage (see BinaryOp.cpp).
api::vTensor to_buffer_storage_dispatch(
    api::Context* context,
    const api::vTensor& src);

// Defined in Copy.cpp; the element type conversion entry point.
Tensor to_dtype_kernel(
    const Tensor& self,
    DType dtype,
    bool non_blocking,
    bool copy,
    std::optional<int64_t> memory_format);

// Defined below in this file; adds the rows a code list names into the
// destination along any axis.
Tensor& index_add_rows_inplace(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source);

// Defined in View.cpp; materializes a strided view of a payload.  An identity
// mapping over a word-stored source releases an image copy of the same
// elements, which is how a lookup that had to stream its table still hands its
// rows to the kernels that read texels.
Tensor materialize_view(
    const Tensor& self,
    const std::vector<int64_t>& out_sizes,
    const std::vector<int64_t>& out_strides,
    int64_t storage_offset,
    std::optional<api::StorageType> destination = std::nullopt);

namespace {

void validate_gather_operand(const Tensor& t, const char* name) {
  TP_CHECK(
      t.dtype() == DType::Float32 || t.dtype() == DType::Float16,
      std::string("Vulkan ") + name +
          " supports Float32 and Float16 tensors only");
  TP_CHECK(
      t.dim() >= 1 && t.dim() <= 4,
      std::string("Vulkan ") + name + " supports 1d to 4d tensors");
}

// A row lookup copies whole rows without reading what they hold, so a payload
// of counts travels as well as one that measures.  The lookups that also write
// into a payload keep the narrower check above, since their write path has to
// know the width it is storing.
void validate_row_lookup_operand(const Tensor& t, const char* name) {
  TP_CHECK(
      t.dtype() == DType::Float32 || t.dtype() == DType::Float16 ||
          t.dtype() == DType::Int32 || t.dtype() == DType::Int64,
      std::string("Vulkan ") + name +
          " supports Float32, Float16, Int32 and Int64 tensors only");
  TP_CHECK(
      t.dim() >= 1 && t.dim() <= 4,
      std::string("Vulkan ") + name + " supports 1d to 4d tensors");
}

// The number of payload elements one group of words holds: two halves, four
// words of a measure or a count, or one code wider than a word.
uint32_t row_lookup_lanes(DType dtype) {
  if (dtype == DType::Float16) {
    return 2u;
  }
  return dtype == DType::Int64 ? 1u : 4u;
}

// The linear row-lookup kernels read and write the payload at its own width, so
// each element type has its own name.  The tail of that name is listed here; the
// single-precision kernel carries the bare name.
const char* row_lookup_suffix(DType dtype) {
  switch (dtype) {
    case DType::Float16:
      return "_half";
    case DType::Int32:
      return "_int32";
    case DType::Int64:
      return "_i64";
    default:
      return "";
  }
}

struct EmbeddingBlock final {
  int rows;
  int features;
  int weight_rows;
  int fill;
};

struct IndexSelectBlock final {
  // The gathered payload reads as planes x rows x width: the axes above the
  // gathered one count blocks, the codes name a row of a block and the axes
  // below it walk along with it.  width is also the stride between rows.
  int width;
  int planes;
  int count;
  int rows;
};

// A shape left-padded to four axes with ones, outermost first - the form the
// row lookups address a 1-d to 4-d payload with.
ivec4 padded_sizes(const std::vector<int64_t>& sizes) {
  ivec4 padded{1, 1, 1, 1};
  const int rank = static_cast<int>(sizes.size());
  const int offset = 4 - rank;
  for (int axis = 0; axis < rank; ++axis) {
    padded[offset + axis] = static_cast<int32_t>(sizes[static_cast<size_t>(axis)]);
  }
  return padded;
}

// Contiguous strides of that padded shape.  A padded axis has size one and
// inherits the stride of the axis below it, and every element of the payload
// sits below that stride, so its coordinate comes out zero.
ivec4 padded_strides(const std::vector<int64_t>& sizes) {
  const ivec4 padded = padded_sizes(sizes);
  ivec4 strides{1, 1, 1, 1};
  strides[3] = 1;
  for (int axis = 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * padded[axis + 1];
  }
  return strides;
}

// Builds the Int32 payload a lookup walks: one code per entry of a flat 1-D
// list, in the storage class the looked-up rows live in.  Following the model
// keeps a lookup on the route it already chose: a dense list beside a texel
// table would otherwise drag the whole table into linear storage to bind both
// operands alike.  A list already on the device stays there, because a queue
// sync to narrow its codes on the host costs a full wait per call and a decode
// step makes one per token.  Codes in any other element type still come through
// the host, which converts whatever it is handed.
api::vTensor upload_index_payload(
    const Tensor& indices,
    api::StorageType model_storage) {
  api::Context* const context = api::context();

  const api::GPUMemoryLayout model_layout =
      model_storage == api::StorageType::BUFFER
      ? api::GPUMemoryLayout::TENSOR_WIDTH_PACKED
      : api::GPUMemoryLayout::TENSOR_CHANNELS_PACKED;

  if (indices.device().is_vulkan() &&
      (indices.dtype() == DType::Int32 || indices.dtype() == DType::Int64)) {
    Tensor flat =
        indices.dim() == 1 ? indices : indices.reshape({indices.numel()});
    api::vTensor v{
        context, {flat.numel()}, DType::Int32, model_storage, model_layout};
    // The copy is the whole move: it narrows each 64-bit code to its low word,
    // crosses the storage class if the list arrived in the other one, and is a
    // plain transfer when both already agree.
    Tensor codes = convert(v);
    codes.copy_(flat);
    return v;
  }

  Tensor flat_cpu =
      indices.to(Device(DeviceType::CPU))
          .reshape({indices.numel()})
          .to(DType::Int32)
          .contiguous();

  api::vTensor v{
      context, {flat_cpu.numel()}, DType::Int32, model_storage, model_layout};
  // The payload layout follows the storage: a texel holds one index in its .x
  // lane, so the packed host bytes are the texel-linear image, while a linear
  // payload is one int per element in row order.  Uploading the packed bytes
  // over a linear allocation would also write past it, since the host repack
  // is four ints per index.
  if (v.storage_type() == api::StorageType::BUFFER) {
    utils::upload_host_bytes(
        v,
        flat_cpu.impl()->storage().data(),
        flat_cpu.numel() * flat_cpu.itemsize());
  } else {
    Tensor flat_packed = utils::nchw_to_nc4hw(flat_cpu);
    utils::upload_host_bytes(
        v,
        flat_packed.impl()->storage().data(),
        flat_packed.numel() * flat_packed.itemsize());
  }
  return v;
}

} // namespace

namespace {

// Leaves autograd off for the duration of an in-place row mutation; a local
// copy of the completion-kernel guard, which the vulkan side has not needed
// until the scatter family.
struct NoGradGuard final {
  const bool previous;
  NoGradGuard() : previous(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~NoGradGuard() { GradMode::set_enabled(previous); }
};

} // namespace

Tensor embedding_kernel(
    const Tensor& weight,
    const Tensor& indices,
    int64_t padding_idx,
    bool scale_grad_by_freq,
    bool sparse) {
  (void)padding_idx;
  (void)scale_grad_by_freq;
  (void)sparse;
  TP_CHECK(
      weight.dtype() == DType::Float32 || weight.dtype() == DType::Float16,
      "Vulkan embedding supports a Float32 or Float16 weight only");
  TP_CHECK(
      indices.dtype() == DType::Int64 || indices.dtype() == DType::Int32,
      "Vulkan embedding: indices must be Int64 or Int32");
  TP_CHECK(
      weight.dim() == 2,
      "Vulkan embedding expects a 2d [rows, features] weight");

  api::Context* const context = api::context();

  api::vTensor v_weight = convert(weight);

  const int64_t index_count = indices.numel();
  const int64_t features = weight.size(1);

  // The list is built in the class the lookup is going to use: a table with no
  // image form, or a result too long to have one, takes the flat route and wants
  // a dense list, while a lookup that can stay in texels keeps one code per
  // texel.
  const api::StorageType index_storage =
      v_weight.storage_type() == api::StorageType::BUFFER ||
          !image_storage_supported(context, {index_count, features})
      ? api::StorageType::BUFFER
      : api::StorageType::TEXTURE_3D;
  api::vTensor v_indices = upload_index_payload(indices, index_storage);

  // A lookup runs on the flat path as soon as one of the three payloads it
  // touches has no image form: the table (a wide vocabulary), the index list
  // (one texel per entry) or the output rows it implies.  The texture-stored
  // operands are copied into dense linear storage so the same row-major
  // shader serves small and large lookups, and the output is released as a
  // linear payload beside them.
  const bool linear_lookup =
      v_weight.storage_type() == api::StorageType::BUFFER ||
      v_indices.storage_type() == api::StorageType::BUFFER ||
      !image_storage_supported(context, {index_count, features});
  if (linear_lookup) {
    api::vTensor v_weight_buf = to_buffer_storage_dispatch(context, v_weight);
    api::vTensor v_indices_buf =
        to_buffer_storage_dispatch(context, v_indices);
    api::vTensor v_output{
        context, {index_count, features}, weight.dtype(),
        api::StorageType::BUFFER, api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
    // Words of the output payload: single precision fills one with four lanes,
    // half packs two.
    const uint32_t lanes = weight.dtype() == DType::Float16 ? 2u : 4u;
    const uint32_t n =
        static_cast<uint32_t>(index_count) * static_cast<uint32_t>(features);
    const struct EmbeddingBufferBlock {
      int32_t rows;
      int32_t features;
      int32_t weight_rows;
      int32_t fill;
    } block{
        static_cast<int32_t>(index_count),
        static_cast<int32_t>(features),
        static_cast<int32_t>(weight.size(0)),
        0};
    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(weight.dtype() == DType::Float16
                               ? "embedding_buffer_half"
                               : "embedding_buffer"),
        pipeline_barrier,
        {api::utils::div_up(n, lanes), 1u, 1u}, {256u, 1u, 1u}, VK_NULL_HANDLE,
        v_output.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_weight_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        v_indices_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
    Tensor out = convert(v_output);
    // A lookup that had to stream its table hands its rows out in the form their
    // own shape and element type draw: only a payload that allocation would put
    // in an image crosses, so a matrix of the types that fill a texel's lanes
    // stays in the words it was written to and skips a copy onto itself.
    if (image_form_of(context, {index_count, features}, weight.dtype())) {
      out = materialize_view(
          out, {index_count, features}, {features, 1}, 0);
    }
    if (indices.dim() != 1) {
      std::vector<int64_t> out_sizes =
          static_cast<std::vector<int64_t>>(indices.shape());
      out_sizes.push_back(features);
      out = out.reshape(out_sizes);
    }
    return out;
  }

  // Output {index_count, features}: the 2-D texture geometry puts feature
  // columns on x and the lookup row on y.  Non-1d index tensors are flattened
  // for the lookup and reshaped back to `index_shape + (features,)`.  The walk
  // writes texels, so the result is reserved as an image even for a shape an
  // unasked allocation would keep in words.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, {index_count, features},
      weight.dtype());

  const struct EmbeddingBlock block{
      static_cast<int32_t>(index_count),
      static_cast<int32_t>(features),
      static_cast<int32_t>(weight.size(0)),
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      kernel_for("embedding", weight.dtype()),
      pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_weight.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  Tensor out = convert(v_output);
  if (indices.dim() != 1) {
    std::vector<int64_t> out_sizes = static_cast<std::vector<int64_t>>(indices.shape());
    out_sizes.push_back(features);
    out = out.reshape(out_sizes);
  }
  return out;
}

//
//
// The gradient of a table lookup.  Every read of a row answers with that row,
// so the gradient a row receives is the sum of the gradients of every lookup
// that named it, and a row the list never read keeps a zero.  The gradient
// arrives shaped like the lookup answered -- the list's own axes followed by
// the row -- so folding those axes into one count leaves the list and the rows
// facing each other on the first axis of the table.
//
// The accumulation runs on the row walk that adds whole rows a list names,
// which reads the list from the destination: a code the table does not carry
// names no row and contributes nothing, exactly as it answers no row in the
// lookup.  That walk costs one pass of the list per row of the table, so a
// vocabulary too wide to afford it is stopped by the walk's own budget rather
// than left to stall the queue.
//
// A proportion scaled by frequency divides each row by how many times the list
// named it.  The tally travels in single precision, where a count of a lookup
// list stays exact, and reaches the division in the element type the gradient
// was called for; a row the list never named divides by one, so its zeros stay
// zeros.  A padding row leaves the list before the walk, so it adds to neither
// the gradient nor the tally.
Tensor embedding_dense_backward_kernel(
    const Tensor& grad_output,
    const Tensor& indices,
    int64_t num_weights,
    int64_t padding_idx,
    bool scale_grad_by_freq) {
  NoGradGuard no_grad;
  TP_CHECK(
      grad_output.device().is_vulkan() && indices.device().is_vulkan(),
      "Vulkan embedding_dense_backward: both tensors must be on the device");
  TP_CHECK(
      grad_output.dtype() == DType::Float32 ||
          grad_output.dtype() == DType::Float16,
      "Vulkan embedding_dense_backward: Float32 and Float16 only");
  TP_CHECK(
      indices.dtype() == DType::Int64 || indices.dtype() == DType::Int32,
      "Vulkan embedding_dense_backward: indices must be Int64 or Int32");
  TP_CHECK(
      num_weights >= 0,
      "Vulkan embedding_dense_backward: a table holds no negative count of rows");
  TP_CHECK(
      grad_output.dim() >= 1,
      "Vulkan embedding_dense_backward: the gradient carries no row to add");

  const int64_t features = grad_output.size(-1);
  const int64_t n = indices.numel();
  TP_CHECK(
      grad_output.numel() == n * features,
      "Vulkan embedding_dense_backward: the gradient must carry one row per "
      "entry of the list");

  const Device device = grad_output.device();
  Tensor grad_weight =
      zeros_kernel({num_weights, features}, grad_output.dtype(), device, false);
  if (n == 0 || num_weights == 0) {
    return grad_weight;
  }

  // One code per lookup, in the width the row walk and the selection read.
  Tensor codes = to_dtype_kernel(
      reshape_kernel(indices, {n}), DType::Int32, false, false, std::nullopt);
  if (padding_idx >= 0 && padding_idx < num_weights) {
    codes = tpx::ops::where(
        tpx::ops::eq(codes, padding_idx),
        full_kernel({1}, -1, DType::Int32, device, false),
        codes);
  }
  index_add_rows_inplace(
      grad_weight, 0, codes, reshape_kernel(grad_output, {n, features}));

  if (scale_grad_by_freq) {
    Tensor counts =
        zeros_kernel({num_weights, 1}, DType::Float32, device, false);
    index_add_rows_inplace(
        counts, 0, codes, ones_kernel({n, 1}, DType::Float32, device, false));
    Tensor divisor = tpx::ops::maximum(
        counts, full_kernel({1}, 1.0, DType::Float32, device, false));
    if (divisor.dtype() != grad_output.dtype()) {
      divisor = to_dtype_kernel(
          divisor, grad_output.dtype(), false, false, std::nullopt);
    }
    grad_weight = tpx::ops::div(grad_weight, divisor);
  }
  return grad_weight;
}

// In-place index_copy_: role as the vulkan write path for row updates along
// any axis, e.g. appending decode steps to a preallocated kv cache or writing
// a page of a slot table.  The destination rows arrive through an Int32 payload
// that the shader walks, so a list already on the device stays there: folding it
// onto the host would cost a queue sync per call, and a decode step makes one
// per token.  Range is settled in the shader, where a code naming no row writes
// nothing.
//
// Geometry: a row is the block of elements the scattered axis names, so the
// payload flattens to planes x rows x width with planes the axes above it and
// width the axes below it.  A linear payload is that block in row-major order
// and any axis works.  An image payload keeps the axis just above its last one
// on the texture's y extent and packs the rest of the row into texels and lanes,
// so only that axis names whole texels; a row straddling the packed axis would
// have to be copied lane by lane and stays composite-side.
//
// Two codes naming the same row race for it texel by texel, so which source row
// survives is unspecified; nothing reads a row back mid-scatter, so the race
// costs no correctness beyond that freedom.
Tensor& index_copy_rows_inplace(Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
  NoGradGuard no_grad;
  TP_CHECK(
      self.device().is_vulkan() && source.device().is_vulkan(),
      "Vulkan index_copy_: both tensors must be on the device");
  const int64_t rank = self.dim();
  const int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan index_copy_: dimension out of range");
  TP_CHECK(
      index.dim() < 2,
      "Vulkan index_copy_: index must be a vector or a single code");
  TP_CHECK(
      source.dim() == rank,
      "Vulkan index_copy_: source and destination must have the same rank");
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
          self.dtype() == DType::Int64,
      "Vulkan index_copy_: Float32, Float16 and Int64 only");
  TP_CHECK(
      source.dtype() == self.dtype(),
      "Vulkan index_copy_: source dtype must match the destination");
  TP_CHECK(
      index.dtype() == DType::Int64 || index.dtype() == DType::Int32,
      "Vulkan index_copy_: index must be Int64 or Int32");

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  const int64_t rows = self.size(wrapped);
  const int64_t n_idx = index.numel();
  int64_t planes = 1;
  int64_t width = 1;
  for (int64_t axis = 0; axis < wrapped; ++axis) {
    planes *= self.size(axis);
  }
  for (int64_t axis = wrapped + 1; axis < rank; ++axis) {
    width *= self.size(axis);
  }
  TP_CHECK(
      source.size(wrapped) == n_idx,
      "Vulkan index_copy_: source rows must match the index length");
  for (int64_t axis = 0; axis < rank; ++axis) {
    TP_CHECK(
        axis == wrapped || source.size(axis) == self.size(axis),
        "Vulkan index_copy_: source must match off-axis sizes");
  }
  // The row walk addresses elements as words of a four-lane group, so the whole
  // payload has to stay inside the signed range the block arithmetic uses.
  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max(),
      "Vulkan index_copy_: destination holds more than two billion elements");

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_source = convert(source);
  api::vTensor v_indices = upload_index_payload(index, v_self.storage_type());

  const bool image_destination =
      v_self.storage_type() != api::StorageType::BUFFER;
  // A source that arrives without an image form is given one below; the payload
  // that owns those elements has to outlive the dispatch that reads them.
  Tensor source_image;
  if (image_destination) {
    TP_CHECK(
        rank >= 2 && wrapped == rank - 2,
        "Vulkan index_copy_: an image payload scatters the axis above its last "
        "one only");
    // The texel route binds both payloads as images, so a source that arrived
    // in words crosses over first; the identity gather releases the same
    // elements as a texture of the source's own shape.
    if (v_source.storage_type() == api::StorageType::BUFFER) {
      const std::vector<int64_t> source_sizes(
          static_cast<std::vector<int64_t>>(source.shape()));
      source_image = materialize_view(
          source,
          source_sizes,
          SizesAndStrides::compute_contiguous_strides(source_sizes),
          0);
      v_source = convert(source_image);
    }
  } else {
    // Linear payloads scatter through a buffer-to-buffer variant: the index
    // payload is copied to a dense Int32 buffer and each invocation copies four
    // feature lanes from a source row into the indexed destination row, walking
    // every plane above the scattered axis.
    v_indices = to_buffer_storage_dispatch(context, v_indices);
    // The source payload may still fit texture storage when the scatter is
    // small; bring it to a dense buffer so every linear-path argument has
    // memory attached (an empty buffer binding would silently skip the job).
    v_source = to_buffer_storage_dispatch(context, v_source);
    // Two lanes of a half payload share one word, so that walk cannot be driven
    // from the rows it fills: an odd feature count puts the last lane of one row
    // in the same word as the first of the next, and a walk that owns elements
    // rather than words would rewrite the lane the scatter never named.  It runs
    // from the destination one word per invocation instead.  A single-precision
    // payload answers each lane through a word of its own, so it stays driven
    // from the source rows it touches and never reads the destination.
    const bool paired_lanes = self.dtype() == DType::Float16;
    // A code wider than a word owns a pair of them, so that walk is driven by
    // destination elements: one invocation copies one whole element and never
    // edits half of one.
    const bool wide = self.dtype() == DType::Int64;
    const uint32_t nf4 = static_cast<uint32_t>((width + 3) / 4);
    const int64_t invocations = wide
        ? planes * n_idx * width
        : paired_lanes
        ? (self.numel() + 1) / 2
        : static_cast<int64_t>(nf4) * planes * n_idx;
    TP_CHECK(
        invocations <= std::numeric_limits<int32_t>::max(),
        "Vulkan index_copy_: the row walk needs more than two billion "
        "invocations");
    const uint32_t n = static_cast<uint32_t>(invocations);
    const struct IndexCopyBufferBlock {
      int32_t planes;
      int32_t n_idx;
      int32_t width;
      int32_t rows;
    } block{
        static_cast<int32_t>(planes),
        static_cast<int32_t>(n_idx),
        static_cast<int32_t>(width),
        static_cast<int32_t>(rows),
    };
    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(wide
                               ? "index_copy_buffer_i64"
                               : paired_lanes ? "index_copy_buffer_half"
                                              : "index_copy_buffer"),
        pipeline_barrier,
        {n, 1u, 1u}, {256u, 1u, 1u}, VK_NULL_HANDLE,
        v_self.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            paired_lanes
                ? (api::MemoryAccessType::READ |
                   api::MemoryAccessType::WRITE)
                : api::MemoryAccessType::WRITE),
        v_source.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        v_indices.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
    return self;
  }

  const struct IndexCopyBlock final {
    ivec4 extents; // (texel width, destination rows, texel planes, unused)
    int n_idx;
    int fill;
    int fill2;
    int fill3;
  } block{
      ivec4(
          static_cast<int32_t>(v_self.extents()[0u]),
          static_cast<int32_t>(v_self.extents()[1u]),
          static_cast<int32_t>(v_self.extents()[2u]),
          0),
      static_cast<int32_t>(n_idx),
      0,
      0,
      0,
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  const api::utils::uvec3 grid{
      v_self.extents()[0u],
      safe_downcast_to_u32(n_idx),
      v_self.extents()[2u],
  };
  context->submit_compute_job(
      kernel_for("index_copy", self.dtype()),
      pipeline_barrier,
      grid,
      adaptive_work_group_size(grid),
      VK_NULL_HANDLE,
      v_self.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_source.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());
  return self;
}

Tensor& index_copy__kernel(Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
  return index_copy_rows_inplace(self, dim, index, source);
}

Tensor index_copy_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
  Tensor out = self.clone();
  index_copy_rows_inplace(out, dim, index, source);
  return out;
}

// Adds every source row into the destination row the same entry of the index
// payload names, along any axis.  Where a code repeats, its rows are added one
// after another in the order the list states them.
Tensor& index_add_rows_inplace(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source) {
  NoGradGuard no_grad;
  TP_CHECK(
      self.device().is_vulkan() && source.device().is_vulkan(),
      "Vulkan index_add_: both tensors must be on the device");
  const int64_t rank = self.dim();
  const int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan index_add_: dimension out of range");
  TP_CHECK(
      index.dim() < 2,
      "Vulkan index_add_: index must be a vector or a single code");
  TP_CHECK(
      source.dim() == rank,
      "Vulkan index_add_: source and destination must have the same rank");
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16,
      "Vulkan index_add_: Float32 and Float16 only");
  TP_CHECK(
      source.dtype() == self.dtype(),
      "Vulkan index_add_: source dtype must match the destination");
  TP_CHECK(
      index.dtype() == DType::Int64 || index.dtype() == DType::Int32,
      "Vulkan index_add_: index must be Int64 or Int32");

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  const int64_t rows = self.size(wrapped);
  const int64_t n_idx = index.numel();
  int64_t planes = 1;
  int64_t width = 1;
  for (int64_t axis = 0; axis < wrapped; ++axis) {
    planes *= self.size(axis);
  }
  for (int64_t axis = wrapped + 1; axis < rank; ++axis) {
    width *= self.size(axis);
  }
  TP_CHECK(
      source.size(wrapped) == n_idx,
      "Vulkan index_add_: source rows must match the index length");
  for (int64_t axis = 0; axis < rank; ++axis) {
    TP_CHECK(
        axis == wrapped || source.size(axis) == self.size(axis),
        "Vulkan index_add_: source must match off-axis sizes");
  }
  // Both walks address elements as signed words of a group, so neither payload
  // may pass the range that arithmetic represents.
  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max() &&
          source.numel() <= std::numeric_limits<int32_t>::max(),
      "Vulkan index_add_: a payload holds more than two billion elements");

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_source = convert(source);

  const bool image_destination =
      v_self.storage_type() != api::StorageType::BUFFER;
  api::vTensor v_indices = upload_index_payload(
      index,
      image_destination ? api::StorageType::TEXTURE_3D
                        : api::StorageType::BUFFER);

  // The texel walk reads a destination row through the texture's y extent, so
  // it serves an axis just above the last one of a payload whose list and rows
  // both have a texel form.  Every other case accumulates in linear storage.
  const bool texel_walk =
      image_destination && rank >= 2 && wrapped == rank - 2 &&
      v_indices.storage_type() != api::StorageType::BUFFER &&
      image_storage_supported(
          context, static_cast<std::vector<int64_t>>(source.shape()));

  // The payload that owns the source's texels has to outlive the dispatch that
  // reads them.
  Tensor source_image;
  if (texel_walk) {
    if (v_source.storage_type() == api::StorageType::BUFFER) {
      const std::vector<int64_t> source_sizes(
          static_cast<std::vector<int64_t>>(source.shape()));
      source_image = materialize_view(
          source,
          source_sizes,
          SizesAndStrides::compute_contiguous_strides(source_sizes),
          0);
      v_source = convert(source_image);
    }

    const struct IndexAddBlock final {
      ivec4 extents; // (texel width, destination rows, texel planes, unused)
      int n_idx;
      int fill;
      int fill2;
      int fill3;
    } block{
        ivec4(
            static_cast<int32_t>(v_self.extents()[0u]),
            static_cast<int32_t>(v_self.extents()[1u]),
            static_cast<int32_t>(v_self.extents()[2u]),
            0),
        static_cast<int32_t>(n_idx),
        0,
        0,
        0,
    };

    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    const api::utils::uvec3 grid{
        v_self.extents()[0u],
        safe_downcast_to_u32(rows),
        v_self.extents()[2u],
    };
    context->submit_compute_job(
        kernel_for("index_add", self.dtype()),
        pipeline_barrier,
        grid,
        adaptive_work_group_size(grid),
        VK_NULL_HANDLE,
        v_self.image(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        v_source.image(pipeline_barrier, api::PipelineStage::COMPUTE),
        v_indices.image(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());
    return self;
  }

  // A destination that came out of an image keeps its own storage: the
  // accumulation runs on a dense copy of it, which travels back through the
  // copy kernel once the rows are totalled.
  api::vTensor v_target = image_destination
      ? to_buffer_storage_dispatch(context, v_self)
      : v_self;
  v_source = to_buffer_storage_dispatch(context, v_source);
  v_indices = to_buffer_storage_dispatch(context, v_indices);

  const uint32_t nf4 = static_cast<uint32_t>((width + 3) / 4);
  const int64_t invocations = planes * rows * static_cast<int64_t>(nf4);
  TP_CHECK(
      invocations <= std::numeric_limits<int32_t>::max(),
      "Vulkan index_add_: the row walk needs more than two billion "
      "invocations");
  // One group of lanes reads the list once, so a walk of this shape costs that
  // many passes; naming the ceiling keeps a call whose destination and list are
  // both long from stalling the queue instead of answering.
  const int64_t passes = (invocations + 255) / 256;
  TP_CHECK(
      n_idx <= (int64_t(1) << 28) / std::max<int64_t>(passes, 1),
      "Vulkan index_add_: this walk would read the list past the budget the "
      "device gives it");
  const uint32_t n = static_cast<uint32_t>(invocations);
  const struct IndexAddBufferBlock {
    int32_t planes;
    int32_t rows;
    int32_t width;
    int32_t n_idx;
  } block{
      static_cast<int32_t>(planes),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(width),
      static_cast<int32_t>(n_idx),
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(self.dtype() == DType::Float16
                             ? "index_add_buffer_half"
                             : "index_add_buffer"),
      pipeline_barrier,
      {n, 1u, 1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_target.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_source.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      v_indices.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());
  if (image_destination) {
    Tensor carried = convert(v_target);
    self.copy_(carried);
  }
  return self;
}

Tensor& index_add__kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source) {
  return index_add_rows_inplace(self, dim, index, source);
}

Tensor index_add_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source) {
  Tensor out = self.clone();
  index_add_rows_inplace(out, dim, index, source);
  return out;
}

Tensor index_select_kernel(
    const Tensor& self, int64_t dim, const Tensor& index) {
  validate_row_lookup_operand(self, "index_select");
  TP_CHECK(
      index.dim() == 1,
      "Vulkan index_select: index should be a vector");
  const int64_t rank = self.dim();
  const int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan index_select: dimension out of range");
  // The payload flattens to planes x rows x width, so a selection runs over
  // every block the axes above the gathered one name and carries the axes
  // below it along.  Nothing about that walk depends on where the gathered
  // axis sits.
  int64_t planes = 1;
  int64_t width = 1;
  for (int64_t axis = 0; axis < wrapped; ++axis) {
    planes *= self.size(axis);
  }
  for (int64_t axis = wrapped + 1; axis < rank; ++axis) {
    width *= self.size(axis);
  }
  const int64_t rows = self.size(wrapped);
  const int64_t index_count = index.numel();
  const int64_t out_count = planes * index_count * width;
  // The walk addresses elements through signed words, so it cannot run past
  // the reach of the word it counts with.
  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max() &&
          out_count <= std::numeric_limits<int32_t>::max(),
      "Vulkan index_select: the walk holds more than two billion elements");

  api::Context* const context = api::context();

  api::vTensor v_self = convert(self);

  // The list is built in the class the gather is going to use, so a source with
  // an image form is not dragged into dense storage just because the codes
  // arrived wide.
  //
  // The texel route addresses the payload flattened, and the walk reads it as a
  // 1-D texture; a shape that its own allocation keeps in words has no such
  // texture to sample, so the flat route is chosen for that gather too and the
  // crossing never happens.
  const bool flat_image_form =
      image_form_of(context, {self.numel()}, self.dtype());
  const api::StorageType index_storage =
      v_self.storage_type() == api::StorageType::BUFFER ||
          !flat_image_form || !image_storage_supported(context, {out_count})
      ? api::StorageType::BUFFER
      : api::StorageType::TEXTURE_3D;
  api::vTensor v_indices = upload_index_payload(index, index_storage);

  // The texel route walks the payload as a flat 1-D texture, so the source seen
  // whole and the gathered rows must both have an image form, and the index
  // list must fit one texel per entry.  A payload whose element is wider than a
  // word has no image form at all, so it is already linear and takes the flat
  // route.  Otherwise the gather runs flat: a texture-stored source is copied
  // into dense linear storage, whose row-major order is already the flattened
  // one, so no 1-D view is materialized.
  const bool texture_gather =
      v_self.storage_type() != api::StorageType::BUFFER &&
      v_indices.storage_type() != api::StorageType::BUFFER &&
      flat_image_form && image_storage_supported(context, {out_count});
  if (!texture_gather) {
    api::vTensor v_input_buf =
        v_self.storage_type() == api::StorageType::BUFFER
        ? v_self
        : to_buffer_storage_dispatch(context, v_self);
    api::vTensor v_indices_buf =
        to_buffer_storage_dispatch(context, v_indices);
    api::vTensor v_out_buf{
        context, {out_count}, self.dtype(), api::StorageType::BUFFER,
        api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
    const uint32_t lanes = row_lookup_lanes(self.dtype());
    const uint32_t n = static_cast<uint32_t>(out_count);
    const struct IndexSelectBufferBlock {
      int32_t width;
      int32_t planes;
      int32_t count;
      int32_t rows;
    } block{
        static_cast<int32_t>(width),
        static_cast<int32_t>(planes),
        static_cast<int32_t>(index_count),
        static_cast<int32_t>(rows),
    };
    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(
            std::string("index_select_buffer") +
            row_lookup_suffix(self.dtype())),
        pipeline_barrier,
        {api::utils::div_up(n, lanes), 1u, 1u}, {256u, 1u, 1u}, VK_NULL_HANDLE,
        v_out_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_input_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        v_indices_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
    std::vector<int64_t> out_sizes(
        static_cast<std::vector<int64_t>>(self.shape()));
    out_sizes[static_cast<size_t>(wrapped)] = index_count;
    Tensor flat_out = convert(v_out_buf);
    return flat_out.reshape(out_sizes);
  }

  // Both operands have an image form, so the gather walks the flattened texture
  // with one texel per selected element, and the answer is written as texels by
  // the same walk: the row it gathers has no reason to match the shape a bare
  // allocation would have kept in words.
  Tensor flat = self.reshape({self.numel()});
  api::vTensor v_input = convert(flat);
  api::vTensor v_output{
      context,
      {out_count},
      self.dtype(),
      api::StorageType::TEXTURE_3D,
      api::GPUMemoryLayout::TENSOR_CHANNELS_PACKED};

  const struct IndexSelectBlock block{
      static_cast<int32_t>(width),
      static_cast<int32_t>(planes),
      static_cast<int32_t>(index_count),
      static_cast<int32_t>(rows),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  // The shader reads invocation (slot inside the gathered row, index, block),
  // so the grid spans the row width by the index count by the plane count even
  // though each payload is a flat 1-D texture: the output's own extents only run
  // over the flat element and would leave every row past the first slot
  // unwritten.
  const api::utils::uvec3 grid{
      static_cast<uint32_t>(width),
      static_cast<uint32_t>(index_count),
      static_cast<uint32_t>(planes)};

  context->submit_compute_job(
      self.dtype() == DType::Int32 ? VK_KERNEL(index_select_int32)
                                   : kernel_for("index_select", self.dtype()),
      pipeline_barrier, grid,
      adaptive_work_group_size(grid), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  // Rebuild the logical shape through the materializing reshape.
  std::vector<int64_t> out_sizes(
      static_cast<std::vector<int64_t>>(self.shape()));
  out_sizes[static_cast<size_t>(wrapped)] = index_count;
  Tensor flat_out = convert(v_output);
  return flat_out.reshape(out_sizes);
}

// A flat lookup: the payload's own shape drops out and every code names one
// element of it in row-major order, so the answer has the list's shape rather
// than the payload's.
Tensor take_kernel(const Tensor& self, const Tensor& index) {
  TP_CHECK(
      index.dtype() == DType::Int64 || index.dtype() == DType::Int32,
      "Vulkan take: index must be Int32 or Int64");
  TP_CHECK(
      !(self.numel() == 0 && index.numel() != 0),
      "Vulkan take: tried to take from an empty tensor");
  const int64_t entries = self.numel();
  const std::vector<int64_t> out_sizes =
      static_cast<std::vector<int64_t>>(index.shape());
  if (index.numel() == 0) {
    api::Context* const context = api::context();
    api::vTensor v_output{context, out_sizes, self.dtype()};
    return convert(v_output);
  }
  // The list arrives with the payload's rank but the walk reads one code per
  // entry, and a code wider than a word narrows to its low half the way the
  // other row lookups of this backend do.
  Tensor codes = index.reshape({index.numel()});
  if (codes.dtype() == DType::Int64) {
    codes = codes.to(DType::Int32);
  }
  // A code below zero counts back from the end of the flattened payload.
  codes = tpx::ops::where(tpx::ops::lt(codes, 0), codes + Scalar(entries), codes);
  Tensor picked =
      index_select_kernel(self.reshape({entries}), 0, codes);
  return picked.reshape(out_sizes);
}

//
// Per-position row selection: output element e stands for the source element at
// e's own coordinates with the gathered coordinate replaced by the e-th code.
// The index tensor has the source's rank and is no wider than it along any other
// axis, so the output has exactly the index shape.  Which route runs depends on
// where the gathered axis sits in the texel layout: the two innermost axes are
// the width and the height, so a code moves the fetch along a texel axis and one
// invocation can write a whole output texel; the channel and batch axes live in
// the lanes and the depth planes, where a code would have to move a value
// between lanes of different texels, so those gathers run over linear storage.
// A code naming no row of the source contributes a zero, the answer the other row
// lookups of this backend already give.
Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
  validate_row_lookup_operand(self, "gather");
  TP_CHECK(
      index.dtype() == DType::Int32 || index.dtype() == DType::Int64,
      "Vulkan gather: index must be Int32 or Int64");
  const int64_t wrapped = dim < 0 ? dim + self.dim() : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < self.dim(),
      "Vulkan gather: dimension out of range");
  TP_CHECK(
      index.dim() == self.dim(),
      "Vulkan gather: index must have the same rank as the source");
  for (int64_t axis = 0; axis < self.dim(); ++axis) {
    TP_CHECK(
        axis == wrapped || index.size(axis) <= self.size(axis),
        "Vulkan gather: index is wider than the source at dimension ",
        axis);
  }

  const std::vector<int64_t> out_sizes(
      static_cast<std::vector<int64_t>>(index.shape()));
  const int64_t out_count = index.numel();
  if (out_count == 0) {
    return empty_kernel(out_sizes, self.dtype(), self.device(), false);
  }

  api::Context* const context = api::context();

  // Both routes read a row-major payload, so a strided source is laid out flat
  // first; the index list is flattened by its own upload.
  Tensor src = self.is_contiguous() ? self : self.contiguous();
  api::vTensor v_self = convert(src);

  // The gathered axis counted in the padded four-axis shape the mapping walks.
  const int32_t axis = static_cast<int32_t>(wrapped + 4 - self.dim());
  const bool texel_axis =
      wrapped == self.dim() - 1 || wrapped == self.dim() - 2;
  const bool texture_gather =
      texel_axis && v_self.storage_type() != api::StorageType::BUFFER &&
      image_storage_supported(context, out_sizes) &&
      image_storage_supported(context, {out_count});

  api::vTensor v_indices = upload_index_payload(
      index,
      texture_gather ? api::StorageType::TEXTURE_3D
                     : api::StorageType::BUFFER);

  if (!texture_gather) {
    api::vTensor v_input_buf =
        v_self.storage_type() == api::StorageType::BUFFER
        ? v_self
        : to_buffer_storage_dispatch(context, v_self);
    api::vTensor v_indices_buf =
        to_buffer_storage_dispatch(context, v_indices);
    api::vTensor v_out_buf{
        context, {out_count}, self.dtype(), api::StorageType::BUFFER,
        api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
    const uint32_t lanes = row_lookup_lanes(self.dtype());
    const ivec4 out_strides = padded_strides(out_sizes);
    const ivec4 self_strides = padded_strides(
        static_cast<std::vector<int64_t>>(self.shape()));
    const struct GatherBufferBlock {
      ivec4 out_strides;
      ivec4 self_strides;
      int32_t axis;
      int32_t self_rows;
      int32_t count;
      int32_t fill;
    } block{
        out_strides,
        self_strides,
        axis,
        static_cast<int32_t>(self.size(wrapped)),
        static_cast<int32_t>(out_count),
        0};
    api::UniformParamsBuffer params(context, block);
    api::PipelineBarrier pipeline_barrier{};
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(
            std::string("gather_buffer") + row_lookup_suffix(self.dtype())),
        pipeline_barrier,
        {api::utils::div_up(static_cast<uint32_t>(out_count), lanes), 1u, 1u},
        {256u, 1u, 1u}, VK_NULL_HANDLE,
        v_out_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::WRITE),
        v_input_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        v_indices_buf.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ),
        params.buffer());
    Tensor flat_out = convert(v_out_buf);
    return flat_out.reshape(out_sizes);
  }

  // The texel route: one invocation per output texel, four channel lanes at a
  // time.  The depth axis stacks each payload's own channel groups, so the plane
  // a code is read from is counted with the source's groups per batch - the index
  // tensor may hold fewer channels than the source.  The result is reserved as an
  // image, because the walk writes texels.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, out_sizes, self.dtype());

  const ivec4 out_padded = padded_sizes(out_sizes);
  const ivec4 self_padded =
      padded_sizes(static_cast<std::vector<int64_t>>(self.shape()));
  const struct GatherBlock {
    ivec4 out_sizes; // (width, height, channel, batch) of the output
    int32_t self_planes_per_batch;
    int32_t gather_width;
    int32_t self_rows;
    int32_t fill;
  } block{
      ivec4{
          out_padded[3],
          out_padded[2],
          out_padded[1],
          out_padded[0]},
      (self_padded[1] + 3) / 4,
      wrapped == self.dim() - 1 ? 1 : 0,
      static_cast<int32_t>(self.size(wrapped)),
      0};

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  const api::utils::uvec3 grid = v_output.extents();

  context->submit_compute_job(
      self.dtype() == DType::Int32 ? VK_KERNEL(gather_int32)
                                   : kernel_for("gather", self.dtype()),
      pipeline_barrier, grid,
      adaptive_work_group_size(grid), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_self.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_indices.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

//
// Scatter of one repeated number: the codes of the index list name elements of
// the destination, and each of those takes the number in place of what it held.
//
// The write cannot be a single pass, because a destination element is a lane of
// a texel or of a packed word, and an image or word store always replaces the
// whole group.  Two invocations that each own one lane of the same group would
// hand each other's lane back as stale, so the pass is split the way the row
// lookups of this backend split a request that outgrows one store:
//
//   1. a mark pass over the index list, which records in a word of its own
//      which entry names each element of the destination;
//   2. an apply pass over the destination, where one invocation owns one whole
//      texel or word and rewrites the lanes its marks name.
//
// The mark payload is one 32-bit word per element, which a whole-word store
// reaches without disturbing a neighbour, and it holds the position of the
// entry plus one so that the clearing pass can leave "nothing names me" as
// zero.  Recording a position rather than a bare hit is what lets one mark pass
// serve both rewrites: a constant needs only the mark, a source payload reads
// the entry it points at.
//
// Both passes address the destination in its row-major logical order: the mark
// pass runs the gather mapping backwards from an entry of the list, the apply
// pass walks the texel or word layout of the payload it rewrites.  A code that
// names no row marks nothing, which is the answer a row lookup already gives to
// a request outside its rows.
//

// Words of the mark payload, one per element of the destination, cleared on the
// device: an upload of the same size would cross the host twice over.
api::vTensor zeroed_marks(api::Context* const context, const int64_t elements) {
  api::vTensor v{
      context,
      {elements},
      DType::Int32,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};
  const uint32_t count = safe_downcast_to_u32(elements);
  const struct MarksZero final {
    uint32_t buf_length;
  } block{count};
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      VK_KERNEL(buffer_zero), pipeline_barrier, {count, 1u, 1u},
      {256u, 1u, 1u}, VK_NULL_HANDLE,
      v.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      params.buffer());
  return v;
}

// Addressing shared by both passes: the rank and axis checks a gather already
// makes, since the index list of a scatter has the geometry of the destination
// it writes.
void check_scatter_geometry(
    const Tensor& self,
    int64_t wrapped,
    const Tensor& index) {
  TP_CHECK(
      index.dim() == self.dim(),
      "Vulkan scatter: index must have the same rank as the destination");
  for (int64_t axis = 0; axis < self.dim(); ++axis) {
    TP_CHECK(
        axis == wrapped || index.size(axis) <= self.size(axis),
        "Vulkan scatter: index is wider than the destination at dimension ",
        axis);
  }
}

// The pass that pairs the entries of a scatter's list with the destination: one
// invocation per entry writes, into the slot its shader names, the other half of
// the pair.  A rewrite keeps one word per element of the destination, holding the
// position of the entry that names it plus one, since only the last entry to
// reach an element has any effect; an accumulation keeps one word per entry,
// holding the element it names, so that every entry reaching a repeated element
// is counted and in the order the list states.  Both shapes use the same
// addressing and differ only in which side of the pair each writes.
void record_scatter_pairs(
    api::Context* const context,
    api::PipelineBarrier& pipeline_barrier,
    const Tensor& self,
    const Tensor& index,
    int64_t wrapped,
    api::vTensor& v_pairs,
    api::vTensor& v_indices,
    const api::ShaderInfo& pair_shader) {
  const int64_t rank = self.dim();
  const ivec4 index_strides =
      padded_strides(static_cast<std::vector<int64_t>>(index.shape()));
  const ivec4 self_strides =
      padded_strides(static_cast<std::vector<int64_t>>(self.shape()));
  const struct PairBlock final {
    ivec4 index_strides;
    ivec4 self_strides;
    int32_t axis; // the scattered axis of the padded four-axis shape
    int32_t self_rows; // entries available along that axis
    int32_t count; // entries of the index list
    int32_t fill;
  } pair_block{
      index_strides,
      self_strides,
      static_cast<int32_t>(wrapped + 4 - rank),
      static_cast<int32_t>(self.size(wrapped)),
      static_cast<int32_t>(index.numel()),
      0};

  api::UniformParamsBuffer pair_params(context, pair_block);
  context->submit_compute_job(
      pair_shader, pipeline_barrier,
      {safe_downcast_to_u32(index.numel()), 1u, 1u}, {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_pairs.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_indices.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      pair_params.buffer());
}

Tensor& scatter_value_inplace_kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value) {
  NoGradGuard no_grad;
  validate_gather_operand(self, "scatter");
  TP_CHECK(
      index.dtype() == DType::Int32 || index.dtype() == DType::Int64,
      "Vulkan scatter: index must be Int32 or Int64");
  const int64_t rank = self.dim();
  int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan scatter: dimension out of range");
  check_scatter_geometry(self, wrapped, index);

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_marks = zeroed_marks(context, self.numel());
  // The list is walked by its own flat order in both passes, so it always rides
  // linear storage; the upload narrows a wider code to the word the pass reads.
  api::vTensor v_indices =
      upload_index_payload(index, api::StorageType::BUFFER);

  api::PipelineBarrier pipeline_barrier{};
  record_scatter_pairs(
      context,
      pipeline_barrier,
      self,
      index,
      wrapped,
      v_marks,
      v_indices,
      VK_KERNEL(scatter_mark));

  const float written = static_cast<float>(value.toDouble());

  if (v_self.storage_type() == api::StorageType::BUFFER) {
    const struct ValueBufferBlock final {
      int32_t count; // elements of the destination
      float value;
      int32_t fill;
      int32_t fill2;
    } block{static_cast<int32_t>(self.numel()), written, 0, 0};
    api::UniformParamsBuffer params(context, block);
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(buffer_shader_for_dtype(
            "buffer_scatter_value", self.dtype())),
        pipeline_barrier,
        {buffer_dispatch_count(
             safe_downcast_to_u32(self.numel()), self.dtype(), 4u),
         1u,
         1u},
        {256u, 1u, 1u}, VK_NULL_HANDLE,
        // The apply pass reads the lanes it leaves alone, so the destination is
        // bound in both directions.
        v_self.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());
    return self;
  }

  const ivec4 self_sizes = make_whcn_ivec4(
      static_cast<std::vector<int64_t>>(self.shape()));
  const struct ValueBlock final {
    ivec4 self_sizes; // (width, height, channels, batch)
    int32_t planes_per_batch; // channel groups of four stacked per batch
    float value;
    int32_t fill;
    int32_t fill2;
  } block{
      self_sizes,
      static_cast<int32_t>((self_sizes[2] + 3) / 4),
      written,
      0,
      0};
  api::UniformParamsBuffer params(context, block);
  const api::utils::uvec3 grid = v_self.extents();

  context->submit_compute_job(
      kernel_for("scatter_value", self.dtype()), pipeline_barrier, grid,
      adaptive_work_group_size(grid), VK_NULL_HANDLE,
      v_self.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return self;
}

Tensor scatter_value_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value) {
  Tensor out = self.clone();
  scatter_value_inplace_kernel(out, dim, index, value);
  return out;
}

// The values a scatter moves are read at the flat position of the entry that
// names a destination, so the payload has to be walkable by position: whatever
// storage it arrived in, it is brought to dense linear order here, which is
// already the row-major order its entries are counted in.
//
// A payload that lives in the very storage being written would have to be bound
// in both directions at once, and the apply pass reads a lane it was not asked
// to change as well as the one it stores.  Copying such a source out first is
// what keeps the two bindings apart; the usual separate payload copies nothing.
api::vTensor scatter_source_payload(
    api::Context* const context,
    const Tensor& self,
    const Tensor& src) {
  const bool shares_storage = self.impl()->storage().unsafeGetStorageImpl() ==
      src.impl()->storage().unsafeGetStorageImpl();
  api::vTensor v_src = convert(shares_storage ? src.clone() : src);
  if (v_src.storage_type() == api::StorageType::BUFFER) {
    return v_src;
  }
  return to_buffer_storage_dispatch(context, v_src);
}

Tensor& scatter_src_inplace_kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src) {
  NoGradGuard no_grad;
  validate_gather_operand(self, "scatter");
  validate_gather_operand(src, "scatter");
  TP_CHECK(
      index.dtype() == DType::Int32 || index.dtype() == DType::Int64,
      "Vulkan scatter: index must be Int32 or Int64");
  const int64_t rank = self.dim();
  int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan scatter: dimension out of range");
  check_scatter_geometry(self, wrapped, index);

  // The values are read at the position of the entry that names a destination,
  // so the payload has to cover the list: fewer axes than the list has take the
  // outer ones as they stand, one value repeats over every entry, a payload
  // narrower along an axis is read again for the entries below it, and a
  // narrower element type widens to the one the destination carries.
  const std::vector<int64_t> list_shape(
      static_cast<std::vector<int64_t>>(index.shape()));
  const int64_t depth = static_cast<int64_t>(list_shape.size());
  TP_CHECK(
      src.dim() <= depth,
      "Vulkan scatter: the source must not have more axes than the list");
  // The axes the list carries that the payload does not spell out stand at the
  // front of it, each with one value to reach the entries below.
  const int64_t lead = depth - src.dim();
  std::vector<int64_t> held_shape(static_cast<size_t>(lead), 1);
  for (int64_t axis = 0; axis < src.dim(); ++axis) {
    TP_CHECK(
        src.size(axis) == 1 || src.size(axis) == list_shape[lead + axis],
        "Vulkan scatter: the source must reach the list at dimension ", axis);
    held_shape.push_back(src.size(axis));
  }
  Tensor payload =
      src.dtype() == self.dtype() ? src : src.to(self.dtype());
  if (held_shape != list_shape) {
    payload = payload.reshape(held_shape).expand(list_shape).contiguous();
  }

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_marks = zeroed_marks(context, self.numel());
  api::vTensor v_indices =
      upload_index_payload(index, api::StorageType::BUFFER);
  api::vTensor v_src = scatter_source_payload(context, self, payload);

  api::PipelineBarrier pipeline_barrier{};
  record_scatter_pairs(
      context,
      pipeline_barrier,
      self,
      index,
      wrapped,
      v_marks,
      v_indices,
      VK_KERNEL(scatter_mark));

  if (v_self.storage_type() == api::StorageType::BUFFER) {
    const struct SrcBufferBlock final {
      int32_t count; // elements of the destination
      int32_t fill;
      int32_t fill2;
      int32_t fill3;
    } block{static_cast<int32_t>(self.numel()), 0, 0, 0};
    api::UniformParamsBuffer params(context, block);
    context->submit_compute_job(
        VK_KERNEL_FROM_STR(buffer_shader_for_dtype(
            "buffer_scatter_src", self.dtype())),
        pipeline_barrier,
        {buffer_dispatch_count(
             safe_downcast_to_u32(self.numel()), self.dtype(), 4u),
         1u,
         1u},
        {256u, 1u, 1u}, VK_NULL_HANDLE,
        // The apply pass reads the lanes it leaves alone, so the destination is
        // bound in both directions.
        v_self.buffer(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
        v_src.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());
    return self;
  }

  const ivec4 self_sizes = make_whcn_ivec4(
      static_cast<std::vector<int64_t>>(self.shape()));
  const struct SrcBlock final {
    ivec4 self_sizes; // (width, height, channels, batch)
    int32_t planes_per_batch; // channel groups of four stacked per batch
    int32_t fill;
    int32_t fill2;
  } block{
      self_sizes,
      static_cast<int32_t>((self_sizes[2] + 3) / 4),
      0,
      0};
  api::UniformParamsBuffer params(context, block);
  const api::utils::uvec3 grid = v_self.extents();

  context->submit_compute_job(
      kernel_for("scatter_src", self.dtype()), pipeline_barrier, grid,
      adaptive_work_group_size(grid), VK_NULL_HANDLE,
      v_self.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      v_src.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return self;
}

Tensor scatter_src_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src) {
  Tensor out = self.clone();
  scatter_src_inplace_kernel(out, dim, index, src);
  return out;
}

//
// Accumulating scatter: every entry of a list names an element of the
// destination and adds its own value onto it.  A rewrite could keep one word per
// element of the destination and let the last entry to reach it win; a total has
// to keep every entry, so the request splits the other way round:
//
//   1. a naming pass over the list, one word per entry, holding the element of
//      the destination that entry asks to grow and -1 for a code that names no
//      row;
//   2. an accumulation pass over the destination, where one invocation owns one
//      whole word, walks the names in their own order and adds the source value
//      of every entry that names one of its lanes.
//
// The walk starts from the destination rather than from the list, so no two
// invocations touch one word and the total of a repeated element is the same
// number on every call: an accumulation that ran from the list would need a
// device-side add into a group one other invocation is rewriting at the same
// time, which either needs a lock or gives an answer that depends on who won.
//
// The cost is that each group of lanes reads the whole list, so a destination
// and a list that are both long are refused by a budget instead of stalling the
// queue.  A code given from the end names no element and adds nothing, the way
// the rewrites above read the same list.
//
Tensor& scatter_add_inplace_kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src) {
  NoGradGuard no_grad;
  validate_gather_operand(self, "scatter_add");
  validate_gather_operand(src, "scatter_add");
  TP_CHECK(
      index.dtype() == DType::Int32 || index.dtype() == DType::Int64,
      "Vulkan scatter_add: index must be Int32 or Int64");
  const int64_t rank = self.dim();
  int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan scatter_add: dimension out of range");
  check_scatter_geometry(self, wrapped, index);

  // The values are read at the position of the entry that names a destination,
  // so the payload has to cover the list: fewer axes than the list carries take
  // the outer ones as they stand, one value repeats over every entry, a payload
  // narrower along an axis is read again for the entries below it, and a
  // narrower element type widens to the one the destination carries.
  const std::vector<int64_t> list_shape(
      static_cast<std::vector<int64_t>>(index.shape()));
  const int64_t depth = static_cast<int64_t>(list_shape.size());
  TP_CHECK(
      src.dim() <= depth,
      "Vulkan scatter_add: the source must not have more axes than the list");
  // The axes the list carries that the payload does not spell out stand at the
  // front of it, each with one value to reach the entries below.
  const int64_t lead = depth - src.dim();
  std::vector<int64_t> held_shape(static_cast<size_t>(lead), 1);
  for (int64_t axis = 0; axis < src.dim(); ++axis) {
    TP_CHECK(
        src.size(axis) == 1 || src.size(axis) == list_shape[lead + axis],
        "Vulkan scatter_add: the source must reach the list at dimension ",
        axis);
    held_shape.push_back(src.size(axis));
  }
  Tensor payload =
      src.dtype() == self.dtype() ? src : src.to(self.dtype());
  if (held_shape != list_shape) {
    payload = payload.reshape(held_shape).expand(list_shape).contiguous();
  }

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  const int64_t entries = index.numel();
  // Both passes address elements and entries as signed words, so neither the
  // destination nor the list may pass the range that arithmetic represents.
  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max() &&
          entries <= std::numeric_limits<int32_t>::max(),
      "Vulkan scatter_add: a payload holds more than two billion elements");

  // The accumulation owns a whole word of linear storage - four lanes of a float
  // payload, two of a half one - since a store replaces the group.  Which flat
  // elements the channels of a texel hold differs between the two ways a payload
  // is packed into textures, so no texel owns a fixed set of elements: a
  // destination that came out of an image keeps its own storage, the total runs
  // on a dense copy of it, and that copy travels back through the copy kernel.
  const int64_t lanes = self.dtype() == DType::Float16 ? 2 : 4;
  const int64_t invocations = (self.numel() + lanes - 1) / lanes;
  TP_CHECK(
      invocations <= std::numeric_limits<int32_t>::max(),
      "Vulkan scatter_add: the accumulation needs more than two billion "
      "invocations");
  // One group of lanes reads the list once, so a walk of this shape costs that
  // many passes; naming the ceiling keeps a call whose destination and list are
  // both long from stalling the queue instead of answering.
  const int64_t passes = (invocations + 255) / 256;
  TP_CHECK(
      entries <= (int64_t(1) << 28) / std::max<int64_t>(passes, 1),
      "Vulkan scatter_add: this walk would read the list past the budget the "
      "device gives it");

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_indices =
      upload_index_payload(index, api::StorageType::BUFFER);
  api::vTensor v_src = scatter_source_payload(context, self, payload);
  // Every entry writes its own word, including the ones that name nothing, so
  // this payload needs no clearing pass before the naming runs.
  api::vTensor v_names{
      context,
      {entries},
      DType::Int32,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  api::PipelineBarrier pipeline_barrier{};
  record_scatter_pairs(
      context,
      pipeline_barrier,
      self,
      index,
      wrapped,
      v_names,
      v_indices,
      VK_KERNEL(scatter_add_dest));

  const bool image_destination =
      v_self.storage_type() != api::StorageType::BUFFER;
  api::vTensor v_target = image_destination
      ? to_buffer_storage_dispatch(context, v_self)
      : v_self;

  const struct AddBlock final {
    int32_t count; // elements of the destination
    int32_t n;     // entries of the index list
    int32_t fill;
    int32_t fill2;
  } block{
      static_cast<int32_t>(self.numel()),
      static_cast<int32_t>(entries),
      0,
      0};
  api::UniformParamsBuffer params(context, block);
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(
          buffer_shader_for_dtype("scatter_add_buffer", self.dtype())),
      pipeline_barrier,
      {buffer_dispatch_count(
           safe_downcast_to_u32(self.numel()), self.dtype(), 4u),
       1u,
       1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      // The accumulation grows what the destination holds, so the payload is
      // bound in both directions.
      v_target.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_names.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      v_src.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());
  if (image_destination) {
    Tensor carried = convert(v_target);
    self.copy_(carried);
  }
  return self;
}

Tensor scatter_add_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src) {
  Tensor out = self.clone();
  scatter_add_inplace_kernel(out, dim, index, src);
  return out;
}

namespace {

enum class ScatterFold { Sum, Prod, Mean, Amin, Amax };

ScatterFold scatter_fold(const std::string& reduce) {
  if (reduce == "sum") return ScatterFold::Sum;
  if (reduce == "prod") return ScatterFold::Prod;
  if (reduce == "mean") return ScatterFold::Mean;
  if (reduce == "amin") return ScatterFold::Amin;
  if (reduce == "amax") return ScatterFold::Amax;
  TP_THROW(ValueError,
           "reduce argument must be one of 'sum', 'prod', 'mean', 'amin', "
           "'amax' but got: " + reduce);
}

const char* scatter_fold_name(ScatterFold fold) {
  switch (fold) {
    case ScatterFold::Sum: return "sum";
    case ScatterFold::Prod: return "prod";
    case ScatterFold::Mean: return "mean";
    case ScatterFold::Amin: return "amin";
    case ScatterFold::Amax: return "amax";
  }
  return "sum"; // unreachable
}

} // namespace

//
// Fold of a value into the element an index names: every entry of a list hands
// its number to the element it names, and the element grows by that number the
// way the fold says - a total, a product, an average, the largest or the
// smallest.  Several entries can name one element, so the fold runs over the
// destination the way the accumulating scatter does: one invocation owns one
// whole word, walks the list in the order it states, and keeps every entry that
// reaches a lane of its word.  That is what makes a repeated element answer the
// same number for every caller, with no atomic and no clearing pass.
//
// Whether the element the destination already holds counts as one of the
// contributions is the whole difference between keeping it and discarding it:
// discarded, the lane starts from the identity of the fold, so the entries alone
// decide it, and a lane the list never names keeps what it held.  An average
// divides by the entries that reached the lane plus the one the destination
// contributes when it is kept; the count rides along with the fold rather than
// in a second payload, since a lane either was reached or was not.
//
Tensor& scatter_reduce_inplace_kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    const std::string& reduce,
    bool include_self) {
  NoGradGuard no_grad;
  const ScatterFold fold = scatter_fold(reduce);
  validate_gather_operand(self, "scatter_reduce");
  validate_gather_operand(src, "scatter_reduce");
  TP_CHECK(
      index.dtype() == DType::Int32 || index.dtype() == DType::Int64,
      "Vulkan scatter_reduce: index must be Int32 or Int64");
  const int64_t rank = self.dim();
  int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan scatter_reduce: dimension out of range");
  check_scatter_geometry(self, wrapped, index);
  TP_CHECK(
      src.dtype() == self.dtype(),
      "Vulkan scatter_reduce: the payload must hold the element type the "
      "destination holds");
  // A fold keeps the width it grows in, so a payload of another element type
  // cannot be widened on the way in without answering a different number.
  TP_CHECK(
      src.dim() == index.dim(),
      "Vulkan scatter_reduce: the payload must have the same rank as the list");

  // The value of an entry is read where the entry stands, so the payload has to
  // cover the list: it may reach further along an axis than the list does, and
  // whatever lies past the list is never read.
  Tensor payload = src;
  for (int64_t axis = 0; axis < rank; ++axis) {
    TP_CHECK(
        index.size(axis) <= payload.size(axis),
        "Vulkan scatter_reduce: the list reaches past the payload at dimension ",
        axis);
    if (payload.size(axis) > index.size(axis)) {
      payload = payload.narrow(axis, 0, index.size(axis));
    }
  }
  payload = payload.contiguous();

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  const int64_t entries = index.numel();
  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max() &&
          entries <= std::numeric_limits<int32_t>::max(),
      "Vulkan scatter_reduce: a payload holds more than two billion elements");
  const int64_t lanes = self.dtype() == DType::Float16 ? 2 : 4;
  const int64_t invocations = (self.numel() + lanes - 1) / lanes;
  TP_CHECK(
      invocations <= std::numeric_limits<int32_t>::max(),
      "Vulkan scatter_reduce: the fold needs more than two billion invocations");
  // One group of lanes reads the list once, so a walk of this shape costs that
  // many passes; naming the ceiling keeps a call whose destination and list are
  // both long from stalling the queue instead of answering.
  const int64_t passes = (invocations + 255) / 256;
  TP_CHECK(
      entries <= (int64_t(1) << 28) / std::max<int64_t>(passes, 1),
      "Vulkan scatter_reduce: this walk would read the list past the budget the "
      "device gives it");

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  api::vTensor v_indices =
      upload_index_payload(index, api::StorageType::BUFFER);
  api::vTensor v_src = scatter_source_payload(context, self, payload);
  // One word per entry, holding the element of the destination it names, read in
  // the order the list states so that a repeated element folds in that order.
  api::vTensor v_names{
      context,
      {entries},
      DType::Int32,
      api::StorageType::BUFFER,
      api::GPUMemoryLayout::TENSOR_WIDTH_PACKED};

  api::PipelineBarrier pipeline_barrier{};
  record_scatter_pairs(
      context,
      pipeline_barrier,
      self,
      index,
      wrapped,
      v_names,
      v_indices,
      VK_KERNEL(scatter_add_dest));

  // The fold owns a whole word of linear storage, so a destination that came
  // out of an image runs on a dense copy of itself and carries that copy back.
  const bool image_destination =
      v_self.storage_type() != api::StorageType::BUFFER;
  api::vTensor v_target = image_destination
      ? to_buffer_storage_dispatch(context, v_self)
      : v_self;

  const struct FoldBlock final {
    int32_t count; // elements of the destination
    int32_t n;     // entries of the index list
    int32_t keep;  // whether the destination is one of the contributions
    int32_t fill;
  } block{
      static_cast<int32_t>(self.numel()),
      static_cast<int32_t>(entries),
      include_self ? 1 : 0,
      0};
  api::UniformParamsBuffer params(context, block);
  const std::string variant =
      std::string("scatter_reduce_") + scatter_fold_name(fold) + "_buffer";
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(buffer_shader_for_dtype(variant, self.dtype())),
      pipeline_barrier,
      {buffer_dispatch_count(
           safe_downcast_to_u32(self.numel()), self.dtype(), 4u),
       1u,
       1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      // The fold may start from what the destination holds, so the payload is
      // bound in both directions.
      v_target.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_names.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      v_src.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ),
      params.buffer());
  if (image_destination) {
    Tensor carried = convert(v_target);
    self.copy_(carried);
  }
  return self;
}

Tensor scatter_reduce_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    const std::string& reduce,
    bool include_self) {
  Tensor out = self.clone();
  scatter_reduce_inplace_kernel(out, dim, index, src, reduce, include_self);
  return out;
}

//
// Fill of whole rows: the codes of a list name rows of the destination along one
// axis, and every element of a named row takes the given number in place of what
// it held.
//
// The write cannot be a single pass, because a row is a line of texels or of
// packed words and a store replaces a whole group: an invocation that owned one
// lane of a named row would hand the group back as stale to whoever owns the
// rest of it.  So the request is split the way the row scatter splits it:
//
//   1. a mark pass over the list, which records one word per row the axis offers
//      - not one per element those rows cover, so its cost is the length of the
//      list alone and a code the list repeats costs nothing beyond the first;
//   2. an apply pass over the destination, where one invocation owns one whole
//      texel or word and rewrites the lanes whose row is marked.
//
// A code given from the end names the row that many from it, which is the answer
// a row lookup gives to a negative subscript.  A code beyond the rows the
// destination offers names no row and marks nothing; asking the host whether the
// list fits would cost a queue sync per call, and a decode step makes one per
// token.
//
Tensor& index_fill_rows_inplace(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value) {
  NoGradGuard no_grad;
  validate_gather_operand(self, "index_fill");
  TP_CHECK(
      self.device().is_vulkan(),
      "Vulkan index_fill_: the destination must be on the device");
  const int64_t rank = self.dim();
  const int64_t wrapped = dim < 0 ? dim + rank : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < rank,
      "Vulkan index_fill_: dimension out of range");
  TP_CHECK(
      index.dim() < 2,
      "Vulkan index_fill_: index must be a vector or a single code");
  TP_CHECK(
      index.dtype() == DType::Int64 || index.dtype() == DType::Int32,
      "Vulkan index_fill_: index must be Int64 or Int32");

  if (self.numel() == 0 || index.numel() == 0) {
    return self;
  }

  const int64_t rows = self.size(wrapped);
  const int64_t n_idx = index.numel();

  api::Context* const context = api::context();
  api::vTensor v_self = convert(self);
  // The mark pass walks the list by its own flat order, so the list rides linear
  // storage whatever the destination does; the upload narrows a wide code to the
  // word the pass reads and leaves a list already on the device there.
  api::vTensor v_indices =
      upload_index_payload(index, api::StorageType::BUFFER);
  api::vTensor v_marks = zeroed_marks(context, rows);

  api::PipelineBarrier pipeline_barrier{};
  const struct MarkBlock final {
    int32_t n_idx; // entries of the code list
    int32_t rows;  // entries the destination offers along the axis
    int32_t fill;
    int32_t fill2;
  } mark_block{
      static_cast<int32_t>(n_idx),
      static_cast<int32_t>(rows),
      0,
      0};
  api::UniformParamsBuffer mark_params(context, mark_block);
  context->submit_compute_job(
      VK_KERNEL(index_fill_mark),
      pipeline_barrier,
      {safe_downcast_to_u32(n_idx), 1u, 1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      v_marks.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_indices.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      mark_params.buffer());

  const float written = static_cast<float>(value.toDouble());
  const bool image_destination =
      v_self.storage_type() != api::StorageType::BUFFER;

  // Where the axis the codes name is the texture's y extent, a named row is a
  // line of whole texels and the apply pass rewrites them where they lie.  A
  // texel's four lanes all stand for elements of that one row, so a mark read
  // once decides the whole store.
  if (image_destination && rank >= 2 && wrapped == rank - 2) {
    const api::utils::uvec3 extents = v_self.extents();
    const struct FillBlock final {
      ivec4 extents; // (texel width, destination rows, texel planes, unused)
      int32_t rows; // entries the destination offers along the axis
      float value;
      int32_t fill;
      int32_t fill2;
    } block{
        ivec4(
            static_cast<int32_t>(extents[0u]),
            static_cast<int32_t>(extents[1u]),
            static_cast<int32_t>(extents[2u]),
            0),
        static_cast<int32_t>(rows),
        written,
        0,
        0};
    api::UniformParamsBuffer params(context, block);
    const api::utils::uvec3 grid{
        extents[0u],
        safe_downcast_to_u32(rows),
        extents[2u]};
    context->submit_compute_job(
        kernel_for("index_fill", self.dtype()),
        pipeline_barrier,
        grid,
        adaptive_work_group_size(grid),
        VK_NULL_HANDLE,
        v_self.image(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());
    return self;
  }

  TP_CHECK(
      self.numel() <= std::numeric_limits<int32_t>::max(),
      "Vulkan index_fill_: a payload holds more than two billion elements");
  // A destination that came out of an image keeps its own storage: the fill runs
  // on a dense copy of it, which travels back through the copy kernel once the
  // marked rows are rewritten.
  api::vTensor v_target = image_destination
      ? to_buffer_storage_dispatch(context, v_self)
      : v_self;
  int64_t width = 1;
  for (int64_t axis = wrapped + 1; axis < rank; ++axis) {
    width *= self.size(axis);
  }
  const struct FillBufferBlock final {
    int32_t count; // elements of the destination
    int32_t width; // elements of one row, and the stride between rows
    int32_t rows;  // entries the destination offers along the axis
    float value;
    int32_t fill;
  } block{
      static_cast<int32_t>(self.numel()),
      static_cast<int32_t>(width),
      static_cast<int32_t>(rows),
      written,
      0};
  api::UniformParamsBuffer params(context, block);
  context->submit_compute_job(
      VK_KERNEL_FROM_STR(
          buffer_shader_for_dtype("index_fill_buffer", self.dtype())),
      pipeline_barrier,
      {buffer_dispatch_count(
           safe_downcast_to_u32(self.numel()), self.dtype(), 4u),
       1u,
       1u},
      {256u, 1u, 1u},
      VK_NULL_HANDLE,
      // The apply pass reads the lanes it leaves alone, so the destination is
      // bound in both directions.
      v_target.buffer(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
      v_marks.buffer(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());
  if (image_destination) {
    Tensor carried = convert(v_target);
    self.copy_(carried);
  }
  return self;
}

Tensor& index_fill_scalar__kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value) {
  return index_fill_rows_inplace(self, dim, index, value);
}

Tensor index_fill_scalar_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value) {
  Tensor out = self.clone();
  index_fill_rows_inplace(out, dim, index, value);
  return out;
}

// The tensor form carries its number in a payload of one element, so the number
// is read off it here; a payload spelling out more than one holds more than one
// number to write, which this fill does not describe.
Tensor& index_fill_tensor__kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& value) {
  TP_CHECK(
      value.dim() == 0,
      "Vulkan index_fill_: the value must hold a single number, it holds ",
      value.dim(),
      " dimension(s)");
  return index_fill_rows_inplace(self, dim, index, value.item());
}

Tensor index_fill_tensor_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& value) {
  TP_CHECK(
      value.dim() == 0,
      "Vulkan index_fill: the value must hold a single number, it holds ",
      value.dim(),
      " dimension(s)");
  Tensor out = self.clone();
  index_fill_rows_inplace(out, dim, index, value.item());
  return out;
}

//
// Advanced indexing: the read a tuple of indices answers and the write it
// lands.  Both entry points carry the whole tuple, so the forms a row lookup
// can drive are decided here.  A tuple with one list of row codes names one
// axis: the read is that axis's row lookup with the codes' shape spliced in,
// the write the row scatter the same axis already drives.  A read that names
// more than one axis, or compacts an axis by a mask, is answered instead by a
// walk that turns every coordinate into an address of the flattened payload
// and hands those addresses to the flat lookup.  A write of several lists is
// answered by neither: the addresses a walk composes name single lanes inside
// the payload, and no row scatter describes them, while a write through the
// payload narrowed to a line reaches a copy of it rather than the payload
// itself.  The lanes one mask opens are the exception, because a mask names
// them in the order the payload holds them.
//
namespace {

// The axis a lone list of codes names, or -1 when the tuple carries none and
// means the whole payload.  Anything a row lookup cannot answer throws.
int64_t checked_code_axis(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices,
    const char* name) {
  TP_CHECK(
      indices.size() <= static_cast<size_t>(self.dim()),
      std::string("Vulkan ") + name +
          ": the tuple holds more indices than the payload has axes");
  int64_t axis = -1;
  int64_t named = 0;
  for (size_t entry = 0; entry < indices.size(); ++entry) {
    if (!indices[entry].has_value() || !indices[entry]->defined()) {
      continue;
    }
    ++named;
    axis = static_cast<int64_t>(entry);
  }
  if (named == 0) {
    return -1;
  }
  // The count is settled before the vocabulary, so a tuple of several indices
  // says how many it carries rather than what the first of them holds.
  TP_CHECK(
      named <= 1,
      std::string("Vulkan ") + name +
          ": a tuple of several lists of codes is not answered on the device");
  const Tensor& codes = *indices[static_cast<size_t>(axis)];
  // A list that arrived from the host is taken along by the row walk, which
  // uploads it in the same move that narrows a wide code to a word; a list
  // already on the device never crosses that transfer.
  TP_CHECK(
      codes.dtype() == DType::Int32 || codes.dtype() == DType::Int64,
      std::string("Vulkan ") + name + ": an index has to be a list of row codes");
  return axis;
}

// The shape a read answers with: the payload's axes with the one the codes
// name replaced by the codes' own shape.
std::vector<int64_t> indexed_shape(
    const Tensor& self,
    int64_t axis,
    const Tensor& codes) {
  std::vector<int64_t> sizes(
      static_cast<std::vector<int64_t>>(self.shape()));
  std::vector<int64_t> code_sizes(
      static_cast<std::vector<int64_t>>(codes.shape()));
  sizes.erase(sizes.begin() + axis);
  sizes.insert(
      sizes.begin() + axis, code_sizes.begin(), code_sizes.end());
  return sizes;
}

// The axis a tuple holding exactly one list of integer codes names.  Nothing
// is returned when the tuple carries a mask, several lists, or no list at all:
// those forms reach past a single row of one axis, so only the walk below
// describes them.
std::optional<int64_t> lone_code_axis(
    const std::vector<std::optional<Tensor>>& indices) {
  std::optional<int64_t> axis;
  for (size_t entry = 0; entry < indices.size(); ++entry) {
    if (!indices[entry].has_value() || !indices[entry]->defined()) {
      continue;
    }
    const DType codes_type = indices[entry]->dtype();
    if (codes_type != DType::Int32 && codes_type != DType::Int64) {
      return std::nullopt;
    }
    if (axis.has_value()) {
      return std::nullopt;
    }
    axis = static_cast<int64_t>(entry);
  }
  return axis;
}

// The read a tuple of masks and code lists answers, by way of the addresses
// its own coordinates trace through the payload.
//
// The tuple is first brought to one code list per axis it names: a mask is
// compacted to the positions of the lanes it selects, lists broadcast against
// each other, and lists that sit apart move the block they name in front of the
// axes left whole, which is the order a walk over the whole payload leaves them
// in.  Every axis then contributes one term to the addresses: a named axis its
// own codes, an axis taken whole a count of its lanes.  Each term is measured
// by the distance one step along that axis covers in the payload as it lies in
// storage, so the sum names one element of the flattened payload per answer
// lane, and the flat lookup reads them.
//
// No shader of its own is needed: the compaction, the counting and the lookup
// are all answered elsewhere in this backend.  The addresses are counts wider
// than a word because a payload's reach is, and the walk costs one term per
// axis of the payload plus the answer itself.
Tensor advanced_index_read(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices) {
  std::pair<Tensor, std::vector<Tensor>> prepared =
      indexing::native::prepare_indices(self, indices, true);
  Tensor payload = std::move(prepared.first);
  std::vector<Tensor>& lists = prepared.second;
  const int64_t rank = payload.dim();

  int64_t first = 0;
  int64_t indexed = 0;
  std::vector<int64_t> block;
  for (int64_t axis = 0; axis < rank; ++axis) {
    const Tensor& codes = lists[static_cast<size_t>(axis)];
    if (!codes.defined()) {
      continue;
    }
    if (indexed == 0) {
      first = axis;
    }
    ++indexed;
    block = static_cast<std::vector<int64_t>>(codes.shape());
  }
  if (indexed == 0) {
    // Nothing is taken along an axis, so the answer is the payload itself.
    return tpx::ops::clone(payload, std::nullopt);
  }
  if (!payload.is_contiguous()) {
    payload = tpx::ops::contiguous(payload);
  }
  const int64_t entries = payload.numel();
  // The walk addresses elements through signed words, so it cannot reach past
  // the word it counts with.
  TP_CHECK(
      entries <= std::numeric_limits<int32_t>::max(),
      "Vulkan index: the walk holds more than two billion elements");

  // The terms of a named axis are laid out over the block the codes broadcast
  // to; the axes left whole hold one lane per address and stand outside it.
  // A block with no dimension of its own is what a tuple of single numbers
  // leaves, and those axes drop out of the answer.
  std::vector<int64_t> layout;
  layout.reserve(static_cast<size_t>(rank));
  for (int64_t axis = 0; axis < first; ++axis) {
    layout.push_back(1);
  }
  layout.insert(layout.end(), block.begin(), block.end());
  for (int64_t axis = first + indexed; axis < rank; ++axis) {
    layout.push_back(1);
  }
  std::vector<int64_t> out_sizes =
      static_cast<std::vector<int64_t>>(payload.shape());
  out_sizes.erase(
      out_sizes.begin() + first, out_sizes.begin() + first + indexed);
  out_sizes.insert(
      out_sizes.begin() + first, block.begin(), block.end());

  // The block the codes broadcast to can be wider than the axes it names, so
  // the addresses carry the rank of the answer rather than that of the payload.
  // A leading axis keeps its place; an axis after the block follows the block.
  const int64_t width = static_cast<int64_t>(layout.size());
  auto layout_slot = [first, indexed, &block](int64_t axis) {
    if (axis < first) {
      return axis;
    }
    if (axis >= first + indexed) {
      return axis - indexed + static_cast<int64_t>(block.size());
    }
    return axis;
  };

  Tensor addresses;
  for (int64_t axis = 0; axis < rank; ++axis) {
    const int64_t size = payload.size(axis);
    const int64_t stride = payload.strides()[static_cast<size_t>(axis)];
    Tensor term;
    if (axis >= first && axis < first + indexed) {
      term = lists[static_cast<size_t>(axis)].reshape(layout);
      // A code below zero counts back from the end of the axis it names.
      term = tpx::ops::where(
          tpx::ops::lt(term, Scalar(0)),
          tpx::ops::add(term, Scalar(size)),
          term);
    } else {
      std::vector<int64_t> shape(
          static_cast<size_t>(width), 1);
      shape[static_cast<size_t>(layout_slot(axis))] = size;
      term = tpx::ops::arange(
                   Scalar(0),
                   Scalar(size),
                   Scalar(1),
                   DType::Int64,
                   payload.device())
                   .reshape(shape);
    }
    if (stride != 1) {
      term = tpx::ops::mul(term, Scalar(stride));
    }
    addresses =
        addresses.defined() ? tpx::ops::add(addresses, term) : std::move(term);
  }
  // The addresses broadcast to one lane per answer element as they are summed;
  // the lookup hands them back in the shape the tuple names.
  return tpx::ops::take(payload, addresses).reshape(out_sizes);
}

// The mask a tuple carries when it holds exactly one and that mask lines up
// with the leading axes of the payload, brought to the payload's own shape.
// Nothing is returned for a tuple of several indices or one whose index holds
// counts rather than lanes.
std::optional<Tensor> lone_flag_mask(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices) {
  std::optional<Tensor> found;
  int64_t consumed = 0;
  for (const auto& entry : indices) {
    if (!entry.has_value() || !entry->defined()) {
      // An axis left whole still takes a place in the tuple, so the mask that
      // follows it names the axis after that place.
      if (!found.has_value()) {
        ++consumed;
      }
      continue;
    }
    if (found.has_value()) {
      return std::nullopt;
    }
    const Tensor& mask = *entry;
    if (mask.dtype() != DType::Bool && mask.dtype() != DType::UInt8) {
      return std::nullopt;
    }
    // A mask with no axis of its own opens a dimension rather than naming the
    // lanes of one, which no walk of this payload answers.
    TP_CHECK(
        mask.dim() > 0,
        "Vulkan index_put_: a mask has to name the lanes of an axis");
    for (int64_t axis = 0; axis < mask.dim(); ++axis) {
      TP_CHECK(
          consumed + axis < self.dim() &&
              mask.size(axis) == self.size(consumed + axis),
          "Vulkan index_put_: the shape of the mask does not match the "
          "tensor it writes");
    }
    consumed += mask.dim();
    found = mask;
  }
  if (!found.has_value()) {
    return std::nullopt;
  }
  Tensor flags = *found;
  if (flags.device() != self.device()) {
    flags = flags.to(self.device());
  }
  if (flags.dtype() != DType::Bool) {
    flags = tpx::ops::ne(flags, Scalar(0));
  }
  // The axes the mask does not name are held one lane deep, so the write reads
  // every lane the payload holds under each of its own.
  std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(flags.shape());
  shape.insert(shape.end(), static_cast<size_t>(self.dim() - consumed), 1);
  return flags.reshape(shape);
}

// The write that opens the lanes one mask selects.  A lone number is laid in
// every lane the mask opens, and a payload is spread over them in the order the
// mask walks the lanes, which is the order the compaction reads them.  Both
// forms keep to the device, so no step of the write waits on the queue; the
// spread is answered for the element type that travels as a fraction.
Tensor& mask_write_inplace(
    Tensor& self,
    const Tensor& mask,
    const Tensor& values,
    bool accumulate) {
  TP_CHECK(
      values.dtype() == self.dtype(),
      "Index put requires the source and destination dtypes match");
  if (values.numel() == 1) {
    // A number that stayed on the host costs one lane to bring along.
    const Tensor filler =
        values.device() == self.device() ? values : values.to(self.device());
    // The lanes the mask opens take the number, the rest keep what they held;
    // adding hands the opened lanes the sum of the pair instead.
    const Tensor opened = accumulate ? tpx::ops::add(self, filler) : filler;
    self.copy_(tpx::ops::where(mask, opened, self));
    return self;
  }
  // A payload that arrived from elsewhere is left where it is, so the spread
  // reports the pair of devices rather than copying through the host.
  if (accumulate) {
    // The lanes the mask closes hold nothing, so the sum leaves them alone.
    self.copy_(tpx::ops::add(
        self,
        tpx::ops::masked_scatter(
            tpx::ops::zeros_like(self, DType::Undefined, self.device(), false),
            mask,
            values)));
    return self;
  }
  self.copy_(tpx::ops::masked_scatter(self, mask, values));
  return self;
}

} // namespace

Tensor index_tensor_kernel(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices) {
  const std::optional<int64_t> axis = lone_code_axis(indices);
  if (!axis.has_value()) {
    // The tuple names more than a row of one axis: masks, several lists, or
    // nothing at all.  The walk reads it.
    return advanced_index_read(self, indices);
  }
  const Tensor codes = *indices[static_cast<size_t>(*axis)];
  const std::vector<int64_t> out_sizes = indexed_shape(self, *axis, codes);
  if (codes.numel() == 0) {
    // A list of no codes names no row, so the answer holds no element.
    return tpx::ops::empty(out_sizes, self.dtype(), self.device());
  }
  // A code below zero counts back from the end of the axis it names, the way
  // the host and the walk below read it; the count is settled on the device,
  // so no step of it waits on the queue.  A code past the end still names no
  // row, and the row lookup answers that with zeros.
  const Tensor wrapped = tpx::ops::where(
      tpx::ops::lt(codes, Scalar(0)),
      tpx::ops::add(codes, Scalar(self.size(*axis))),
      codes);
  // One code per row, in the order the codes list them; the codes' shape then
  // splices back onto the axis they walked.
  Tensor picked = tpx::ops::index_select(
      self, *axis, wrapped.reshape({wrapped.numel()}));
  return picked.reshape(out_sizes);
}

Tensor& index_put_impl__kernel(
    Tensor& self,
    const std::vector<std::optional<Tensor>>& indices,
    const Tensor& values,
    bool accumulate,
    bool unsafe) {
  (void)unsafe;
  if (const auto mask = lone_flag_mask(self, indices)) {
    return mask_write_inplace(self, *mask, values, accumulate);
  }
  const int64_t axis = checked_code_axis(self, indices, "index_put_");
  if (axis < 0) {
    // The whole payload is named, so the write is a plain transfer; adding
    // hands the whole payload to the elementwise sum.
    if (accumulate) {
      tpx::ops::add_(self, values, 1.0);
    } else {
      self.copy_(values);
    }
    return self;
  }
  const Tensor codes = *indices[static_cast<size_t>(axis)];
  if (codes.numel() == 0) {
    return self;
  }
  std::vector<int64_t> source_sizes(
      static_cast<std::vector<int64_t>>(self.shape()));
  source_sizes[static_cast<size_t>(axis)] = codes.numel();
  // A lone host scalar is the one value shape that costs nothing to bring
  // along; a payload that arrived from elsewhere is left where it is, so the
  // scatter reports the pair of devices rather than copying through the host.
  Tensor source = values;
  if (values.device() != self.device() && values.numel() == 1 &&
      values.dim() == 0) {
    source = values.to(self.device());
  }
  if (static_cast<std::vector<int64_t>>(source.shape()) != source_sizes) {
    // A narrower source is read once per row it lands in, so the rows it
    // repeats are written out before the scatter walks them.
    source = tpx::ops::clone(tpx::ops::expand(source, source_sizes, false));
  }
  if (accumulate) {
    // Several codes may name one row; the walk adds those rows one after
    // another instead of letting the last of them stand alone.
    index_add_rows_inplace(
        self, axis, codes.reshape({codes.numel()}), source);
    return self;
  }
  index_copy_rows_inplace(
      self, axis, codes.reshape({codes.numel()}), source);
  return self;
}

/*
 * A tally of how often each value occurs.  The input is a list of
 * non-negative whole numbers and the answer holds one count per value, from
 * zero up to the largest one, or further when the caller asks for at least
 * that many bins.  A weighted tally adds the weight of each entry instead of
 * one.
 */
Tensor bincount_kernel(
    const Tensor& self,
    const std::optional<Tensor>& weights_opt,
    int64_t minlength) {
  TP_CHECK(minlength >= 0, "minlength should be >= 0");
  TP_CHECK(
      self.dtype() == DType::Int32 || self.dtype() == DType::Int64,
      "Vulkan bincount: the input must be an Int32 or Int64 tensor");
  TP_CHECK(
      self.dim() == 1,
      "bincount only supports 1-d non-negative integral inputs.");
  const Tensor weights = weights_opt.value_or(Tensor());
  if (self.numel() == 0) {
    return Tensor::zeros({minlength}, DType::Int64, self.device());
  }

  // The answer's length depends on the largest value, so it is settled before
  // the tally runs.  A negative value names no bin at all.
  const int64_t lowest = self.min().item().to<int64_t>();
  const int64_t highest = self.max().item().to<int64_t>();
  TP_CHECK(
      lowest >= 0,
      "bincount only supports 1-d non-negative integral inputs.");
  TP_CHECK(
      highest < std::numeric_limits<int64_t>::max(),
      "maximum value of input overflowed");
  const int64_t bins = std::max(highest + 1, minlength);
  TP_CHECK(
      bins <= std::numeric_limits<int32_t>::max(),
      "Vulkan bincount: more bins than a word can address");

  if (weights.defined()) {
    TP_CHECK(
        weights.dim() == 1 && weights.size(0) == self.numel(),
        "weights should be 1-d and have the same length as input");
    TP_CHECK(
        weights.dtype() == DType::Float32,
        "Vulkan bincount: the weights must be Float32");
    return Tensor::zeros({bins}, DType::Float32, self.device())
        .scatter_add(0, self, weights);
  }
  // The tally accumulates in single precision, which counts every whole
  // number up to the point a word loses its unit, and widens afterwards.
  const Tensor ones =
      ones_kernel({self.numel()}, DType::Float32, self.device(), false);
  return Tensor::zeros({bins}, DType::Float32, self.device())
      .scatter_add(0, self, ones)
      .to(DType::Int64);
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, IndexingKernels) {
  m.impl("embedding", &tensorplay::vulkan::ops::embedding_kernel);
  m.impl(
      "embedding_dense_backward",
      &tensorplay::vulkan::ops::embedding_dense_backward_kernel);
  m.impl("index_select", &tensorplay::vulkan::ops::index_select_kernel);
  m.impl("take", &tensorplay::vulkan::ops::take_kernel);
  m.impl("bincount", &tensorplay::vulkan::ops::bincount_kernel);
  m.impl("index.Tensor", &tensorplay::vulkan::ops::index_tensor_kernel);
  m.impl(
      "_index_put_impl_",
      &tensorplay::vulkan::ops::index_put_impl__kernel);
  m.impl("gather", &tensorplay::vulkan::ops::gather_kernel);
  m.impl("index_copy_", &tensorplay::vulkan::ops::index_copy__kernel);
  m.impl("index_copy", &tensorplay::vulkan::ops::index_copy_kernel);
  m.impl("index_add_", &tensorplay::vulkan::ops::index_add__kernel);
  m.impl("index_add", &tensorplay::vulkan::ops::index_add_kernel);
  m.impl(
      "index_fill_.Scalar",
      &tensorplay::vulkan::ops::index_fill_scalar__kernel);
  m.impl(
      "index_fill.Scalar",
      &tensorplay::vulkan::ops::index_fill_scalar_kernel);
  m.impl(
      "index_fill_.Tensor",
      &tensorplay::vulkan::ops::index_fill_tensor__kernel);
  m.impl(
      "index_fill.Tensor",
      &tensorplay::vulkan::ops::index_fill_tensor_kernel);
  m.impl("scatter.value", &tensorplay::vulkan::ops::scatter_value_kernel);
  m.impl(
      "scatter_.value",
      &tensorplay::vulkan::ops::scatter_value_inplace_kernel);
  m.impl("scatter.src", &tensorplay::vulkan::ops::scatter_src_kernel);
  m.impl(
      "scatter_.src",
      &tensorplay::vulkan::ops::scatter_src_inplace_kernel);
  m.impl("scatter_add", &tensorplay::vulkan::ops::scatter_add_kernel);
  m.impl(
      "scatter_add_",
      &tensorplay::vulkan::ops::scatter_add_inplace_kernel);
  m.impl(
      "scatter_reduce",
      &tensorplay::vulkan::ops::scatter_reduce_kernel);
  m.impl(
      "scatter_reduce_.two",
      &tensorplay::vulkan::ops::scatter_reduce_inplace_kernel);
}

#endif /* USE_VULKAN */
