#ifdef USE_VULKAN

#include "Blocks.h"
#include "Common.h"
#include "Convert.h"
#include "Factory.h"
#include "Utils.h"

#include <Utils.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <vector>

namespace tensorplay {
namespace vulkan {
namespace ops {

// Defined in View.cpp; materializes a strided view into a dense payload.
// Buffer-stored inputs use the linear gather path.
Tensor materialize_view(
    const Tensor& self,
    const std::vector<int64_t>& out_sizes,
    const std::vector<int64_t>& out_strides,
    int64_t storage_offset,
    std::optional<api::StorageType> destination = std::nullopt);

// Defined in Factory.cpp; materializes a host-filled 1-D payload.  The
// triangular masks below use Int32 index tensors, the widest integer dtype
// the linear path stores.
Tensor arange_start_step_kernel(
    const Scalar& start,
    const Scalar& end,
    const Scalar& step,
    DType dtype,
    std::optional<Device> device);

// Defined in BinaryOp.cpp / Comparison.cpp / Where.cpp.  The triangular mask
// is a broadcast difference compared against the diagonal offset, then
// selects through the three-operand where kernel.
Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor ge_scalar_kernel(const Tensor& self, const Scalar& other);
Tensor le_scalar_kernel(const Tensor& self, const Scalar& other);
Tensor where_kernel(
    const Tensor& condition,
    const Tensor& self,
    const Tensor& other);

// Defined in Misc.cpp; reverses the flagged axes.  rot90 composes this with
// the transpose kernel below.
Tensor flip_kernel(const Tensor& self, const std::vector<int64_t>& dims);

// Defined in Reduction.cpp; totals every lane of a payload into one.
Tensor sum_kernel(const Tensor& self, DType dtype);

// Defined in BinaryOp.cpp; copies a texture payload into a dense buffer.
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

// Defined in Indexing.cpp; writes each source row into the destination row the
// matching index entry names.
Tensor& index_copy__kernel(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source);

namespace {

//
// Shape ops on Vulkan tensors.  The backend owns GPU resources but not
// stride bookkeeping (the ordinary TensorImpl does), so metadata-style ops
// (transpose/permute/unsqueeze/squeeze) materialize a payload with the new
// shape by streaming through the linear host-order representation, and
// data-movement ops (slice/select/cat) gather elements in a shader.
//

Tensor repack_with_sizes(
    const Tensor& self,
    const std::vector<int64_t>& new_sizes) {
  return reshape_kernel(self, new_sizes);
}


namespace {

// Materializes a tensor's shape into a plain sizes vector.  The shape
// accessor returns a value object, so the copy must be taken once instead
// of reaching through repeated temporaries.
std::vector<int64_t> shape_vector(const Tensor& t) {
  const Size shape = t.shape();
  return std::vector<int64_t>(shape.begin(), shape.end());
}

// Sizes of `self` after the prepadded-axis permutation `perm` (out axis k
// reads in axis perm[k]).
std::vector<int64_t> permuted_sizes(
    const Tensor& self,
    const ivec4& perm) {
  const std::vector<int64_t> in_sizes = shape_vector(self);
  std::vector<int64_t> padded(4, 1);
  const int64_t offset = 4 - static_cast<int64_t>(in_sizes.size());
  for (size_t i = 0; i < in_sizes.size(); ++i) {
    padded[static_cast<size_t>(offset + static_cast<int64_t>(i))] = in_sizes[i];
  }

  std::vector<int64_t> out_padded(4, 1);
  for (int64_t k = 0; k < 4; ++k) {
    out_padded[static_cast<size_t>(k)] =
        padded[static_cast<size_t>(perm[static_cast<size_t>(k)])];
  }

  // Collapse the prepadded leading axes that the input rank did not have.
  const int64_t extra = 4 - static_cast<int64_t>(in_sizes.size());
  return std::vector<int64_t>(
      out_padded.begin() + extra, out_padded.end());
}

} // namespace

} // namespace

// Permutes a texture-backed tensor through the dedicated gather shader:
// the output invocation reconstructs its logical coordinates, permutes them
// back to input coordinates, and fetches one element per channel lane, so
// payload reordering happens on the GPU without a host round-trip.
Tensor permute_with_dims(const Tensor& self, const ivec4& perm) {
  api::Context* const context = api::context();

  // A view has no payload of its own, so the reorder below reads one laid out
  // densely first; the walk that gathers it also picks up a broadcast or a
  // sliced extent, which a stride-renaming alone could not.
  const Tensor source = dense_payload_of_view(self);
  api::vTensor v_input = convert(source);

  // Permute over a linear payload is a stride-permuted view: output axis
  // k reads input slot perm[base + k], whose logical dim is that slot
  // minus the prepadded base.  Materializing through the strided gather
  // reorders the elements into a dense buffer in one pass.
  if (v_input.storage_type() == api::StorageType::BUFFER) {
    const int64_t ndim = source.dim();
    const int64_t base = 4 - ndim;
    std::vector<int64_t> out_strides;
    out_strides.reserve(static_cast<size_t>(ndim));
    for (int64_t k = 0; k < ndim; ++k) {
      const int64_t in_slot =
          perm[static_cast<size_t>(base + static_cast<int64_t>(k))];
      out_strides.push_back(
          source.stride(static_cast<size_t>(in_slot - base)));
    }
    const int64_t offset = source.unsafeGetTensorImpl()->storage_offset();
    return materialize_view(
        source, permuted_sizes(source, perm), out_strides, offset);
  }

  // The reorder below samples and writes texels, so the result keeps the image
  // form even where an unasked allocation would choose words.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, permuted_sizes(source, perm),
      source.dtype());

  // Prepadded {d0, d1, d2, d3} logical sizes, d0 = batch, d1 = channel.
  auto prepadded = [](const std::vector<int64_t>& sizes) {
    std::vector<int64_t> padded(4, 1);
    const int64_t offset = 4 - static_cast<int64_t>(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
      padded[static_cast<size_t>(offset + static_cast<int64_t>(i))] = sizes[i];
    }
    return padded;
  };

  const std::vector<int64_t> in_logical = prepadded(shape_vector(source));
  const std::vector<int64_t> out_logical =
      prepadded(permuted_sizes(source, perm));

  const struct PermuteBlock final {
    ivec4 in_logical;
    ivec4 out_logical;
    ivec4 perm;
    int in_c_depth;
    int out_c_depth;
  } block{
      // The shader reads the prepadded axes in natural {d0, d1, d2, d3}
      // order, so the block is built directly rather than through the
      // right-aligned WHCN helper (which would reverse the vector).
      ivec4(
          static_cast<int32_t>(in_logical[0]),
          static_cast<int32_t>(in_logical[1]),
          static_cast<int32_t>(in_logical[2]),
          static_cast<int32_t>(in_logical[3])),
      ivec4(
          static_cast<int32_t>(out_logical[0]),
          static_cast<int32_t>(out_logical[1]),
          static_cast<int32_t>(out_logical[2]),
          static_cast<int32_t>(out_logical[3])),
      perm,
      c_depth_of(in_logical),
      c_depth_of(out_logical),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  context->submit_compute_job(
      kernel_for("permute", source.dtype()),
      pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor transpose_kernel(const Tensor& self, int64_t dim0, int64_t dim1) {
  const int64_t ndim = self.dim();
  dim0 = dim0 < 0 ? dim0 + ndim : dim0;
  dim1 = dim1 < 0 ? dim1 + ndim : dim1;
  TP_CHECK(
      dim0 >= 0 && dim0 < ndim && dim1 >= 0 && dim1 < ndim,
      "Vulkan transpose: dim out of range");

  if (dim0 == dim1) {
    return self;
  }

  // A matrix's transpose renames the two axes of a payload that a stride map
  // already describes, so the storage stays put and only the TensorImpl moves:
  // sizes (r, c) with strides (c, 1) become sizes (c, r) with strides (1, c).
  // A product that wants the reduction along the other axis gathers straight
  // out of that storage, which is what lets a weight a model hands over
  // transposed keep one packed form for its whole life instead of being copied
  // and re-gathered on every call.  Higher ranks and operands that are
  // themselves views have no such reader yet, so they keep the permute walk.
  if (ndim == 2 && self.is_contiguous() &&
      self.unsafeGetTensorImpl()->storage_offset() == 0) {
    const std::vector<int64_t> sizes{self.size(1), self.size(0)};
    const std::vector<int64_t> strides{self.stride(1), self.stride(0)};
    Tensor out(
        self.unsafeGetTensorImpl()->storage(),
        sizes,
        strides,
        self.dtype(),
        /*storage_offset=*/0);
    out.unsafeGetTensorImpl()->share_version_counter(
        *self.unsafeGetTensorImpl());
    return out;
  }

  // A swap of innermost-first axes k0 = ndim-1-dim0, k1 = ndim-1-dim1
  // becomes a swap of prepadded axes p0 = 4-(k0+1), p1 = 4-(k1+1).
  std::vector<int64_t> perm{0, 1, 2, 3};
  std::swap(
      perm[static_cast<size_t>(3 - (ndim - 1 - dim0))],
      perm[static_cast<size_t>(3 - (ndim - 1 - dim1))]);

  return permute_with_dims(
      self,
      ivec4(
          static_cast<int32_t>(perm[0]),
          static_cast<int32_t>(perm[1]),
          static_cast<int32_t>(perm[2]),
          static_cast<int32_t>(perm[3])));
}

Tensor permute_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
  const int64_t ndim = self.dim();
  TP_CHECK(
      static_cast<int64_t>(dims.size()) == ndim,
      "Vulkan permute: number of dims does not match tensor rank");

  std::set<int64_t> unique(dims.begin(), dims.end());
  TP_CHECK(
      static_cast<int64_t>(unique.size()) == ndim,
      "Vulkan permute: repeated dim in the permutation");

  std::vector<int64_t> new_sizes;
  new_sizes.reserve(dims.size());
  for (const int64_t d : dims) {
    const int64_t wrapped = d < 0 ? d + ndim : d;
    TP_CHECK(
        wrapped >= 0 && wrapped < ndim,
        "Vulkan permute: dim out of range");
    new_sizes.push_back(self.size(wrapped));
  }

  // out axis k reads in axis perm[k].  Both sides are expressed in
  // prepadded d-slots: leftmost axis k lives in slot 4-ndim+k.
  std::vector<int64_t> perm(4, 0);
  for (int64_t k = 0; k < ndim; ++k) {
    int64_t wrapped = dims[static_cast<size_t>(k)];
    wrapped = wrapped < 0 ? wrapped + ndim : wrapped;
    perm[static_cast<size_t>(4 - ndim + k)] =
        static_cast<int64_t>(4 - ndim + wrapped);
  }

  return permute_with_dims(
      self,
      ivec4(
          static_cast<int32_t>(perm[0]),
          static_cast<int32_t>(perm[1]),
          static_cast<int32_t>(perm[2]),
          static_cast<int32_t>(perm[3])));
}

Tensor t_kernel(const Tensor& self) {
  TP_CHECK(
      self.dim() <= 2,
      "Vulkan t() expects a tensor with <= 2 dimensions");
  if (self.dim() < 2) {
    return self;
  }
  return transpose_kernel(self, 0, 1);
}

Tensor squeeze_dim_kernel(const Tensor& self, int64_t dim) {
  const int64_t ndim = self.dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(dim >= 0 && dim < ndim, "Vulkan squeeze: dim out of range");
  if (self.size(dim) != 1) {
    // Non-singleton dims return an equivalent tensor.
    return self;
  }

  std::vector<int64_t> new_sizes = shape_vector(self);
  new_sizes.erase(new_sizes.begin() + dim);

  return repack_with_sizes(self, new_sizes);
}

Tensor unsqueeze_kernel(const Tensor& self, int64_t dim) {
  const int64_t ndim = self.dim();
  dim = dim < 0 ? dim + ndim + 1 : dim;
  TP_CHECK(
      dim >= 0 && dim <= ndim, "Vulkan unsqueeze: dim out of range");

  std::vector<int64_t> new_sizes = shape_vector(self);
  new_sizes.insert(new_sizes.begin() + dim, 1);

  return repack_with_sizes(self, new_sizes);
}

Tensor slice_kernel(
    const Tensor& self,
    int64_t dim,
    std::optional<int64_t> start,
    std::optional<int64_t> end,
    int64_t step) {
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
          self.dtype() == DType::Int32 || self.dtype() == DType::Int64,
      "Vulkan slice supports Float32, Float16, Int32 and Int64 tensors only");
  TP_CHECK(
      self.dim() >= 1 && self.dim() <= 4,
      "Vulkan slice supports 1d to 4d tensors");
  TP_CHECK(step > 0, "Vulkan slice: step must be positive");

  const int64_t ndim = self.dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(dim >= 0 && dim < ndim, "Vulkan slice: dim out of range");

  const int64_t length = self.size(dim);
  const int64_t s = start.value_or(0) < 0
      ? start.value_or(0) + length
      : start.value_or(0);
  const int64_t e = end.value_or(length) < 0
      ? end.value_or(length) + length
      : end.value_or(length);
  const int64_t clamped_start = std::clamp<int64_t>(s, 0, length);
  const int64_t clamped_end = std::clamp<int64_t>(e, 0, length);

  const int64_t out_len =
      (clamped_end - clamped_start + step - 1) / step;

  std::vector<int64_t> new_sizes = shape_vector(self);
  new_sizes[static_cast<size_t>(dim)] = out_len;

  api::Context* const context = api::context();

  api::vTensor v_input = convert(self);

  if (v_input.storage_type() == api::StorageType::BUFFER) {
    // A linear payload must be sliced through the strided-view gather,
    // whether the dense result lands in buffer or image storage: the
    // sliced axis keeps out_len elements and its stride is scaled by the
    // step, while the storage offset advances by clamped_start elements along
    // that axis.  A code wider than a word has no image to be sliced into, so
    // this is the only route it takes, and the gather moves each of its
    // elements as the pair of words it is.
    const std::vector<int64_t> self_strides = self.strides();
    std::vector<int64_t> out_strides(
        self_strides.begin(), self_strides.end());
    out_strides[static_cast<size_t>(dim)] *= step;
    const int64_t offset =
        self.unsafeGetTensorImpl()->storage_offset() +
        clamped_start * self_strides[static_cast<size_t>(dim)];
    return materialize_view(self, new_sizes, out_strides, offset);
  }

  // The walk below samples texels and writes texels, so the result is reserved
  // as an image even for a shape an unasked allocation would keep in words.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, new_sizes, self.dtype());

  const struct SliceBlock final {
    ivec4 out_sizes;
    int axis;
    int start;
    int step;
    int removed;
    int in_c_depth;
    int out_c_depth;
  } block{
      make_whcn_ivec4(v_output.sizes()),
      static_cast<int32_t>(ndim - 1 - dim),
      static_cast<int32_t>(clamped_start),
      static_cast<int32_t>(step),
      0,
      c_depth_of(v_input.sizes()),
      c_depth_of(v_output.sizes()),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  const api::ShaderInfo shader = self.dtype() == DType::Int32
      ? VK_KERNEL(slice_int32)
      : kernel_for("slice", self.dtype());
  context->submit_compute_job(
      shader, pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor select_kernel(const Tensor& self, int64_t dim, int64_t index) {
  // A selection is a slice with one axis removed, so it reads the texel planes
  // in the width the payload was written in: single precision on a float texel,
  // signed words on a count, and a strided line of pairs for a code wider than
  // a word, which never has an image form.
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
          self.dtype() == DType::Int32 || self.dtype() == DType::Int64,
      "Vulkan select supports Float32, Float16, Int32 and Int64 tensors only");
  TP_CHECK(
      self.dim() >= 1 && self.dim() <= 4,
      "Vulkan select supports 1d to 4d tensors");

  const int64_t ndim = self.dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(dim >= 0 && dim < ndim, "Vulkan select: dim out of range");

  const int64_t length = self.size(dim);
  TP_CHECK(
      index >= -length && index < length,
      "Vulkan select: index out of range");
  if (index < 0) {
    index += length;
  }

  std::vector<int64_t> new_sizes = shape_vector(self);
  new_sizes.erase(new_sizes.begin() + dim);

  api::Context* const context = api::context();

  api::vTensor v_input = convert(self);

  if (v_input.storage_type() == api::StorageType::BUFFER) {
    // Select over a linear payload is a strided view: the selected axis is
    // dropped from the output strides and the storage offset advances by
    // index elements along it.
    const std::vector<int64_t> self_strides = self.strides();
    std::vector<int64_t> out_strides(
        self_strides.begin(), self_strides.end());
    out_strides.erase(out_strides.begin() + dim);
    const int64_t offset =
        self.unsafeGetTensorImpl()->storage_offset() +
        index * self_strides[static_cast<size_t>(dim)];
    return materialize_view(self, new_sizes, out_strides, offset);
  }

  // As with a slice: the walk samples and writes texels, so the result keeps
  // the image form even where an unasked allocation would choose words.
  api::vTensor v_output = allocate_output(
      context, api::StorageType::TEXTURE_3D, new_sizes, self.dtype());

  const struct SliceBlock final {
    ivec4 out_sizes;
    int axis;
    int start;
    int step;
    int removed;
    int in_c_depth;
    int out_c_depth;
  } block{
      make_whcn_ivec4(v_output.sizes()),
      static_cast<int32_t>(ndim - 1 - dim),
      static_cast<int32_t>(index),
      1,
      1,
      c_depth_of(v_input.sizes()),
      c_depth_of(v_output.sizes()),
  };

  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};

  // A selection is a slice with one axis removed, so it reads the texel planes
  // in the width the payload itself was written in.
  const api::ShaderInfo shader = self.dtype() == DType::Int32
      ? VK_KERNEL(slice_int32)
      : kernel_for("slice", self.dtype());
  context->submit_compute_job(
      shader, pipeline_barrier, v_output.extents(),
      adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  return convert(v_output);
}

Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  TP_CHECK(!tensors.empty(), "Vulkan cat expects a non-empty tensor list");
  if (tensors.size() == 1) {
    return tensors[0].clone();
  }

  const int64_t ndim = tensors[0].dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(
      dim >= 0 && dim < ndim, "Vulkan cat: dim out of range");

  for (const Tensor& t : tensors) {
    TP_CHECK(
        t.dim() == ndim, "Vulkan cat: tensors must have the same rank");
    TP_CHECK(
        t.dtype() == tensors[0].dtype(),
        "Vulkan cat: tensors must have the same dtype");
  }

  std::vector<int64_t> new_sizes = shape_vector(tensors[0]);
  new_sizes[static_cast<size_t>(dim)] = 0;
  for (const Tensor& t : tensors) {
    new_sizes[static_cast<size_t>(dim)] += t.size(dim);
    if (&t != &tensors[0]) {
      for (int64_t d = 0; d < ndim; ++d) {
        if (d != dim) {
          TP_CHECK(
              t.size(d) == tensors[0].size(d),
              "Vulkan cat: tensor sizes must match outside the concat dim");
        }
      }
    }
  }

  // A join copies each part through a payload walk, so a part that carries
  // its elements through swapped strides is gathered once here; the shape
  // checks above stay on the operands the caller handed over because a
  // gathered part keeps the shape it was viewed with.
  std::vector<Tensor> gathered;
  gathered.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    gathered.push_back(dense_payload_of_view(t));
  }
  const std::vector<Tensor>& sources = gathered;

  api::Context* const context = api::context();

  // One dense input makes the whole result dense: the linear route pulls a
  // texel operand into words, but nothing turns a word operand into a texel
  // for the image route to sample.
  api::StorageType storage = api::StorageType::TEXTURE_3D;
  for (const Tensor& t : sources) {
    if (convert(t).storage_type() == api::StorageType::BUFFER) {
      storage = api::StorageType::BUFFER;
      break;
    }
  }
  api::vTensor v_output =
      allocate_output(context, storage, new_sizes, tensors[0].dtype());

  if (v_output.storage_type() == api::StorageType::BUFFER) {
    TP_CHECK(
        tensors[0].dtype() == DType::Float32 ||
            tensors[0].dtype() == DType::Int32 ||
            tensors[0].dtype() == DType::Int64 ||
            tensors[0].dtype() == DType::Float16,
        "Vulkan cat over buffer storage supports Float32, Int32, Int64 and "
        "Float16 only");
    TP_CHECK(
        ndim >= 1 && ndim <= 4,
        "Vulkan cat supports 1d to 4d tensors");
    const bool is_int32 = tensors[0].dtype() == DType::Int32;
    const bool is_int64 = tensors[0].dtype() == DType::Int64;
    const bool is_half = tensors[0].dtype() == DType::Float16;
    const api::ShaderInfo shader = is_int64
        ? VK_KERNEL(cat_int64_buffer_to_buffer)
        : is_int32
        ? VK_KERNEL(cat_int32_buffer_to_buffer)
        : is_half
        ? VK_KERNEL_FROM_STR("cat_buffer_to_buffer_half")
        : kernel_for("cat_buffer_to_buffer", tensors[0].dtype());

    const auto prepad = [](const std::vector<int64_t>& v) {
      std::vector<int64_t> out(4, 1);
      const int64_t offset_slots = 4 - static_cast<int64_t>(v.size());
      for (size_t i = 0; i < v.size(); ++i) {
        out[static_cast<size_t>(offset_slots + static_cast<int64_t>(i))] =
            v[i];
      }
      return out;
    };

    const std::vector<int64_t> out_pre = prepad(
        std::vector<int64_t>(v_output.sizes().begin(), v_output.sizes().end()));
    const int32_t axis = static_cast<int32_t>(ndim - 1 - dim);
    const int32_t out_c_depth =
        static_cast<int32_t>((out_pre[1] + 3) / 4);
    const int64_t new_numel = multiply_integers(new_sizes);

    // One linear dispatch per input: the shader scatters each input's
    // elements into the row-major output buffer, shifting only the
    // concatenated axis by the running offset.  Passes reuse the barrier
    // object and declare read/write on the output to serialize through the
    // barrier system, the same way the image path does.
    api::PipelineBarrier pipeline_barrier{};
    int64_t offset = 0;
    for (const Tensor& t : sources) {
      api::vTensor v_src = convert(t);
      // A small texture input has no linear buffer backing; copy it into a
      // dense buffer first so the linear cat shader can read it.
      if (v_src.storage_type() == api::StorageType::TEXTURE_3D) {
        v_src = to_buffer_storage_dispatch(context, v_src);
      }
      const std::vector<int64_t> in_pre = prepad(
          std::vector<int64_t>(v_src.sizes().begin(), v_src.sizes().end()));
      const std::vector<int64_t> in_strides =
          SizesAndStrides::compute_contiguous_strides(in_pre);

      const struct CatBufferBlock final {
        ivec4 out_sizes;
        ivec4 in_sizes;
        ivec4 in_strides;
        int32_t axis;
        int32_t offset;
        int32_t out_c_depth;
        int32_t pad; // std140 rounds the uniform block up to 64 bytes
      } block{
          ivec4(out_pre[0], out_pre[1], out_pre[2], out_pre[3]),
          ivec4(in_pre[0], in_pre[1], in_pre[2], in_pre[3]),
          ivec4(in_strides[0], in_strides[1], in_strides[2], in_strides[3]),
          axis,
          static_cast<int32_t>(offset),
          out_c_depth,
          0,
      };

      api::UniformParamsBuffer params(context, block);

      const api::utils::uvec3 grid = is_half
          // A half payload packs two lanes per word, so its passes run over
          // destination words in row-major order rather than over output
          // coordinates; each invocation then owns every lane of its word.
          ? api::utils::uvec3{
                static_cast<uint32_t>((new_numel + 1) / 2), 1u, 1u}
          : api::utils::uvec3{
                static_cast<uint32_t>(out_pre[3]),
                static_cast<uint32_t>(out_pre[2]),
                static_cast<uint32_t>(out_pre[0]) *
                    static_cast<uint32_t>(out_c_depth)};

      context->submit_compute_job(
          shader, pipeline_barrier, grid,
          is_half ? api::utils::uvec3{256u, 1u, 1u}
                  : adaptive_work_group_size(grid),
          VK_NULL_HANDLE,
          v_output.buffer(
              pipeline_barrier,
              api::PipelineStage::COMPUTE,
              api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
          v_src.buffer(
              pipeline_barrier, api::PipelineStage::COMPUTE,
              api::MemoryAccessType::READ),
          params.buffer());

      offset += t.size(dim);
    }
    return convert(v_output);
  }

  // One gather dispatch per input: the shader maps each output texel back
  // to its input coordinates in innermost-first axis order, so inputs whose
  // batch or channel slots land inside another input's texel (3d inputs
  // concatenated along the batch axis) still reach the right planes.  When
  // the channel-axis offset falls mid-texel, the four lane writes stay
  // pairwise disjoint, so the per-pass imageStore never overlaps a previous
  // pass; every pass declares READ|WRITE on the output to serialize the
  // passes through the barrier system.
  api::PipelineBarrier pipeline_barrier{};

  int64_t offset = 0;
  for (const Tensor& t : sources) {
    api::vTensor v_src = convert(t);

    const struct CatBlock final {
      ivec4 out_sizes;
      ivec4 in_sizes;
      int axis;
      int offset;
      int in_c_depth;
      int out_c_depth;
    } block{
        make_whcn_ivec4(v_output.sizes()),
        make_whcn_ivec4(v_src.sizes()),
        static_cast<int32_t>(ndim - 1 - dim),
        static_cast<int32_t>(offset),
        c_depth_of(v_src.sizes()),
        c_depth_of(v_output.sizes()),
    };

    api::UniformParamsBuffer params(context, block);

    context->submit_compute_job(
        kernel_for("cat", tensors[0].dtype()),
        pipeline_barrier, v_output.extents(),
        adaptive_work_group_size(v_output.extents()), VK_NULL_HANDLE,
        v_output.image(
            pipeline_barrier,
            api::PipelineStage::COMPUTE,
            api::MemoryAccessType::READ | api::MemoryAccessType::WRITE),
        v_src.image(pipeline_barrier, api::PipelineStage::COMPUTE),
        params.buffer());

    offset += t.size(dim);
  }

  return convert(v_output);
}

Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  TP_CHECK(!tensors.empty(), "Vulkan stack expects a non-empty tensor list");

  const int64_t ndim = tensors[0].dim();
  dim = dim < 0 ? dim + ndim + 1 : dim;
  TP_CHECK(
      dim >= 0 && dim <= ndim, "Vulkan stack: dim out of range");
  TP_CHECK(
      ndim + 1 <= 4,
      "Vulkan stack: result would exceed the 4d backend limit");

  std::vector<Tensor> unsqueezed;
  unsqueezed.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    unsqueezed.push_back(unsqueeze_kernel(t, dim));
  }
  return cat_kernel(unsqueezed, dim);
}

/*
 * Tiling via repeated concatenation, one output axis at a time.  The
 * source is padded to the repeat rank with leading singleton axes first;
 * short repeat lists are promoted with leading ones by the tile() entry,
 * matching the public tiling contract.
 */
Tensor repeat_kernel(const Tensor& self, const std::vector<int64_t>& repeats) {
  TP_CHECK(
      self.dim() <= 4,
      "Vulkan repeat only supports tensors <= 4 dimensions");
  const int64_t in_ndims = self.dim();
  const int64_t out_ndims = static_cast<int64_t>(repeats.size());
  TP_CHECK(
      out_ndims >= in_ndims,
      "Number of dimensions of repeat dims can not be smaller than "
      "number of dimensions of tensor");
  const int64_t add_ndims = out_ndims - in_ndims;

  Tensor tensor_to_repeat = clone_kernel(self);
  for (int64_t i = 0; i < add_ndims; ++i) {
    tensor_to_repeat = unsqueeze_kernel(tensor_to_repeat, 0);
  }

  for (int64_t i = 0; i < out_ndims; ++i) {
    if (repeats[i] == 1) {
      continue;
    }
    TP_CHECK(repeats[i] >= 0, "Vulkan repeat: repeats must be non-negative");
    std::vector<Tensor> tensor_seq_to_concat;
    tensor_seq_to_concat.reserve(static_cast<size_t>(repeats[i]));
    for (int64_t k = 0; k < repeats[i]; ++k) {
      tensor_seq_to_concat.push_back(clone_kernel(tensor_to_repeat));
    }
    tensor_to_repeat = cat_kernel(tensor_seq_to_concat, i);
  }
  return tensor_to_repeat;
}

Tensor tile_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
  const int64_t size_diff = self.dim() - static_cast<int64_t>(dims.size());
  if (size_diff > 0) {
    std::vector<int64_t> new_repeats(static_cast<size_t>(size_diff), 1);
    new_repeats.insert(new_repeats.end(), dims.begin(), dims.end());
    return repeat_kernel(self, new_repeats);
  }
  return repeat_kernel(self, dims);
}

namespace {

int64_t wrap_dim_checked(int64_t dim, int64_t ndim) {
  const int64_t min = -ndim;
  const int64_t max = ndim - 1;
  TP_CHECK(
      dim >= min && dim <= max,
      "Dimension out of range (expected to be in range of [", min, ", ",
      max, "], but got ", dim, ")");
  return dim < 0 ? dim + ndim : dim;
}

} // namespace

/*
 * A constant pad leaves the payload where it sits and frames it: a negative
 * count crops that end of its axis, a positive one joins a slab of the fill
 * value.  Every slab joins through the concat walk, which copies both of its
 * inputs, so a padded result is never written through a view.  The cost is one
 * full copy per joined slab, which is why a pad of a single axis and a single
 * side costs one pass.
 */
Tensor constant_pad_nd_kernel(
    const Tensor& self,
    const std::vector<int64_t>& pad,
    const Scalar& value) {
  TP_CHECK(
      pad.size() % 2 == 0,
      "Vulkan pad: the pad list must be pairs of counts, got ", pad.size());
  const int64_t axes = self.dim();
  const int64_t padded = static_cast<int64_t>(pad.size()) / 2;
  TP_CHECK(
      axes >= 1 && axes <= 4, "Vulkan pad supports 1d to 4d tensors");
  TP_CHECK(
      padded <= axes,
      "Vulkan pad: the pad list covers ", pad.size(), " ends but the tensor "
      "has ", axes, " axes");
  // The list counts from the last axis inwards, so axis a reads the pair at
  // 2 * (axes - a - 1).
  for (int64_t axis = axes - padded; axis < axes; ++axis) {
    const int64_t at = 2 * (axes - axis - 1);
    TP_CHECK(
        self.size(axis) + pad[at] + pad[at + 1] >= 0,
        "Vulkan pad: axis ", axis, " of size ", self.size(axis),
        " cannot take ", pad[at], " and ", pad[at + 1]);
  }

  Tensor drawn = self;
  for (int64_t axis = axes - padded; axis < axes; ++axis) {
    const int64_t at = 2 * (axes - axis - 1);
    if (pad[at] < 0) {
      drawn = drawn.slice(axis, -pad[at], drawn.size(axis));
    }
    if (pad[at + 1] < 0) {
      drawn = drawn.slice(axis, 0, drawn.size(axis) + pad[at + 1]);
    }
  }
  if (std::none_of(pad.begin(), pad.end(), [](int64_t count) {
        return count > 0;
      })) {
    return drawn.clone();
  }
  // The concat walk reads dense payloads, so the cropped view is laid out
  // before any slab joins it.
  drawn = drawn.clone();
  const auto slab = [&drawn, &value, &self](int64_t axis, int64_t count) {
    std::vector<int64_t> frame = shape_vector(drawn);
    frame[static_cast<size_t>(axis)] = count;
    return full_kernel(
        frame, value, self.dtype(), self.device(), false);
  };
  for (int64_t axis = axes - padded; axis < axes; ++axis) {
    const int64_t at = 2 * (axes - axis - 1);
    if (pad[at] > 0) {
      drawn = cat_kernel({slab(axis, pad[at]), drawn}, axis);
    }
    if (pad[at + 1] > 0) {
      drawn = cat_kernel({drawn, slab(axis, pad[at + 1])}, axis);
    }
  }
  return drawn;
}

/*
 * Chunking is repeated slicing; unbinding is repeated selection.  Both ride
 * the strided-view materialization the slice/select entries own.
 */
std::vector<Tensor> split_sizes_kernel(
    const Tensor& self,
    const std::vector<int64_t>& split_sizes,
    int64_t dim) {
  TP_CHECK(
      self.dim() > 0, "split expects at least a 1-dimensional tensor");
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t dim_size = self.size(dim);

  std::vector<Tensor> result;
  result.reserve(split_sizes.size());
  int64_t start_idx = 0;
  for (const int64_t length : split_sizes) {
    TP_CHECK(
        length >= 0,
        "split_with_sizes expects split_sizes have only non-negative entries");
    result.push_back(slice_kernel(self, dim, start_idx, start_idx + length, 1));
    start_idx += length;
  }
  TP_CHECK(
      start_idx == dim_size,
      "split_with_sizes expects split_sizes to sum exactly to the input "
      "tensor's size at dimension ", dim);
  return result;
}

std::vector<Tensor> split_kernel(
    const Tensor& self,
    int64_t split_size,
    int64_t dim) {
  TP_CHECK(
      self.dim() > 0, "split expects at least a 1-dimensional tensor");
  TP_CHECK(
      split_size >= 0,
      "split expects split_size be non-negative, but got split_size=",
      split_size);
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t dim_size = self.size(dim);
  TP_CHECK(
      split_size > 0 || dim_size == 0,
      "split_size can only be 0 if dimension size is 0, but got dimension "
      "size of ", dim_size);

  // split_size == 0 && dim_size == 0 yields exactly one empty split.
  int64_t num_splits = 1;
  int64_t last_split_size = 0;
  if (split_size != 0) {
    const int64_t quotient = dim_size / split_size;
    const int64_t remainder = dim_size % split_size;
    num_splits = std::max<int64_t>(quotient + (remainder != 0 ? 1 : 0), 1);
    last_split_size =
        (dim_size != 0 && remainder == 0) ? split_size : remainder;
  }
  std::vector<Tensor> result;
  result.reserve(static_cast<size_t>(num_splits));
  for (int64_t i = 0; i < num_splits; ++i) {
    const int64_t length =
        i < num_splits - 1 ? split_size : last_split_size;
    result.push_back(
        slice_kernel(self, dim, i * split_size, i * split_size + length, 1));
  }
  return result;
}

std::vector<Tensor> chunk_kernel(
    const Tensor& self,
    int64_t chunks,
    int64_t dim) {
  TP_CHECK(
      self.dim() > 0, "chunk expects at least a 1-dimensional tensor");
  TP_CHECK(chunks > 0, "chunk expects `chunks` to be greater than 0");
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t dim_size = self.size(dim);
  const int64_t split_size = (dim_size + chunks - 1) / chunks;
  std::vector<int64_t> split_sizes(
      static_cast<size_t>(chunks), split_size);
  // The tail chunk absorbs the remainder so the sizes sum to the axis.
  if (split_size > 0 && dim_size % split_size != 0) {
    split_sizes.back() = dim_size - split_size * (chunks - 1);
  } else if (split_size == 0) {
    split_sizes.back() = 0;
  }
  return split_sizes_kernel(self, split_sizes, dim);
}

std::vector<Tensor> unbind_kernel(const Tensor& self, int64_t dim) {
  TP_CHECK(
      self.dim() > 0,
      "Dimension specified as ", dim, " but tensor has no dimensions");
  dim = wrap_dim_checked(dim, self.dim());
  std::vector<Tensor> result;
  result.reserve(static_cast<size_t>(self.size(dim)));
  for (int64_t i = 0; i < self.size(dim); ++i) {
    result.push_back(select_kernel(self, dim, i));
  }
  return result;
}

/*
 * Channel regrouping is a permutation of the payload: it maps each output
 * position to a source position without combining values.  The three forms
 * differ only in how an output channel, row and column resolve their source,
 * so they share one walk over the output texels.  A three-axis operand names
 * (C, H, W) for the space forms and (N, C, L) for the regrouping form; both
 * are one implicit axis away from the four axes the walk addresses.
 */
namespace {

Tensor channel_permute_impl(
    const Tensor& self,
    int64_t factor,
    int32_t mode,
    const char* name) {
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16,
      std::string("Vulkan ") + name +
          " supports Float32 and Float16 tensors only");
  TP_CHECK(
      self.dim() <= 4,
      std::string("Vulkan ") + name + " supports up to 4d tensors");
  TP_CHECK(
      factor >= 1,
      std::string("Vulkan ") + name + " expects a positive factor");
  // The walk multiplies the factor by itself a word at a time for the space
  // forms, so the square has to stay inside that width.
  TP_CHECK(
      mode == 2 || factor <= 46340,
      std::string("Vulkan ") + name +
          ": the factor is too large for the walk");

  if (mode == 2) {
    TP_CHECK(
        self.dim() > 2,
        std::string("Vulkan ") + name +
            " expects a tensor with more than two axes");
  } else {
    TP_CHECK(
        self.dim() >= 3,
        std::string("Vulkan ") + name +
            " expects a tensor with at least three axes");
  }

  const bool adds_batch = self.dim() == 3 && mode != 2;
  const bool adds_width = self.dim() == 3 && mode == 2;
  Tensor operand = self;
  if (adds_batch) {
    operand = self.unsqueeze(0);
  } else if (adds_width) {
    operand = self.unsqueeze(-1);
  }

  std::vector<int64_t> in_sizes = shape_vector(operand);
  std::vector<int64_t> out_sizes = in_sizes;
  const int64_t channels = in_sizes[1];
  const int64_t height = in_sizes[2];
  const int64_t width = in_sizes[3];

  if (mode == 0) {
    // Channels are split into a spatial square: channel c holds the square
    // root of the factor in each of the two inner positions.
    TP_CHECK(
        channels % (factor * factor) == 0,
        std::string("Vulkan ") + name +
            ": the channel dim must be divisible by the square of the factor");
    TP_CHECK(
        height > 0 && width > 0,
        std::string("Vulkan ") + name + ": the spatial extent is empty");
    out_sizes[1] = channels / (factor * factor);
    out_sizes[2] = height * factor;
    out_sizes[3] = width * factor;
  } else if (mode == 1) {
    TP_CHECK(
        height % factor == 0 && width % factor == 0,
        std::string("Vulkan ") + name +
            ": the spatial dims must be divisible by the factor");
    TP_CHECK(
        channels <=
            std::numeric_limits<int64_t>::max() / (factor * factor),
        std::string("Vulkan ") + name + ": the channel dim is too large");
    out_sizes[1] = channels * factor * factor;
    out_sizes[2] = height / factor;
    out_sizes[3] = width / factor;
  } else {
    TP_CHECK(
        channels % factor == 0,
        std::string("Vulkan ") + name +
            ": the channel dim is not divisible by the group count");
  }

  api::Context* const context = api::context();
  // The walk samples texel coordinates, so an operand whose strides disagree
  // with the storage order is walked into a dense one first.
  const Tensor dense = dense_payload_of_view(operand);
  api::vTensor v_input = convert(dense);
  TP_CHECK(
      v_input.storage_type() == api::StorageType::TEXTURE_3D,
      std::string("Vulkan ") + name +
          ": a linear payload has no texel form for this walk");

  api::vTensor v_output =
      allocate_output(context, api::StorageType::TEXTURE_3D, out_sizes,
                      operand.dtype());
  TP_CHECK(
      v_output.storage_type() == api::StorageType::TEXTURE_3D,
      std::string("Vulkan ") + name +
          ": the answer exceeds the image extents");

  const struct PixelPermuteBlock final {
    ivec4 in_sizes;
    ivec4 out_sizes;
    int32_t in_c_depth;
    int32_t out_c_depth;
    int32_t factor;
    int32_t mode;
  } block{
      make_whcn_ivec4(v_input.sizes()),
      make_whcn_ivec4(v_output.sizes()),
      c_depth_of(v_input.sizes()),
      c_depth_of(v_output.sizes()),
      static_cast<int32_t>(factor),
      mode,
  };
  api::UniformParamsBuffer params(context, block);
  api::PipelineBarrier pipeline_barrier{};
  context->submit_compute_job(
      kernel_for("pixel_permute", operand.dtype()), pipeline_barrier,
      v_output.extents(), adaptive_work_group_size(v_output.extents()),
      VK_NULL_HANDLE,
      v_output.image(
          pipeline_barrier,
          api::PipelineStage::COMPUTE,
          api::MemoryAccessType::WRITE),
      v_input.image(pipeline_barrier, api::PipelineStage::COMPUTE),
      params.buffer());

  const Tensor result = convert(v_output);
  if (adds_batch) {
    return result.squeeze(0);
  }
  if (adds_width) {
    return result.squeeze(-1);
  }
  return result;
}

} // namespace

Tensor pixel_shuffle_kernel(const Tensor& self, int64_t upscale_factor) {
  return channel_permute_impl(self, upscale_factor, 0, "pixel_shuffle");
}

Tensor pixel_unshuffle_kernel(const Tensor& self, int64_t downscale_factor) {
  return channel_permute_impl(self, downscale_factor, 1, "pixel_unshuffle");
}

Tensor channel_shuffle_kernel(const Tensor& self, int64_t groups) {
  return channel_permute_impl(self, groups, 2, "channel_shuffle");
}

/*
 * Axis moves are permutations: destination slots take the moved dims in
 * order, remaining slots keep their original dims in ascending order.
 */
Tensor movedim_kernel(
    const Tensor& self,
    const std::vector<int64_t>& source,
    const std::vector<int64_t>& destination) {
  const int64_t ndim = self.dim();
  TP_CHECK(
      source.size() == destination.size(),
      "movedim: source and destination must contain the same number of dims");
  std::vector<int64_t> src(source), dst(destination);
  for (auto& d : src) d = wrap_dim_checked(d, ndim);
  for (auto& d : dst) d = wrap_dim_checked(d, ndim);
  auto all_unique = [](std::vector<int64_t> dims) {
    std::sort(dims.begin(), dims.end());
    return std::adjacent_find(dims.begin(), dims.end()) == dims.end();
  };
  TP_CHECK(all_unique(src), "movedim: repeated dim in `source`");
  TP_CHECK(all_unique(dst), "movedim: repeated dim in `destination`");
  if (ndim == 0) {
    return self;
  }

  std::vector<bool> src_seen(static_cast<size_t>(ndim), false);
  std::vector<bool> dst_seen(static_cast<size_t>(ndim), false);
  for (const int64_t d : src) src_seen[static_cast<size_t>(d)] = true;
  for (const int64_t d : dst) dst_seen[static_cast<size_t>(d)] = true;

  std::vector<int64_t> permutation(static_cast<size_t>(ndim), -1);
  for (size_t k = 0; k < src.size(); ++k) {
    permutation[static_cast<size_t>(dst[k])] = src[k];
  }
  int64_t cursor = 0;
  for (int64_t i = 0; i < ndim; ++i) {
    if (!dst_seen[static_cast<size_t>(i)]) {
      while (src_seen[static_cast<size_t>(cursor)]) ++cursor;
      permutation[static_cast<size_t>(i)] = cursor++;
    }
  }
  return permute_kernel(self, permutation);
}

// narrow is slice over a fixed-length window starting at `start`.
Tensor narrow_kernel(const Tensor& self, int64_t dim, int64_t start,
                     int64_t length) {
  return slice_kernel(self, dim, start, start + length, 1);
}

Tensor slice_scatter_kernel(
    const Tensor& self,
    const Tensor& src,
    int64_t dim,
    std::optional<int64_t> start,
    std::optional<int64_t> end,
    int64_t step);

// Every operand grows to the shape their trailing axes imply, so the widest
// plane decides the answer and a narrower one repeats along the axes it lacks.
std::vector<Tensor> broadcast_tensors_kernel(const std::vector<Tensor>& tensors) {
  std::vector<int64_t> shape;
  for (const Tensor& t : tensors) {
    shape = tensorplay::broadcast_shapes(
        shape, static_cast<std::vector<int64_t>>(t.shape()));
  }
  std::vector<Tensor> widened;
  widened.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    const std::vector<int64_t> own(
        static_cast<std::vector<int64_t>>(t.shape()));
    if (own == shape) {
      widened.push_back(t);
      continue;
    }
    // A widening view records the reduction that brings its gradient back, so
    // the call has to be the dispatching form rather than the raw kernel.
    widened.push_back(t.expand(shape));
  }
  return widened;
}

// Replacing one position along an axis is a one-element slice write: the
// window opens and closes on the same position, so the rest of the payload is
// carried over unchanged.
Tensor select_scatter_kernel(
    const Tensor& self,
    const Tensor& src,
    int64_t dim,
    int64_t index) {
  const int64_t ndim = self.dim();
  TP_CHECK(ndim >= 1, "Vulkan select_scatter: the payload has no axis");
  const int64_t wrapped = dim < 0 ? dim + ndim : dim;
  TP_CHECK(
      wrapped >= 0 && wrapped < ndim,
      "Vulkan select_scatter: dimension out of range");
  const int64_t length = self.size(wrapped);
  const int64_t at = index < 0 ? index + length : index;
  TP_CHECK(
      at >= 0 && at < length,
      "Vulkan select_scatter: index out of range for an axis of ", length);
  // The replacement carries the axis the selection drops, so it takes that
  // axis back before it lands in the window.
  const Tensor drawn = unsqueeze_kernel(src, wrapped);
  return slice_scatter_kernel(
      self, drawn, wrapped, std::optional<int64_t>(at),
      std::optional<int64_t>(at + 1), 1);
}

// Writing a block back into a payload is the slice read backwards: the same
// bounds decide where the block belongs, and everything the block does not
// cover keeps the value it was read with.  A step of one therefore splices the
// source between the head and the tail of the payload it falls into.  A wider
// step leaves the rows between the ones it names, so each row the window keeps
// is named in turn and written by the scatter that reads an index.
Tensor slice_scatter_kernel(
    const Tensor& self,
    const Tensor& src,
    int64_t dim,
    std::optional<int64_t> start,
    std::optional<int64_t> end,
    int64_t step) {
  TP_CHECK(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16,
      "Vulkan slice_scatter supports Float32 and Float16 tensors only");
  TP_CHECK(step > 0, "Vulkan slice_scatter: step must be positive");
  TP_CHECK(
      self.dim() >= 1 && self.dim() <= 4,
      "Vulkan slice_scatter supports 1d to 4d tensors");

  const int64_t ndim = self.dim();
  dim = dim < 0 ? dim + ndim : dim;
  TP_CHECK(dim >= 0 && dim < ndim, "Vulkan slice_scatter: dim out of range");

  const int64_t length = self.size(dim);
  const int64_t raw_start = start.value_or(0);
  const int64_t raw_end = end.value_or(length);
  const int64_t begin = std::clamp<int64_t>(
      raw_start < 0 ? raw_start + length : raw_start, 0, length);
  const int64_t past = std::clamp<int64_t>(
      raw_end < 0 ? raw_end + length : raw_end, 0, length);
  // A window that closes before it opens holds nothing, and neither does one
  // that starts where the payload ends.
  const int64_t finish = std::max(begin, past);
  const int64_t out_len = (finish - begin + step - 1) / step;

  std::vector<int64_t> window = shape_vector(self);
  window[static_cast<size_t>(dim)] = out_len;
  TP_CHECK(
      static_cast<std::vector<int64_t>>(src.shape()) == window,
      "Vulkan slice_scatter: expected src to have a size equal to the slice "
      "of self");

  // The result carries the dtype the payload was read with, so a source of
  // another is converted before it is written.
  const Tensor drawn = src.dtype() == self.dtype()
      ? src
      : to_dtype_kernel(src, self.dtype(), false, false, std::nullopt);

  if (step == 1) {
    std::vector<Tensor> pieces;
    if (begin > 0) {
      pieces.push_back(slice_kernel(self, dim, 0, begin, 1));
    }
    if (out_len > 0) {
      pieces.push_back(drawn);
    }
    if (finish < length) {
      pieces.push_back(slice_kernel(self, dim, finish, length, 1));
    }
    // Nothing to write means the payload was empty along this axis already.
    if (pieces.empty()) {
      return clone_kernel(self);
    }
    return cat_kernel(pieces, dim);
  }

  Tensor out = clone_kernel(self);
  if (out_len == 0) {
    return out;
  }
  // A row scatter on an image payload writes the axis above its last one, so
  // the axes on either side of the one the window runs along are folded into a
  // pair of counts and every row the step names is written on the middle of
  // three.  The clone owns its storage, so reshaping it and writing through
  // that reshape leaves the payload the caller handed in untouched.
  int64_t before = 1;
  int64_t after = 1;
  for (int64_t axis = 0; axis < dim; ++axis) {
    before *= self.size(axis);
  }
  for (int64_t axis = dim + 1; axis < ndim; ++axis) {
    after *= self.size(axis);
  }
  Tensor rows = reshape_kernel(out, {before, length, after});
  Tensor block = reshape_kernel(drawn, {before, out_len, after});
  Tensor codes = arange_start_step_kernel(
      Scalar(begin), Scalar(finish), Scalar(step), DType::Int32, std::nullopt);
  index_copy__kernel(rows, 1, codes, block);
  return reshape_kernel(rows, shape_vector(self));
}

namespace {

// Batch sizes of a triangular op: every axis before the last two repeats the
// same rows x cols mask.  The function also returns the matrix extents.
std::vector<int64_t> triangular_batch_sizes(
    const Tensor& self,
    int64_t& rows,
    int64_t& cols) {
  TP_CHECK(
      self.dim() >= 2,
      "triangular ops require a tensor with at least 2 dimensions");
  const std::vector<int64_t> sizes = shape_vector(self);
  rows = sizes[sizes.size() - 2];
  cols = sizes[sizes.size() - 1];
  return std::vector<int64_t>(sizes.begin(), sizes.end() - 2);
}

// Materializes a Bool triangular mask and selects the kept triangle with
// where.  The mask is a broadcast difference between Int32 column and row
// index tensors, so both buffer and texture payloads take the same
// elementwise path already implemented by the backend.
Tensor triangular_mask_kernel(
    const Tensor& self,
    int64_t diagonal,
    bool keep_upper) {
  int64_t rows = 0;
  int64_t cols = 0;
  const std::vector<int64_t> batch = triangular_batch_sizes(self, rows, cols);
  const size_t batch_rank = batch.size();

  // Row indices: (batch..., rows, 1).  Column indices: (batch..., 1, cols).
  Tensor row_indices = arange_start_step_kernel(
      Scalar(0), Scalar(rows), Scalar(1), DType::Int32, std::nullopt);
  for (size_t i = 0; i < batch_rank; ++i) {
    row_indices = unsqueeze_kernel(row_indices, 0);
  }
  row_indices = unsqueeze_kernel(row_indices, -1);
  std::vector<int64_t> row_sizes = batch;
  row_sizes.push_back(rows);
  row_sizes.push_back(1);
  row_indices = row_indices.expand(row_sizes);

  Tensor col_indices = arange_start_step_kernel(
      Scalar(0), Scalar(cols), Scalar(1), DType::Int32, std::nullopt);
  for (size_t i = 0; i < batch_rank; ++i) {
    col_indices = unsqueeze_kernel(col_indices, 0);
  }
  col_indices = unsqueeze_kernel(
      col_indices, static_cast<int64_t>(batch_rank));
  std::vector<int64_t> col_sizes = batch;
  col_sizes.push_back(1);
  col_sizes.push_back(cols);
  col_indices = col_indices.expand(col_sizes);

  // col - row >= diagonal keeps the upper triangle; <= keeps the lower one.
  const Tensor diff = sub_kernel(col_indices, row_indices, Scalar(1));
  const Tensor mask = keep_upper
      ? ge_scalar_kernel(diff, Scalar(diagonal))
      : le_scalar_kernel(diff, Scalar(diagonal));

  return where_kernel(
      mask,
      self,
      zeros_like_kernel(self, DType::Undefined, std::nullopt));
}

} // namespace

Tensor triu_kernel(const Tensor& self, int64_t diagonal) {
  return triangular_mask_kernel(self, diagonal, true);
}

Tensor tril_kernel(const Tensor& self, int64_t diagonal) {
  return triangular_mask_kernel(self, diagonal, false);
}

Tensor& triu_inplace_kernel(Tensor& self, int64_t diagonal) {
  self.copy_(triu_kernel(self, diagonal));
  return self;
}

Tensor& tril_inplace_kernel(Tensor& self, int64_t diagonal) {
  self.copy_(tril_kernel(self, diagonal));
  return self;
}

namespace {

// One wrap-around shift along `dim`: destination coordinate c reads source
// coordinate (c + start) % size, which is the concatenation of the trailing
// [start, size) block with the leading [0, start) block.
Tensor roll_one_dim(
    const Tensor& self,
    int64_t shift,
    int64_t dim) {
  if (self.numel() == 0) {
    return self.clone();
  }
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t size = self.size(dim);
  const int64_t shift_norm = ((shift % size) + size) % size;
  const int64_t start = (size - shift_norm) % size;
  if (start == 0) {
    return self.clone();
  }
  return cat_kernel(
      {slice_kernel(self, dim, start, std::nullopt, 1),
       slice_kernel(self, dim, 0, start, 1)},
      dim);
}

} // namespace

Tensor roll_kernel(
    const Tensor& self,
    const std::vector<int64_t>& shifts,
    const std::vector<int64_t>& dims) {
  if (shifts.empty()) {
    TP_THROW(RuntimeError, "`shifts` required");
  }
  if (dims.empty() && shifts.size() == 1) {
    // Flatten-roll: roll the flattened payload and restore the shape.
    const Tensor flat = self.contiguous().reshape({self.numel()});
    return roll_kernel(flat, {shifts[0]}, {0}).reshape(shape_vector(self));
  }
  if (shifts.size() != dims.size()) {
    TP_THROW(
        RuntimeError,
        "shifts and dimensions must align. shifts: ", shifts.size(),
        ", dims: ", dims.size());
  }
  Tensor cur = self;
  for (size_t i = 0; i < dims.size(); ++i) {
    cur = roll_one_dim(cur, shifts[i], dims[i]);
  }
  return cur;
}

Tensor rot90_kernel(
    const Tensor& self,
    int64_t k,
    const std::vector<int64_t>& dims) {
  const int64_t total_dims = self.dim();
  TP_CHECK(
      dims.size() == 2,
      "expected total rotation dims == 2, but got dims = ", dims.size());
  TP_CHECK(
      total_dims >= 2,
      "expected total dims >= 2, but got total dims = ", total_dims);
  const int64_t dim0 = wrap_dim_checked(dims[0], total_dims);
  const int64_t dim1 = wrap_dim_checked(dims[1], total_dims);
  TP_CHECK(
      dim0 != dim1,
      "expected rotation dims to be different, but got dim0 = ", dims[0],
      " and dim1 = ", dims[1]);
  k = (4 + (k % 4)) % 4;
  switch (k) {
    case 1:
      return transpose_kernel(flip_kernel(self, {dim1}), dim0, dim1);
    case 2:
      return flip_kernel(self, {dim0, dim1});
    case 3:
      return transpose_kernel(flip_kernel(self, {dim0}), dim0, dim1);
    default:
      return self.clone();
  }
}

// diagonal extracts the offset diagonal of a 2-D slice; the result is a
// strided view (offset elements apart along both axes) materialized through
// the shared gather path.
Tensor diagonal_kernel(
    const Tensor& self,
    int64_t offset,
    int64_t dim1,
    int64_t dim2) {
  const int64_t ndim = self.dim();
  TP_CHECK(
      ndim >= 2,
      "diagonal requires a tensor with at least 2 dimensions");
  const int64_t dim1_arg = dim1;
  const int64_t dim2_arg = dim2;
  dim1 = wrap_dim_checked(dim1, ndim);
  dim2 = wrap_dim_checked(dim2, ndim);
  TP_CHECK(
      dim1 != dim2,
      "diagonal dimensions cannot be identical ", dim1_arg, ", ", dim2_arg);

  const int64_t size1 = self.size(dim1);
  const int64_t size2 = self.size(dim2);
  const std::vector<int64_t> strides = self.strides();
  const int64_t stride1 = strides[static_cast<size_t>(dim1)];
  const int64_t stride2 = strides[static_cast<size_t>(dim2)];

  // Every axis outside the rotated plane keeps its own extent and stride;
  // the diagonal axis replaces the plane pair.
  std::vector<int64_t> sizes;
  std::vector<int64_t> out_strides;
  sizes.reserve(static_cast<size_t>(ndim - 1));
  out_strides.reserve(static_cast<size_t>(ndim - 1));
  for (int64_t i = 0; i < ndim; ++i) {
    if (i != dim1 && i != dim2) {
      sizes.push_back(self.size(i));
      out_strides.push_back(strides[static_cast<size_t>(i)]);
    }
  }

  int64_t diag_size = 0;
  int64_t storage_offset =
      static_cast<int64_t>(self.unsafeGetTensorImpl()->storage_offset());
  if (offset >= 0) {
    if (offset < size2) {
      diag_size = std::min(size1, size2 - offset);
      storage_offset += offset * stride2;
    }
  } else if (offset != std::numeric_limits<int64_t>::min()) {
    const int64_t offset_abs = -offset;
    if (offset_abs < size1) {
      diag_size = std::min(size1 - offset_abs, size2);
      storage_offset += offset_abs * stride1;
    }
  }
  sizes.push_back(diag_size);
  out_strides.push_back(stride1 + stride2);
  return materialize_view(self, sizes, out_strides, storage_offset);
}

// The trace of a matrix: the diagonal folded into a single lane.  A count
// totals into the wider count its answer names; a narrow measured lane is
// folded in a width that can hold the whole total and is rounded back to the
// width the payload was read in, so one rounding covers the whole walk.
Tensor trace_kernel(const Tensor& self) {
  TP_CHECK(
      self.dim() == 2,
      "Vulkan trace expects a matrix, but got a tensor with ",
      self.dim(),
      " dimensions");
  const bool counts =
      self.dtype() == DType::Int32 || self.dtype() == DType::Int64;
  TP_CHECK(
      counts || self.dtype() == DType::Float32 ||
          self.dtype() == DType::Float16,
      "Vulkan trace supports Float32, Float16, Int32 and Int64 matrices only");
  const Tensor line = diagonal_kernel(self, 0, 0, 1);
  if (counts) {
    return sum_kernel(line, DType::Int64);
  }
  if (self.dtype() == DType::Float16) {
    return to_dtype_kernel(
        sum_kernel(
            to_dtype_kernel(line, DType::Float32, false, false, std::nullopt),
            DType::Undefined),
        DType::Float16,
        false,
        false,
        std::nullopt);
  }
  return sum_kernel(line, DType::Undefined);
}

} // namespace ops
} // namespace vulkan
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(Vulkan, ShapeKernels) {
  m.impl("transpose", &tensorplay::vulkan::ops::transpose_kernel);
  m.impl("t", &tensorplay::vulkan::ops::t_kernel);
  m.impl("permute", &tensorplay::vulkan::ops::permute_kernel);
  m.impl("squeeze.dim", &tensorplay::vulkan::ops::squeeze_dim_kernel);
  m.impl("unsqueeze", &tensorplay::vulkan::ops::unsqueeze_kernel);
  m.impl("slice.Tensor", &tensorplay::vulkan::ops::slice_kernel);
  m.impl("narrow", &tensorplay::vulkan::ops::narrow_kernel);
  m.impl("slice_scatter", &tensorplay::vulkan::ops::slice_scatter_kernel);
  m.impl("select_scatter", &tensorplay::vulkan::ops::select_scatter_kernel);
  m.impl(
      "broadcast_tensors",
      &tensorplay::vulkan::ops::broadcast_tensors_kernel);
  m.impl("triu", &tensorplay::vulkan::ops::triu_kernel);
  m.impl("tril", &tensorplay::vulkan::ops::tril_kernel);
  m.impl("triu_", &tensorplay::vulkan::ops::triu_inplace_kernel);
  m.impl("tril_", &tensorplay::vulkan::ops::tril_inplace_kernel);
  m.impl("roll", &tensorplay::vulkan::ops::roll_kernel);
  m.impl("rot90", &tensorplay::vulkan::ops::rot90_kernel);
  m.impl("diagonal", &tensorplay::vulkan::ops::diagonal_kernel);
  m.impl("trace", &tensorplay::vulkan::ops::trace_kernel);
  m.impl("select.int", &tensorplay::vulkan::ops::select_kernel);
  m.impl("cat", &tensorplay::vulkan::ops::cat_kernel);
  m.impl("constant_pad_nd", &tensorplay::vulkan::ops::constant_pad_nd_kernel);
  m.impl("stack", &tensorplay::vulkan::ops::stack_kernel);
  m.impl("repeat", &tensorplay::vulkan::ops::repeat_kernel);
  m.impl("tile", &tensorplay::vulkan::ops::tile_kernel);
  m.impl("split.sizes", &tensorplay::vulkan::ops::split_sizes_kernel);
  m.impl("split", &tensorplay::vulkan::ops::split_kernel);
  m.impl("chunk", &tensorplay::vulkan::ops::chunk_kernel);
  m.impl("unbind", &tensorplay::vulkan::ops::unbind_kernel);
  m.impl("movedim", &tensorplay::vulkan::ops::movedim_kernel);
  m.impl("pixel_shuffle", &tensorplay::vulkan::ops::pixel_shuffle_kernel);
  m.impl(
      "pixel_unshuffle",
      &tensorplay::vulkan::ops::pixel_unshuffle_kernel);
  m.impl("channel_shuffle", &tensorplay::vulkan::ops::channel_shuffle_kernel);
}

#endif /* USE_VULKAN */
