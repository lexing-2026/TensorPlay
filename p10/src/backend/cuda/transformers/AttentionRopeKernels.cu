// Rotary position embedding (RoPE), fused RoPE and grouped GEMM entry
// points for the CUDA backend.  Split from AttentionKernels.cu (which keeps
// the scaled-dot-product attention kernels) so LLM-side edits do not
// recompile the WMMA attention paths.  The composite dispatcher entries
// resolve through AttentionComposite.h -> TPXOpsGenerated.h; no local
// re-declarations.

#include "Tensor.h"
#include "Context.h"
#include "CUDNNAttention.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Allocator.h"
#include "CudaGemm.h"
#include "GradMode.h"
#include "../composite/AttentionComposite.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <vector>


// nvcc mis-resolves the unqualified `tensorplay` in TP_THROW after the
// namespace reopen above (it synthesizes a phantom
// tensorplay::cuda::tensorplay member), so pin the throw target explicitly.

namespace tensorplay {
namespace cuda {

// nvcc mis-resolves the unqualified `tensorplay` in TP_THROW after the
// namespace reopen above (it synthesizes a phantom
// tensorplay::cuda::tensorplay member), so pin the throw target explicitly.
#if defined(TP_THROW)
#undef TP_THROW
#endif
#define TP_THROW(err_type, ...)                                               \
    throw ::tensorplay::err_type(                                             \
        {__FILE__, __func__, __LINE__},                                       \
        ::tensorplay::detail::format_msg(__VA_ARGS__))

// flash-attention's rotary Q/K handling), so keep these kernels beside SDPA
// and grouped attention rather than under an LLM-specific translation unit.
namespace {

#define TP_CUDA_CHECK(condition)                                             \
  do {                                                                       \
    cudaError_t error = condition;                                           \
    if (error != cudaSuccess) {                                              \
      TP_THROW(RuntimeError,                                                 \
               std::string("CUDA Error: ") + cudaGetErrorString(error));     \
    }                                                                        \
  } while (0)

inline bool rope_float_dtype(DType dtype) {
  return dtype == DType::Float32 || dtype == DType::Float64 ||
         dtype == DType::Float16 || dtype == DType::BFloat16;
}

inline int64_t rope_tokens(const Tensor& input, const char* op) {
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, op, ": input must have at least 2 dimensions");
  }
  if ((input.size(-1) & 1) != 0) {
    TP_THROW(RuntimeError, op, ": the last dimension must be even");
  }
  if (!rope_float_dtype(input.dtype())) {
    TP_THROW(NotImplementedError, op,
             ": only float32/float64/float16/bfloat16 are supported");
  }
  return input.size(-2);
}

struct RopeTable {
  int64_t rows;
  int64_t half_dim;
};

RopeTable check_rope_table(const Tensor& cos, const Tensor& sin,
                           int64_t half_dim, int64_t tokens,
                           int64_t position_offset, const Device& device,
                           const char* op) {
  if (position_offset < 0) {
    TP_THROW(RuntimeError, op, ": position_offset must be non-negative");
  }
  if (cos.device() != device || sin.device() != device ||
      cos.device() != sin.device()) {
    TP_THROW(DeviceMismatchError, op,
             ": input and cos/sin must be on the same device");
  }
  if (cos.dtype() != sin.dtype() || !rope_float_dtype(cos.dtype())) {
    TP_THROW(RuntimeError, op,
             ": cos and sin must have the same floating dtype");
  }

  int64_t rows = 0;
  if (cos.dim() == 1 && sin.dim() == 1) {
    if (cos.size(0) != half_dim || sin.size(0) != half_dim) {
      TP_THROW(RuntimeError, op,
               ": 1D cos/sin tables must have head_dim/2 entries");
    }
    rows = 1;
  } else if (cos.dim() == 2 && sin.dim() == 2) {
    if (cos.size(1) != half_dim || sin.size(1) != half_dim ||
        cos.size(0) != sin.size(0)) {
      TP_THROW(RuntimeError, op,
               ": cos/sin tables must be [positions, head_dim/2]");
    }
    rows = cos.size(0);
  } else {
    TP_THROW(RuntimeError, op,
             ": cos and sin must both be 1D or both be 2D");
  }
  if (rows != 1 &&
      (position_offset > rows || tokens > rows - position_offset)) {
    TP_THROW(RuntimeError, op,
             ": cos/sin table is shorter than the requested positions");
  }
  if (rows == 1 && position_offset != 0) {
    TP_THROW(RuntimeError, op,
             ": position_offset must be zero for a one-row table");
  }
  return {rows, half_dim};
}

template <typename T, typename C, typename Acc>
__device__ inline void rotate_pair(const T* input, T* output, const C* cos,
                                   const C* sin, int64_t input_offset,
                                   int64_t table_offset) {
  const Acc x0 = static_cast<Acc>(input[input_offset]);
  const Acc x1 = static_cast<Acc>(input[input_offset + 1]);
  const Acc c = static_cast<Acc>(cos[table_offset]);
  const Acc s = static_cast<Acc>(sin[table_offset]);
  output[input_offset] = static_cast<T>(x0 * c - x1 * s);
  output[input_offset + 1] = static_cast<T>(x0 * s + x1 * c);
}

template <typename T, typename C, typename Acc>
__global__ void rotary_embedding_kernel(
    const T* input, T* output, const C* cos, const C* sin, int64_t pairs,
    int64_t tokens, int64_t half_dim, int64_t table_rows,
    int64_t position_offset) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t pair = first; pair < pairs; pair += stride) {
    const int64_t row = pair / half_dim;
    const int64_t pair_in_row = pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t table_row = table_rows == 1 ? 0 : position_offset + token;
    rotate_pair<T, C, Acc>(
        input, output, cos, sin, row * (2 * half_dim) + 2 * pair_in_row,
        table_row * half_dim + pair_in_row);
  }
}

// The rotation is orthogonal, so its transpose is the same rotation with the
// sine reversed; that is the whole backward pass for this operator.
template <typename T, typename C, typename Acc>
__global__ void rotary_embedding_backward_kernel(
    const T* input, T* output, const C* cos, const C* sin, int64_t pairs,
    int64_t tokens, int64_t half_dim, int64_t table_rows,
    int64_t position_offset) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t pair = first; pair < pairs; pair += stride) {
    const int64_t row = pair / half_dim;
    const int64_t pair_in_row = pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t table_row = table_rows == 1 ? 0 : position_offset + token;
    const int64_t input_offset = row * (2 * half_dim) + 2 * pair_in_row;
    const int64_t table_offset = table_row * half_dim + pair_in_row;
    const Acc x0 = static_cast<Acc>(input[input_offset]);
    const Acc x1 = static_cast<Acc>(input[input_offset + 1]);
    const Acc c = static_cast<Acc>(cos[table_offset]);
    const Acc s = -static_cast<Acc>(sin[table_offset]);
    output[input_offset] = static_cast<T>(x0 * c - x1 * s);
    output[input_offset + 1] = static_cast<T>(x0 * s + x1 * c);
  }
}

template <typename T, typename C, typename Acc>
__global__ void fused_rope_kernel(
    const T* query, T* query_out, const T* key, T* key_out,
    const C* cos, const C* sin, int64_t query_pairs, int64_t key_pairs,
    int64_t query_tokens, int64_t key_tokens, int64_t half_dim,
    int64_t table_rows, int64_t position_offset) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const int64_t total_pairs = query_pairs + key_pairs;
  for (int64_t pair = first; pair < total_pairs; pair += stride) {
    const T* input = query;
    T* output = query_out;
    int64_t local_pair = pair;
    int64_t tokens = query_tokens;
    if (pair >= query_pairs) {
      local_pair -= query_pairs;
      input = key;
      output = key_out;
      tokens = key_tokens;
    }
    const int64_t row = local_pair / half_dim;
    const int64_t pair_in_row = local_pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t table_row = table_rows == 1 ? 0 : position_offset + token;
    rotate_pair<T, C, Acc>(
        input, output, cos, sin, row * (2 * half_dim) + 2 * pair_in_row,
        table_row * half_dim + pair_in_row);
  }
}

// The transformer path presents Q/K as a [B,H,T,D] view over a contiguous
// [B,T,H,D] linear result.  Its innermost D dimension is still contiguous, so
// RoPE can read that view directly instead of first materializing Q and K.
// Keep the generic flat kernel above for other ranks/layouts.
template <typename T, typename C, typename Acc>
__global__ void fused_rope_4d_strided_kernel(
    const T* query, T* query_out, const T* key, T* key_out,
    const C* cos, const C* sin, int64_t query_pairs, int64_t key_pairs,
    int64_t query_tokens, int64_t key_tokens, int64_t half_dim,
    int64_t table_rows, int64_t position_offset,
    int64_t query_batch_stride, int64_t query_head_stride,
    int64_t query_token_stride, int64_t query_out_batch_stride,
    int64_t query_out_head_stride, int64_t query_out_token_stride,
    int64_t query_heads, int64_t key_batch_stride, int64_t key_head_stride,
    int64_t key_token_stride, int64_t key_out_batch_stride,
    int64_t key_out_head_stride, int64_t key_out_token_stride,
    int64_t key_heads) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const int64_t total_pairs = query_pairs + key_pairs;
  for (int64_t pair = first; pair < total_pairs; pair += stride) {
    const T* input = query;
    T* output = query_out;
    int64_t local_pair = pair;
    int64_t tokens = query_tokens;
    int64_t batch_stride = query_batch_stride;
    int64_t head_stride = query_head_stride;
    int64_t token_stride = query_token_stride;
    int64_t out_batch_stride = query_out_batch_stride;
    int64_t out_head_stride = query_out_head_stride;
    int64_t out_token_stride = query_out_token_stride;
    int64_t heads = query_heads;
    if (pair >= query_pairs) {
      local_pair -= query_pairs;
      input = key;
      output = key_out;
      tokens = key_tokens;
      batch_stride = key_batch_stride;
      head_stride = key_head_stride;
      token_stride = key_token_stride;
      out_batch_stride = key_out_batch_stride;
      out_head_stride = key_out_head_stride;
      out_token_stride = key_out_token_stride;
      heads = key_heads;
    }
    const int64_t row = local_pair / half_dim;
    const int64_t pair_in_row = local_pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t outer = row / tokens;
    const int64_t batch = outer / heads;
    const int64_t head = outer - batch * heads;
    const int64_t input_offset = batch * batch_stride +
                                 head * head_stride +
                                 token * token_stride +
                                 2 * pair_in_row;
    const int64_t output_offset = batch * out_batch_stride +
                                  head * out_head_stride +
                                  token * out_token_stride +
                                  2 * pair_in_row;
    const int64_t table_row = table_rows == 1 ? 0 : position_offset + token;
    const Acc x0 = static_cast<Acc>(input[input_offset]);
    const Acc x1 = static_cast<Acc>(input[input_offset + 1]);
    const Acc c = static_cast<Acc>(cos[table_row * half_dim + pair_in_row]);
    const Acc s = static_cast<Acc>(sin[table_row * half_dim + pair_in_row]);
    output[output_offset] = static_cast<T>(x0 * c - x1 * s);
    output[output_offset + 1] = static_cast<T>(x0 * s + x1 * c);
  }
}

inline unsigned rope_blocks(int64_t n) {
  constexpr int64_t kThreads = 256;
  return static_cast<unsigned>(std::min<int64_t>(
      (n + kThreads - 1) / kThreads, 65535));
}

// The half-split layout: the i-th element of the first half of a head
// rotates against the i-th element of the second half.  A thread owns one
// such pair, reads the table entry that names its position, and writes both
// halves.  The table is gathered per position, so it carries the batch and
// the token axes of its own.
template <typename T, typename C, typename Acc>
__global__ void fused_rope_neox_kernel(
    const T* input, T* output, const C* cos, const C* sin, int64_t pairs,
    int64_t half_dim, int64_t tokens, int64_t heads,
    int64_t batch_stride, int64_t head_stride, int64_t token_stride,
    int64_t out_batch_stride, int64_t out_head_stride, int64_t out_token_stride,
    int64_t table_batch_stride, int64_t table_token_stride, bool negate_sin) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t pair = first; pair < pairs; pair += stride) {
    const int64_t row = pair / half_dim;
    const int64_t pair_in_row = pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t outer = row / tokens;
    const int64_t head = outer % heads;
    const int64_t batch = outer / heads;
    const int64_t input_offset = batch * batch_stride + head * head_stride +
                                 token * token_stride + pair_in_row;
    const int64_t output_offset = batch * out_batch_stride +
                                  head * out_head_stride +
                                  token * out_token_stride + pair_in_row;
    const int64_t table_offset = batch * table_batch_stride +
                                 token * table_token_stride + pair_in_row;
    const Acc x0 = static_cast<Acc>(input[input_offset]);
    const Acc x1 = static_cast<Acc>(input[input_offset + half_dim]);
    const Acc c = static_cast<Acc>(cos[table_offset]);
    const Acc s = static_cast<Acc>(sin[table_offset]);
    // The rotation is orthogonal, so its own transpose is the same rotation
    // with the sine turned around: the backward reads the same table with
    // the sign of the sine reversed.
    const Acc sn = negate_sin ? -s : s;
    output[output_offset] = static_cast<T>(x0 * c - x1 * sn);
    output[output_offset + half_dim] = static_cast<T>(x1 * c + x0 * sn);
  }
}

template <typename T, typename C>
void rope_neox_launch(const Tensor& input, Tensor& output, const Tensor& cos,
                      const Tensor& sin, bool negate_sin) {
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const int64_t B = input.size(0), H = input.size(1);
  const int64_t tokens = input.size(2), D = input.size(3);
  const int64_t half_dim = D / 2;
  const int64_t pairs = B * H * tokens * half_dim;
  fused_rope_neox_kernel<T, C, Acc><<<rope_blocks(pairs), 256, 0,
                                      getCurrentCUDAStream().stream()>>>(
      input.data_ptr<T>(), output.data_ptr<T>(), cos.data_ptr<C>(),
      sin.data_ptr<C>(), pairs, half_dim, tokens, H, input.stride(0),
      input.stride(1), input.stride(2), output.stride(0), output.stride(1),
      output.stride(2), cos.stride(0), cos.stride(1), negate_sin);
  TP_CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename C>
Tensor rope_single_typed(const Tensor& input, const Tensor& cos,
                         const Tensor& sin, const RopeTable& table,
                         int64_t tokens, int64_t position_offset) {
  Tensor input_c = input.is_contiguous() ? input : input.contiguous();
  Tensor cos_c = cos.is_contiguous() ? cos : cos.contiguous();
  Tensor sin_c = sin.is_contiguous() ? sin : sin.contiguous();
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input_c.shape()), input_c.dtype(),
      input_c.device());
  if (output.numel() == 0) return output;
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  rotary_embedding_kernel<T, C, Acc><<<
      rope_blocks(input_c.numel() / 2), 256, 0,
      getCurrentCUDAStream().stream()>>>(
      input_c.data_ptr<T>(), output.data_ptr<T>(), cos_c.data_ptr<C>(),
      sin_c.data_ptr<C>(), input_c.numel() / 2, tokens, table.half_dim,
      table.rows, position_offset);
  TP_CUDA_CHECK(cudaGetLastError());
  return output;
}

template <typename T, typename C>
Tensor rope_single_backward_typed(const Tensor& grad_out, const Tensor& cos,
                                  const Tensor& sin, const RopeTable& table,
                                  int64_t tokens, int64_t position_offset) {
  Tensor grad_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
  Tensor cos_c = cos.is_contiguous() ? cos : cos.contiguous();
  Tensor sin_c = sin.is_contiguous() ? sin : sin.contiguous();
  Tensor grad_input = Tensor::empty(
      static_cast<std::vector<int64_t>>(grad_c.shape()), grad_c.dtype(),
      grad_c.device());
  if (grad_input.numel() == 0) return grad_input;
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  rotary_embedding_backward_kernel<T, C, Acc><<<
      rope_blocks(grad_c.numel() / 2), 256, 0,
      getCurrentCUDAStream().stream()>>>(
      grad_c.data_ptr<T>(), grad_input.data_ptr<T>(), cos_c.data_ptr<C>(),
      sin_c.data_ptr<C>(), grad_c.numel() / 2, tokens, table.half_dim,
      table.rows, position_offset);
  TP_CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

template <typename T, typename C>
std::tuple<Tensor, Tensor> rope_pair_typed(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, const RopeTable& table, int64_t query_tokens,
    int64_t key_tokens, int64_t position_offset) {
  const bool strided_4d = query.dim() == 4 && key.dim() == 4 &&
                          query.stride(3) == 1 && key.stride(3) == 1;
  Tensor query_c = strided_4d || query.is_contiguous()
      ? query : query.contiguous();
  Tensor key_c = strided_4d || key.is_contiguous()
      ? key : key.contiguous();
  Tensor cos_c = cos.is_contiguous() ? cos : cos.contiguous();
  Tensor sin_c = sin.is_contiguous() ? sin : sin.contiguous();
  Tensor query_out = Tensor::empty(
      static_cast<std::vector<int64_t>>(query_c.shape()), query_c.dtype(),
      query_c.device());
  Tensor key_out = Tensor::empty(
      static_cast<std::vector<int64_t>>(key_c.shape()), key_c.dtype(),
      key_c.device());
  const int64_t query_pairs = query_c.numel() / 2;
  const int64_t key_pairs = key_c.numel() / 2;
  if (query_pairs + key_pairs == 0) {
    return std::make_tuple(query_out, key_out);
  }
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  if (strided_4d) {
    fused_rope_4d_strided_kernel<T, C, Acc><<<
        rope_blocks(query_pairs + key_pairs), 256, 0,
        getCurrentCUDAStream().stream()>>>(
        query_c.data_ptr<T>(), query_out.data_ptr<T>(), key_c.data_ptr<T>(),
        key_out.data_ptr<T>(), cos_c.data_ptr<C>(), sin_c.data_ptr<C>(),
        query_pairs, key_pairs, query_tokens, key_tokens, table.half_dim,
        table.rows, position_offset,
        query_c.stride(0), query_c.stride(1), query_c.stride(2),
        query_out.stride(0), query_out.stride(1), query_out.stride(2),
        query_c.size(1), key_c.stride(0), key_c.stride(1), key_c.stride(2),
        key_out.stride(0), key_out.stride(1), key_out.stride(2),
        key_c.size(1));
  } else {
    fused_rope_kernel<T, C, Acc><<<
        rope_blocks(query_pairs + key_pairs), 256, 0,
        getCurrentCUDAStream().stream()>>>(
        query_c.data_ptr<T>(), query_out.data_ptr<T>(), key_c.data_ptr<T>(),
        key_out.data_ptr<T>(), cos_c.data_ptr<C>(), sin_c.data_ptr<C>(),
        query_pairs, key_pairs, query_tokens, key_tokens, table.half_dim,
        table.rows, position_offset);
  }
  TP_CUDA_CHECK(cudaGetLastError());
  return std::make_tuple(query_out, key_out);
}

template <typename T>
Tensor rope_single_dispatch(const Tensor& input, const Tensor& cos,
                            const Tensor& sin, const RopeTable& table,
                            int64_t tokens, int64_t position_offset) {
  switch (cos.dtype()) {
    case DType::Float32:
      return rope_single_typed<T, float>(input, cos, sin, table, tokens,
                                         position_offset);
    case DType::Float64:
      return rope_single_typed<T, double>(input, cos, sin, table, tokens,
                                          position_offset);
    case DType::Float16:
      return rope_single_typed<T, tensorplay::Half>(
          input, cos, sin, table, tokens, position_offset);
    case DType::BFloat16:
      return rope_single_typed<T, tensorplay::BFloat16>(
          input, cos, sin, table, tokens, position_offset);
    default:
      TP_THROW(NotImplementedError, "rotary_embedding: unsupported table dtype");
  }
}

template <typename T>
Tensor rope_single_backward_dispatch(const Tensor& grad_out, const Tensor& cos,
                                     const Tensor& sin,
                                     const RopeTable& table, int64_t tokens,
                                     int64_t position_offset) {
  switch (cos.dtype()) {
    case DType::Float32:
      return rope_single_backward_typed<T, float>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::Float64:
      return rope_single_backward_typed<T, double>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::Float16:
      return rope_single_backward_typed<T, tensorplay::Half>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::BFloat16:
      return rope_single_backward_typed<T, tensorplay::BFloat16>(
          grad_out, cos, sin, table, tokens, position_offset);
    default:
      TP_THROW(NotImplementedError,
               "rotary_embedding_backward: unsupported table dtype");
  }
}

template <typename T>
std::tuple<Tensor, Tensor> rope_pair_dispatch(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, const RopeTable& table, int64_t query_tokens,
    int64_t key_tokens, int64_t position_offset) {
  switch (cos.dtype()) {
    case DType::Float32:
      return rope_pair_typed<T, float>(query, key, cos, sin, table,
                                       query_tokens, key_tokens,
                                       position_offset);
    case DType::Float64:
      return rope_pair_typed<T, double>(query, key, cos, sin, table,
                                        query_tokens, key_tokens,
                                        position_offset);
    case DType::Float16:
      return rope_pair_typed<T, tensorplay::Half>(
          query, key, cos, sin, table, query_tokens, key_tokens,
          position_offset);
    case DType::BFloat16:
      return rope_pair_typed<T, tensorplay::BFloat16>(
          query, key, cos, sin, table, query_tokens, key_tokens,
          position_offset);
    default:
      TP_THROW(NotImplementedError, "fused_rope: unsupported table dtype");
  }
}

} // namespace

Tensor rotary_embedding_cuda(const Tensor& input, const Tensor& cos,
                             const Tensor& sin, int64_t position_offset) {
  const int64_t tokens = rope_tokens(input, "rotary_embedding");
  const RopeTable table = check_rope_table(
      cos, sin, input.size(-1) / 2, tokens, position_offset, input.device(),
      "rotary_embedding");
  switch (input.dtype()) {
    case DType::Float32:
      return rope_single_dispatch<float>(input, cos, sin, table, tokens,
                                         position_offset);
    case DType::Float64:
      return rope_single_dispatch<double>(input, cos, sin, table, tokens,
                                          position_offset);
    case DType::Float16:
      return rope_single_dispatch<tensorplay::Half>(
          input, cos, sin, table, tokens, position_offset);
    case DType::BFloat16:
      return rope_single_dispatch<tensorplay::BFloat16>(
          input, cos, sin, table, tokens, position_offset);
    default:
      TP_THROW(NotImplementedError, "rotary_embedding: unsupported input dtype");
  }
}

Tensor rotary_embedding_backward_cuda(const Tensor& grad_out,
                                      const Tensor& cos, const Tensor& sin,
                                      int64_t position_offset) {
  const int64_t tokens = rope_tokens(grad_out, "rotary_embedding_backward");
  const RopeTable table = check_rope_table(
      cos, sin, grad_out.size(-1) / 2, tokens, position_offset,
      grad_out.device(), "rotary_embedding_backward");
  switch (grad_out.dtype()) {
    case DType::Float32:
      return rope_single_backward_dispatch<float>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::Float64:
      return rope_single_backward_dispatch<double>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::Float16:
      return rope_single_backward_dispatch<tensorplay::Half>(
          grad_out, cos, sin, table, tokens, position_offset);
    case DType::BFloat16:
      return rope_single_backward_dispatch<tensorplay::BFloat16>(
          grad_out, cos, sin, table, tokens, position_offset);
    default:
      TP_THROW(NotImplementedError,
               "rotary_embedding_backward: unsupported input dtype");
  }
}

std::tuple<Tensor, Tensor> fused_rope_cuda(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, int64_t position_offset) {
  const int64_t query_tokens = rope_tokens(query, "fused_rope");
  const int64_t key_tokens = rope_tokens(key, "fused_rope");
  if (query.device() != key.device()) {
    TP_THROW(DeviceMismatchError,
             "fused_rope: query and key must be on the same device");
  }
  if (query.dtype() != key.dtype()) {
    TP_THROW(RuntimeError, "fused_rope: query and key must have the same dtype");
  }
  if (query.dim() != key.dim() || query.size(-1) != key.size(-1) ||
      query_tokens != key_tokens) {
    TP_THROW(RuntimeError,
             "fused_rope: query/key must have the same rank, token length, and head dimension");
  }
  const RopeTable table = check_rope_table(
      cos, sin, query.size(-1) / 2, query_tokens, position_offset,
      query.device(), "fused_rope");
  switch (query.dtype()) {
    case DType::Float32:
      return rope_pair_dispatch<float>(query, key, cos, sin, table,
                                       query_tokens, key_tokens,
                                       position_offset);
    case DType::Float64:
      return rope_pair_dispatch<double>(query, key, cos, sin, table,
                                        query_tokens, key_tokens,
                                        position_offset);
    case DType::Float16:
      return rope_pair_dispatch<tensorplay::Half>(
          query, key, cos, sin, table, query_tokens, key_tokens,
          position_offset);
    case DType::BFloat16:
      return rope_pair_dispatch<tensorplay::BFloat16>(
          query, key, cos, sin, table, query_tokens, key_tokens,
          position_offset);
    default:
      TP_THROW(NotImplementedError, "fused_rope: unsupported input dtype");
  }
}

// MoE expert compute on CUDA: ragged grouped GEMM.
//   - No-grad fast path: a single persistent tensor-op kernel walks every
//     group with descriptors built and clamped on the device; device-side
//     offsets never round-trip to the host (TP_GROUPED_MM_VALIDATE=1 forces
//     the eager check).  When the dtype/shape is outside the tensor-op
//     envelope the host bounds are materialized once and the plan-cached
//     cublasLt entry (gemm_impl) runs one pass over zero-copy slice views,
//     still writing straight into the preallocated output -- no per-group
//     dispatcher round-trips, no cat copy pass.
//   - GradMode path: differentiable composite (narrow/mm/cat through the
//     dispatcher) so CIA records inner nodes automatically.
Tensor grouped_mm_cuda(const Tensor& self, const Tensor& mat2,
                       const Tensor& offs) {
  if (self.dim() != 2 || mat2.dim() != 3) {
    TP_THROW(RuntimeError,
             "grouped_mm(): expected 2D self and 3D mat2, got ", self.dim(),
             "D and ", mat2.dim(), "D");
  }
  const int64_t M = self.size(0), K = self.size(1);
  const int64_t G = mat2.size(0);
  const int64_t N = mat2.size(2);
  if (mat2.size(1) != K) {
    TP_THROW(RuntimeError,
             "grouped_mm(): self.size(1) must match mat2.size(1): ", K,
             " vs ", mat2.size(1));
  }
  if (offs.dim() != 1 || offs.numel() != G) {
    TP_THROW(RuntimeError,
             "grouped_mm(): offs must be 1D of length mat2.size(0)=", G,
             ", got ", offs.dim(), "D/", offs.numel(), " elements");
  }
  if (offs.dtype() != DType::Int32 && offs.dtype() != DType::Int64) {
    TP_THROW(TypeError, "grouped_mm(): offs must be int32 or int64");
  }
  const Tensor offs_c = offs.is_contiguous() ? offs : offs.contiguous();

  // Host validation reads the loop bounds up front: free when the offsets
  // already live on the host, a stream-scoped D2H copy when they do not.
  // Device-resident offsets skip that round trip entirely (the tensor-op
  // path derives and clamps every descriptor on the device); setting
  // TP_GROUPED_MM_VALIDATE restores the eager check for debugging.
  static const bool strict_validate =
      std::getenv("TP_GROUPED_MM_VALIDATE") != nullptr;
  const bool offs_on_host = offs_c.device().type() != DeviceType::CUDA;
  std::vector<unsigned char> hoff;
  std::vector<int64_t> ends(static_cast<size_t>(G));
  int64_t max_group_rows = 0;
  bool host_validated = false;
  auto read_off = [&](int64_t i) -> int64_t {
    return offs_c.dtype() == DType::Int32
               ? static_cast<int64_t>(
                     reinterpret_cast<const int32_t*>(hoff.data())[i])
               : reinterpret_cast<const int64_t*>(hoff.data())[i];
  };
  auto validate_host = [&]() {
    const int64_t nbytes =
        G * (offs_c.dtype() == DType::Int32 ? 4 : 8);
    hoff.resize(static_cast<size_t>(nbytes));
    if (offs_on_host) {
      std::memcpy(hoff.data(), offs_c.data_ptr(), static_cast<size_t>(nbytes));
    } else {
      cudaStream_t cur = getCurrentCUDAStream().stream();
      TP_CUDA_CHECK(cudaMemcpyAsync(hoff.data(), offs_c.data_ptr(), nbytes,
                                    cudaMemcpyDeviceToHost, cur));
      TP_CUDA_CHECK(cudaStreamSynchronize(cur));
    }
    int64_t covered = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      if (end < covered || end > M) {
        TP_THROW(RuntimeError,
                 "grouped_mm(): offs must be non-decreasing in [0, M_total=", M,
                 "], got offs[", g, "]=", end);
      }
      max_group_rows = std::max(max_group_rows, end - covered);
      ends[static_cast<size_t>(g)] = end;
      covered = end;
    }
    host_validated = true;
  };
  if (offs_on_host || strict_validate) validate_host();

  const bool needs_grad =
      GradMode::is_enabled() && (self.requires_grad() || mat2.requires_grad());
  if (needs_grad) {
    // Differentiable composite: dispatcher primitives record inner nodes.
    if (!host_validated) validate_host();
    std::vector<Tensor> parts;
    parts.reserve(G + 1);
    int64_t start = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      const int64_t len = end - start;
      if (len > 0) {
        Tensor wg = tpx::ops::narrow(mat2, 0, g, 1);
        wg = tpx::ops::reshape(wg, {K, N});
        parts.push_back(
            tpx::ops::mm(tpx::ops::narrow(self, 0, start, len), wg));
      }
      start = end;
    }
    if (start < M) {
      parts.push_back(tpx::ops::zeros({M - start, N}, self.dtype(),
                                      self.device(), false, false));
    }
    if (parts.empty()) {
      return tpx::ops::zeros({M, N}, self.dtype(), self.device(), false,
                             false);
    }
    return tpx::ops::cat(parts, 0);
  }

  // Fast path: one persistent tensor-op kernel walks every group with
  // descriptors built on the device.  `ends_host == nullptr` selects the
  // synchronization-free mode -- the kernel clamps malformed offsets and
  // zeroes uncovered tail rows itself.  When the dtype/shape is outside the
  // tensor-op envelope the host bounds are materialized (one D2H copy, only
  // here) and the plan-cached cublasLt entry (gemm_impl) runs one pass over
  // zero-copy slice views, still writing straight into the preallocated
  // output -- no per-group dispatcher round-trips, no cat copy pass.
  Tensor out = Tensor::empty({M, N}, self.dtype(), self.device());
  if (host_validated && (G == 0 || ends[static_cast<size_t>(G - 1)] < M)) {
    zero_matmul_output_cuda(out);
  }
  if (!try_grouped_gemm_tensor_op(
          self, mat2, offs_c, out,
          host_validated ? ends.data() : nullptr,
          // Without host-validated bounds the per-group row count is only
          // bounded by M; the uniform-split average keeps the tile choice
          // from overshooting on decode-sized batches.
          host_validated ? max_group_rows : (G > 0 ? (M + G - 1) / G : M))) {
    if (!host_validated) validate_host();
    int64_t start = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      const int64_t len = end - start;
      if (len > 0) {
        Tensor aslice = self.slice(0, start, end);
        Tensor bg = mat2.select(0, g);          // [K, N], zero-copy
        Tensor oslice = out.slice(0, start, end);
        gemm_impl(aslice, bg, oslice, 1.0, 0.0, nullptr);
      }
      start = end;
    }
  }
  return out;
}

std::tuple<Tensor, Tensor> sdpa_math_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    const std::optional<Tensor>& dropout_mask,
    std::optional<double> scale, bool enable_gqa) {
  return tensorplay::composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal, dropout_mask, scale,
      enable_gqa);
}

std::tuple<Tensor, Tensor> native_multi_head_attention_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    int64_t embed_dim, int64_t num_head, const Tensor& qkv_weight,
    const Tensor& qkv_bias, const Tensor& proj_weight, const Tensor& proj_bias,
    const std::optional<Tensor>& mask, bool need_weights,
    bool average_attn_weights, std::optional<int64_t> mask_type) {
  return tensorplay::composite::native_mha_composite(
      query, key, value, embed_dim, num_head, qkv_weight, qkv_bias,
      proj_weight, proj_bias, mask, need_weights, average_attn_weights,
      mask_type);
}

int64_t fused_sdp_choice_cuda(const Tensor& query, const Tensor& key,
                              const Tensor& value,
                              const std::optional<Tensor>& attn_mask,
                              double dropout_p, bool is_causal,
                              std::optional<double> scale, bool enable_gqa) {
  auto& ctx = globalContext();
  const auto order = ctx.sdpPriorityOrder();
  for (SDPBackend backend : order) {
    switch (backend) {
      case SDPBackend::flash_attention:
        if (ctx.userEnabledFlashSDP() &&
            tensorplay::composite::fused_sdpa_schedule(
                query, key, value, attn_mask, dropout_p, scale, enable_gqa,
                is_causal) != tensorplay::composite::FusedSdpaSchedule::kNone) {
          return static_cast<int64_t>(SDPBackend::flash_attention);
        }
        break;
      case SDPBackend::cudnn_attention:
        if (ctx.userEnabledCuDNNSDP() &&
            can_use_cudnn_sdpa(query, key, value, attn_mask, dropout_p,
                               is_causal, enable_gqa, /*debug=*/false)) {
          return static_cast<int64_t>(SDPBackend::cudnn_attention);
        }
        break;
      case SDPBackend::math:
        if (ctx.userEnabledMathSDP()) {
          const DType dt = query.dtype();
          const bool math_ok = dt == DType::Float32 || dt == DType::Float64 ||
                               dt == DType::Float16 || dt == DType::BFloat16;
          if (math_ok) {
            return static_cast<int64_t>(SDPBackend::math);
          }
        }
        break;
      default:
        break;
    }
  }
  return static_cast<int64_t>(SDPBackend::error);
}

// The half-split rotation over a gathered table: the query and the key are
// rotated by one launch each, with the table naming every position.
namespace {

Tensor rope_neox_impl(const Tensor& input, const Tensor& cos,
                      const Tensor& sin, bool negate_sin) {
  if (input.dim() != 4) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: input must be 4D [batch, heads, tokens, width]");
  }
  if (!rope_float_dtype(input.dtype())) {
    TP_THROW(NotImplementedError,
             "fused_rope_neox: only float32/float64/float16/bfloat16 are "
             "supported");
  }
  const int64_t B = input.size(0), H = input.size(1);
  const int64_t tokens = input.size(2), D = input.size(3);
  if ((D & 1) != 0) {
    TP_THROW(RuntimeError, "fused_rope_neox: the head width must be even");
  }
  const int64_t half_dim = D / 2;
  if (cos.dim() != 3 || sin.dim() != 3 || cos.size(0) != B ||
      sin.size(0) != B || cos.size(1) != tokens || sin.size(1) != tokens ||
      cos.size(2) != half_dim || sin.size(2) != half_dim) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: cos and sin must be [batch, tokens, width/2]");
  }
  if (cos.dtype() != sin.dtype() || !rope_float_dtype(cos.dtype())) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: cos and sin must have the same floating dtype");
  }
  if (input.device() != cos.device() || input.device() != sin.device()) {
    TP_THROW(DeviceMismatchError,
             "fused_rope_neox: input and cos/sin must be on the same device");
  }
  // The innermost axis names the two elements of a pair, so it has to be
  // contiguous; the axes above it are read through their own strides.
  Tensor input_c = input.stride(3) == 1 ? input : input.contiguous();
  Tensor cos_c = cos.stride(2) == 1 ? cos : cos.contiguous();
  Tensor sin_c = sin.stride(2) == 1 ? sin : sin.contiguous();
  Tensor output = Tensor::empty({B, H, tokens, D}, input.dtype(),
                                input.device());
  if (output.numel() == 0) {
    return output;
  }
  switch (input.dtype()) {
    case DType::Float32:
      if (cos.dtype() == DType::Float32) {
        rope_neox_launch<float, float>(input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float64) {
        rope_neox_launch<float, double>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::Float64:
      if (cos.dtype() == DType::Float64) {
        rope_neox_launch<double, double>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::Float16:
      if (cos.dtype() == DType::Float16) {
        rope_neox_launch<tensorplay::Half, tensorplay::Half>(
            input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float32) {
        rope_neox_launch<tensorplay::Half, float>(input_c, output, cos_c, sin_c,
                                                  negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::BFloat16:
      if (cos.dtype() == DType::BFloat16) {
        rope_neox_launch<tensorplay::BFloat16, tensorplay::BFloat16>(
            input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float32) {
        rope_neox_launch<tensorplay::BFloat16, float>(input_c, output, cos_c,
                                                      sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    default:
      TP_THROW(NotImplementedError, "fused_rope_neox: unsupported dtype");
  }
  return output;
}

} // namespace

Tensor fused_rope_neox_cuda(const Tensor& input, const Tensor& cos,
                            const Tensor& sin) {
  return rope_neox_impl(input, cos, sin, /*negate_sin=*/false);
}

// The transpose of the half-split rotation is the rotation with the sine
// turned around, so the backward is the same kernel over the same table.
// The input is taken and not read: it keeps the graph connected, so a
// second derivative has a path to walk.
Tensor fused_rope_neox_backward_cuda(const Tensor& grad_out, const Tensor& input,
                                     const Tensor& cos, const Tensor& sin) {
  (void)input;
  return rope_neox_impl(grad_out, cos, sin, /*negate_sin=*/true);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, AttentionRopeKernels) {
  m.impl("_scaled_dot_product_attention_math", sdpa_math_cuda);
  m.impl("_native_multi_head_attention", native_multi_head_attention_cuda);
  m.impl("_fused_sdp_choice", fused_sdp_choice_cuda);
  m.impl("grouped_mm", grouped_mm_cuda);
  m.impl("rotary_embedding", rotary_embedding_cuda);
  m.impl("rotary_embedding_backward", rotary_embedding_backward_cuda);
  m.impl("fused_rope", fused_rope_cuda);
  m.impl("_fused_rope_neox", fused_rope_neox_cuda);
  m.impl("_fused_rope_neox_backward", fused_rope_neox_backward_cuda);
}

} // namespace cuda
} // namespace tensorplay
