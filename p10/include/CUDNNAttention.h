#pragma once

#include "Macros.h"
#include "Tensor.h"

#include <optional>

namespace tensorplay {
namespace cuda {

// Returns true when the cuDNN graph SDPA backend is compiled in and supported
// by the active CUDA device and runtime cuDNN library.
P10_API bool is_cudnn_sdpa_available();

// Returns true when a dense 4D scaled dot-product attention call can execute
// on the cuDNN SDPA backend. When `debug` is true, logs the rejection reason.
P10_API bool can_use_cudnn_sdpa(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool enable_gqa,
    bool debug = false);

// Executes fused cuDNN SDPA forward on 4D BHSD tensors (B, H, S, D).
// Returns true on success; returns false when the configuration is unsupported
// so the caller may fall back cleanly.
//
// On success:
// - `out` has shape (B, H_q, S_q, D_v) and query's dtype.
// - If `compute_logsumexp` is true, `lse` has shape (B, H_q, S_q, 1), Float32.
// - `philox_seed` and `philox_offset` are scalar Int64 CUDA tensors.
P10_API bool try_cudnn_sdpa_forward(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_bias,
    bool compute_logsumexp,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    Tensor& out,
    Tensor& lse,
    Tensor& philox_seed,
    Tensor& philox_offset);

// Executes fused cuDNN SDPA backward on 4D BHSD tensors.
// Returns true on success; returns false when the configuration is unsupported
// so the caller may fall back cleanly.
P10_API bool try_cudnn_sdpa_backward(
    const Tensor& grad_out,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& out,
    const Tensor& logsumexp,
    const Tensor& philox_seed,
    const Tensor& philox_offset,
    const std::optional<Tensor>& attn_bias,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    Tensor& dQ,
    Tensor& dK,
    Tensor& dV);

}  // namespace cuda
}  // namespace tensorplay
