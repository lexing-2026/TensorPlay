// Scaled dot-product attention backed by the CoreX flash-attention library
// (libixattnbkd).  Supports forward and backward passes for FP16, BF16 and
// FP32 tensors with causal masking, grouped-query attention, custom scales,
// dropout, and zero-copy BHSD/BSHD descriptor layouts.  Calls outside the
// library's envelope or when flash attention is disabled fall back to the
// composed math schedule.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Context.h"
#include "Exception.h"
#include "Allocator.h"
#include "CUDARuntime.h"
#include "CUDAGenerator.h"
#include "../composite/AttentionComposite.h"
#include "../composite/AttentionPrivate.h"

#include <ixattnbkd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

inline bool to_ixattn_dtype(DType dt, ixAttnBkdDataType_t* out) {
  switch (dt) {
    case DType::Float16:
      *out = IXATTNBKD_DATA_HALF;
      return true;
    case DType::BFloat16:
      *out = IXATTNBKD_DATA_BF16;
      return true;
    case DType::Float32:
      *out = IXATTNBKD_DATA_FLOAT;
      return true;
    default:
      return false;
  }
}

inline Tensor ensure_last_dim_contiguous(const Tensor& t) {
  return (t.dim() == 4 && t.stride(3) == 1) ? t : t.contiguous();
}

// Describe a 4D tensor in [B, S, H, D] logical order for ixattnbkd.
// When bhsd is true the input tensor is shaped [B, H, S, D] and its H/S axes
// are mapped through strides without copying memory.
inline ixAttnBkdTensorDesc make_tensor_desc(const Tensor& t, bool bhsd,
                                            ixAttnBkdDataType_t dt) {
  ixAttnBkdTensorDesc desc;
  desc.n_dims = 4;
  desc.dataType = dt;
  if (bhsd) {
    desc.dim = {
        static_cast<size_t>(t.size(0)),
        static_cast<size_t>(t.size(2)),
        static_cast<size_t>(t.size(1)),
        static_cast<size_t>(t.size(3)),
    };
    desc.stride = {
        static_cast<size_t>(t.stride(0)),
        static_cast<size_t>(t.stride(2)),
        static_cast<size_t>(t.stride(1)),
        static_cast<size_t>(t.stride(3)),
    };
  } else {
    desc.dim = {
        static_cast<size_t>(t.size(0)),
        static_cast<size_t>(t.size(1)),
        static_cast<size_t>(t.size(2)),
        static_cast<size_t>(t.size(3)),
    };
    desc.stride = {
        static_cast<size_t>(t.stride(0)),
        static_cast<size_t>(t.stride(1)),
        static_cast<size_t>(t.stride(2)),
        static_cast<size_t>(t.stride(3)),
    };
  }
  return desc;
}

inline ixAttnBkdTensorDesc make_lse_desc(int64_t B, int64_t Hq, int64_t Sq) {
  ixAttnBkdTensorDesc desc;
  desc.n_dims = 3;
  desc.dim = {
      static_cast<size_t>(B),
      static_cast<size_t>(Hq),
      static_cast<size_t>(Sq),
  };
  desc.stride = {
      static_cast<size_t>(Hq * Sq),
      static_cast<size_t>(Sq),
      1,
  };
  desc.dataType = IXATTNBKD_DATA_FLOAT;
  return desc;
}

inline ixAttnBkdImpMode_t preferred_imp_mode(DType dt, int64_t head_dim) {
  // High-throughput tensor-op mode serves FP16/BF16 with head dim 64 or 128;
  // other head widths and FP32 run through the general memory-efficient mode.
  if ((dt == DType::Float16 || dt == DType::BFloat16) &&
      (head_dim == 64 || head_dim == 128)) {
    return IXATTNBKD_FATTN_PERF_MODE;
  }
  return IXATTNBKD_FATTN_MEM_MODE;
}

inline bool flash_attention_allowed_by_context() {
  return globalContext().userEnabledFlashSDP() ||
         globalContext().userEnabledMemEfficientSDP();
}

bool ixattn_sdpa_eligible(const Tensor& query, const Tensor& key,
                          const Tensor& value,
                          const std::optional<Tensor>& attn_mask,
                          double dropout_p, bool enable_gqa,
                          bool allow_dropout) {
  if (!flash_attention_allowed_by_context()) return false;
  if (attn_mask.has_value()) return false;
  if (dropout_p < 0.0 || dropout_p >= 1.0) return false;
  if (!allow_dropout && dropout_p != 0.0) return false;
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return false;

  ixAttnBkdDataType_t dt;
  if (!to_ixattn_dtype(query.dtype(), &dt)) return false;
  if (key.dtype() != query.dtype() || value.dtype() != query.dtype()) {
    return false;
  }

  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Sq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Sk = key.size(2);

  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Sq <= 0 || Sk <= 0 || D <= 0) {
    return false;
  }
  if (D > 256 || (D % 8) != 0) return false;
  if (key.size(0) != B || value.size(0) != B) return false;
  if (value.size(1) != Hkv || value.size(2) != Sk) return false;
  if (key.size(3) != D || value.size(3) != D) return false;
  if (enable_gqa ? (Hq % Hkv != 0) : (Hq != Hkv)) return false;
  return true;
}

bool run_ixattn_forward(const Tensor& query_in, const Tensor& key_in,
                        const Tensor& value_in, bool bhsd, bool is_causal,
                        uint32_t causal_mode, double dropout_p,
                        std::optional<double> scale, bool need_lse,
                        Tensor* out_tensor, Tensor* lse_tensor,
                        const ixAttnBkdPhiloxState* philox_override = nullptr,
                        int64_t* seed_writeback = nullptr,
                        int64_t* offset_writeback = nullptr) {
  ixAttnBkdDataType_t dt;
  if (!to_ixattn_dtype(query_in.dtype(), &dt)) return false;

  Tensor q = ensure_last_dim_contiguous(query_in);
  Tensor k = ensure_last_dim_contiguous(key_in);
  Tensor v = ensure_last_dim_contiguous(value_in);

  const int64_t B = q.size(0);
  const int64_t Hq = bhsd ? q.size(1) : q.size(2);
  const int64_t Sq = bhsd ? q.size(2) : q.size(1);
  const int64_t D = q.size(3);
  const int64_t Hkv = bhsd ? k.size(1) : k.size(2);
  const int64_t Sk = bhsd ? k.size(2) : k.size(1);

  std::vector<int64_t> out_shape =
      bhsd ? std::vector<int64_t>{B, Hq, Sq, D}
           : std::vector<int64_t>{B, Sq, Hq, D};
  Tensor out = Tensor::empty(out_shape, q.dtype(), q.device());
  // Backend dropout path requires a valid softmax LSE buffer even when the caller discards it.
  const bool alloc_lse = need_lse || (dropout_p > 0.0);
  Tensor lse;
  if (alloc_lse) {
    lse = Tensor::empty({B, Hq, Sq}, DType::Float32, q.device());
  }

  ixAttnBkdTensorDesc q_desc = make_tensor_desc(q, bhsd, dt);
  ixAttnBkdTensorDesc k_desc = make_tensor_desc(k, bhsd, dt);
  ixAttnBkdTensorDesc v_desc = make_tensor_desc(v, bhsd, dt);
  ixAttnBkdTensorDesc o_desc = make_tensor_desc(out, bhsd, dt);
  ixAttnBkdTensorDesc m_desc;
  ixAttnBkdTensorDesc lse_desc =
      alloc_lse ? make_lse_desc(B, Hq, Sq) : ixAttnBkdTensorDesc{};

  ixAttnBkdConfigInfo cfg;
  cfg.stream = static_cast<void*>(getCurrentCUDAStream().stream());
  cfg.softmax_scale = static_cast<float>(
      scale.has_value() ? *scale : (1.0 / std::sqrt(static_cast<double>(D))));
  cfg.dropout_prob = static_cast<float>(dropout_p);
  Tensor rng_scratch;
  if (philox_override != nullptr) {
    cfg.philox_args = *philox_override;
    cfg.seed = seed_writeback;
    cfg.extragraph_offset = offset_writeback;
  } else if (dropout_p > 0.0) {
    const uint64_t inc =
        static_cast<uint64_t>(B) * static_cast<uint64_t>(Hq) * 64ULL;
    PhiloxCudaState st = philox_cuda_state(inc);
    if (st.captured) {
      cfg.philox_args = ixAttnBkdPhiloxState(
          const_cast<int64_t*>(reinterpret_cast<const int64_t*>(st.seed_dev)),
          const_cast<int64_t*>(reinterpret_cast<const int64_t*>(st.offset_dev)),
          static_cast<uint32_t>(st.offset_intragraph));
    } else {
      cfg.philox_args = ixAttnBkdPhiloxState(st.seed, st.offset);
    }
  }
  if (dropout_p > 0.0 && (cfg.seed == nullptr || cfg.extragraph_offset == nullptr)) {
    // Backend writes back seed and offset through device pointers whenever dropout is active.
    rng_scratch = Tensor::empty({2}, DType::Int64, q.device());
    int64_t* p = rng_scratch.data_ptr<int64_t>();
    if (cfg.seed == nullptr) cfg.seed = p;
    if (cfg.extragraph_offset == nullptr) cfg.extragraph_offset = p + 1;
  }
  cfg.is_causal = is_causal;
  cfg.causal_mode = causal_mode;
  cfg.return_softmax_lse = alloc_lse;
  cfg.is_alibi = false;
  cfg.is_unpad = false;
  cfg.batch = static_cast<unsigned>(B);
  cfg.max_seq_len_src = static_cast<unsigned>(Sk);
  cfg.max_seq_len_trg = static_cast<unsigned>(Sq);

  const ixAttnBkdImpMode_t primary = preferred_imp_mode(q.dtype(), D);
  const ixAttnBkdImpMode_t modes[2] = {primary, IXATTNBKD_FATTN_MEM_MODE};
  const int n_modes = (primary == IXATTNBKD_FATTN_MEM_MODE) ? 1 : 2;

  for (int i = 0; i < n_modes; ++i) {
    cfg.imp_mode = modes[i];
    size_t ws_bytes = 0;
    if (ixAttnBkdGetFlashAttnFwdBuffSize(
            static_cast<uint32_t>(B), static_cast<uint32_t>(Hq),
            static_cast<uint32_t>(Hkv), static_cast<uint32_t>(Sk),
            static_cast<uint32_t>(Sq), static_cast<uint32_t>(D),
            static_cast<uint32_t>(D), &ws_bytes,
            cfg.imp_mode) != IXATTNBKD_STATUS_SUCCESS) {
      continue;
    }
    DataPtr ws_guard;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
      ws_guard = getAllocator(DeviceType::CUDA)->allocate(ws_bytes, q.device());
      ws_ptr = ws_guard.get();
    }
    const ixAttnBkdStatus_t st = ixAttnBkdFlashAttnForward(
        cfg, q_desc, k_desc, v_desc, m_desc, o_desc, lse_desc, q.data_ptr(),
        k.data_ptr(), v.data_ptr(), nullptr, nullptr, nullptr, nullptr, nullptr,
        ws_ptr, out.data_ptr(), alloc_lse ? lse.data_ptr() : nullptr);
    if (st == IXATTNBKD_STATUS_SUCCESS) {
      *out_tensor = std::move(out);
      if (need_lse && lse_tensor != nullptr) {
        *lse_tensor = std::move(lse);
      }
      return true;
    }
  }
  return false;
}

bool run_ixattn_backward(const Tensor& grad_out_in, const Tensor& query_in,
                         const Tensor& key_in, const Tensor& value_in,
                         const Tensor& out_in, const Tensor& lse_in, bool bhsd,
                         bool is_causal, uint32_t causal_mode,
                         double dropout_p, std::optional<double> scale,
                         Tensor* dq_out, Tensor* dk_out, Tensor* dv_out,
                         const ixAttnBkdPhiloxState* philox_override = nullptr) {
  ixAttnBkdDataType_t dt;
  if (!to_ixattn_dtype(query_in.dtype(), &dt)) return false;

  Tensor go = ensure_last_dim_contiguous(grad_out_in);
  Tensor q = ensure_last_dim_contiguous(query_in);
  Tensor k = ensure_last_dim_contiguous(key_in);
  Tensor v = ensure_last_dim_contiguous(value_in);
  Tensor o = ensure_last_dim_contiguous(out_in);
  Tensor lse = lse_in.is_contiguous() ? lse_in : lse_in.contiguous();

  const int64_t B = q.size(0);
  const int64_t Hq = bhsd ? q.size(1) : q.size(2);
  const int64_t Sq = bhsd ? q.size(2) : q.size(1);
  const int64_t D = q.size(3);
  const int64_t Hkv = bhsd ? k.size(1) : k.size(2);
  const int64_t Sk = bhsd ? k.size(2) : k.size(1);

  if (lse.dtype() != DType::Float32 || lse.numel() != B * Hq * Sq) {
    return false;
  }

  std::vector<int64_t> q_shape =
      bhsd ? std::vector<int64_t>{B, Hq, Sq, D}
           : std::vector<int64_t>{B, Sq, Hq, D};
  std::vector<int64_t> kv_shape =
      bhsd ? std::vector<int64_t>{B, Hkv, Sk, D}
           : std::vector<int64_t>{B, Sk, Hkv, D};
  Tensor dq = Tensor::empty(q_shape, q.dtype(), q.device());
  Tensor dk = Tensor::empty(kv_shape, k.dtype(), k.device());
  Tensor dv = Tensor::empty(kv_shape, v.dtype(), v.device());

  ixAttnBkdTensorDesc q_desc = make_tensor_desc(q, bhsd, dt);
  ixAttnBkdTensorDesc k_desc = make_tensor_desc(k, bhsd, dt);
  ixAttnBkdTensorDesc v_desc = make_tensor_desc(v, bhsd, dt);
  ixAttnBkdTensorDesc o_desc = make_tensor_desc(o, bhsd, dt);
  ixAttnBkdTensorDesc do_desc = make_tensor_desc(go, bhsd, dt);
  ixAttnBkdTensorDesc dq_desc = make_tensor_desc(dq, bhsd, dt);
  ixAttnBkdTensorDesc dk_desc = make_tensor_desc(dk, bhsd, dt);
  ixAttnBkdTensorDesc dv_desc = make_tensor_desc(dv, bhsd, dt);
  ixAttnBkdTensorDesc m_desc;
  ixAttnBkdTensorDesc lse_desc = make_lse_desc(B, Hq, Sq);

  ixAttnBkdConfigInfo cfg;
  cfg.stream = static_cast<void*>(getCurrentCUDAStream().stream());
  cfg.softmax_scale = static_cast<float>(
      scale.has_value() ? *scale : (1.0 / std::sqrt(static_cast<double>(D))));
  cfg.dropout_prob = static_cast<float>(dropout_p);
  if (philox_override != nullptr) {
    cfg.philox_args = *philox_override;
  }
  cfg.is_causal = is_causal;
  cfg.causal_mode = causal_mode;
  cfg.return_softmax_lse = true;
  cfg.is_alibi = false;
  cfg.is_unpad = false;
  cfg.batch = static_cast<unsigned>(B);
  cfg.max_seq_len_src = static_cast<unsigned>(Sk);
  cfg.max_seq_len_trg = static_cast<unsigned>(Sq);

  const ixAttnBkdImpMode_t primary = preferred_imp_mode(q.dtype(), D);
  const ixAttnBkdImpMode_t modes[2] = {primary, IXATTNBKD_FATTN_MEM_MODE};
  const int n_modes = (primary == IXATTNBKD_FATTN_MEM_MODE) ? 1 : 2;

  for (int i = 0; i < n_modes; ++i) {
    cfg.imp_mode = modes[i];
    size_t ws_bytes = 0;
    if (ixAttnBkdGetFlashAttnBwdBuffSize(
            static_cast<uint32_t>(B), static_cast<uint32_t>(Hq),
            static_cast<uint32_t>(Hkv), static_cast<uint32_t>(Sk),
            static_cast<uint32_t>(Sq), static_cast<uint32_t>(D),
            static_cast<uint32_t>(D), static_cast<uint32_t>(B * Sq), false,
            &ws_bytes, cfg.imp_mode) != IXATTNBKD_STATUS_SUCCESS) {
      continue;
    }
    DataPtr ws_guard;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
      ws_guard = getAllocator(DeviceType::CUDA)->allocate(ws_bytes, q.device());
      ws_ptr = ws_guard.get();
    }
    const ixAttnBkdStatus_t st = ixAttnBkdFlashAttnBackward(
        cfg, q_desc, k_desc, v_desc, o_desc, m_desc, lse_desc, dq_desc,
        dk_desc, dv_desc, do_desc, q.data_ptr(), k.data_ptr(), v.data_ptr(),
        o.data_ptr(), go.data_ptr(), nullptr, nullptr, nullptr, nullptr,
        nullptr, lse.data_ptr(), ws_ptr, dq.data_ptr(), dk.data_ptr(),
        dv.data_ptr());
    if (st == IXATTNBKD_STATUS_SUCCESS) {
      *dq_out = std::move(dq);
      *dk_out = std::move(dk);
      *dv_out = std::move(dv);
      return true;
    }
  }
  return false;
}

Tensor sdpa_corex(const Tensor& query, const Tensor& key, const Tensor& value,
                  const std::optional<Tensor>& attn_mask, double dropout_p,
                  bool is_causal, std::optional<double> scale,
                  bool enable_gqa) {
  if (ixattn_sdpa_eligible(query, key, value, attn_mask, dropout_p, enable_gqa,
                           /*allow_dropout=*/true)) {
    Tensor out;
    if (run_ixattn_forward(query, key, value, /*bhsd=*/true, is_causal,
                           /*causal_mode=*/0, dropout_p, scale,
                           /*need_lse=*/false, &out, nullptr)) {
      return out;
    }
  }
  return std::get<0>(composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal, std::nullopt, scale,
      enable_gqa));
}

std::tuple<Tensor, Tensor> sdpa_corex_with_lse(
    const Tensor& query, const Tensor& key, const Tensor& value, bool is_causal,
    int64_t impl) {
  if (impl == 0 &&
      ixattn_sdpa_eligible(query, key, value, std::nullopt, 0.0,
                           /*enable_gqa=*/false, /*allow_dropout=*/false)) {
    Tensor out, lse;
    if (run_ixattn_forward(query, key, value, /*bhsd=*/true, is_causal,
                           /*causal_mode=*/0, 0.0, std::nullopt,
                           /*need_lse=*/true, &out, &lse)) {
      return {std::move(out), std::move(lse)};
    }
  }
  return composite::sdpa_math_composite_with_lse(
      query, key, value, std::nullopt, 0.0, is_causal, std::nullopt,
      std::nullopt, false);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_corex_backward(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double dropout_p, bool is_causal, std::optional<double> scale,
    bool enable_gqa) {
  if (grad_output.defined() && grad_output.dtype() == query.dtype() &&
      ixattn_sdpa_eligible(query, key, value, attn_mask, dropout_p, enable_gqa,
                           /*allow_dropout=*/false)) {
    Tensor out, lse, dq, dk, dv;
    if (run_ixattn_forward(query, key, value, /*bhsd=*/true, is_causal,
                           /*causal_mode=*/0, 0.0, scale, /*need_lse=*/true,
                           &out, &lse) &&
        run_ixattn_backward(grad_output, query, key, value, out, lse,
                            /*bhsd=*/true, is_causal, /*causal_mode=*/0, 0.0,
                            scale, &dq, &dk, &dv)) {
      return {std::move(dq), std::move(dk), std::move(dv)};
    }
  }
  return composite::sdpa_math_backward_composite(
      grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale,
      enable_gqa);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_corex_backward_with_lse(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal, int64_t impl) {
  if (impl == 0 && grad_output.defined() && output.defined() &&
      logsumexp.defined() && grad_output.dtype() == query.dtype() &&
      output.dtype() == query.dtype() &&
      ixattn_sdpa_eligible(query, key, value, std::nullopt, 0.0,
                           /*enable_gqa=*/false, /*allow_dropout=*/false)) {
    Tensor dq, dk, dv;
    if (run_ixattn_backward(grad_output, query, key, value, output, logsumexp,
                            /*bhsd=*/true, is_causal, /*causal_mode=*/0, 0.0,
                            std::nullopt, &dq, &dk, &dv)) {
      return {std::move(dq), std::move(dk), std::move(dv)};
    }
  }
  return composite::sdpa_math_backward_composite(
      grad_output, query, key, value, std::nullopt, 0.0, is_causal,
      std::nullopt, false);
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> flash_attention_forward_corex(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& cum_seq_q,
    const std::optional<Tensor>& cum_seq_k, int64_t max_q, int64_t max_k,
    double dropout_p, bool is_causal, bool return_debug_mask,
    std::optional<double> scale, std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& seqused_k,
    const std::optional<Tensor>& alibi_slopes,
    const std::optional<Tensor>& block_table,
    std::optional<int64_t> num_splits) {
  const bool packed = cum_seq_q.has_value();
  const int64_t left = window_size_left.value_or(-1);
  const int64_t right = is_causal ? 0 : window_size_right.value_or(-1);
  const bool plain_window = left < 0 && (right < 0 || right == 0);
  const bool causal = (right == 0);

  if (!packed && !cum_seq_k.has_value() && !seqused_k.has_value() &&
      !alibi_slopes.has_value() && !block_table.has_value() &&
      !return_debug_mask && plain_window && query.dim() == 4 &&
      key.dim() == 4 && value.dim() == 4 && dropout_p >= 0.0 &&
      dropout_p < 1.0) {
    // Inputs arrive in [B, S, H, D] order.
    const int64_t B = query.size(0);
    const int64_t Sq = query.size(1);
    const int64_t Hq = query.size(2);
    const int64_t D = query.size(3);
    const int64_t Sk = key.size(1);
    const int64_t Hkv = key.size(2);
    ixAttnBkdDataType_t dt;
    if (to_ixattn_dtype(query.dtype(), &dt) && key.dtype() == query.dtype() &&
        value.dtype() == query.dtype() && B > 0 && Sq > 0 && Sk > 0 &&
        Hq > 0 && Hkv > 0 && D > 0 && D <= 256 && (D % 8) == 0 &&
        (Hq % Hkv) == 0 && key.size(0) == B && value.size(0) == B &&
        value.size(1) == Sk && value.size(2) == Hkv && key.size(3) == D &&
        value.size(3) == D) {
      Tensor rng_state = Tensor::zeros({2}, DType::Int64, Device(DeviceType::CPU));
      ixAttnBkdPhiloxState philox;
      if (dropout_p > 0.0) {
        const uint64_t inc =
            static_cast<uint64_t>(B) * static_cast<uint64_t>(Hq) * 64ULL;
        auto [seed, offset] = philox_engine_inputs(inc);
        philox = ixAttnBkdPhiloxState(seed, offset);
        int64_t* rng_ptr = rng_state.data_ptr<int64_t>();
        rng_ptr[0] = static_cast<int64_t>(seed);
        rng_ptr[1] = static_cast<int64_t>(offset);
      }
      Tensor out, lse;
      // Flash attention convention aligns causal masks to the bottom-right when
      // Sq != Sk (causal_mode = 1); when Sq == Sk both alignments coincide.
      const uint32_t cmode = (Sq == Sk) ? 0u : 1u;
      if (run_ixattn_forward(query, key, value, /*bhsd=*/false, causal, cmode,
                             dropout_p, scale, /*need_lse=*/true, &out, &lse,
                             dropout_p > 0.0 ? &philox : nullptr)) {
        Tensor unused = Tensor::empty({0}, DType::Float32, query.device());
        Tensor dbg = Tensor::empty({0}, query.dtype(), query.device());
        return {std::move(out), std::move(lse), std::move(rng_state),
                std::move(unused), std::move(dbg)};
      }
    }
  }
  return composite::attention::flash_forward(
      query, key, value, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
      is_causal, return_debug_mask, scale, window_size_left, window_size_right,
      seqused_k, alibi_slopes, block_table, num_splits);
}

std::tuple<Tensor, Tensor, Tensor> flash_attention_backward_corex(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& cum_seq_q, const Tensor& cum_seq_k, int64_t max_q,
    int64_t max_k, double dropout_p, bool is_causal, const Tensor& rng_state,
    const Tensor& unused, std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right) {
  const int64_t left = window_size_left.value_or(-1);
  const int64_t right = is_causal ? 0 : window_size_right.value_or(-1);
  const bool plain_window = left < 0 && (right < 0 || right == 0);
  const bool causal = (right == 0);

  if (grad_out.defined() && !cum_seq_q.defined() && !cum_seq_k.defined() &&
      plain_window && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      dropout_p >= 0.0 && dropout_p < 1.0) {
    const int64_t B = query.size(0);
    const int64_t Sq = query.size(1);
    const int64_t Hq = query.size(2);
    const int64_t D = query.size(3);
    const int64_t Sk = key.size(1);
    const int64_t Hkv = key.size(2);
    ixAttnBkdDataType_t dt;
    if (to_ixattn_dtype(query.dtype(), &dt) && key.dtype() == query.dtype() &&
        value.dtype() == query.dtype() && grad_out.dtype() == query.dtype() &&
        out.dtype() == query.dtype() && B > 0 && Sq > 0 && Sk > 0 &&
        Hq > 0 && Hkv > 0 && D > 0 && D <= 256 && (D % 8) == 0 &&
        (Hq % Hkv) == 0 && key.size(0) == B && value.size(0) == B &&
        value.size(1) == Sk && value.size(2) == Hkv && key.size(3) == D &&
        value.size(3) == D) {
      ixAttnBkdPhiloxState philox;
      bool have_philox = false;
      if (dropout_p > 0.0 && rng_state.defined() && rng_state.numel() >= 2) {
        Tensor rng_cpu =
            rng_state.device().type() == DeviceType::CPU
                ? rng_state.contiguous()
                : rng_state.to(Device(DeviceType::CPU)).contiguous();
        if (rng_cpu.dtype() == DType::Int64) {
          const int64_t* p = rng_cpu.data_ptr<int64_t>();
          philox = ixAttnBkdPhiloxState(static_cast<uint64_t>(p[0]),
                                        static_cast<uint64_t>(p[1]));
          have_philox = true;
        }
      }
      if (dropout_p == 0.0 || have_philox) {
        Tensor dq, dk, dv;
        const uint32_t cmode = (Sq == Sk) ? 0u : 1u;
        if (run_ixattn_backward(grad_out, query, key, value, out, logsumexp,
                                /*bhsd=*/false, causal, cmode, dropout_p, scale,
                                &dq, &dk, &dv,
                                have_philox ? &philox : nullptr)) {
          return {std::move(dq), std::move(dk), std::move(dv)};
        }
      }
    }
  }
  return composite::attention::flash_backward(
      grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q,
      max_k, dropout_p, is_causal, rng_state, unused, scale, window_size_left,
      window_size_right);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SdpaCorex) {
  m.impl("scaled_dot_product_attention", sdpa_corex);
  m.impl("scaled_dot_product_attention_backward", sdpa_corex_backward);
  m.impl("_scaled_dot_product_attention_with_lse", sdpa_corex_with_lse);
  m.impl("_scaled_dot_product_attention_backward_with_lse",
         sdpa_corex_backward_with_lse);
  m.impl("_flash_attention_forward", flash_attention_forward_corex);
  m.impl("_flash_attention_backward", flash_attention_backward_corex);
}

}  // namespace cuda
}  // namespace tensorplay
