#include "CUDNNAttention.h"

#include "Allocator.h"
#include "Context.h"
#include "CUDAContext.h"
#include "CUDAGenerator.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Tensor.h"

#if defined(TP_HAS_CUDNN_FRONTEND) && defined(USE_CUDNN) && !defined(USE_ROCM)
#include <cudnn.h>
#include <cudnn_frontend.h>
#include <cudnn_frontend_version.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace cuda {

#if !defined(TP_HAS_CUDNN_FRONTEND) || !defined(USE_CUDNN) || defined(USE_ROCM) || \
    !defined(CUDNN_VERSION) || (CUDNN_VERSION < 8900) || \
    !defined(CUDNN_FRONTEND_VERSION) || (CUDNN_FRONTEND_VERSION < 10100)

bool is_cudnn_sdpa_available() { return false; }

bool can_use_cudnn_sdpa(
    const Tensor&, const Tensor&, const Tensor&, const std::optional<Tensor>&,
    double, bool, bool, bool debug) {
  if (debug) {
    TP_WARN(
        "cuDNN attention can't be used because cuDNN graph SDPA is not "
        "enabled in this build");
  }
  return false;
}

bool try_cudnn_sdpa_forward(
    const Tensor&, const Tensor&, const Tensor&, const std::optional<Tensor>&,
    bool, double, bool, std::optional<double>, Tensor&, Tensor&, Tensor&,
    Tensor&) {
  return false;
}

bool try_cudnn_sdpa_backward(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const Tensor&, const Tensor&, const Tensor&, const std::optional<Tensor>&,
    double, bool, std::optional<double>, Tensor&, Tensor&, Tensor&) {
  return false;
}

#else

namespace fe = cudnn_frontend;

namespace {

enum MhaTensorUid : int64_t {
  kUidQ = 1,
  kUidK = 2,
  kUidV = 3,
  kUidO = 4,
  kUidBias = 5,
  kUidScale = 6,
  kUidSeed = 7,
  kUidOffset = 8,
  kUidLse = 9,
  kUidDO = 10,
  kUidDQ = 11,
  kUidDK = 12,
  kUidDV = 13,
};

struct DeviceCap {
  int major = 0;
  int minor = 0;
  bool valid = false;
};

DeviceCap query_device_cap(int device_index) {
  DeviceCap cap;
  if (device_index < 0 || device_index >= deviceCount()) {
    return cap;
  }
  if (cudaDeviceGetAttribute(&cap.major, cudaDevAttrComputeCapabilityMajor,
                             device_index) != cudaSuccess ||
      cudaDeviceGetAttribute(&cap.minor, cudaDevAttrComputeCapabilityMinor,
                             device_index) != cudaSuccess) {
    return cap;
  }
  cap.valid = true;
  return cap;
}

bool sm_supports_cudnn_sdpa(const DeviceCap& cap) {
  if (!cap.valid) return false;
  const int sm = cap.major * 10 + cap.minor;
  return sm >= 80 && sm <= 121;
}

long cudnn_runtime_version() {
  static const long ver = static_cast<long>(cudnnGetVersion());
  return ver;
}

bool to_fe_dtype(DType dt, fe::DataType_t& out) {
  switch (dt) {
    case DType::Float16:
      out = fe::DataType_t::HALF;
      return true;
    case DType::BFloat16:
      out = fe::DataType_t::BFLOAT16;
      return true;
    case DType::Float32:
      out = fe::DataType_t::FLOAT;
      return true;
    default:
      return false;
  }
}

std::vector<int64_t> tensor_dims(const Tensor& t) {
  std::vector<int64_t> out(static_cast<size_t>(t.dim()));
  for (int64_t i = 0; i < t.dim(); ++i) out[i] = t.size(i);
  return out;
}

std::vector<int64_t> tensor_strides(const Tensor& t) {
  std::vector<int64_t> out(static_cast<size_t>(t.dim()));
  for (int64_t i = 0; i < t.dim(); ++i) out[i] = t.stride(i);
  return out;
}

// Replace zero strides on size-1 dimensions with non-zero monotonic strides so
// cuDNN layout validation accepts broadcasted singleton axes.
std::vector<int64_t> fix_size_one_strides(const std::vector<int64_t>& sizes,
                                          std::vector<int64_t> strides) {
  const int dims = static_cast<int>(sizes.size());
  for (int d = dims - 1; d >= 0; --d) {
    if (sizes[d] == 1 && strides[d] == 0) {
      int64_t stride = 1;
      for (int d2 = d + 1; d2 < dims; ++d2) {
        stride *= std::max<int64_t>(sizes[d2], 1);
      }
      strides[d] = stride;
    }
  }
  return strides;
}

bool has_non_singleton_zero_stride(const Tensor& t) {
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1 && t.stride(d) == 0) {
      return true;
    }
  }
  return false;
}

bool needs_materialization_for_cudnn(const Tensor& t) {
  if (t.dim() != 4) return true;
  if (t.size(3) > 1 && t.stride(3) != 1) return true;
  if (has_non_singleton_zero_stride(t)) return true;
  return false;
}

// Normalizes a 2D/3D/4D additive float attention bias to a 4D CUDA tensor with
// dimensions broadcast-compatible with (B, H_q, S_q, S_kv) and contiguous last
// dimension. Returns std::nullopt if the bias cannot be represented for cuDNN.
std::optional<Tensor> prepare_cudnn_bias(const Tensor& raw_bias,
                                         int64_t b, int64_t h_q,
                                         int64_t s_q, int64_t s_kv,
                                         DType query_dtype,
                                         const Device& device) {
  if (!raw_bias.defined()) return std::nullopt;
  if (!raw_bias.device().is_cuda() || raw_bias.device() != device) return std::nullopt;
  if (raw_bias.dtype() != DType::Float16 &&
      raw_bias.dtype() != DType::BFloat16 &&
      raw_bias.dtype() != DType::Float32) {
    return std::nullopt;
  }

  Tensor bias = raw_bias;
  if (bias.dim() == 2) {
    bias = bias.unsqueeze(0).unsqueeze(0);
  } else if (bias.dim() == 3) {
    bias = bias.unsqueeze(0);
  } else if (bias.dim() != 4) {
    return std::nullopt;
  }

  const int64_t mb = bias.size(0);
  const int64_t mh = bias.size(1);
  const int64_t mq = bias.size(2);
  const int64_t mk = bias.size(3);
  if ((mb != 1 && mb != b) || (mh != 1 && mh != h_q) ||
      (mq != 1 && mq != s_q) || (mk != 1 && mk != s_kv)) {
    return std::nullopt;
  }

  // cuDNN SDPA expects bias last dimension to be S_kv (or broadcastable);
  // materialize if the last dimension is broadcast from 1 or non-unit-strided.
  if (mk != s_kv || (bias.size(3) > 1 && bias.stride(3) != 1) ||
      has_non_singleton_zero_stride(bias)) {
    std::vector<int64_t> target_shape = {mb, mh, mq, s_kv};
    bias = bias.expand(target_shape).contiguous();
  }
  (void)query_dtype;
  return bias;
}

// ---------------------------------------------------------------------------
// Bounded LRU cache for compiled cuDNN SDPA execution graphs
// ---------------------------------------------------------------------------

struct MhaGraphKey {
  int device_index = 0;
  bool is_backward = false;
  int io_dtype = 0;
  int bias_dtype = -1;
  int seed_dtype = -1;
  bool is_causal = false;
  bool return_lse = false;
  uint64_t dropout_bits = 0;
  std::array<int64_t, 4> q_dim{};
  std::array<int64_t, 4> q_stride{};
  std::array<int64_t, 4> k_dim{};
  std::array<int64_t, 4> k_stride{};
  std::array<int64_t, 4> v_dim{};
  std::array<int64_t, 4> v_stride{};
  std::array<int64_t, 4> o_dim{};
  std::array<int64_t, 4> o_stride{};
  std::array<int64_t, 4> bias_dim{};
  std::array<int64_t, 4> bias_stride{};
  std::array<int64_t, 4> lse_dim{};
  std::array<int64_t, 4> lse_stride{};
  std::array<int64_t, 4> do_stride{};
  std::array<int64_t, 4> dq_stride{};
  std::array<int64_t, 4> dk_stride{};
  std::array<int64_t, 4> dv_stride{};

  bool operator==(const MhaGraphKey& o) const = default;
};

struct MhaGraphKeyHash {
  static void combine(size_t& h, uint64_t v) {
    h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  static void combine_arr(size_t& h, const std::array<int64_t, 4>& a) {
    for (int64_t v : a) combine(h, static_cast<uint64_t>(v));
  }
  size_t operator()(const MhaGraphKey& k) const {
    size_t h = 0;
    combine(h, static_cast<uint64_t>(k.device_index));
    combine(h, static_cast<uint64_t>(k.is_backward));
    combine(h, static_cast<uint64_t>(k.io_dtype));
    combine(h, static_cast<uint64_t>(k.bias_dtype));
    combine(h, static_cast<uint64_t>(k.seed_dtype));
    combine(h, static_cast<uint64_t>(k.is_causal));
    combine(h, static_cast<uint64_t>(k.return_lse));
    combine(h, k.dropout_bits);
    combine_arr(h, k.q_dim);
    combine_arr(h, k.q_stride);
    combine_arr(h, k.k_dim);
    combine_arr(h, k.k_stride);
    combine_arr(h, k.v_dim);
    combine_arr(h, k.v_stride);
    combine_arr(h, k.o_dim);
    combine_arr(h, k.o_stride);
    combine_arr(h, k.bias_dim);
    combine_arr(h, k.bias_stride);
    combine_arr(h, k.lse_dim);
    combine_arr(h, k.lse_stride);
    combine_arr(h, k.do_stride);
    combine_arr(h, k.dq_stride);
    combine_arr(h, k.dk_stride);
    combine_arr(h, k.dv_stride);
    return h;
  }
};

std::array<int64_t, 4> to_arr4(const std::vector<int64_t>& v) {
  std::array<int64_t, 4> a{0, 0, 0, 0};
  for (size_t i = 0; i < std::min<size_t>(4, v.size()); ++i) a[i] = v[i];
  return a;
}

class MhaGraphLruCache {
 public:
  static constexpr size_t kMaxEntries = 512;

  struct Entry {
    // nullptr represents a negative-cached unsupported graph configuration.
    std::shared_ptr<fe::graph::Graph> graph;
    bool found = false;
  };

  Entry lookup(const MhaGraphKey& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) return {nullptr, false};
    lru_.splice(lru_.begin(), lru_, it->second);
    return {it->second->second, true};
  }

  void insert(const MhaGraphKey& key, std::shared_ptr<fe::graph::Graph> graph) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) {
      it->second->second = std::move(graph);
      lru_.splice(lru_.begin(), lru_, it->second);
      return;
    }
    if (lru_.size() >= kMaxEntries) {
      map_.erase(lru_.back().first);
      lru_.pop_back();
    }
    lru_.emplace_front(key, std::move(graph));
    map_[key] = lru_.begin();
  }

 private:
  using ListNode = std::pair<MhaGraphKey, std::shared_ptr<fe::graph::Graph>>;
  std::mutex mu_;
  std::list<ListNode> lru_;
  std::unordered_map<MhaGraphKey, std::list<ListNode>::iterator, MhaGraphKeyHash>
      map_;
};

MhaGraphLruCache& mha_graph_cache() {
  static MhaGraphLruCache* instance = new MhaGraphLruCache();
  return *instance;
}

uint64_t double_to_bits(double v) {
  uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v));
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::shared_ptr<fe::graph::Graph> build_forward_graph(
    cudnnHandle_t handle,
    fe::DataType_t io_dtype,
    const std::vector<int64_t>& q_dims,
    const std::vector<int64_t>& q_strides,
    const std::vector<int64_t>& k_dims,
    const std::vector<int64_t>& k_strides,
    const std::vector<int64_t>& v_dims,
    const std::vector<int64_t>& v_strides,
    const std::vector<int64_t>& o_dims,
    const std::vector<int64_t>& o_strides,
    bool has_bias,
    fe::DataType_t bias_dtype,
    const std::vector<int64_t>& bias_dims,
    const std::vector<int64_t>& bias_strides,
    bool return_lse,
    const std::vector<int64_t>& lse_dims,
    const std::vector<int64_t>& lse_strides,
    bool is_causal,
    double dropout_p,
    fe::DataType_t seed_dtype) {
  auto graph = std::make_shared<fe::graph::Graph>();
  graph->set_io_data_type(io_dtype)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);

  auto attn_scale = graph->tensor(
      fe::graph::Tensor_attributes()
          .set_uid(kUidScale)
          .set_name("attn_scale")
          .set_dim({1, 1, 1, 1})
          .set_stride({1, 1, 1, 1})
          .set_is_pass_by_value(true)
          .set_data_type(fe::DataType_t::FLOAT));

  auto sdpa_attrs = fe::graph::SDPA_attributes()
                        .set_name("cudnn_sdpa_fwd")
#if CUDNN_FRONTEND_VERSION <= 11200
                        .set_is_inference(!return_lse)
#else
                        .set_generate_stats(return_lse)
#endif
                        .set_causal_mask(is_causal)
                        .set_attn_scale(attn_scale);

  if (dropout_p > 0.0) {
    auto seed = graph->tensor(fe::graph::Tensor_attributes()
                                  .set_uid(kUidSeed)
                                  .set_name("seed")
                                  .set_dim({1, 1, 1, 1})
                                  .set_stride({1, 1, 1, 1})
                                  .set_data_type(seed_dtype));
    auto offset = graph->tensor(fe::graph::Tensor_attributes()
                                    .set_uid(kUidOffset)
                                    .set_name("offset")
                                    .set_dim({1, 1, 1, 1})
                                    .set_stride({1, 1, 1, 1})
                                    .set_data_type(seed_dtype));
    sdpa_attrs.set_dropout(static_cast<float>(dropout_p), seed, offset);
  }

  if (has_bias) {
    auto bias = graph->tensor(fe::graph::Tensor_attributes()
                                  .set_uid(kUidBias)
                                  .set_name("bias")
                                  .set_dim(bias_dims)
                                  .set_stride(bias_strides)
                                  .set_data_type(bias_dtype));
    sdpa_attrs.set_bias(bias);
  }

  auto Q = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidQ)
                             .set_name("Q")
                             .set_dim(q_dims)
                             .set_stride(q_strides));
  auto K = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidK)
                             .set_name("K")
                             .set_dim(k_dims)
                             .set_stride(k_strides));
  auto V = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidV)
                             .set_name("V")
                             .set_dim(v_dims)
                             .set_stride(v_strides));

  auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_attrs);
  O->set_uid(kUidO).set_output(true).set_dim(o_dims).set_stride(o_strides);
  if (Stats) {
    Stats->set_uid(kUidLse)
        .set_output(true)
        .set_data_type(fe::DataType_t::FLOAT)
        .set_dim(lse_dims)
        .set_stride(lse_strides);
  }

  if (graph->validate().is_bad()) return nullptr;
  if (graph->build_operation_graph(handle).is_bad()) return nullptr;
  if (graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK})
          .is_bad()) {
    return nullptr;
  }
  if (graph->check_support(handle).is_bad()) return nullptr;
  if (graph->build_plans(handle).is_bad()) return nullptr;
  return graph;
}

std::shared_ptr<fe::graph::Graph> build_backward_graph(
    cudnnHandle_t handle,
    fe::DataType_t io_dtype,
    const std::vector<int64_t>& q_dims,
    const std::vector<int64_t>& q_strides,
    const std::vector<int64_t>& k_dims,
    const std::vector<int64_t>& k_strides,
    const std::vector<int64_t>& v_dims,
    const std::vector<int64_t>& v_strides,
    const std::vector<int64_t>& o_dims,
    const std::vector<int64_t>& o_strides,
    const std::vector<int64_t>& do_strides,
    const std::vector<int64_t>& dq_strides,
    const std::vector<int64_t>& dk_strides,
    const std::vector<int64_t>& dv_strides,
    const std::vector<int64_t>& lse_dims,
    const std::vector<int64_t>& lse_strides,
    bool has_bias,
    fe::DataType_t bias_dtype,
    const std::vector<int64_t>& bias_dims,
    const std::vector<int64_t>& bias_strides,
    bool is_causal,
    double dropout_p,
    fe::DataType_t seed_dtype) {
  auto graph = std::make_shared<fe::graph::Graph>();
  graph->set_io_data_type(io_dtype)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);

  auto attn_scale = graph->tensor(
      fe::graph::Tensor_attributes()
          .set_uid(kUidScale)
          .set_name("attn_scale")
          .set_dim({1, 1, 1, 1})
          .set_stride({1, 1, 1, 1})
          .set_is_pass_by_value(true)
          .set_data_type(fe::DataType_t::FLOAT));

  auto bwd_attrs = fe::graph::SDPA_backward_attributes()
                       .set_name("cudnn_sdpa_bwd")
                       .set_causal_mask(is_causal)
                       .set_attn_scale(attn_scale);

  if (has_bias) {
    auto bias = graph->tensor(fe::graph::Tensor_attributes()
                                  .set_uid(kUidBias)
                                  .set_name("bias")
                                  .set_dim(bias_dims)
                                  .set_stride(bias_strides)
                                  .set_data_type(bias_dtype));
    bwd_attrs.set_bias(bias);
  }

  if (dropout_p > 0.0) {
    auto seed = graph->tensor(fe::graph::Tensor_attributes()
                                  .set_uid(kUidSeed)
                                  .set_name("seed")
                                  .set_dim({1, 1, 1, 1})
                                  .set_stride({1, 1, 1, 1})
                                  .set_data_type(seed_dtype));
    auto offset = graph->tensor(fe::graph::Tensor_attributes()
                                    .set_uid(kUidOffset)
                                    .set_name("offset")
                                    .set_dim({1, 1, 1, 1})
                                    .set_stride({1, 1, 1, 1})
                                    .set_data_type(seed_dtype));
    bwd_attrs.set_dropout(static_cast<float>(dropout_p), seed, offset);
  }

  auto Q = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidQ)
                             .set_name("Q")
                             .set_dim(q_dims)
                             .set_stride(q_strides));
  auto K = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidK)
                             .set_name("K")
                             .set_dim(k_dims)
                             .set_stride(k_strides));
  auto V = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidV)
                             .set_name("V")
                             .set_dim(v_dims)
                             .set_stride(v_strides));
  auto O = graph->tensor(fe::graph::Tensor_attributes()
                             .set_uid(kUidO)
                             .set_name("O")
                             .set_dim(o_dims)
                             .set_stride(o_strides));
  auto dO = graph->tensor(fe::graph::Tensor_attributes()
                              .set_uid(kUidDO)
                              .set_name("dO")
                              .set_dim(o_dims)
                              .set_stride(do_strides));
  auto Stats = graph->tensor(fe::graph::Tensor_attributes()
                                 .set_uid(kUidLse)
                                 .set_name("Stats")
                                 .set_dim(lse_dims)
                                 .set_stride(lse_strides)
                                 .set_data_type(fe::DataType_t::FLOAT));

  auto [dQ, dK, dV] = graph->sdpa_backward(Q, K, V, O, dO, Stats, bwd_attrs);
  dQ->set_uid(kUidDQ).set_output(true).set_dim(q_dims).set_stride(dq_strides);
  dK->set_uid(kUidDK).set_output(true).set_dim(k_dims).set_stride(dk_strides);
  dV->set_uid(kUidDV).set_output(true).set_dim(v_dims).set_stride(dv_strides);

  if (graph->validate().is_bad()) return nullptr;
  if (graph->build_operation_graph(handle).is_bad()) return nullptr;
  if (graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK})
          .is_bad()) {
    return nullptr;
  }
  if (graph->check_support(handle).is_bad()) return nullptr;
  if (graph->build_plans(handle).is_bad()) return nullptr;
  return graph;
}

}  // namespace

bool is_cudnn_sdpa_available() {
  if (cudnn_runtime_version() < 8903) return false;
  if (deviceCount() <= 0) return false;
  return sm_supports_cudnn_sdpa(query_device_cap(currentDevice()));
}

bool can_use_cudnn_sdpa(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool enable_gqa,
    bool debug) {
  auto reject = [&](const char* reason) {
    if (debug) {
      TP_WARN("cuDNN attention can't be used because: ", reason);
    }
    return false;
  };

  auto& ctx = globalContext();
  if (!ctx.userEnabledCuDNNSDP()) {
    return reject("cuDNN attention has been runtime disabled");
  }
  if (ctx.deterministicAlgorithms() && !ctx.deterministicAlgorithmsWarnOnly()) {
    return reject("cuDNN SDPA is not deterministic");
  }
  if (!query.device().is_cuda() || !key.device().is_cuda() || !value.device().is_cuda()) {
    return reject("query, key, and value must be CUDA tensors");
  }
  if (query.device() != key.device() || query.device() != value.device()) {
    return reject("query, key, and value must reside on the same CUDA device");
  }
  const long ver = cudnn_runtime_version();
  if (ver < 8903) {
    return reject("cuDNN SDPA requires cuDNN 8.9.3 or newer");
  }
  if (ver < 8906 && dropout_p != 0.0) {
    return reject("cuDNN SDPA dropout requires cuDNN 8.9.6 or newer");
  }
  const DeviceCap cap = query_device_cap(query.device().index());
  if (!sm_supports_cudnn_sdpa(cap)) {
    return reject("GPU compute capability is outside [sm80, sm121]");
  }
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) {
    return reject("query, key, and value must be 4D tensors");
  }
  const DType dt = query.dtype();
  if (dt != DType::Float16 && dt != DType::BFloat16) {
    return reject("only float16 and bfloat16 are supported");
  }
  if (key.dtype() != dt || value.dtype() != dt) {
    return reject("query, key, and value must share the same dtype");
  }
  const int64_t b = query.size(0);
  const int64_t h_q = query.size(1);
  const int64_t s_q = query.size(2);
  const int64_t d_qk = query.size(3);
  const int64_t h_k = key.size(1);
  const int64_t s_kv = key.size(2);
  const int64_t d_v = value.size(3);

  constexpr int64_t kMaxCudnnDim = 65535;
  if (b <= 0 || h_q <= 0 || s_q <= 0 || s_kv <= 0 || d_qk <= 0 || d_v <= 0) {
    return reject("all tensor dimensions must be positive");
  }
  if (b > kMaxCudnnDim || h_q > kMaxCudnnDim) {
    return reject("batch size or head count exceeds 65535");
  }
  if (key.size(0) != b || value.size(0) != b || key.size(3) != d_qk ||
      value.size(1) != h_k || value.size(2) != s_kv) {
    return reject("incompatible query, key, and value shapes");
  }
  if (h_q != h_k) {
    if (!enable_gqa || h_k <= 0 || (h_q % h_k) != 0) {
      return reject("grouped heads require enable_gqa=True and H_q % H_kv == 0");
    }
  }
  const bool is_sm90_or_sm10x =
      (cap.major == 9 && cap.minor == 0) || cap.major == 10;
  const int64_t head_dim_limit = is_sm90_or_sm10x ? 256 : 128;
  if (d_qk > head_dim_limit || d_v > head_dim_limit) {
    return reject("head dimension exceeds device cuDNN SDPA limit");
  }
  if ((d_qk % 8) != 0 || (d_v % 8) != 0) {
    return reject("head dimensions must be multiples of 8");
  }
  if (dropout_p < 0.0 || dropout_p >= 1.0) {
    return reject("dropout probability must be in [0, 1)");
  }
  if (dropout_p > 0.0 &&
      dropout_p * 16.0 != std::floor(dropout_p * 16.0)) {
    return reject("cuDNN dropout probability must be a multiple of 1/16");
  }
  if (is_causal && attn_mask.has_value() && attn_mask->defined()) {
    return reject("cannot combine is_causal=True with an explicit attn_mask");
  }
  if (attn_mask.has_value() && attn_mask->defined()) {
    const Tensor& mask = *attn_mask;
    if (!mask.device().is_cuda() || mask.device() != query.device()) {
      return reject("attn_mask must be on the same CUDA device as query");
    }
    if (mask.requires_grad()) {
      return reject("cuDNN SDPA does not compute gradients with respect to attn_mask");
    }
    const DType mdt = mask.dtype();
    if (mdt != DType::Bool && mdt != DType::Float16 &&
        mdt != DType::BFloat16 && mdt != DType::Float32) {
      return reject("attn_mask must be bool, float16, bfloat16, or float32");
    }
    if (mask.dim() < 2 || mask.dim() > 4) {
      return reject("attn_mask must be 2D, 3D, or 4D");
    }
    const int64_t m_sq = mask.size(mask.dim() - 2);
    const int64_t m_sk = mask.size(mask.dim() - 1);
    if ((m_sq != 1 && m_sq != s_q) || (m_sk != 1 && m_sk != s_kv)) {
      return reject("attn_mask sequence dimensions are incompatible with query/key");
    }
    if (mask.dim() >= 3) {
      const int64_t m_h = mask.size(mask.dim() - 3);
      if (m_h != 1 && m_h != h_q) {
        return reject("attn_mask head dimension is incompatible with query");
      }
    }
    if (mask.dim() == 4) {
      const int64_t m_b = mask.size(0);
      if (m_b != 1 && m_b != b) {
        return reject("attn_mask batch dimension is incompatible with query");
      }
    }
  }
  return true;
}

bool try_cudnn_sdpa_forward(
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
    Tensor& philox_offset) {
  if (!query.defined() || !key.defined() || !value.defined()) return false;
  if (!query.device().is_cuda() || !key.device().is_cuda() || !value.device().is_cuda()) return false;
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return false;
  if (query.numel() == 0 || key.numel() == 0 || value.numel() == 0) {
    return false;
  }

  const bool grouped = query.size(1) != key.size(1);
  if (!can_use_cudnn_sdpa(query, key, value, attn_bias, dropout_p, is_causal,
                          /*enable_gqa=*/grouped, /*debug=*/false)) {
    return false;
  }

  CUDAGuard guard(query.device());
  const int dev_idx = query.device().index();

  fe::DataType_t io_dtype;
  if (!to_fe_dtype(query.dtype(), io_dtype) ||
      io_dtype == fe::DataType_t::FLOAT) {
    return false;
  }

  Tensor q = needs_materialization_for_cudnn(query) ? query.contiguous() : query;
  Tensor k = needs_materialization_for_cudnn(key) ? key.contiguous() : key;
  Tensor v = needs_materialization_for_cudnn(value) ? value.contiguous() : value;

  const int64_t b = q.size(0);
  const int64_t h_q = q.size(1);
  const int64_t s_q = q.size(2);
  const int64_t d_qk = q.size(3);
  const int64_t s_kv = k.size(2);
  const int64_t d_v = v.size(3);

  std::optional<Tensor> bias_opt;
  fe::DataType_t bias_fe_dtype = io_dtype;
  if (attn_bias.has_value() && attn_bias->defined()) {
    // Boolean masks are expected to be converted to additive float bias by the
    // caller so forward and backward share the exact same bias tensor.
    if (attn_bias->dtype() == DType::Bool) return false;
    bias_opt = prepare_cudnn_bias(*attn_bias, b, h_q, s_q, s_kv, q.dtype(),
                                  q.device());
    if (!bias_opt.has_value()) return false;
    if (!to_fe_dtype(bias_opt->dtype(), bias_fe_dtype)) return false;
  }

  out = Tensor::empty({b, h_q, s_q, d_v}, q.dtype(), q.device());
  if (compute_logsumexp) {
    lse = Tensor::empty({b, h_q, s_q, 1}, DType::Float32, q.device());
  } else {
    lse = Tensor();
  }

  if (dropout_p > 0.0) {
    const uint64_t raw_inc =
        static_cast<uint64_t>(std::max<int64_t>(s_q * s_kv, 16));
    const uint64_t inc = ((raw_inc + 3ULL) / 4ULL) * 4ULL;
    auto [seed_val, offset_val] = philox_engine_inputs(inc);
    philox_seed = Tensor::full(
        {}, Scalar(static_cast<int64_t>(seed_val)), DType::Int64, q.device());
    philox_offset = Tensor::full(
        {}, Scalar(static_cast<int64_t>(offset_val)), DType::Int64, q.device());
  } else {
    philox_seed = Tensor::zeros({}, DType::Int64, q.device());
    philox_offset = Tensor::zeros({}, DType::Int64, q.device());
  }

  const std::vector<int64_t> q_dims = tensor_dims(q);
  const std::vector<int64_t> k_dims = tensor_dims(k);
  const std::vector<int64_t> v_dims = tensor_dims(v);
  const std::vector<int64_t> o_dims = tensor_dims(out);
  const std::vector<int64_t> q_strides =
      fix_size_one_strides(q_dims, tensor_strides(q));
  const std::vector<int64_t> k_strides =
      fix_size_one_strides(k_dims, tensor_strides(k));
  const std::vector<int64_t> v_strides =
      fix_size_one_strides(v_dims, tensor_strides(v));
  const std::vector<int64_t> o_strides =
      fix_size_one_strides(o_dims, tensor_strides(out));

  std::vector<int64_t> bias_dims;
  std::vector<int64_t> bias_strides;
  if (bias_opt.has_value()) {
    bias_dims = tensor_dims(*bias_opt);
    bias_strides = fix_size_one_strides(bias_dims, tensor_strides(*bias_opt));
  }
  std::vector<int64_t> lse_dims;
  std::vector<int64_t> lse_strides;
  if (compute_logsumexp) {
    lse_dims = tensor_dims(lse);
    lse_strides = fix_size_one_strides(lse_dims, tensor_strides(lse));
  }

  MhaGraphKey cache_key;
  cache_key.device_index = dev_idx;
  cache_key.is_backward = false;
  cache_key.io_dtype = static_cast<int>(io_dtype);
  cache_key.bias_dtype = bias_opt.has_value() ? static_cast<int>(bias_fe_dtype) : -1;
  cache_key.seed_dtype =
      dropout_p > 0.0 ? static_cast<int>(fe::DataType_t::INT64) : -1;
  cache_key.is_causal = is_causal;
  cache_key.return_lse = compute_logsumexp;
  cache_key.dropout_bits = double_to_bits(dropout_p);
  cache_key.q_dim = to_arr4(q_dims);
  cache_key.q_stride = to_arr4(q_strides);
  cache_key.k_dim = to_arr4(k_dims);
  cache_key.k_stride = to_arr4(k_strides);
  cache_key.v_dim = to_arr4(v_dims);
  cache_key.v_stride = to_arr4(v_strides);
  cache_key.o_dim = to_arr4(o_dims);
  cache_key.o_stride = to_arr4(o_strides);
  if (bias_opt.has_value()) {
    cache_key.bias_dim = to_arr4(bias_dims);
    cache_key.bias_stride = to_arr4(bias_strides);
  }
  if (compute_logsumexp) {
    cache_key.lse_dim = to_arr4(lse_dims);
    cache_key.lse_stride = to_arr4(lse_strides);
  }

  cudnnHandle_t handle = CUDAContext::getCudnnHandle();
  auto cached = mha_graph_cache().lookup(cache_key);
  std::shared_ptr<fe::graph::Graph> graph = cached.graph;
  if (!cached.found) {
    graph = build_forward_graph(
        handle, io_dtype, q_dims, q_strides, k_dims, k_strides, v_dims,
        v_strides, o_dims, o_strides, bias_opt.has_value(), bias_fe_dtype,
        bias_dims, bias_strides, compute_logsumexp, lse_dims, lse_strides,
        is_causal, dropout_p, fe::DataType_t::INT64);
    mha_graph_cache().insert(cache_key, graph);
  }
  if (!graph) return false;

  float scaling_factor =
      static_cast<float>(scale.value_or(1.0 / std::sqrt(static_cast<double>(d_qk))));
  std::unordered_map<int64_t, void*> variant_pack = {
      {kUidQ, const_cast<void*>(q.data_ptr())},
      {kUidK, const_cast<void*>(k.data_ptr())},
      {kUidV, const_cast<void*>(v.data_ptr())},
      {kUidO, out.data_ptr()},
      {kUidScale, &scaling_factor},
  };
  if (compute_logsumexp) {
    variant_pack[kUidLse] = lse.data_ptr();
  }
  if (bias_opt.has_value()) {
    variant_pack[kUidBias] = const_cast<void*>(bias_opt->data_ptr());
  }
  if (dropout_p > 0.0) {
    variant_pack[kUidSeed] = philox_seed.data_ptr();
    variant_pack[kUidOffset] = philox_offset.data_ptr();
  }

  int64_t workspace_size = 0;
  if (graph->get_workspace_size(workspace_size).is_bad()) return false;
  DataPtr workspace;
  void* ws_ptr = nullptr;
  if (workspace_size > 0) {
    workspace = getAllocator(DeviceType::CUDA)->allocate(
        static_cast<size_t>(workspace_size));
    ws_ptr = workspace.get();
  }

  auto exec_err = graph->execute(handle, variant_pack, ws_ptr);
  if (exec_err.is_bad()) {
    TP_THROW(RuntimeError, "cuDNN SDPA forward execution failed: ",
             exec_err.get_message());
  }
  return true;
}

bool try_cudnn_sdpa_backward(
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
    Tensor& dV) {
  if (!grad_out.defined() || !query.defined() || !key.defined() ||
      !value.defined() || !out.defined() || !logsumexp.defined()) {
    return false;
  }
  if (!query.device().is_cuda() || !key.device().is_cuda() || !value.device().is_cuda() ||
      !out.device().is_cuda() || !grad_out.device().is_cuda() || !logsumexp.device().is_cuda()) {
    return false;
  }
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
      out.dim() != 4 || grad_out.dim() != 4) {
    return false;
  }
  if (query.numel() == 0 || key.numel() == 0 || value.numel() == 0) {
    return false;
  }

  const bool grouped = query.size(1) != key.size(1);
  if (!can_use_cudnn_sdpa(query, key, value, attn_bias, dropout_p, is_causal,
                          /*enable_gqa=*/grouped, /*debug=*/false)) {
    return false;
  }

  CUDAGuard guard(query.device());
  const int dev_idx = query.device().index();

  fe::DataType_t io_dtype;
  if (!to_fe_dtype(query.dtype(), io_dtype) ||
      io_dtype == fe::DataType_t::FLOAT) {
    return false;
  }
  if (out.dtype() != query.dtype() || grad_out.dtype() != query.dtype()) {
    return false;
  }

  // cuDNN 9.8 faults inside its runtime-compiled engine while it enumerates
  // configurations for the backward graph; the crash happens below this layer,
  // so there is nothing left to handle once it starts.  The same graph is
  // answered by 9.10, so a library older than that leaves the backward to the
  // composed schedule and keeps the forward, which does not fault.
  if (cudnn_runtime_version() < 91000) return false;

  Tensor q = needs_materialization_for_cudnn(query) ? query.contiguous() : query;
  Tensor k = needs_materialization_for_cudnn(key) ? key.contiguous() : key;
  Tensor v = needs_materialization_for_cudnn(value) ? value.contiguous() : value;
  Tensor o = needs_materialization_for_cudnn(out) ? out.contiguous() : out;
  Tensor dO =
      needs_materialization_for_cudnn(grad_out) ? grad_out.contiguous() : grad_out;

  const int64_t b = q.size(0);
  const int64_t h_q = q.size(1);
  const int64_t s_q = q.size(2);
  const int64_t d_qk = q.size(3);
  const int64_t h_kv = k.size(1);
  const int64_t s_kv = k.size(2);
  const int64_t d_v = v.size(3);

  if (o.size(0) != b || o.size(1) != h_q || o.size(2) != s_q ||
      o.size(3) != d_v || dO.shape() != o.shape()) {
    return false;
  }

  Tensor lse = logsumexp;
  if (lse.dim() == 3) {
    lse = lse.unsqueeze(-1);
  }
  if (lse.dim() != 4 || lse.size(0) != b || lse.size(1) != h_q ||
      lse.size(2) != s_q || lse.size(3) != 1) {
    return false;
  }
  if (lse.dtype() != DType::Float32) {
    lse = lse.to(DType::Float32);
  }
  if (!lse.is_contiguous()) {
    lse = lse.contiguous();
  }

  std::optional<Tensor> bias_opt;
  fe::DataType_t bias_fe_dtype = io_dtype;
  if (attn_bias.has_value() && attn_bias->defined()) {
    if (attn_bias->dtype() == DType::Bool) return false;
    bias_opt = prepare_cudnn_bias(*attn_bias, b, h_q, s_q, s_kv, q.dtype(),
                                  q.device());
    if (!bias_opt.has_value()) return false;
    if (!to_fe_dtype(bias_opt->dtype(), bias_fe_dtype)) return false;
  }

  Tensor seed_dev;
  Tensor offset_dev;
  fe::DataType_t seed_fe_dtype = fe::DataType_t::INT64;
  if (dropout_p > 0.0) {
    if (!philox_seed.defined() || !philox_offset.defined()) return false;
    seed_dev = philox_seed.device().is_cuda() ? philox_seed : philox_seed.to(q.device());
    offset_dev =
        philox_offset.device().is_cuda() ? philox_offset : philox_offset.to(q.device());
    if (seed_dev.dtype() == DType::Int32 && offset_dev.dtype() == DType::Int32) {
      seed_fe_dtype = fe::DataType_t::INT32;
    } else {
      if (seed_dev.dtype() != DType::Int64) seed_dev = seed_dev.to(DType::Int64);
      if (offset_dev.dtype() != DType::Int64) {
        offset_dev = offset_dev.to(DType::Int64);
      }
      seed_fe_dtype = fe::DataType_t::INT64;
    }
    if (!seed_dev.is_contiguous()) seed_dev = seed_dev.contiguous();
    if (!offset_dev.is_contiguous()) offset_dev = offset_dev.contiguous();
  }

  dQ = Tensor::empty({b, h_q, s_q, d_qk}, q.dtype(), q.device());
  dK = Tensor::empty({b, h_kv, s_kv, d_qk}, k.dtype(), k.device());
  dV = Tensor::empty({b, h_kv, s_kv, d_v}, v.dtype(), v.device());

  const std::vector<int64_t> q_dims = tensor_dims(q);
  const std::vector<int64_t> k_dims = tensor_dims(k);
  const std::vector<int64_t> v_dims = tensor_dims(v);
  const std::vector<int64_t> o_dims = tensor_dims(o);
  const std::vector<int64_t> lse_dims = tensor_dims(lse);

  const std::vector<int64_t> q_strides =
      fix_size_one_strides(q_dims, tensor_strides(q));
  const std::vector<int64_t> k_strides =
      fix_size_one_strides(k_dims, tensor_strides(k));
  const std::vector<int64_t> v_strides =
      fix_size_one_strides(v_dims, tensor_strides(v));
  const std::vector<int64_t> o_strides =
      fix_size_one_strides(o_dims, tensor_strides(o));
  const std::vector<int64_t> do_strides =
      fix_size_one_strides(o_dims, tensor_strides(dO));
  const std::vector<int64_t> dq_strides =
      fix_size_one_strides(q_dims, tensor_strides(dQ));
  const std::vector<int64_t> dk_strides =
      fix_size_one_strides(k_dims, tensor_strides(dK));
  const std::vector<int64_t> dv_strides =
      fix_size_one_strides(v_dims, tensor_strides(dV));
  const std::vector<int64_t> lse_strides =
      fix_size_one_strides(lse_dims, tensor_strides(lse));

  std::vector<int64_t> bias_dims;
  std::vector<int64_t> bias_strides;
  if (bias_opt.has_value()) {
    bias_dims = tensor_dims(*bias_opt);
    bias_strides = fix_size_one_strides(bias_dims, tensor_strides(*bias_opt));
  }

  MhaGraphKey cache_key;
  cache_key.device_index = dev_idx;
  cache_key.is_backward = true;
  cache_key.io_dtype = static_cast<int>(io_dtype);
  cache_key.bias_dtype = bias_opt.has_value() ? static_cast<int>(bias_fe_dtype) : -1;
  cache_key.seed_dtype = dropout_p > 0.0 ? static_cast<int>(seed_fe_dtype) : -1;
  cache_key.is_causal = is_causal;
  cache_key.return_lse = true;
  cache_key.dropout_bits = double_to_bits(dropout_p);
  cache_key.q_dim = to_arr4(q_dims);
  cache_key.q_stride = to_arr4(q_strides);
  cache_key.k_dim = to_arr4(k_dims);
  cache_key.k_stride = to_arr4(k_strides);
  cache_key.v_dim = to_arr4(v_dims);
  cache_key.v_stride = to_arr4(v_strides);
  cache_key.o_dim = to_arr4(o_dims);
  cache_key.o_stride = to_arr4(o_strides);
  cache_key.lse_dim = to_arr4(lse_dims);
  cache_key.lse_stride = to_arr4(lse_strides);
  cache_key.do_stride = to_arr4(do_strides);
  cache_key.dq_stride = to_arr4(dq_strides);
  cache_key.dk_stride = to_arr4(dk_strides);
  cache_key.dv_stride = to_arr4(dv_strides);
  if (bias_opt.has_value()) {
    cache_key.bias_dim = to_arr4(bias_dims);
    cache_key.bias_stride = to_arr4(bias_strides);
  }

  cudnnHandle_t handle = CUDAContext::getCudnnHandle();
  auto cached = mha_graph_cache().lookup(cache_key);
  std::shared_ptr<fe::graph::Graph> graph = cached.graph;
  if (!cached.found) {
    graph = build_backward_graph(
        handle, io_dtype, q_dims, q_strides, k_dims, k_strides, v_dims,
        v_strides, o_dims, o_strides, do_strides, dq_strides, dk_strides,
        dv_strides, lse_dims, lse_strides, bias_opt.has_value(), bias_fe_dtype,
        bias_dims, bias_strides, is_causal, dropout_p, seed_fe_dtype);
    mha_graph_cache().insert(cache_key, graph);
  }
  if (!graph) return false;

  float scaling_factor =
      static_cast<float>(scale.value_or(1.0 / std::sqrt(static_cast<double>(d_qk))));
  std::unordered_map<int64_t, void*> variant_pack = {
      {kUidQ, const_cast<void*>(q.data_ptr())},
      {kUidK, const_cast<void*>(k.data_ptr())},
      {kUidV, const_cast<void*>(v.data_ptr())},
      {kUidO, const_cast<void*>(o.data_ptr())},
      {kUidDO, const_cast<void*>(dO.data_ptr())},
      {kUidLse, const_cast<void*>(lse.data_ptr())},
      {kUidDQ, dQ.data_ptr()},
      {kUidDK, dK.data_ptr()},
      {kUidDV, dV.data_ptr()},
      {kUidScale, &scaling_factor},
  };
  if (bias_opt.has_value()) {
    variant_pack[kUidBias] = const_cast<void*>(bias_opt->data_ptr());
  }
  if (dropout_p > 0.0) {
    variant_pack[kUidSeed] = seed_dev.data_ptr();
    variant_pack[kUidOffset] = offset_dev.data_ptr();
  }

  int64_t workspace_size = 0;
  if (graph->get_workspace_size(workspace_size).is_bad()) return false;
  DataPtr workspace;
  void* ws_ptr = nullptr;
  if (workspace_size > 0) {
    workspace = getAllocator(DeviceType::CUDA)->allocate(
        static_cast<size_t>(workspace_size));
    ws_ptr = workspace.get();
  }

  auto exec_err = graph->execute(handle, variant_pack, ws_ptr);
  if (exec_err.is_bad()) {
    TP_THROW(RuntimeError, "cuDNN SDPA backward execution failed: ",
             exec_err.get_message());
  }
  return true;
}

#endif

}  // namespace cuda
}  // namespace tensorplay
