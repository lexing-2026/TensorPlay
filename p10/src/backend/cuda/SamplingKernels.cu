#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Allocator.h"
#include "Generator.h"
#include "CUDAContext.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include <cuda_runtime.h>
#include <curand.h>
#include <vector>
#include <algorithm>
#include <cmath>

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)


// LLM hot-path sampling operators.
//   - multinomial: row-wise draw from a weight distribution; a single draw
//                  scans the row once, several draws share one prefix sum.
//   - sample:      temperature / top-k / top-p decoder sampler.

namespace tensorplay {
namespace cuda {

namespace ops = tensorplay::tpx::ops;

namespace {

#define TP_CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

template <typename T>
__device__ inline T warpReduceSum(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffffffffffffull, val, offset);
  return val;
}

template <typename T>
__device__ inline T warpReduceMax(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val = max(val, __shfl_down_sync(0xffffffffffffffffull, val, offset));
  return val;
}

template <typename T>
__device__ inline T blockReduceSum(T val, T* smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = warpReduceSum(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : static_cast<T>(0);
  if (wid == 0) val = warpReduceSum(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

template <typename T>
__device__ inline T blockReduceMax(T val, T* smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = warpReduceMax(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : static_cast<T>(-INFINITY);
  if (wid == 0) val = warpReduceMax(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

// ---------------------------------------------------------------------------
// Computes the normalized inclusive prefix sum of every row in a single
// kernel (renormRowsL1 + cumsum fused), so the input tensor is never mutated.
// ---------------------------------------------------------------------------

// Inclusive scan of one value per thread. A thread carries a contiguous run
// of kItems positions of the row chunk; its local prefix feeds a warp scan of
// the thread totals, then the warp totals are scanned by the first warp.
template <int kItems>
__device__ __forceinline__ void block_inclusive_scan(
    float (&v)[kItems], float* warp_sums) {
#pragma unroll
  for (int i = 1; i < kItems; ++i) v[i] += v[i - 1];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float x = v[kItems - 1];
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float y = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();

  const int nwarps = blockDim.x >> 5;
  if (warp == 0) {
    float w = (lane < nwarps) ? warp_sums[lane] : 0.f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float y = __shfl_up_sync(0xffffffffu, w, off);
      if (lane >= off) w += y;
    }
    if (lane < nwarps) warp_sums[lane] = w;
  }
  __syncthreads();

  const float prior = (warp == 0) ? 0.f : warp_sums[warp - 1];
  const float exclusive = prior + x - v[kItems - 1];
#pragma unroll
  for (int i = 0; i < kItems; ++i) v[i] += exclusive;
}

// ---------------------------------------------------------------------------
// Mask selection. The top-k and top-p boundaries are found without sorting:
// the ordered key of each logit is reduced byte by byte, and a cumulative scan
// from the most significant byte down locates the value where the rank (top-k)
// or the probability mass (top-p) crosses its budget. Every block replays the
// recorded byte histograms, so the passes share no mutable state.
// ---------------------------------------------------------------------------

// Monotone integer image of a float: larger floats map to larger keys.
__device__ __forceinline__ unsigned int ordered_key(float x) {
  const unsigned int u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Highest bin whose cumulative share from the top reaches `target`, over a
// 256-bin histogram indexed so that bin 255 holds the largest digit. Returns
// -1 when the histogram holds less than `target` and otherwise stores the
// amount strictly above the returned bin in *above. Requires blockDim.x = 256.
__device__ __forceinline__ int crossing_bin(
    const float* __restrict__ hist, float target, float* warp_sums,
    float* above) {
  const int bin = 255 - static_cast<int>(threadIdx.x);
  const float own = hist[bin];
  float v[1] = {own};
  block_inclusive_scan<1>(v, warp_sums);
  __syncthreads();
  const bool hit = (v[0] - own) < target && v[0] >= target;
  float best = hit ? static_cast<float>(bin) : -1.f;
  best = blockReduceMax(best, warp_sums);
  __syncthreads();
  if (best >= 0.f && threadIdx.x == 255 - static_cast<int>(best))
    *above = v[0] - own;
  __syncthreads();
  return static_cast<int>(best);
}

// Replays the recorded byte histograms on every block to recover the boundary
// key shared by the whole row. The first bytes decide which of top-k and top-p
// binds; once their buckets differ the tighter one wins and the other is
// dropped, since the final mask keeps only the values above the tighter
// boundary. `nbytes` counts the bytes recorded so far (0 = no filtering yet).
__device__ __forceinline__ unsigned int replay_selection(
    const float* __restrict__ counts, const float* __restrict__ masses,
    int nbytes, bool use_k, int* k_rem, bool use_p, float* mass_rem,
    float* warp_sums, float* above) {
  unsigned int prefix = 0;
  for (int i = 0; i < nbytes; ++i) {
    const int byte = 3 - i;
    const int shift = 8 * byte;
    int bk = -1;
    int bp = -1;
    float above_k = 0.f;
    float above_p = 0.f;
    if (use_k) {
      bk = crossing_bin(counts + byte * 256, static_cast<float>(*k_rem),
                        warp_sums, above);
      above_k = *above;
    }
    if (use_p) {
      bp = crossing_bin(masses + byte * 256, *mass_rem, warp_sums, above);
      above_p = *above;
    }
    if (bk < 0) use_k = false;
    if (bp < 0) use_p = false;
    if (use_k && use_p) {
      if (bk > bp) {
        use_p = false;
      } else if (bp > bk) {
        use_k = false;
      }
    }
    if (!use_k && !use_p) return 0;
    if (use_k) {
      *k_rem -= static_cast<int>(above_k);
      prefix |= static_cast<unsigned int>(bk) << shift;
    } else {
      *mass_rem -= above_p;
      prefix |= static_cast<unsigned int>(bp) << shift;
    }
    __syncthreads();
  }
  return prefix;
}

__global__ void prefix_renorm_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int64_t rows, int64_t cols) {
  extern __shared__ float smem[];  // blockDim floats
  constexpr int kItems = 8;
  const int64_t row = blockIdx.x;
  const float* row_in = in + row * cols;
  float* row_out = out + row * cols;

  float total = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    total += row_in[c];
  total = blockReduceSum(total, smem);
  __syncthreads();

  if (!(total > 0.f)) {
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
      row_out[c] = static_cast<float>(c + 1) / static_cast<float>(cols);
    return;
  }

  const float inv_total = 1.f / total;
  const int64_t chunk = static_cast<int64_t>(blockDim.x) * kItems;
  float carry = 0.f;
  for (int64_t base = 0; base < cols; base += chunk) {
    // Threads own consecutive runs so the block scan's (thread, item) order
    // matches the row's memory order.
    const int64_t thread_base = base + static_cast<int64_t>(threadIdx.x) * kItems;
    float v[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
      const int64_t idx = thread_base + i;
      v[i] = idx < cols ? row_in[idx] : 0.f;
    }
    block_inclusive_scan<kItems>(v, smem);
    const float chunk_total = smem[(blockDim.x >> 5) - 1];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
      const int64_t idx = thread_base + i;
      if (idx < cols) row_out[idx] = (v[i] + carry) * inv_total;
    }
    carry += chunk_total;
    __syncthreads();
  }
}

__device__ int binary_search_multinomial(const float* cumdist, int64_t size, float val) {
  int lo = 0, hi = (int)size - 1;
  if (val >= cumdist[hi]) return hi;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (cumdist[mid] >= val) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

__global__ void binary_search_sample_kernel(
    const float* __restrict__ cumdist,
    const float* __restrict__ uniforms,
    int64_t* __restrict__ dest,
    int64_t rows, int64_t cols, int64_t samples_per_row) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = rows * samples_per_row;
  if (idx >= total) return;
  int64_t row = idx / samples_per_row;
  int64_t sample = idx % samples_per_row;
  dest[idx] = binary_search_multinomial(cumdist + row * cols, cols, uniforms[idx]);
}

// ---------------------------------------------------------------------------
// Fast path for the unmasked sampler. The row is split into fixed-size chunks;
// the first kernel records each chunk's maximum and exponential sum, and the
// second rebuilds the row's normalizer and chunk offsets from those records,
// normalizes, prefix-sums and samples in one pass. Every block derives the same
// chunk offsets from the same records, so exactly one block owns the draw.
// ---------------------------------------------------------------------------

constexpr int kSampleChunkItems = 8;

// One block per (row, chunk); records max(x) and sum(exp((x - max) / T)).
// A non-null zero buffer is cleared first; the launch boundary orders the clear
// before the consumers of that workspace.
__global__ void chunk_sample_stats_kernel(
    const float* __restrict__ in, float2* __restrict__ stats,
    int64_t cols, int64_t nchunks, float inv_temp,
    float* __restrict__ zero_buf, int64_t zero_elems) {
  extern __shared__ float smem[];  // blockDim floats
  const int64_t rc = blockIdx.x;
  const int64_t row = rc / nchunks;
  const int64_t chunk = rc - row * nchunks;
  const int64_t start = chunk * static_cast<int64_t>(blockDim.x) * kSampleChunkItems;
  const float* base = in + row * cols + start;
  const int64_t n =
      min(static_cast<int64_t>(blockDim.x) * kSampleChunkItems, cols - start);

  if (zero_buf != nullptr) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < zero_elems;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
      zero_buf[i] = 0.f;
  }

  float x[kSampleChunkItems];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < kSampleChunkItems; ++i) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) * kSampleChunkItems + i;
    x[i] = idx < n ? base[idx] : -INFINITY;
    m = max(m, x[i]);
  }
  m = blockReduceMax(m, smem);
  __syncthreads();

  float s = 0.f;
  if (m > -INFINITY) {
#pragma unroll
    for (int i = 0; i < kSampleChunkItems; ++i)
      s += expf((x[i] - m) * inv_temp);
  }
  s = blockReduceSum(s, smem);
  if (threadIdx.x == 0) stats[rc] = make_float2(m, s);
}

// One block per (row, chunk); normalizes, prefix-sums and samples. The block
// whose chunk interval contains the draw writes the index for its row.
__global__ void chunk_sample_kernel(
    const float* __restrict__ in, const float2* __restrict__ stats,
    const float* __restrict__ uniforms, int64_t* __restrict__ dest,
    int64_t cols, int64_t nchunks, float inv_temp) {
  extern __shared__ float smem[];  // blockDim floats + (nchunks + 1) floats
  float* cum = smem + blockDim.x;
  const int64_t rc = blockIdx.x;
  const int64_t row = rc / nchunks;
  const int64_t chunk = rc - row * nchunks;
  const int64_t start = chunk * static_cast<int64_t>(blockDim.x) * kSampleChunkItems;
  const float* base = in + row * cols + start;
  const int64_t n =
      min(static_cast<int64_t>(blockDim.x) * kSampleChunkItems, cols - start);
  const float2* rs = stats + row * nchunks;

  float m = -INFINITY;
  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x)
    m = max(m, rs[c].x);
  m = blockReduceMax(m, smem);
  __syncthreads();

  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x) {
    cum[c + 1] = (rs[c].x > -INFINITY)
        ? rs[c].y * expf((rs[c].x - m) * inv_temp) : 0.f;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    cum[0] = 0.f;
    for (int64_t c = 0; c < nchunks; ++c) cum[c + 1] += cum[c];
  }
  __syncthreads();

  const float total = cum[nchunks];
  if (!(total > 0.f)) {
    if (threadIdx.x == 0 && chunk == 0) dest[row] = 0;
    return;
  }
  const float inv_total = 1.f / total;
  const float off = cum[chunk] * inv_total;
  const float end = cum[chunk + 1] * inv_total;

  float v[kSampleChunkItems];
#pragma unroll
  for (int i = 0; i < kSampleChunkItems; ++i) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) * kSampleChunkItems + i;
    v[i] = idx < n ? expf((base[idx] - m) * inv_temp) * inv_total : 0.f;
  }
  block_inclusive_scan<kSampleChunkItems>(v, smem);

  const float u = uniforms[row];
  const bool last = (chunk == nchunks - 1);
  const bool owner = (u >= off && u < end) || (last && u >= end);

  __shared__ unsigned long long found;
  if (threadIdx.x == 0) found = ~0ull;
  __syncthreads();

  if (owner) {
    unsigned long long cand = ~0ull;
#pragma unroll
    for (int i = 0; i < kSampleChunkItems; ++i) {
      const int64_t idx = static_cast<int64_t>(threadIdx.x) * kSampleChunkItems + i;
      if (idx < n && v[i] + off >= u) {
        cand = static_cast<unsigned long long>(idx);
        break;
      }
    }
    if (cand != ~0ull) atomicMin(&found, cand);
  }
  __syncthreads();

  // Only the owning block knows the draw's position, and the index is local to
  // the chunk; the other blocks must not touch the row's slot.
  if (owner && threadIdx.x == 0)
    dest[row] = (found == ~0ull) ? start + n - 1 : start + static_cast<int64_t>(found);
}

// ---------------------------------------------------------------------------
// Row maximum and its exponential sum rescaled to that maximum, rebuilt from
// the per-chunk records.
__device__ __forceinline__ float2 row_max_sum(
    const float2* __restrict__ stats, int64_t nchunks, float inv_temp,
    float* smem) {
  float m = -INFINITY;
  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x)
    m = max(m, stats[c].x);
  m = blockReduceMax(m, smem);
  __syncthreads();
  float s = 0.f;
  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x)
    if (stats[c].x > -INFINITY)
      s += stats[c].y * expf((stats[c].x - m) * inv_temp);
  s = blockReduceSum(s, smem);
  __syncthreads();
  return make_float2(m, s);
}

// One block per (row, chunk); records the counts (top-k) and the exponential
// mass (top-p) of one byte of the ordered key. The pass filters on the bytes
// fixed by the earlier passes, which every block replays from the histograms.
template <int kByte>
__global__ void radix_pass_kernel(
    const float* __restrict__ in, const float2* __restrict__ stats,
    float* __restrict__ hists,
    int64_t cols, int64_t nchunks, int64_t top_k, float top_p,
    float inv_temp, bool use_k, bool use_p) {
  extern __shared__ float smem[];  // blockDim + 1 + 2*256 floats
  float* warp_sums = smem;
  float* above = smem + blockDim.x;
  float* shist = above + 1;
  float* smass = shist + 256;
  float* counts = hists;
  float* masses = hists + static_cast<int64_t>(gridDim.x / nchunks) * 1024;

  const int64_t rc = blockIdx.x;
  const int64_t row = rc / nchunks;
  const int64_t chunk = rc - row * nchunks;
  const int64_t start = chunk * static_cast<int64_t>(blockDim.x) * kSampleChunkItems;
  const int64_t n =
      min(static_cast<int64_t>(blockDim.x) * kSampleChunkItems, cols - start);
  const float* base = in + row * cols + start;

  const float2 ms = row_max_sum(stats + row * nchunks, nchunks, inv_temp,
                                warp_sums);
  float mass_rem = top_p * ms.y;
  int k_rem = static_cast<int>(top_k);
  const unsigned int prefix = replay_selection(
      counts + row * 1024, masses + row * 1024, 3 - kByte,
      use_k, &k_rem, use_p, &mass_rem, warp_sums, above);
  __syncthreads();

  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    shist[i] = 0.f;
    smass[i] = 0.f;
  }
  __syncthreads();

  const int shift = 8 * (kByte + 1);
  const bool finite = ms.x > -INFINITY;
  for (int64_t idx = threadIdx.x; idx < n; idx += blockDim.x) {
    const unsigned int key = ordered_key(base[idx]);
    if constexpr (kByte < 3) {
      if ((key >> shift) != (prefix >> shift)) continue;
    }
    const int digit = static_cast<int>((key >> (8 * kByte)) & 0xffu);
    if (use_k) atomicAdd(&shist[digit], 1.f);
    if (use_p && finite)
      atomicAdd(&smass[digit], expf((base[idx] - ms.x) * inv_temp));
  }
  __syncthreads();

  float* count_out = counts + row * 1024 + kByte * 256;
  float* mass_out = masses + row * 1024 + kByte * 256;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    if (use_k && shist[i] != 0.f) atomicAdd(count_out + i, shist[i]);
    if (use_p && smass[i] != 0.f) atomicAdd(mass_out + i, smass[i]);
  }
}

// One block per (row, chunk); replays the whole selection and records the
// chunk's kept exponential mass plus the row's boundary key.
__global__ void masked_chunk_sum_kernel(
    const float* __restrict__ in, const float2* __restrict__ stats,
    const float* __restrict__ hists,
    float* __restrict__ chunk_mass, unsigned int* __restrict__ threshold,
    int64_t cols, int64_t nchunks, int64_t top_k, float top_p,
    float inv_temp, bool use_k, bool use_p) {
  extern __shared__ float smem[];  // blockDim + 1 floats
  float* warp_sums = smem;
  float* above = smem + blockDim.x;

  const int64_t rc = blockIdx.x;
  const int64_t row = rc / nchunks;
  const int64_t chunk = rc - row * nchunks;
  const int64_t start = chunk * static_cast<int64_t>(blockDim.x) * kSampleChunkItems;
  const int64_t n =
      min(static_cast<int64_t>(blockDim.x) * kSampleChunkItems, cols - start);
  const float* base = in + row * cols + start;
  const int64_t rows = gridDim.x / nchunks;

  const float2 ms = row_max_sum(stats + row * nchunks, nchunks, inv_temp,
                                warp_sums);
  float mass_rem = top_p * ms.y;
  int k_rem = static_cast<int>(top_k);
  const unsigned int bound = replay_selection(
      hists + row * 1024, hists + rows * 1024 + row * 1024, 4,
      use_k, &k_rem, use_p, &mass_rem, warp_sums, above);
  __syncthreads();

  const bool finite = ms.x > -INFINITY;
  float s = 0.f;
  for (int64_t idx = threadIdx.x; idx < n; idx += blockDim.x) {
    if (ordered_key(base[idx]) < bound) continue;
    if (finite) s += expf((base[idx] - ms.x) * inv_temp);
  }
  s = blockReduceSum(s, warp_sums);
  if (threadIdx.x == 0) {
    chunk_mass[rc] = s;
    if (chunk == 0) threshold[row] = bound;
  }
}

// One block per (row, chunk); normalizes by the kept mass, prefix-sums the
// masked probabilities and lets the block whose interval contains the draw
// write the index.
__global__ void masked_chunk_sample_kernel(
    const float* __restrict__ in, const float2* __restrict__ stats,
    const float* __restrict__ chunk_mass,
    const unsigned int* __restrict__ threshold,
    const float* __restrict__ uniforms, int64_t* __restrict__ dest,
    int64_t cols, int64_t nchunks, float inv_temp) {
  extern __shared__ float smem[];  // blockDim + (nchunks + 1) + 1 floats
  float* scan = smem;
  float* cum = smem + blockDim.x;
  float* above = cum + nchunks + 1;

  const int64_t rc = blockIdx.x;
  const int64_t row = rc / nchunks;
  const int64_t chunk = rc - row * nchunks;
  const int64_t start = chunk * static_cast<int64_t>(blockDim.x) * kSampleChunkItems;
  const int64_t n =
      min(static_cast<int64_t>(blockDim.x) * kSampleChunkItems, cols - start);
  const float* base = in + row * cols + start;
  const float2* rs = stats + row * nchunks;
  const float* rm = chunk_mass + row * nchunks;

  float m = -INFINITY;
  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x)
    m = max(m, rs[c].x);
  m = blockReduceMax(m, scan);
  __syncthreads();

  for (int64_t c = threadIdx.x; c < nchunks; c += blockDim.x)
    cum[c + 1] = rm[c];
  __syncthreads();
  if (threadIdx.x == 0) {
    cum[0] = 0.f;
    for (int64_t c = 0; c < nchunks; ++c) cum[c + 1] += cum[c];
  }
  __syncthreads();

  const float total = cum[nchunks];
  if (!(total > 0.f)) {
    if (threadIdx.x == 0 && chunk == 0) dest[row] = 0;
    return;
  }
  const float inv_total = 1.f / total;
  const float off = cum[chunk] * inv_total;
  const float end = cum[chunk + 1] * inv_total;
  const unsigned int bound = threshold[row];

  float v[kSampleChunkItems];
  bool kept[kSampleChunkItems];
#pragma unroll
  for (int i = 0; i < kSampleChunkItems; ++i) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) * kSampleChunkItems + i;
    kept[i] = idx < n && ordered_key(base[idx]) >= bound;
    v[i] = kept[i] ? expf((base[idx] - m) * inv_temp) * inv_total : 0.f;
  }
  block_inclusive_scan<kSampleChunkItems>(v, scan);

  const float u = uniforms[row];
  const bool last = (chunk == nchunks - 1);
  const bool owner = (u >= off && u < end) || (last && u >= end);

  __shared__ unsigned long long found;
  __shared__ int fallback;
  if (threadIdx.x == 0) {
    found = ~0ull;
    fallback = -1;
  }
  __syncthreads();

  if (owner) {
    unsigned long long cand = ~0ull;
    int last_kept = -1;
#pragma unroll
    for (int i = 0; i < kSampleChunkItems; ++i) {
      const int64_t idx = static_cast<int64_t>(threadIdx.x) * kSampleChunkItems + i;
      if (!kept[i]) continue;
      last_kept = static_cast<int>(idx);
      if (cand == ~0ull && v[i] + off >= u)
        cand = static_cast<unsigned long long>(idx);
    }
    if (cand != ~0ull) atomicMin(&found, cand);
    if (last_kept >= 0) atomicMax(&fallback, last_kept);
  }
  __syncthreads();

  // Only the owning block knows the draw's position, and the index is local to
  // the chunk. The last-kept fallback absorbs the rounding overshoot.
  if (owner && threadIdx.x == 0) {
    if (found != ~0ull)
      dest[row] = start + static_cast<int64_t>(found);
    else if (fallback >= 0)
      dest[row] = start + static_cast<int64_t>(fallback);
    else
      dest[row] = start + n - 1;
  }
}

// ---------------------------------------------------------------------------
// One block per row; supports num_samples == 1 (the LLM decode hot path).
// ---------------------------------------------------------------------------

__global__ void scan_sample_kernel(
    const float* __restrict__ dist,
    const float* __restrict__ uniforms,
    int64_t* __restrict__ dest,
    int64_t rows, int64_t cols) {
  extern __shared__ float smem[];  // blockDim + 2 floats
  __shared__ bool found;
  __shared__ int foundPos;

  int64_t row = blockIdx.x;
  const float* row_dist = dist + row * cols;
  int nthreads = blockDim.x;

  float sum = 0.f;
  for (int c = threadIdx.x; c < cols; c += nthreads)
    sum += row_dist[c];
  sum = blockReduceSum(sum, smem);

  if (threadIdx.x == 0) {
    smem[0] = sum;
    smem[1] = uniforms[row];
    foundPos = 0;
  }
  __syncthreads();

  if (smem[0] == 0.f) {
    if (threadIdx.x == 0) dest[row] = 0;
    return;
  }

  float sample = smem[1];
  int chunks = (int)((cols + nthreads - 1) / nthreads);
  float prevHighProb = 0.f;
  found = false;

  for (int chunk = 0; chunk < chunks && !found; ++chunk) {
    int cat = chunk * nthreads + threadIdx.x;
    float dist_val = cat < cols ? row_dist[cat] / smem[0] : 0.f;
    smem[threadIdx.x] = dist_val;
    __syncthreads();

    if (threadIdx.x == 0) {
      for (int i = 1; i < nthreads; ++i)
        smem[i] += smem[i - 1];
    }
    __syncthreads();

    float curBucket = smem[threadIdx.x] + prevHighProb;
    float prevBucket = threadIdx.x == 0 ? prevHighProb : smem[threadIdx.x - 1] + prevHighProb;
    bool inBucket = (cat < cols) && (sample >= prevBucket) && (sample < curBucket) && (dist_val > 0.f);

    if (inBucket) {
      atomicMax(&foundPos, cat);
      found = true;
    }
    prevHighProb += smem[nthreads - 1];
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    if (found) {
      dest[row] = foundPos;
    } else {
      for (int64_t c = cols - 1; c >= 0; --c) {
        if (row_dist[c] > 0.f) {
          dest[row] = c;
          break;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// sample — impl 0 reference pipeline: temp+softmax -> exact top-k mask ->
// exact top-p mask -> multinomial (prefix sum + binary search). Multi-kernel.
// ---------------------------------------------------------------------------

// probs = softmax(logits / temperature), computed in place on a scratch copy.
__global__ void temp_softmax_kernel(float* logits, int64_t rows, int64_t cols, float temperature) {
  extern __shared__ float smem[];  // blockDim floats
  int64_t row = blockIdx.x;
  float* row_logits = logits + row * cols;
  float inv_temp = 1.f / temperature;

  float max_val = -INFINITY;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    max_val = max(max_val, row_logits[c]);
  max_val = blockReduceMax(max_val, smem);

  float sum = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float e = expf((row_logits[c] - max_val) * inv_temp);
    row_logits[c] = e;
    sum += e;
  }
  sum = blockReduceSum(sum, smem);
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    row_logits[c] /= sum;
}

// Exact top-k filter in place: keeps exactly the k largest entries per row,
__global__ void topk_mask_kernel(float* probs, int64_t rows, int64_t cols, int64_t k) {
  extern __shared__ float smem[];  // 2*blockDim floats + padded k floats + k int64
  float* red = smem;
  float* rvals = smem + 2 * blockDim.x;
  // The index array is 64-bit, so its base must sit on an 8-byte boundary;
  // an odd k would otherwise start it at a 4-byte offset.
  int64_t* ridx = reinterpret_cast<int64_t*>(
      rvals + ((k + 1) & ~static_cast<int64_t>(1)));
  int64_t row = blockIdx.x;
  float* row_probs = probs + row * cols;

  for (int64_t t = 0; t < k; ++t) {
    float best = -INFINITY;
    int64_t best_idx = -1;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
      if (row_probs[c] > best) {
        best = row_probs[c];
        best_idx = c;
      }
    }
    red[threadIdx.x * 2] = best;
    red[threadIdx.x * 2 + 1] = (float)best_idx;
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int i = 1; i < blockDim.x; ++i) {
        if (red[i * 2] > red[0]) {
          red[0] = red[i * 2];
          red[1] = red[i * 2 + 1];
        }
      }
      rvals[t] = red[0];
      ridx[t] = (int64_t)red[1];
      if (ridx[t] >= 0) row_probs[ridx[t]] = -INFINITY;
    }
    __syncthreads();
  }
  // Zero everything, then restore only the removed (top-k) elements.
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    row_probs[c] = 0.f;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < k; i += blockDim.x)
    if (ridx[i] >= 0) row_probs[ridx[i]] = rvals[i];
}

// Exact top-p filter in place (nucleus sampling): keeps the smallest set of
// value tiers whose cumulative probability >= top_p; ties within a tier are
// kept together.
__global__ void topp_mask_kernel(float* probs, int64_t rows, int64_t cols, float top_p) {
  extern __shared__ float smem[];  // blockDim floats
  int64_t row = blockIdx.x;
  float* row_probs = probs + row * cols;

  // The whole distribution fits inside the nucleus; nothing to remove.
  float total = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    total += row_probs[c];
  total = blockReduceSum(total, smem);
  if (total <= top_p) return;

  __shared__ float shcum;
  __shared__ float threshold;
  if (threadIdx.x == 0) {
    shcum = 0.f;
    threshold = -INFINITY;
  }
  __syncthreads();

  // Walk the value tiers from the top without masking anything: each step
  // takes the largest value strictly below the previous tier, so the row is
  // left intact and the boundary is applied in one final pass.
  float upper = INFINITY;
  while (true) {
    float best = -INFINITY;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
      if (row_probs[c] < upper) best = max(best, row_probs[c]);
    best = blockReduceMax(best, smem);
    __syncthreads();
    if (best <= 0.f) break;

    float tier = 0.f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
      if (row_probs[c] == best) tier += row_probs[c];
    tier = blockReduceSum(tier, smem);
    __syncthreads();

    if (threadIdx.x == 0) shcum += tier;
    __syncthreads();
    if (shcum >= top_p) {
      if (threadIdx.x == 0) threshold = best;
      break;
    }
    upper = best;
  }
  __syncthreads();

  // Keep the boundary tier and everything above it (the nucleus).
  const float keep = threshold;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    if (row_probs[c] < keep) row_probs[c] = 0.f;
}

// ---------------------------------------------------------------------------
// sample — impl 1: fused single kernel per row: softmax, top-k/top-p
// selection via iterative argmax into a smem candidate list, then prefix sum
// + binary search over candidates. One launch; requires cols <= 4096.
// ---------------------------------------------------------------------------

__global__ void fused_sample_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ uniforms,
    int64_t* __restrict__ dest,
    int64_t rows, int64_t cols,
    float temperature, int64_t top_k, float top_p) {
  // smem layout: probs[cols] | red[2*blockDim] | cand_vals[kMaxCand] | cand_idxs[kMaxCand]
  extern __shared__ float smem[];
  float* probs = smem;
  float* red = smem + 4096;
  float* cand_vals = red + 2 * blockDim.x;
  int64_t* cand_idxs = reinterpret_cast<int64_t*>(cand_vals + 1024);
  constexpr int kMaxCand = 1024;

  int64_t row = blockIdx.x;
  const float* row_logits = logits + row * cols;
  int nthreads = blockDim.x;
  float inv_temp = 1.f / temperature;

  // --- softmax into shared memory ---
  float max_val = -INFINITY;
  for (int64_t c = threadIdx.x; c < cols; c += nthreads)
    max_val = max(max_val, row_logits[c]);
  max_val = blockReduceMax(max_val, red);

  float sum = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += nthreads) {
    float e = expf((row_logits[c] - max_val) * inv_temp);
    probs[c] = e;
    sum += e;
  }
  sum = blockReduceSum(sum, red);
  for (int64_t c = threadIdx.x; c < cols; c += nthreads)
    probs[c] /= sum;
  __syncthreads();

  // --- top-k filter: exact k candidates (one occurrence per iteration) ---
  int count = 0;
  if (top_k > 0 && top_k < cols) {
    int64_t nsel = min(top_k, (int64_t)kMaxCand);
    for (int64_t t = 0; t < nsel; ++t) {
      float best = -INFINITY;
      int64_t best_idx = -1;
      for (int64_t c = threadIdx.x; c < cols; c += nthreads) {
        if (probs[c] > best) {
          best = probs[c];
          best_idx = c;
        }
      }
      red[threadIdx.x * 2] = best;
      red[threadIdx.x * 2 + 1] = (float)best_idx;
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int i = 1; i < nthreads; ++i) {
          if (red[i * 2] > red[0]) {
            red[0] = red[i * 2];
            red[1] = red[i * 2 + 1];
          }
        }
        cand_vals[count] = red[0];
        cand_idxs[count] = (int64_t)red[1];
        if (red[1] >= 0.f) probs[(int64_t)red[1]] = 0.f;
      }
      __syncthreads();
      ++count;
    }
  }

  // --- top-p filter over the candidate set (or full distribution) ---
  if (top_p < 1.f) {
    int m = count > 0 ? count : (int)cols;
    // If the candidate mass cannot reach top_p, keep everything.
    float total = 0.f;
    for (int64_t i = threadIdx.x; i < m; i += nthreads) {
      float v = count > 0 ? cand_vals[i] : probs[i];
      total += v;
    }
    total = blockReduceSum(total, red);
    if (total > top_p) {
      __shared__ float shcum;
      if (threadIdx.x == 0) shcum = 0.f;
      __syncthreads();
      // Keep the smallest set of value tiers (from the top) whose cumulative
      // probability reaches top_p; zero everything below the crossing tier.
      while (true) {
        float best = -INFINITY;
        for (int64_t i = threadIdx.x; i < m; i += nthreads) {
          float v = count > 0 ? cand_vals[i] : probs[i];
          best = max(best, v);
        }
        best = blockReduceMax(best, red);
        if (best <= 0.f) break;

        float tier = 0.f;
        for (int64_t i = threadIdx.x; i < m; i += nthreads) {
          float v = count > 0 ? cand_vals[i] : probs[i];
          if (v == best) tier += v;
        }
        tier = blockReduceSum(tier, red);
        if (threadIdx.x == 0) shcum += tier;
        __syncthreads();
        if (shcum >= top_p) break;

        for (int64_t i = threadIdx.x; i < m; i += nthreads) {
          if (count > 0) {
            if (cand_vals[i] == best) cand_vals[i] = 0.f;
          } else {
            if (probs[i] == best) probs[i] = 0.f;
          }
        }
        __syncthreads();
      }
    }
  }

  // --- normalize candidates + prefix sum + binary search (thread 0) ---
  if (threadIdx.x == 0) {
    // If top-k was applied the candidates live in the smem list; otherwise the
    // full softmax distribution (possibly top-p masked) is the candidate set.
    bool topk_applied = (top_k > 0 && top_k < cols);
    int n = topk_applied ? count : (int)cols;
    float* src = topk_applied ? cand_vals : probs;

    float total = 0.f;
    for (int i = 0; i < n; ++i) total += src[i];
    if (n == 0 || total <= 0.f) {
      dest[row] = 0;
      return;
    }
    float acc = 0.f;
    for (int i = 0; i < n; ++i) {
      acc += src[i] / total;
      src[i] = acc;
    }
    float u = uniforms[row];
    int lo = 0, hi = n - 1;
    if (u >= src[hi]) {
      dest[row] = topk_applied ? cand_idxs[hi] : hi;
      return;
    }
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (src[mid] >= u) hi = mid;
      else lo = mid + 1;
    }
    dest[row] = topk_applied ? cand_idxs[lo] : lo;
  }
}

// ---------------------------------------------------------------------------
// Host wrappers
// ---------------------------------------------------------------------------

Tensor multinomial_kernel_cuda(const Tensor& self, int64_t num_samples, bool replacement,
                               std::optional<Generator> generator) {
  if (num_samples < 0) {
    TP_THROW(RuntimeError, "multinomial: num_samples must be >= 0");
  }

  Tensor prob = self.contiguous();
  if (prob.dim() > 2) {
    TP_THROW(RuntimeError, "multinomial: input must be 1D or 2D");
  }
  bool is_1d = prob.dim() == 1;
  int64_t rows = is_1d ? 1 : prob.size(0);
  int64_t cols = is_1d ? prob.numel() : prob.size(1);
  if (cols == 0 && num_samples > 0) {
    TP_THROW(RuntimeError, "multinomial: input must have at least one category");
  }
  if (prob.dtype() != DType::Float32) {
    prob = prob.to(DType::Float32);
  }

  // Sampling without replacement follows the Gumbel-top-k construction:
  // draw e_k ~ Exp(1) independently per category and score p_k / e_k; the
  // num_samples largest scores form a draw of num_samples distinct
  // categories, so one topk over the scores yields the whole sample.
  if (!replacement) {
    if (num_samples > cols) {
      TP_THROW(RuntimeError,
               "multinomial: cannot sample num_samples > prob_dist.size(-1) samples without replacement");
    }
    Tensor scores = Tensor::empty(
        static_cast<std::vector<int64_t>>(prob.shape()), DType::Float32,
        prob.device());
    ops::exponential_(scores, 1.0, generator);
    scores = ops::div(prob, scores);
    Tensor vals, idxs;
    std::tie(vals, idxs) = ops::topk(scores, num_samples, /*dim=*/-1,
                                     /*largest=*/true, /*sorted=*/true, 0);
    return idxs;
  }

  std::vector<int64_t> out_shape = is_1d ? std::vector<int64_t>{num_samples}
                                         : std::vector<int64_t>{rows, num_samples};
  Tensor result = Tensor::empty(out_shape, DType::Int64, prob.device());
  if (num_samples == 0) return result;

  Tensor uniforms = Tensor::empty({rows * num_samples}, DType::Float32, prob.device());
  ops::uniform_(uniforms, 0.0, 1.0, generator);

  constexpr int kThreads = 256;

  // A single draw per row is one scan over the row; several draws share one
  // prefix sum and search it per draw.
  if (num_samples == 1) {
    size_t smem_once = (kThreads + 2) * sizeof(float);
    scan_sample_kernel<<<rows, kThreads, smem_once, getCurrentCUDAStream().stream()>>>(
        prob.data_ptr<float>(), uniforms.data_ptr<float>(), result.data_ptr<int64_t>(), rows, cols);
    TP_CUDA_CHECK(cudaGetLastError());
  } else {
    Tensor cumdist = Tensor::empty({rows, cols}, DType::Float32, prob.device());
    size_t smem = kThreads * sizeof(float);
    prefix_renorm_kernel<<<rows, kThreads, smem, getCurrentCUDAStream().stream()>>>(
        prob.data_ptr<float>(), cumdist.data_ptr<float>(), rows, cols);
    TP_CUDA_CHECK(cudaGetLastError());
    int64_t total = rows * num_samples;
    binary_search_sample_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, getCurrentCUDAStream().stream()>>>(
        cumdist.data_ptr<float>(), uniforms.data_ptr<float>(), result.data_ptr<int64_t>(),
        rows, cols, num_samples);
    TP_CUDA_CHECK(cudaGetLastError());
  }
  return result;
}

Tensor sample_kernel_cuda(const Tensor& logits, double temperature, int64_t top_k, double top_p, int64_t impl) {
  if (temperature <= 0) {
    TP_THROW(RuntimeError, "sample: temperature must be > 0");
  }
  if (top_p <= 0 || top_p > 1.0) {
    TP_THROW(RuntimeError, "sample: top_p must be in (0, 1]");
  }
  Tensor input = logits.contiguous();
  if (input.dim() != 2) {
    TP_THROW(RuntimeError, "sample: logits must be 2D [batch, vocab]");
  }
  if (input.dtype() != DType::Float32) {
    input = input.to(DType::Float32);
  }
  int64_t rows = input.size(0);
  int64_t cols = input.size(1);
  if (cols == 0) {
    TP_THROW(RuntimeError, "sample: vocab size must be > 0");
  }

  Tensor result = Tensor::empty({rows}, DType::Int64, input.device());
  Tensor uniforms = Tensor::empty({rows}, DType::Float32, input.device());
  uniforms.uniform_(0.0, 1.0);

  constexpr int kThreads = 256;

  if (impl == 0) {
    // Rows are split into fixed-size chunks so a single decode row is spread
    // over many blocks instead of one.
    constexpr int64_t kChunkElems = static_cast<int64_t>(kThreads) * kSampleChunkItems;
    const int64_t nchunks = (cols + kChunkElems - 1) / kChunkElems;
    const bool use_k = top_k > 0 && top_k < cols;
    const bool use_p = top_p < 1.0;
    const bool plain = !use_k && !use_p;
    const float inv_temp = static_cast<float>(1.0 / temperature);
    const size_t smem_fast = static_cast<size_t>(kThreads + nchunks + 1) * sizeof(float);
    if (nchunks <= 512 && smem_fast <= 48 * 1024) {
      Tensor stats = Tensor::empty({rows * nchunks * 2}, DType::Float32, input.device());
      if (plain) {
        chunk_sample_stats_kernel<<<rows * nchunks, kThreads, kThreads * sizeof(float),
                                    getCurrentCUDAStream().stream()>>>(
            input.data_ptr<float>(),
            reinterpret_cast<float2*>(stats.data_ptr<float>()),
            cols, nchunks, inv_temp, nullptr, 0);
        TP_CUDA_CHECK(cudaGetLastError());
        chunk_sample_kernel<<<rows * nchunks, kThreads, smem_fast,
                              getCurrentCUDAStream().stream()>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            uniforms.data_ptr<float>(), result.data_ptr<int64_t>(),
            cols, nchunks, inv_temp);
        TP_CUDA_CHECK(cudaGetLastError());
        return result;
      }

      // Masked configuration: the four byte passes locate the boundary key,
      // then every chunk records its kept mass and the draw is taken over the
      // kept mass alone.
      if (rows <= 8192) {
        Tensor hists = Tensor::empty({rows * 2048}, DType::Float32, input.device());
        Tensor chunk_mass = Tensor::empty({rows * nchunks}, DType::Float32, input.device());
        Tensor threshold = Tensor::empty({rows}, DType::Int32, input.device());
        float* hist_ptr = hists.data_ptr<float>();
        const auto stream = getCurrentCUDAStream().stream();
        const size_t smem_radix = (kThreads + 1 + 512) * sizeof(float);

        chunk_sample_stats_kernel<<<rows * nchunks, kThreads, kThreads * sizeof(float),
                                    stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<float2*>(stats.data_ptr<float>()),
            cols, nchunks, inv_temp, hist_ptr, rows * 2048);
        TP_CUDA_CHECK(cudaGetLastError());

        radix_pass_kernel<3><<<rows * nchunks, kThreads, smem_radix, stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            hist_ptr, cols, nchunks, top_k, (float)top_p, inv_temp, use_k, use_p);
        TP_CUDA_CHECK(cudaGetLastError());
        radix_pass_kernel<2><<<rows * nchunks, kThreads, smem_radix, stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            hist_ptr, cols, nchunks, top_k, (float)top_p, inv_temp, use_k, use_p);
        TP_CUDA_CHECK(cudaGetLastError());
        radix_pass_kernel<1><<<rows * nchunks, kThreads, smem_radix, stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            hist_ptr, cols, nchunks, top_k, (float)top_p, inv_temp, use_k, use_p);
        TP_CUDA_CHECK(cudaGetLastError());
        radix_pass_kernel<0><<<rows * nchunks, kThreads, smem_radix, stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            hist_ptr, cols, nchunks, top_k, (float)top_p, inv_temp, use_k, use_p);
        TP_CUDA_CHECK(cudaGetLastError());

        masked_chunk_sum_kernel<<<rows * nchunks, kThreads, (kThreads + 1) * sizeof(float),
                                  stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            hist_ptr, chunk_mass.data_ptr<float>(),
            reinterpret_cast<unsigned int*>(threshold.data_ptr<int32_t>()),
            cols, nchunks, top_k, (float)top_p, inv_temp, use_k, use_p);
        TP_CUDA_CHECK(cudaGetLastError());

        masked_chunk_sample_kernel<<<rows * nchunks, kThreads, smem_fast + sizeof(float),
                                     stream>>>(
            input.data_ptr<float>(),
            reinterpret_cast<const float2*>(stats.data_ptr<float>()),
            chunk_mass.data_ptr<float>(),
            reinterpret_cast<const unsigned int*>(threshold.data_ptr<int32_t>()),
            uniforms.data_ptr<float>(), result.data_ptr<int64_t>(),
            cols, nchunks, inv_temp);
        TP_CUDA_CHECK(cudaGetLastError());
        return result;
      }
    }

    // Reference pipeline on a scratch copy (never mutate the caller's tensor).
    Tensor work = input.clone();
    size_t smem = kThreads * sizeof(float);
    temp_softmax_kernel<<<rows, kThreads, smem, getCurrentCUDAStream().stream()>>>(work.data_ptr<float>(), rows, cols, (float)temperature);
    TP_CUDA_CHECK(cudaGetLastError());
    if (top_k > 0 && top_k < cols) {
      size_t smem_k = kThreads * 2 * sizeof(float) +
                      static_cast<size_t>((top_k + 1) & ~static_cast<int64_t>(1)) * sizeof(float) +
                      top_k * sizeof(int64_t);
      topk_mask_kernel<<<rows, kThreads, smem_k, getCurrentCUDAStream().stream()>>>(work.data_ptr<float>(), rows, cols, top_k);
      TP_CUDA_CHECK(cudaGetLastError());
    }
    if (top_p < 1.0) {
      topp_mask_kernel<<<rows, kThreads, smem, getCurrentCUDAStream().stream()>>>(work.data_ptr<float>(), rows, cols, (float)top_p);
      TP_CUDA_CHECK(cudaGetLastError());
    }
    Tensor cumdist = Tensor::empty({rows, cols}, DType::Float32, input.device());
    prefix_renorm_kernel<<<rows, kThreads, smem, getCurrentCUDAStream().stream()>>>(work.data_ptr<float>(), cumdist.data_ptr<float>(), rows, cols);
    TP_CUDA_CHECK(cudaGetLastError());
    binary_search_sample_kernel<<<(rows + kThreads - 1) / kThreads, kThreads, 0, getCurrentCUDAStream().stream()>>>(
        cumdist.data_ptr<float>(), uniforms.data_ptr<float>(), result.data_ptr<int64_t>(),
        rows, cols, 1);
    TP_CUDA_CHECK(cudaGetLastError());
  } else if (impl == 1) {
    if (cols > 4096) {
      TP_THROW(NotImplementedError, "sample impl=1 (fused) supports vocab <= 4096; use impl=0 for larger vocab");
    }
    if (top_k > 1024) {
      TP_THROW(NotImplementedError, "sample impl=1 (fused) supports top_k <= 1024; use impl=0");
    }
    size_t smem = 4096 * sizeof(float) + 2 * kThreads * sizeof(float) +
                  1024 * sizeof(float) + 1024 * sizeof(int64_t);
    fused_sample_kernel<<<rows, kThreads, smem, getCurrentCUDAStream().stream()>>>(
        input.data_ptr<float>(), uniforms.data_ptr<float>(), result.data_ptr<int64_t>(),
        rows, cols, (float)temperature, top_k, (float)top_p);
    TP_CUDA_CHECK(cudaGetLastError());
  } else {
    TP_THROW(RuntimeError, "sample: unknown impl " + std::to_string(impl));
  }
  return result;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, SamplingKernels) {
  m.impl("multinomial", multinomial_kernel_cuda);
  m.impl("sample", sample_kernel_cuda);
}

} // namespace
} // namespace cuda
} // namespace tensorplay
