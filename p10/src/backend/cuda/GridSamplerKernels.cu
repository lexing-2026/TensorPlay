#include "QuantTensorOperators.h"
// grid_sampler_2d / grid_sampler_3d CUDA kernels.
//
// The 2D kernels take contiguous tensors. The 3D kernels accept strided views.
//   interpolation_mode: 0=Bilinear 1=Nearest 2=Bicubic(2d only)
//   padding_mode:       0=Zeros 1=Border 2=Reflection
// grad_input scatter uses gpuAtomicAdd (Atomic.cuh).
#include "Tensor.h"
#include "Dispatcher.h"
#include "Context.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Half.h"
#include "BFloat16.h"
#include "Atomic.cuh"
#include "../GridSamplerInline.h"
#include <cuda_runtime.h>
#include <vector>
#include <tuple>
#include <cmath>
#include <limits>
#include <type_traits>

namespace tensorplay {
namespace cuda {

using namespace tensorplay::gridsampler;

namespace {

constexpr int kThreads = 256;

inline int64_t gs_grid_blocks(int64_t n, int threads) {
    int64_t blocks = (n + threads - 1) / threads;
    return blocks > 65535 ? 65535 : blocks;
}

template <typename storage_t, typename compute_t>
__device__ inline void gs_safe_add(storage_t* data, int64_t off, compute_t delta) {
    gpuAtomicAdd(data + off, static_cast<storage_t>(delta));
}

template <typename storage_t, typename compute_t>
__global__ void grid_sampler_2d_kernel(
        const int64_t nthreads,
        const storage_t* __restrict__ input,
        const storage_t* __restrict__ grid,
        storage_t* __restrict__ output,
        const int64_t C, const int64_t inp_H, const int64_t inp_W,
        const int64_t out_H, const int64_t out_W,
        const int interpolation_mode, const int padding_mode,
        const bool align_corners) {
    const int64_t out_vol = out_H * out_W;
    for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < nthreads;
         index += blockDim.x * gridDim.x) {
        const int64_t w = index % out_W;
        const int64_t h = (index / out_W) % out_H;
        const int64_t n = index / out_vol;
        const storage_t* grid_ptr_NHW = grid + index * 2;

        compute_t ix = compute_source_index<compute_t>(
            static_cast<compute_t>(grid_ptr_NHW[0]), inp_W, padding_mode, align_corners);
        compute_t iy = compute_source_index<compute_t>(
            static_cast<compute_t>(grid_ptr_NHW[1]), inp_H, padding_mode, align_corners);

        const storage_t* inp_ptr_N = input + n * C * inp_H * inp_W;
        storage_t* out_ptr_NHW = output + n * C * out_vol + h * out_W + w;

        if (interpolation_mode == Interp::Bilinear) {
            int64_t ix_nw = static_cast<int64_t>(::floor(ix));
            int64_t iy_nw = static_cast<int64_t>(::floor(iy));
            int64_t ix_ne = ix_nw + 1, iy_ne = iy_nw;
            int64_t ix_sw = ix_nw,     iy_sw = iy_nw + 1;
            int64_t ix_se = ix_nw + 1, iy_se = iy_nw + 1;

            compute_t nw = (ix_se - ix) * (iy_se - iy);
            compute_t ne = (ix - ix_sw) * (iy_sw - iy);
            compute_t sw = (ix_ne - ix) * (iy - iy_ne);
            compute_t se = (ix - ix_nw) * (iy - iy_nw);

            for (int64_t c = 0; c < C; ++c) {
                const storage_t* inp_ptr_NC = inp_ptr_N + c * inp_H * inp_W;
                compute_t acc = 0;
                if (within_bounds_2d(iy_nw, ix_nw, inp_H, inp_W))
                    acc += static_cast<compute_t>(inp_ptr_NC[iy_nw * inp_W + ix_nw]) * nw;
                if (within_bounds_2d(iy_ne, ix_ne, inp_H, inp_W))
                    acc += static_cast<compute_t>(inp_ptr_NC[iy_ne * inp_W + ix_ne]) * ne;
                if (within_bounds_2d(iy_sw, ix_sw, inp_H, inp_W))
                    acc += static_cast<compute_t>(inp_ptr_NC[iy_sw * inp_W + ix_sw]) * sw;
                if (within_bounds_2d(iy_se, ix_se, inp_H, inp_W))
                    acc += static_cast<compute_t>(inp_ptr_NC[iy_se * inp_W + ix_se]) * se;
                out_ptr_NHW[c * out_vol] = static_cast<storage_t>(acc);
            }
        } else if (interpolation_mode == Interp::Nearest) {
            int64_t ix_near = static_cast<int64_t>(::nearbyint(ix));
            int64_t iy_near = static_cast<int64_t>(::nearbyint(iy));
            for (int64_t c = 0; c < C; ++c) {
                storage_t v = static_cast<storage_t>(0);
                if (within_bounds_2d(iy_near, ix_near, inp_H, inp_W))
                    v = inp_ptr_N[c * inp_H * inp_W + iy_near * inp_W + ix_near];
                out_ptr_NHW[c * out_vol] = v;
            }
        } else {  // Bicubic
            compute_t x = unnormalize<compute_t>(
                static_cast<compute_t>(grid_ptr_NHW[0]), inp_W, align_corners);
            compute_t y = unnormalize<compute_t>(
                static_cast<compute_t>(grid_ptr_NHW[1]), inp_H, align_corners);
            compute_t ix_nw = ::floor(x);
            compute_t iy_nw = ::floor(y);
            compute_t tx = x - ix_nw;
            compute_t ty = y - iy_nw;
            for (int64_t c = 0; c < C; ++c) {
                const storage_t* inp_ptr_NC = inp_ptr_N + c * inp_H * inp_W;
                compute_t coeffs[4];
                #pragma unroll 4
                for (int64_t i = 0; i < 4; ++i) {
                    coeffs[i] = cubic_interp1d<compute_t>(
                        get_value_bounded<compute_t>(inp_ptr_NC, ix_nw - 1, iy_nw - 1 + i, inp_W, inp_H, 1, inp_W, padding_mode, align_corners),
                        get_value_bounded<compute_t>(inp_ptr_NC, ix_nw + 0, iy_nw - 1 + i, inp_W, inp_H, 1, inp_W, padding_mode, align_corners),
                        get_value_bounded<compute_t>(inp_ptr_NC, ix_nw + 1, iy_nw - 1 + i, inp_W, inp_H, 1, inp_W, padding_mode, align_corners),
                        get_value_bounded<compute_t>(inp_ptr_NC, ix_nw + 2, iy_nw - 1 + i, inp_W, inp_H, 1, inp_W, padding_mode, align_corners),
                        tx);
                }
                out_ptr_NHW[c * out_vol] = static_cast<storage_t>(
                    cubic_interp1d<compute_t>(coeffs[0], coeffs[1], coeffs[2], coeffs[3], ty));
            }
        }
    }
}

template <typename storage_t, typename compute_t>
__global__ void grid_sampler_2d_backward_kernel(
        const int64_t nthreads,
        const storage_t* __restrict__ grad_output,
        const storage_t* __restrict__ input,
        const storage_t* __restrict__ grid,
        storage_t* __restrict__ grad_input,   // zeros-initialized or null
        storage_t* __restrict__ grad_grid,    // or null
        const int64_t C, const int64_t inp_H, const int64_t inp_W,
        const int64_t out_H, const int64_t out_W,
        const int interpolation_mode, const int padding_mode,
        const bool align_corners, const bool need_gi, const bool need_gg) {
    const int64_t out_vol = out_H * out_W;
    for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < nthreads;
         index += blockDim.x * gridDim.x) {
        const int64_t w = index % out_W;
        const int64_t h = (index / out_W) % out_H;
        const int64_t n = index / out_vol;
        const storage_t* grid_ptr_NHW = grid + index * 2;

        compute_t gix_mult, giy_mult;
        compute_t ix = compute_source_index_set_grad<compute_t>(
            static_cast<compute_t>(grid_ptr_NHW[0]), inp_W, padding_mode, align_corners, &gix_mult);
        compute_t iy = compute_source_index_set_grad<compute_t>(
            static_cast<compute_t>(grid_ptr_NHW[1]), inp_H, padding_mode, align_corners, &giy_mult);

        const storage_t* inp_ptr_N = input + n * C * inp_H * inp_W;

        if (interpolation_mode == Interp::Bilinear) {
            int64_t ix_nw = static_cast<int64_t>(::floor(ix));
            int64_t iy_nw = static_cast<int64_t>(::floor(iy));
            int64_t ix_ne = ix_nw + 1, iy_ne = iy_nw;
            int64_t ix_sw = ix_nw,     iy_sw = iy_nw + 1;
            int64_t ix_se = ix_nw + 1, iy_se = iy_nw + 1;

            compute_t nw = (ix_se - ix) * (iy_se - iy);
            compute_t ne = (ix - ix_sw) * (iy_sw - iy);
            compute_t sw = (ix_ne - ix) * (iy - iy_ne);
            compute_t se = (ix - ix_nw) * (iy - iy_nw);

            compute_t gix = 0, giy = 0;
            for (int64_t c = 0; c < C; ++c) {
                const compute_t gOut = static_cast<compute_t>(
                    grad_output[(n * C + c) * out_vol + h * out_W + w]);
                const storage_t* inp_ptr_NC = inp_ptr_N + c * inp_H * inp_W;
                storage_t* gInp_ptr_NC = need_gi ? grad_input + (n * C + c) * inp_H * inp_W : nullptr;

                if (need_gi) {
                    if (within_bounds_2d(iy_nw, ix_nw, inp_H, inp_W))
                        gs_safe_add(gInp_ptr_NC, iy_nw * inp_W + ix_nw, nw * gOut);
                    if (within_bounds_2d(iy_ne, ix_ne, inp_H, inp_W))
                        gs_safe_add(gInp_ptr_NC, iy_ne * inp_W + ix_ne, ne * gOut);
                    if (within_bounds_2d(iy_sw, ix_sw, inp_H, inp_W))
                        gs_safe_add(gInp_ptr_NC, iy_sw * inp_W + ix_sw, sw * gOut);
                    if (within_bounds_2d(iy_se, ix_se, inp_H, inp_W))
                        gs_safe_add(gInp_ptr_NC, iy_se * inp_W + ix_se, se * gOut);
                }

                if (within_bounds_2d(iy_nw, ix_nw, inp_H, inp_W)) {
                    compute_t v = static_cast<compute_t>(inp_ptr_NC[iy_nw * inp_W + ix_nw]);
                    gix -= v * (iy_se - iy) * gOut;
                    giy -= v * (ix_se - ix) * gOut;
                }
                if (within_bounds_2d(iy_ne, ix_ne, inp_H, inp_W)) {
                    compute_t v = static_cast<compute_t>(inp_ptr_NC[iy_ne * inp_W + ix_ne]);
                    gix += v * (iy_sw - iy) * gOut;
                    giy -= v * (ix - ix_sw) * gOut;
                }
                if (within_bounds_2d(iy_sw, ix_sw, inp_H, inp_W)) {
                    compute_t v = static_cast<compute_t>(inp_ptr_NC[iy_sw * inp_W + ix_sw]);
                    gix -= v * (iy - iy_ne) * gOut;
                    giy += v * (ix_ne - ix) * gOut;
                }
                if (within_bounds_2d(iy_se, ix_se, inp_H, inp_W)) {
                    compute_t v = static_cast<compute_t>(inp_ptr_NC[iy_se * inp_W + ix_se]);
                    gix += v * (iy - iy_nw) * gOut;
                    giy += v * (ix - ix_nw) * gOut;
                }
            }
            if (need_gg) {
                storage_t* gGrid_ptr_NHW = grad_grid + index * 2;
                gGrid_ptr_NHW[0] = static_cast<storage_t>(gix_mult * gix);
                gGrid_ptr_NHW[1] = static_cast<storage_t>(giy_mult * giy);
            }
        } else if (interpolation_mode == Interp::Nearest) {
            if (need_gi) {
                int64_t ix_near = static_cast<int64_t>(::nearbyint(ix));
                int64_t iy_near = static_cast<int64_t>(::nearbyint(iy));
                if (within_bounds_2d(iy_near, ix_near, inp_H, inp_W)) {
                    for (int64_t c = 0; c < C; ++c) {
                        const compute_t gOut = static_cast<compute_t>(
                            grad_output[(n * C + c) * out_vol + h * out_W + w]);
                        gs_safe_add(grad_input + (n * C + c) * inp_H * inp_W,
                                    iy_near * inp_W + ix_near, gOut);
                    }
                }
            }
            if (need_gg) {
                storage_t* gGrid_ptr_NHW = grad_grid + index * 2;
                gGrid_ptr_NHW[0] = static_cast<storage_t>(0);
                gGrid_ptr_NHW[1] = static_cast<storage_t>(0);
            }
        } else {  // Bicubic
            compute_t x = unnormalize_set_grad<compute_t>(
                static_cast<compute_t>(grid_ptr_NHW[0]), inp_W, align_corners, &gix_mult);
            compute_t y = unnormalize_set_grad<compute_t>(
                static_cast<compute_t>(grid_ptr_NHW[1]), inp_H, align_corners, &giy_mult);
            compute_t ix_nw = ::floor(x);
            compute_t iy_nw = ::floor(y);
            compute_t tx = x - ix_nw;
            compute_t ty = y - iy_nw;

            compute_t x_coeffs[4], y_coeffs[4], x_coeffs_grad[4], y_coeffs_grad[4];
            get_cubic_upsampling_coefficients<compute_t>(x_coeffs, tx);
            get_cubic_upsampling_coefficients<compute_t>(y_coeffs, ty);
            get_cubic_coefficients_grad<compute_t>(x_coeffs_grad, tx);
            get_cubic_coefficients_grad<compute_t>(y_coeffs_grad, ty);

            compute_t gix = 0, giy = 0;
            for (int64_t c = 0; c < C; ++c) {
                const compute_t gOut = static_cast<compute_t>(
                    grad_output[(n * C + c) * out_vol + h * out_W + w]);
                const storage_t* inp_ptr_NC = inp_ptr_N + c * inp_H * inp_W;
                storage_t* gInp_ptr_NC = need_gi ? grad_input + (n * C + c) * inp_H * inp_W : nullptr;
                #pragma unroll 4
                for (int64_t i = 0; i < 4; ++i) {
                    #pragma unroll 4
                    for (int64_t j = 0; j < 4; ++j) {
                        const compute_t tap_x = ix_nw - 1 + i;
                        const compute_t tap_y = iy_nw - 1 + j;
                        if (need_gi) {
                            compute_t ax = compute_coordinates(tap_x, inp_W, padding_mode, align_corners);
                            compute_t ay = compute_coordinates(tap_y, inp_H, padding_mode, align_corners);
                            int64_t iax = static_cast<int64_t>(ax);
                            int64_t iay = static_cast<int64_t>(ay);
                            if (within_bounds_2d(iay, iax, inp_H, inp_W))
                                gs_safe_add(gInp_ptr_NC, iay * inp_W + iax,
                                            gOut * x_coeffs[i] * y_coeffs[j]);
                        }
                        compute_t val = get_value_bounded<compute_t>(
                            inp_ptr_NC, tap_x, tap_y, inp_W, inp_H, 1, inp_W,
                            padding_mode, align_corners);
                        gix -= val * x_coeffs_grad[i] * y_coeffs[j] * gOut;
                        giy -= val * y_coeffs_grad[j] * x_coeffs[i] * gOut;
                    }
                }
            }
            if (need_gg) {
                storage_t* gGrid_ptr_NHW = grad_grid + index * 2;
                gGrid_ptr_NHW[0] = static_cast<storage_t>(gix_mult * gix);
                gGrid_ptr_NHW[1] = static_cast<storage_t>(giy_mult * giy);
            }
        }
    }
}

template <typename T, typename index_t>
struct GridTensorInfo {
  T* data;
  index_t sizes[5];
  index_t strides[5];
};

template <typename T, typename index_t>
GridTensorInfo<T, index_t> grid_tensor_info(const Tensor& tensor) {
  GridTensorInfo<T, index_t> info{tensor.data_ptr<std::remove_const_t<T>>(), {}, {}};
  for (int dim = 0; dim < 5; ++dim) {
    info.sizes[dim] = static_cast<index_t>(tensor.size(dim));
    info.strides[dim] = static_cast<index_t>(tensor.stride(dim));
  }
  return info;
}

bool grid_uses_int32(const Tensor& tensor) {
  constexpr int64_t limit = std::numeric_limits<int32_t>::max();
  if (tensor.numel() >= limit) return false;
  int64_t last_offset = 0;
  for (int dim = 0; dim < 5; ++dim) {
    const auto size = tensor.size(dim);
    const auto stride = tensor.stride(dim);
    if (size > limit / 2 || stride < 0 || stride > limit) return false;
    if (size <= 1 || stride == 0) continue;
    if ((size - 1) > (limit - last_offset) / stride) return false;
    last_offset += (size - 1) * stride;
  }
  return true;
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t gs_safe_coordinate(scalar_t coord) {
#if defined(USE_COREX)
  const bool finite = ::isfinite(static_cast<float>(coord));
#else
  const bool finite = ::isfinite(static_cast<double>(coord));
#endif
  constexpr auto max_index = static_cast<double>(std::numeric_limits<int32_t>::max()) - 1.0;
  constexpr auto min_index = static_cast<double>(std::numeric_limits<int32_t>::min());
  return !finite || static_cast<double>(coord) > max_index ||
      static_cast<double>(coord) < min_index
      ? static_cast<scalar_t>(-100) : coord;
}

template <typename scalar_t, typename index_t>
__device__ __forceinline__ scalar_t gs_source_index_3d(
    scalar_t coord, index_t size, int padding_mode, bool align_corners) {
  return gs_safe_coordinate(compute_source_index(coord, size, padding_mode, align_corners));
}

template <typename scalar_t, typename index_t>
__device__ __forceinline__ scalar_t gs_source_index_3d_grad(
    scalar_t coord, index_t size, int padding_mode, bool align_corners, scalar_t* grad) {
  return gs_safe_coordinate(
      compute_source_index_set_grad(coord, size, padding_mode, align_corners, grad));
}

template <typename scalar_t, typename index_t, typename stride_t, typename opmath_t>
__device__ __forceinline__ void gs_safe_add_3d(
    scalar_t* data, index_t d, index_t h, index_t w,
    stride_t stride_d, stride_t stride_h, stride_t stride_w,
    index_t size_d, index_t size_h, index_t size_w, opmath_t value, index_t offset) {
  if (within_bounds_3d(d, h, w, size_d, size_h, size_w)) {
    gs_safe_add(data, offset + d * stride_d + h * stride_h + w * stride_w, value);
  }
}

template <typename scalar_t, typename opmath_t, typename index_t>
__global__ __launch_bounds__(512) void grid_sampler_3d_kernel(
    const index_t nthreads,
    GridTensorInfo<const scalar_t, index_t> input,
    GridTensorInfo<const scalar_t, index_t> grid,
    GridTensorInfo<scalar_t, index_t> output,
    const Interp interpolation_mode,
    const Pad padding_mode,
    bool align_corners) {

  index_t C = input.sizes[1];
  index_t inp_D = input.sizes[2];
  index_t inp_H = input.sizes[3];
  index_t inp_W = input.sizes[4];
  index_t out_D = grid.sizes[1];
  index_t out_H = grid.sizes[2];
  index_t out_W = grid.sizes[3];
  index_t inp_sN = input.strides[0];
  index_t inp_sC = input.strides[1];
  index_t inp_sD = input.strides[2];
  index_t inp_sH = input.strides[3];
  index_t inp_sW = input.strides[4];
  index_t grid_sN = grid.strides[0];
  index_t grid_sD = grid.strides[1];
  index_t grid_sH = grid.strides[2];
  index_t grid_sW = grid.strides[3];
  index_t grid_sCoor = grid.strides[4];
  index_t out_sN = output.strides[0];
  index_t out_sC = output.strides[1];
  index_t out_sD = output.strides[2];
  index_t out_sH = output.strides[3];
  index_t out_sW = output.strides[4];

  for (int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       thread < nthreads; thread += blockDim.x * gridDim.x) {
    const auto index = static_cast<index_t>(thread);
    const index_t w = index % out_W;
    const index_t h = (index / out_W) % out_H;
    const index_t d = (index / (out_H * out_W)) % out_D;
    const index_t n = index / (out_D * out_H * out_W);
    const index_t grid_offset = n * grid_sN + d * grid_sD + h * grid_sH + w * grid_sW;
    opmath_t x = static_cast<opmath_t>(grid.data[grid_offset]);
    opmath_t y = static_cast<opmath_t>(grid.data[grid_offset + grid_sCoor]);
    opmath_t z = static_cast<opmath_t>(grid.data[grid_offset + 2 * grid_sCoor]);

    opmath_t ix = gs_source_index_3d(x, inp_W, padding_mode, align_corners);
    opmath_t iy = gs_source_index_3d(y, inp_H, padding_mode, align_corners);
    opmath_t iz = gs_source_index_3d(z, inp_D, padding_mode, align_corners);

    if (interpolation_mode == Interp::Bilinear) {
      index_t ix_tnw = static_cast<index_t>(::floor(ix));
      index_t iy_tnw = static_cast<index_t>(::floor(iy));
      index_t iz_tnw = static_cast<index_t>(::floor(iz));

      index_t ix_tne = ix_tnw + 1;
      index_t iy_tne = iy_tnw;
      index_t iz_tne = iz_tnw;

      index_t ix_tsw = ix_tnw;
      index_t iy_tsw = iy_tnw + 1;
      index_t iz_tsw = iz_tnw;

      index_t ix_tse = ix_tnw + 1;
      index_t iy_tse = iy_tnw + 1;
      index_t iz_tse = iz_tnw;

      index_t ix_bnw = ix_tnw;
      index_t iy_bnw = iy_tnw;
      index_t iz_bnw = iz_tnw + 1;

      index_t ix_bne = ix_tnw + 1;
      index_t iy_bne = iy_tnw;
      index_t iz_bne = iz_tnw + 1;

      index_t ix_bsw = ix_tnw;
      index_t iy_bsw = iy_tnw + 1;
      index_t iz_bsw = iz_tnw + 1;

      index_t ix_bse = ix_tnw + 1;
      index_t iy_bse = iy_tnw + 1;
      index_t iz_bse = iz_tnw + 1;
      opmath_t tnw = (ix_bse - ix)    * (iy_bse - iy)    * (iz_bse - iz);
      opmath_t tne = (ix    - ix_bsw) * (iy_bsw - iy)    * (iz_bsw - iz);
      opmath_t tsw = (ix_bne - ix)    * (iy    - iy_bne) * (iz_bne - iz);
      opmath_t tse = (ix    - ix_bnw) * (iy    - iy_bnw) * (iz_bnw - iz);
      opmath_t bnw = (ix_tse - ix)    * (iy_tse - iy)    * (iz - iz_tse);
      opmath_t bne = (ix    - ix_tsw) * (iy_tsw - iy)    * (iz - iz_tsw);
      opmath_t bsw = (ix_tne - ix)    * (iy    - iy_tne) * (iz - iz_tne);
      opmath_t bse = (ix    - ix_tnw) * (iy    - iy_tnw) * (iz - iz_tnw);

      auto inp_ptr_NC = input.data + n * inp_sN;
      auto out_ptr_NCDHW = output.data + n * out_sN + d * out_sD + h * out_sH + w * out_sW;
      for (index_t c = 0; c < C; ++c, inp_ptr_NC += inp_sC, out_ptr_NCDHW += out_sC) {
        opmath_t out_acc = 0;
        if (within_bounds_3d(iz_tnw, iy_tnw, ix_tnw, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_tnw * inp_sD + iy_tnw * inp_sH + ix_tnw * inp_sW]) * tnw;
        }
        if (within_bounds_3d(iz_tne, iy_tne, ix_tne, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_tne * inp_sD + iy_tne * inp_sH + ix_tne * inp_sW]) * tne;
        }
        if (within_bounds_3d(iz_tsw, iy_tsw, ix_tsw, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_tsw * inp_sD + iy_tsw * inp_sH + ix_tsw * inp_sW]) * tsw;
        }
        if (within_bounds_3d(iz_tse, iy_tse, ix_tse, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_tse * inp_sD + iy_tse * inp_sH + ix_tse * inp_sW]) * tse;
        }
        if (within_bounds_3d(iz_bnw, iy_bnw, ix_bnw, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_bnw * inp_sD + iy_bnw * inp_sH + ix_bnw * inp_sW]) * bnw;
        }
        if (within_bounds_3d(iz_bne, iy_bne, ix_bne, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_bne * inp_sD + iy_bne * inp_sH + ix_bne * inp_sW]) * bne;
        }
        if (within_bounds_3d(iz_bsw, iy_bsw, ix_bsw, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_bsw * inp_sD + iy_bsw * inp_sH + ix_bsw * inp_sW]) * bsw;
        }
        if (within_bounds_3d(iz_bse, iy_bse, ix_bse, inp_D, inp_H, inp_W)) {
          out_acc += static_cast<opmath_t>(inp_ptr_NC[iz_bse * inp_sD + iy_bse * inp_sH + ix_bse * inp_sW]) * bse;
        }
        *out_ptr_NCDHW = static_cast<scalar_t>(out_acc);
      }
    } else if (interpolation_mode == Interp::Nearest) {
      index_t ix_nearest = static_cast<index_t>(std::nearbyint(ix));
      index_t iy_nearest = static_cast<index_t>(std::nearbyint(iy));
      index_t iz_nearest = static_cast<index_t>(std::nearbyint(iz));
      auto inp_ptr_NC = input.data + n * inp_sN;
      auto out_ptr_NCDHW = output.data + n * out_sN + d * out_sD + h * out_sH + w * out_sW;
      for (index_t c = 0; c < C; ++c, inp_ptr_NC += inp_sC, out_ptr_NCDHW += out_sC) {
        if (within_bounds_3d(iz_nearest, iy_nearest, ix_nearest, inp_D, inp_H, inp_W)) {
          *out_ptr_NCDHW = inp_ptr_NC[iz_nearest * inp_sD + iy_nearest * inp_sH + ix_nearest * inp_sW];
        } else {
          *out_ptr_NCDHW = static_cast<scalar_t>(0);
        }
      }
    }
  }
}

template <typename scalar_t, typename opmath_t, typename index_t>
__global__ __launch_bounds__(256) void grid_sampler_3d_backward_kernel(
    const index_t nthreads,
    GridTensorInfo<const scalar_t, index_t> grad_output,
    GridTensorInfo<const scalar_t, index_t> input,
    GridTensorInfo<const scalar_t, index_t> grid,
    GridTensorInfo<scalar_t, index_t> grad_input,  // initialized to zeros (or unused if input_requires_grad is false)
    GridTensorInfo<scalar_t, index_t> grad_grid,   // initialized to empty
    const Interp interpolation_mode,
    const Pad padding_mode,
    bool align_corners,
    const bool input_requires_grad,
    const bool grid_requires_grad) {

  index_t C = input.sizes[1];
  index_t inp_D = input.sizes[2];
  index_t inp_H = input.sizes[3];
  index_t inp_W = input.sizes[4];
  index_t out_D = grid.sizes[1];
  index_t out_H = grid.sizes[2];
  index_t out_W = grid.sizes[3];
  index_t inp_sN = input.strides[0];
  index_t inp_sC = input.strides[1];
  index_t inp_sD = input.strides[2];
  index_t inp_sH = input.strides[3];
  index_t inp_sW = input.strides[4];
  index_t grid_sN = grid.strides[0];
  index_t grid_sD = grid.strides[1];
  index_t grid_sH = grid.strides[2];
  index_t grid_sW = grid.strides[3];
  index_t grid_sCoor = grid.strides[4];
  index_t gOut_sN = grad_output.strides[0];
  index_t gOut_sC = grad_output.strides[1];
  index_t gOut_sD = grad_output.strides[2];
  index_t gOut_sH = grad_output.strides[3];
  index_t gOut_sW = grad_output.strides[4];
  int64_t gInp_sN = 0;
  int64_t gInp_sC = 0;
  int64_t gInp_sD = 0;
  int64_t gInp_sH = 0;
  int64_t gInp_sW = 0;
  if (input_requires_grad) {
    gInp_sN = grad_input.strides[0];
    gInp_sC = grad_input.strides[1];
    gInp_sD = grad_input.strides[2];
    gInp_sH = grad_input.strides[3];
    gInp_sW = grad_input.strides[4];
  }
  const index_t gGrid_sW = grad_grid.strides[3];

  for (int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       thread < nthreads; thread += blockDim.x * gridDim.x) {
    const auto index = static_cast<index_t>(thread);
    const index_t w = index % out_W;
    const index_t h = (index / out_W) % out_H;
    const index_t d = (index / (out_H * out_W)) % out_D;
    const index_t n = index / (out_D * out_H * out_W);
    const auto grid_offset = n * grid_sN + d * grid_sD + h * grid_sH + w * grid_sW;
    opmath_t ix = static_cast<opmath_t>(grid.data[grid_offset]);
    opmath_t iy = static_cast<opmath_t>(grid.data[grid_offset + grid_sCoor]);
    opmath_t iz = static_cast<opmath_t>(grid.data[grid_offset + 2 * grid_sCoor]);
    opmath_t gix_mult, giy_mult, giz_mult;
    ix = gs_source_index_3d_grad(ix, inp_W, padding_mode, align_corners, &gix_mult);
    iy = gs_source_index_3d_grad(iy, inp_H, padding_mode, align_corners, &giy_mult);
    iz = gs_source_index_3d_grad(iz, inp_D, padding_mode, align_corners, &giz_mult);

    if (interpolation_mode == Interp::Bilinear) {
      index_t ix_tnw = static_cast<index_t>(std::floor(ix));
      index_t iy_tnw = static_cast<index_t>(std::floor(iy));
      index_t iz_tnw = static_cast<index_t>(std::floor(iz));

      index_t ix_tne = ix_tnw + 1;
      index_t iy_tne = iy_tnw;
      index_t iz_tne = iz_tnw;

      index_t ix_tsw = ix_tnw;
      index_t iy_tsw = iy_tnw + 1;
      index_t iz_tsw = iz_tnw;

      index_t ix_tse = ix_tnw + 1;
      index_t iy_tse = iy_tnw + 1;
      index_t iz_tse = iz_tnw;

      index_t ix_bnw = ix_tnw;
      index_t iy_bnw = iy_tnw;
      index_t iz_bnw = iz_tnw + 1;

      index_t ix_bne = ix_tnw + 1;
      index_t iy_bne = iy_tnw;
      index_t iz_bne = iz_tnw + 1;

      index_t ix_bsw = ix_tnw;
      index_t iy_bsw = iy_tnw + 1;
      index_t iz_bsw = iz_tnw + 1;

      index_t ix_bse = ix_tnw + 1;
      index_t iy_bse = iy_tnw + 1;
      index_t iz_bse = iz_tnw + 1;
      opmath_t tnw = (ix_bse - ix)    * (iy_bse - iy)    * (iz_bse - iz);
      opmath_t tne = (ix    - ix_bsw) * (iy_bsw - iy)    * (iz_bsw - iz);
      opmath_t tsw = (ix_bne - ix)    * (iy    - iy_bne) * (iz_bne - iz);
      opmath_t tse = (ix    - ix_bnw) * (iy    - iy_bnw) * (iz_bnw - iz);
      opmath_t bnw = (ix_tse - ix)    * (iy_tse - iy)    * (iz - iz_tse);
      opmath_t bne = (ix    - ix_tsw) * (iy_tsw - iy)    * (iz - iz_tsw);
      opmath_t bsw = (ix_tne - ix)    * (iy    - iy_tne) * (iz - iz_tne);
      opmath_t bse = (ix    - ix_tnw) * (iy    - iy_tnw) * (iz - iz_tnw);

      opmath_t gix = 0, giy = 0, giz = 0;
      const scalar_t *gOut_ptr_NCDHW = grad_output.data + n * gOut_sN + d * gOut_sD + h * gOut_sH + w * gOut_sW;
      index_t NC_offset = input_requires_grad ? n * gInp_sN : 0;
      const scalar_t *inp_ptr_NC = input.data + n * inp_sN;
      for (index_t c = 0; c < C; ++c, gOut_ptr_NCDHW += gOut_sC, NC_offset += gInp_sC, inp_ptr_NC += inp_sC) {
        const auto gOut = static_cast<opmath_t>(*gOut_ptr_NCDHW);
        if (input_requires_grad) {
          gs_safe_add_3d(grad_input.data, iz_tnw, iy_tnw, ix_tnw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tnw * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_tne, iy_tne, ix_tne, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tne * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_tsw, iy_tsw, ix_tsw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tsw * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_tse, iy_tse, ix_tse, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tse * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_bnw, iy_bnw, ix_bnw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bnw * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_bne, iy_bne, ix_bne, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bne * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_bsw, iy_bsw, ix_bsw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bsw * gOut,
                      NC_offset);
          gs_safe_add_3d(grad_input.data, iz_bse, iy_bse, ix_bse, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bse * gOut,
                      NC_offset);
        }
        if (within_bounds_3d(iz_tnw, iy_tnw, ix_tnw, inp_D, inp_H, inp_W)) {
          opmath_t tnw_val = static_cast<opmath_t>(inp_ptr_NC[iz_tnw * inp_sD + iy_tnw * inp_sH + ix_tnw * inp_sW]);
          gix -= tnw_val * (iy_bse - iy)    * (iz_bse - iz)    * gOut;
          giy -= tnw_val * (ix_bse - ix)    * (iz_bse - iz)    * gOut;
          giz -= tnw_val * (ix_bse - ix)    * (iy_bse - iy)    * gOut;
        }
        if (within_bounds_3d(iz_tne, iy_tne, ix_tne, inp_D, inp_H, inp_W)) {
          opmath_t tne_val = static_cast<opmath_t>(inp_ptr_NC[iz_tne * inp_sD + iy_tne * inp_sH + ix_tne * inp_sW]);
          gix += tne_val * (iy_bsw - iy)    * (iz_bsw - iz)    * gOut;
          giy -= tne_val * (ix    - ix_bsw) * (iz_bsw - iz)    * gOut;
          giz -= tne_val * (ix    - ix_bsw) * (iy_bsw - iy)    * gOut;
        }
        if (within_bounds_3d(iz_tsw, iy_tsw, ix_tsw, inp_D, inp_H, inp_W)) {
          opmath_t tsw_val = static_cast<opmath_t>(inp_ptr_NC[iz_tsw * inp_sD + iy_tsw * inp_sH + ix_tsw * inp_sW]);
          gix -= tsw_val * (iy - iy_bne)    * (iz_bne - iz)    * gOut;
          giy += tsw_val * (ix_bne - ix)    * (iz_bne - iz)    * gOut;
          giz -= tsw_val * (ix_bne - ix)    * (iy    - iy_bne) * gOut;
        }
        if (within_bounds_3d(iz_tse, iy_tse, ix_tse, inp_D, inp_H, inp_W)) {
          opmath_t tse_val = static_cast<opmath_t>(inp_ptr_NC[iz_tse * inp_sD + iy_tse * inp_sH + ix_tse * inp_sW]);
          gix += tse_val * (iy - iy_bnw)    * (iz_bnw - iz)    * gOut;
          giy += tse_val * (ix    - ix_bnw) * (iz_bnw - iz)    * gOut;
          giz -= tse_val * (ix    - ix_bnw) * (iy    - iy_bnw) * gOut;
        }
        if (within_bounds_3d(iz_bnw, iy_bnw, ix_bnw, inp_D, inp_H, inp_W)) {
          opmath_t bnw_val = static_cast<opmath_t>(inp_ptr_NC[iz_bnw * inp_sD + iy_bnw * inp_sH + ix_bnw * inp_sW]);
          gix -= bnw_val * (iy_tse - iy)    * (iz - iz_tse)    * gOut;
          giy -= bnw_val * (ix_tse - ix)    * (iz - iz_tse)    * gOut;
          giz += bnw_val * (ix_tse - ix)    * (iy_tse - iy)    * gOut;
        }
        if (within_bounds_3d(iz_bne, iy_bne, ix_bne, inp_D, inp_H, inp_W)) {
          opmath_t bne_val = static_cast<opmath_t>(inp_ptr_NC[iz_bne * inp_sD + iy_bne * inp_sH + ix_bne * inp_sW]);
          gix += bne_val * (iy_tsw - iy)    * (iz - iz_tsw)    * gOut;
          giy -= bne_val * (ix    - ix_tsw) * (iz - iz_tsw)    * gOut;
          giz += bne_val * (ix    - ix_tsw) * (iy_tsw - iy)    * gOut;
        }
        if (within_bounds_3d(iz_bsw, iy_bsw, ix_bsw, inp_D, inp_H, inp_W)) {
          opmath_t bsw_val = static_cast<opmath_t>(inp_ptr_NC[iz_bsw * inp_sD + iy_bsw * inp_sH + ix_bsw * inp_sW]);
          gix -= bsw_val * (iy - iy_tne)    * (iz - iz_tne)    * gOut;
          giy += bsw_val * (ix_tne - ix)    * (iz - iz_tne)    * gOut;
          giz += bsw_val * (ix_tne - ix)    * (iy    - iy_tne) * gOut;
        }
        if (within_bounds_3d(iz_bse, iy_bse, ix_bse, inp_D, inp_H, inp_W)) {
          opmath_t bse_val = static_cast<opmath_t>(inp_ptr_NC[iz_bse * inp_sD + iy_bse * inp_sH + ix_bse * inp_sW]);
          gix += bse_val * (iy - iy_tnw)    * (iz - iz_tnw)    * gOut;
          giy += bse_val * (ix    - ix_tnw) * (iz - iz_tnw)    * gOut;
          giz += bse_val * (ix    - ix_tnw) * (iy    - iy_tnw) * gOut;
        }
      }
      if (grid_requires_grad) {
        scalar_t* gGrid_ptr_NDHW = grad_grid.data + index * gGrid_sW;
        gGrid_ptr_NDHW[0] = static_cast<scalar_t>(gix_mult * gix);
        gGrid_ptr_NDHW[1] = static_cast<scalar_t>(giy_mult * giy);
        gGrid_ptr_NDHW[2] = static_cast<scalar_t>(giz_mult * giz);
      }
    } else if (interpolation_mode == Interp::Nearest) {
      if (input_requires_grad) {
        auto ix_nearest = static_cast<index_t>(std::nearbyint(ix));
        auto iy_nearest = static_cast<index_t>(std::nearbyint(iy));
        auto iz_nearest = static_cast<index_t>(std::nearbyint(iz));
        const scalar_t *gOut_ptr_NCDHW = grad_output.data + n * gOut_sN + d * gOut_sD + h * gOut_sH + w * gOut_sW;
        index_t NC_offset = n * gInp_sN;
        for (index_t c = 0; c < C; ++c, gOut_ptr_NCDHW += gOut_sC, NC_offset += gInp_sC) {
          gs_safe_add_3d(grad_input.data, iz_nearest, iy_nearest, ix_nearest,
                      gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, static_cast<opmath_t>(*gOut_ptr_NCDHW),
                      NC_offset);
        }
      }
      if (grid_requires_grad) {
        scalar_t* gGrid_ptr_NDHW = grad_grid.data + index * gGrid_sW;
        gGrid_ptr_NDHW[0] = static_cast<scalar_t>(0);
        gGrid_ptr_NDHW[1] = static_cast<scalar_t>(0);
        gGrid_ptr_NDHW[2] = static_cast<scalar_t>(0);
      }
    }
  }
}

}  // namespace

template <typename storage_t, typename compute_t>
static Tensor grid_sampler_2d_cuda_impl(const Tensor& input, const Tensor& grid,
                                        int interpolation_mode, int padding_mode,
                                        bool align_corners) {
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t inp_H = input.size(2);
    const int64_t inp_W = input.size(3);
    const int64_t out_H = grid.size(1);
    const int64_t out_W = grid.size(2);
    Tensor output = Tensor::empty({N, C, out_H, out_W}, input.dtype(), input.device());
    const int64_t nthreads = N * out_H * out_W;
    if (nthreads == 0) return output;
    dim3 block(kThreads);
    dim3 grid_dim(gs_grid_blocks(nthreads, kThreads));
    grid_sampler_2d_kernel<storage_t, compute_t><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
        nthreads, input.data_ptr<storage_t>(), grid.data_ptr<storage_t>(),
        output.data_ptr<storage_t>(), C, inp_H, inp_W, out_H, out_W,
        interpolation_mode, padding_mode, align_corners);
    return output;
}

template <typename storage_t, typename compute_t>
static std::tuple<Tensor, Tensor> grid_sampler_2d_backward_cuda_impl(
        const Tensor& grad_output, const Tensor& input, const Tensor& grid,
        int interpolation_mode, int padding_mode, bool align_corners,
        const std::vector<bool>& output_mask) {
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t inp_H = input.size(2);
    const int64_t inp_W = input.size(3);
    const int64_t out_H = grid.size(1);
    const int64_t out_W = grid.size(2);
    const bool need_gi = output_mask.size() > 0 && output_mask[0];
    const bool need_gg = output_mask.size() > 1 && output_mask[1];

    Tensor grad_input = need_gi
        ? Tensor::zeros({N, C, inp_H, inp_W}, input.dtype(), input.device())
        : Tensor::empty({N, C, inp_H, inp_W}, input.dtype(), input.device());
    Tensor grad_grid = need_gg
        ? Tensor::empty({N, out_H, out_W, 2}, grid.dtype(), grid.device())
        : Tensor::zeros({N, out_H, out_W, 2}, grid.dtype(), grid.device());
    const int64_t nthreads = N * out_H * out_W;
    if (nthreads == 0) return {grad_input, grad_grid};
    dim3 block(kThreads);
    dim3 grid_dim(gs_grid_blocks(nthreads, kThreads));
    grid_sampler_2d_backward_kernel<storage_t, compute_t><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
        nthreads, grad_output.data_ptr<storage_t>(), input.data_ptr<storage_t>(),
        grid.data_ptr<storage_t>(),
        need_gi ? grad_input.data_ptr<storage_t>() : nullptr,
        need_gg ? grad_grid.data_ptr<storage_t>() : nullptr,
        C, inp_H, inp_W, out_H, out_W,
        interpolation_mode, padding_mode, align_corners, need_gi, need_gg);
    return {grad_input, grad_grid};
}

template <typename storage_t, typename compute_t>
static Tensor grid_sampler_3d_cuda_impl(const Tensor& input, const Tensor& grid,
                                        int interpolation_mode, int padding_mode,
                                        bool align_corners) {
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    Tensor output = Tensor::empty({N, C, grid.size(1), grid.size(2), grid.size(3)},
                                  input.dtype(), input.device());
    const int64_t nthreads = grid.numel() / 3;
    if (nthreads == 0 || C == 0) return output;
    constexpr int threads = 512;
    const auto stream = getCurrentCUDAStream().stream();
    const auto launch = [&]<typename index_t>() {
      grid_sampler_3d_kernel<storage_t, compute_t, index_t>
          <<<gs_grid_blocks(nthreads, threads), threads, 0, stream>>>(
              static_cast<index_t>(nthreads),
              grid_tensor_info<const storage_t, index_t>(input),
              grid_tensor_info<const storage_t, index_t>(grid),
              grid_tensor_info<storage_t, index_t>(output),
              static_cast<Interp>(interpolation_mode), static_cast<Pad>(padding_mode),
              align_corners);
    };
    if (grid_uses_int32(input) && grid_uses_int32(grid) && grid_uses_int32(output)) {
      launch.template operator()<int32_t>();
    } else {
      launch.template operator()<int64_t>();
    }
    checkCuda(cudaGetLastError(), "grid_sampler_3d");
    return output;
}

template <typename storage_t, typename compute_t>
static std::tuple<Tensor, Tensor> grid_sampler_3d_backward_cuda_impl(
        const Tensor& grad_output, const Tensor& input, const Tensor& grid,
        int interpolation_mode, int padding_mode, bool align_corners,
        const std::vector<bool>& output_mask) {
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t inp_D = input.size(2);
    const int64_t inp_H = input.size(3);
    const int64_t inp_W = input.size(4);
    const int64_t out_D = grid.size(1);
    const int64_t out_H = grid.size(2);
    const int64_t out_W = grid.size(3);
    const bool need_gi = output_mask.size() > 0 && output_mask[0];
    const bool need_gg = output_mask.size() > 1 && output_mask[1];

    Tensor grad_input = need_gi
        ? Tensor::zeros({N, C, inp_D, inp_H, inp_W}, input.dtype(), input.device())
        : Tensor::empty({N, C, inp_D, inp_H, inp_W}, input.dtype(), input.device());
    Tensor grad_grid = need_gg
        ? Tensor::empty({N, out_D, out_H, out_W, 3}, grid.dtype(), grid.device())
        : Tensor::zeros({N, out_D, out_H, out_W, 3}, grid.dtype(), grid.device());
    const int64_t nthreads = N * out_D * out_H * out_W;
    if (nthreads == 0) return {grad_input, grad_grid};
    const auto stream = getCurrentCUDAStream().stream();
    const auto launch = [&]<typename index_t>() {
      grid_sampler_3d_backward_kernel<storage_t, compute_t, index_t>
          <<<gs_grid_blocks(nthreads, kThreads), kThreads, 0, stream>>>(
              static_cast<index_t>(nthreads),
              grid_tensor_info<const storage_t, index_t>(grad_output),
              grid_tensor_info<const storage_t, index_t>(input),
              grid_tensor_info<const storage_t, index_t>(grid),
              need_gi ? grid_tensor_info<storage_t, index_t>(grad_input)
                      : GridTensorInfo<storage_t, index_t>{},
              grid_tensor_info<storage_t, index_t>(grad_grid),
              static_cast<Interp>(interpolation_mode), static_cast<Pad>(padding_mode),
              align_corners, need_gi, need_gg);
    };
    if (grid_uses_int32(input) && grid_uses_int32(grid) && grid_uses_int32(grad_output) &&
        grid_uses_int32(grad_input) && grid_uses_int32(grad_grid)) {
      launch.template operator()<int32_t>();
    } else {
      launch.template operator()<int64_t>();
    }
    checkCuda(cudaGetLastError(), "grid_sampler_3d_backward");
    return {grad_input, grad_grid};
}

Tensor grid_sampler_2d_cuda(const Tensor& input, const Tensor& grid,
                            int64_t interpolation_mode, int64_t padding_mode,
                            bool align_corners) {
    if (isQuantizedType(input.dtype())) return quantized::grid_sample(input, grid, interpolation_mode, padding_mode, align_corners);

    if (input.dim() != 4 || grid.dim() != 4)
        TP_THROW(RuntimeError, "grid_sampler_2d: expected 4D input and grid");
    if (input.size(0) != grid.size(0) || grid.size(3) != 2)
        TP_THROW(RuntimeError, "grid_sampler_2d: grid must be (N, H_out, W_out, 2) with matching N");
    const Tensor ic = input.contiguous();
    const Tensor gc = grid.contiguous();
    const int im = static_cast<int>(interpolation_mode);
    const int pm = static_cast<int>(padding_mode);
    switch (input.dtype()) {
        case DType::Float32: return grid_sampler_2d_cuda_impl<float, float>(ic, gc, im, pm, align_corners);
        case DType::Float64: return grid_sampler_2d_cuda_impl<double, double>(ic, gc, im, pm, align_corners);
        case DType::Float16: return grid_sampler_2d_cuda_impl<Half, float>(ic, gc, im, pm, align_corners);
        case DType::BFloat16: return grid_sampler_2d_cuda_impl<BFloat16, float>(ic, gc, im, pm, align_corners);
        default: TP_THROW(TypeError, "grid_sampler_2d: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> grid_sampler_2d_backward_cuda(
        const Tensor& grad_output, const Tensor& input, const Tensor& grid,
        int64_t interpolation_mode, int64_t padding_mode, bool align_corners,
        const std::vector<bool>& output_mask) {
    if (input.dim() != 4 || grid.dim() != 4)
        TP_THROW(RuntimeError, "grid_sampler_2d_backward: expected 4D input and grid");
    const Tensor goc = grad_output.contiguous();
    const Tensor ic = input.contiguous();
    const Tensor gc = grid.contiguous();
    const int im = static_cast<int>(interpolation_mode);
    const int pm = static_cast<int>(padding_mode);
    switch (input.dtype()) {
        case DType::Float32: return grid_sampler_2d_backward_cuda_impl<float, float>(goc, ic, gc, im, pm, align_corners, output_mask);
        case DType::Float64: return grid_sampler_2d_backward_cuda_impl<double, double>(goc, ic, gc, im, pm, align_corners, output_mask);
        case DType::Float16: return grid_sampler_2d_backward_cuda_impl<Half, float>(goc, ic, gc, im, pm, align_corners, output_mask);
        case DType::BFloat16: return grid_sampler_2d_backward_cuda_impl<BFloat16, float>(goc, ic, gc, im, pm, align_corners, output_mask);
        default: TP_THROW(TypeError, "grid_sampler_2d_backward: unsupported dtype");
    }
}

static void check_grid_sampler_3d(const Tensor& input, const Tensor& grid,
                                  int64_t interpolation_mode) {
    if (input.dim() != 5 || grid.dim() != 5)
        TP_THROW(RuntimeError, "grid_sampler_3d: expected 5D input and grid");
    if (input.size(0) != grid.size(0) || grid.size(4) != 3)
        TP_THROW(RuntimeError, "grid_sampler_3d: grid must be (N, D_out, H_out, W_out, 3) with matching N");
    TP_CHECK(input.device() == grid.device() && input.dtype() == grid.dtype(),
             "grid_sampler_3d: input and grid must have matching devices and dtypes");
    TP_CHECK(input.size(2) > 0 && input.size(3) > 0 && input.size(4) > 0,
             "grid_sampler_3d: expected non-empty input spatial dimensions");
    TP_CHECK(interpolation_mode == Interp::Bilinear || interpolation_mode == Interp::Nearest,
             "grid_sampler_3d: expected bilinear or nearest interpolation");
}

Tensor grid_sampler_3d_cuda(const Tensor& input, const Tensor& grid,
                            int64_t interpolation_mode, int64_t padding_mode,
                            bool align_corners) {
    check_grid_sampler_3d(input, grid, interpolation_mode);
    CUDAGuard guard(input.device());
    const int im = static_cast<int>(interpolation_mode);
    const int pm = static_cast<int>(padding_mode);
    switch (input.dtype()) {
        case DType::Float32: return grid_sampler_3d_cuda_impl<float, float>(input, grid, im, pm, align_corners);
        case DType::Float64: return grid_sampler_3d_cuda_impl<double, double>(input, grid, im, pm, align_corners);
        case DType::Float16: return grid_sampler_3d_cuda_impl<Half, float>(input, grid, im, pm, align_corners);
        case DType::BFloat16: return grid_sampler_3d_cuda_impl<BFloat16, float>(input, grid, im, pm, align_corners);
        default: TP_THROW(TypeError, "grid_sampler_3d: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> grid_sampler_3d_backward_cuda(
        const Tensor& grad_output, const Tensor& input, const Tensor& grid,
        int64_t interpolation_mode, int64_t padding_mode, bool align_corners,
        const std::vector<bool>& output_mask) {
    check_grid_sampler_3d(input, grid, interpolation_mode);
    TP_CHECK(grad_output.dim() == 5 && grad_output.size(0) == input.size(0) &&
             grad_output.size(1) == input.size(1) && grad_output.size(2) == grid.size(1) &&
             grad_output.size(3) == grid.size(2) && grad_output.size(4) == grid.size(3),
             "grid_sampler_3d_backward: unexpected grad_output shape");
    TP_CHECK(grad_output.device() == input.device() && grad_output.dtype() == input.dtype(),
             "grid_sampler_3d_backward: grad_output must have the input device and dtype");
    CUDAGuard guard(input.device());
    const int im = static_cast<int>(interpolation_mode);
    const int pm = static_cast<int>(padding_mode);
    switch (input.dtype()) {
        case DType::Float32: return grid_sampler_3d_backward_cuda_impl<float, float>(grad_output, input, grid, im, pm, align_corners, output_mask);
        case DType::Float64: return grid_sampler_3d_backward_cuda_impl<double, double>(grad_output, input, grid, im, pm, align_corners, output_mask);
        case DType::Float16: return grid_sampler_3d_backward_cuda_impl<Half, float>(grad_output, input, grid, im, pm, align_corners, output_mask);
        case DType::BFloat16: return grid_sampler_3d_backward_cuda_impl<BFloat16, float>(grad_output, input, grid, im, pm, align_corners, output_mask);
        default: TP_THROW(TypeError, "grid_sampler_3d_backward: unsupported dtype");
    }
}

TENSORPLAY_LIBRARY_IMPL(CUDA, GridSamplerKernels) {
    m.impl("grid_sampler_2d", grid_sampler_2d_cuda);
    m.impl("grid_sampler_2d_backward", grid_sampler_2d_backward_cuda);
    m.impl("grid_sampler_3d", grid_sampler_3d_cuda);
    m.impl("grid_sampler_3d_backward", grid_sampler_3d_backward_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
