// Eight-bit weight-only matrix product for a narrow batch.
//
// A decode step multiplies one to eight activation rows by a weight that stays
// in eight-bit form, so the call moves weight bytes and barely touches math.
// The general scaled GEMM tiles both operands for a wide batch and leaves the
// machine mostly idle at this shape; the schedule here is bound to the weight:
// one lane owns one output column and the warps of a block split the reduction
// axis, so a warp step reads one 32-byte row segment of the weight and every
// byte of the weight is used exactly once.
//
// The weight scale is applied on the way out and stays on the device: the call
// never waits for a scalar to travel back to the host.

#ifndef TENSORPLAY_P10_BACKEND_CUDA_FP8GEMMKERNELS_H_
#define TENSORPLAY_P10_BACKEND_CUDA_FP8GEMMKERNELS_H_

#include "Tensor.h"

#include <optional>

namespace tensorplay {
namespace cuda {

// Runs the narrow-batch product when the call matches the supported form and
// returns false otherwise, leaving the caller free to take the general path.
// On success `out` already holds [rows, out_features].
bool try_fp8_weight_gemv(const Tensor& self,
                         const Tensor& mat2,
                         const Tensor& scale_a,
                         const Tensor& scale_b,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& scale_result,
                         Tensor& out);

}  // namespace cuda
}  // namespace tensorplay

#endif  // TENSORPLAY_P10_BACKEND_CUDA_FP8GEMMKERNELS_H_
