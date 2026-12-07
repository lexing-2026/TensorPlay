// Host kernels for scaled narrow-format matrix multiplication (_scaled_mm).

#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace tensorplay {
namespace cpu {

namespace {

enum class ScalingMode {
    TensorWise,
    RowWise,
};

ScalingMode resolve_scaling_mode(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b) {
    TP_CHECK_VALUE(
        scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
        "_scaled_mm: scale_a and scale_b must be float32, got ",
        scale_a.dtype(), " and ", scale_b.dtype());

    if (scale_a.numel() == 1 && scale_b.numel() == 1) {
        return ScalingMode::TensorWise;
    }

    const int64_t M = mat1.size(0);
    const int64_t N = mat2.size(1);
    const bool a_rowwise =
        scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == 1 &&
        scale_a.stride(1) == 1;
    const bool b_rowwise =
        scale_b.dim() == 2 && scale_b.size(0) == 1 && scale_b.size(1) == N &&
        scale_b.stride(1) == 1;
    if (a_rowwise && b_rowwise) {
        return ScalingMode::RowWise;
    }

    TP_THROW(
        ValueError,
        "_scaled_mm: unsupported scale shapes; expected scalar tensor-wise "
        "scales or row-wise scales of shapes (",
        M, ", 1) and (1, ", N, ")");
}

void check_scaled_mm_cpu_args(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    const Tensor& out) {
    TP_CHECK(mat1.dim() == 2, "_scaled_mm: mat1 must be a 2-D matrix, got ",
             mat1.dim(), "-D");
    TP_CHECK(mat2.dim() == 2, "_scaled_mm: mat2 must be a 2-D matrix, got ",
             mat2.dim(), "-D");
    TP_CHECK(mat1.size(1) == mat2.size(0),
             "_scaled_mm: mat1 and mat2 shapes cannot be multiplied (",
             mat1.size(0), "x", mat1.size(1), " and ",
             mat2.size(0), "x", mat2.size(1), ")");
    TP_CHECK_VALUE(
        isFloat8Type(mat1.dtype()) && isFloat8Type(mat2.dtype()),
        "_scaled_mm: mat1 and mat2 must be float8 types, got ",
        mat1.dtype(), " and ", mat2.dtype());
    TP_CHECK_VALUE(
        !out_dtype.has_value() || *out_dtype == out.dtype(),
        "_scaled_mm: out_dtype must match output matrix dtype");
    TP_CHECK(
        !scale_result.has_value() ||
            (scale_result->numel() == 1 &&
             scale_result->dtype() == DType::Float32),
        "_scaled_mm: scale_result must be a single float32 element");
    TP_CHECK(
        !bias.has_value() || bias->numel() == mat2.size(1),
        "_scaled_mm: bias must have ", mat2.size(1), " elements, got ",
        bias.has_value() ? bias->numel() : 0);

    TP_CHECK(
        mat1.device().is_cpu() && mat2.device().is_cpu() &&
            scale_a.device().is_cpu() && scale_b.device().is_cpu() &&
            out.device().is_cpu() &&
            (!bias.has_value() || bias->device().is_cpu()) &&
            (!scale_result.has_value() || scale_result->device().is_cpu()),
        "_scaled_mm: all tensors must reside on CPU");
}

}  // namespace

Tensor& _scaled_mm_out_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool /*use_fast_accum*/,
    Tensor& out) {
    check_scaled_mm_cpu_args(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out);
    const ScalingMode mode = resolve_scaling_mode(self, mat2, scale_a, scale_b);

    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = mat2.size(1);
    const std::vector<int64_t> target_shape{M, N};
    if (static_cast<std::vector<int64_t>>(out.shape()) != target_shape) {
        out.resize_(target_shape);
    }

    if (M == 0 || K == 0 || N == 0) {
        if (K == 0 && out.numel() > 0) {
            out.zero_();
        }
        return out;
    }

    Tensor fp32_a = self.contiguous().to(DType::Float32);
    Tensor fp32_b = mat2.contiguous().to(DType::Float32);
    if (mode == ScalingMode::TensorWise) {
        fp32_a = fp32_a.mul(Scalar(scale_a.item<float>()));
        fp32_b = fp32_b.mul(Scalar(scale_b.item<float>()));
    } else {
        fp32_a = fp32_a.mul(scale_a);
        fp32_b = fp32_b.mul(scale_b);
    }

    Tensor acc = fp32_a.mm(fp32_b);
    if (bias.has_value()) {
        acc = acc.add(bias->to(DType::Float32).reshape({1, N}));
    }

    if (isFloat8Type(out.dtype()) && scale_result.has_value()) {
        acc = acc.mul(Scalar(scale_result->item<float>()));
    }

    out.copy_(acc.to(out.dtype()));
    return out;
}

Tensor _scaled_mm_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool use_fast_accum) {
    const DType resolved_out_dtype = out_dtype.value_or(self.dtype());
    Tensor out = Tensor::empty({0}, resolved_out_dtype, self.device());
    return _scaled_mm_out_cpu(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
        use_fast_accum, out);
}

TENSORPLAY_LIBRARY_IMPL(CPU, ScaledBlasKernels) {
    m.impl("_scaled_mm", _scaled_mm_cpu);
    m.impl("_scaled_mm.out", _scaled_mm_out_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
