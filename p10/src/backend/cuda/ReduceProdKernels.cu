// Reduction CUDA kernels: the product family.
#include "ReduceEngine.cuh"

#include "Complex.h"
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {

using namespace reduce_family;

namespace {

template <typename T, typename OutT = T>
Tensor prod_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, DType dtype) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        return Tensor::ones(reduction_output_shape(input, spec, keepdim), dtype, input.device());
    }
    return run_reduction_typed<T, AccT, OutT>(
        input, spec, keepdim, dtype, ProdOps<T, AccT, OutT>{}, AccT(1));
}
} // namespace

// Prod
Tensor prod_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype) {
    DType out_dtype = dtype;
    if (out_dtype == DType::Undefined) {
        out_dtype = isIntegralType(self.dtype(), true) ? DType::Int64 : self.dtype();
    }
    const ReductionSpec spec = make_reduction_spec(self, dim);
    if (self.dtype() == DType::Float16 && out_dtype == DType::Float32) {
        return prod_same_dtype<Half, float>(self, spec, keepdim, out_dtype);
    }
    if (self.dtype() == DType::BFloat16 && out_dtype == DType::Float32) {
        return prod_same_dtype<BFloat16, float>(self, spec, keepdim, out_dtype);
    }
    if (self.dtype() == DType::ComplexHalf || self.dtype() == DType::BComplex32) {
        if (out_dtype == DType::ComplexFloat) {
            return prod_same_dtype<tensorplay::complex<Half>, tensorplay::complex<float>>(
                self, spec, keepdim, out_dtype);
        }
        return prod_same_dtype<tensorplay::complex<Half>, tensorplay::complex<Half>>(
            self, spec, keepdim, out_dtype);
    }
    // The dtype already matches for the plainest case, so the extent set the
    // source was described with still applies to the operand.
    const bool promoted = self.dtype() != out_dtype;
    Tensor input = promoted ? self.to(out_dtype) : self;
    const ReductionSpec input_spec = promoted ? make_reduction_spec(input, dim) : spec;
    if (input.dtype() == DType::ComplexFloat) {
        return prod_same_dtype<tensorplay::complex<float>>(input, input_spec, keepdim, out_dtype);
    }
    if (input.dtype() == DType::ComplexDouble) {
        return prod_same_dtype<tensorplay::complex<double>>(input, input_spec, keepdim, out_dtype);
    }
    TP_DISPATCH_REDUCTION(prod_same_dtype, input.dtype(), input, input_spec, keepdim, out_dtype);
}

Tensor prod_kernel(const Tensor& self, DType dtype) {
    return prod_dim_kernel(self, {}, false, dtype);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceSumProdKernels) {
    m.impl("prod", prod_kernel);
    m.impl("prod.dim_IntList", prod_dim_kernel);
}

}  // namespace cuda
}  // namespace tensorplay
