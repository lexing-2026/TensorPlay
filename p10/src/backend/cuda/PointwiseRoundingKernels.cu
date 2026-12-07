// Pointwise CUDA kernels: the rounding maps and the fractional part.
#include "PointwiseCommon.cuh"

namespace tensorplay {
namespace cuda {

Tensor ceil_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, CeilFunctor()); }
Tensor floor_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, FloorFunctor()); }
Tensor round_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, RoundFunctor()); }
Tensor trunc_kernel_cuda(const Tensor& self) { return unary_op_kernel_v2(self, TruncFunctor()); }
Tensor frac_kernel_cuda(const Tensor& self) {
    if (isIntegralType(self.dtype())) {
        TP_THROW(NotImplementedError, "frac is not implemented for integral tensors");
    }
    return unary_float_op_kernel_v2(self, FracFunctor());
}

// The composite out= wrappers compute a fresh tensor and copy it into the
// caller's buffer; these run the same body straight into a destination that
// already matches what the allocating form produces.  A destination that
// needs a resize, a cast, or that overlaps an operand in an unsafe way keeps
// the compute-and-hand-over route inside the helpers.

#define TP_KEEP_UNARY_OUT(op, FunctorType)                                    \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_op_kernel_out(self, out, FunctorType());                 \
    }

TP_KEEP_UNARY_OUT(trunc, TruncFunctor)
TP_KEEP_UNARY_OUT(ceil, CeilFunctor)
TP_KEEP_UNARY_OUT(floor, FloorFunctor)
TP_KEEP_UNARY_OUT(round, RoundFunctor)

Tensor& frac_out_cuda(const Tensor& self, Tensor& out) {
    if (isIntegralType(self.dtype()) || isComplexType(self.dtype())) {
        return write_out(out, frac_kernel_cuda(self));
    }
    return unary_float_op_kernel_out(self, out, FracFunctor());
}

#undef TP_KEEP_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("ceil", ceil_kernel_cuda);
    m.impl("floor", floor_kernel_cuda);
    m.impl("round", round_kernel_cuda);
    m.impl("trunc", trunc_kernel_cuda);
    m.impl("frac", frac_kernel_cuda);
    m.impl("trunc.out", trunc_out_cuda);
    m.impl("frac.out", frac_out_cuda);
    m.impl("ceil.out", ceil_out_cuda);
    m.impl("floor.out", floor_out_cuda);
    m.impl("round.out", round_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
