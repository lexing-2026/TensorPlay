#include "PointwiseCommon.cuh"

namespace tensorplay::cuda {

Tensor sin_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSin{});
    return unary_float_op_kernel_v2(self, SinFunctor());
}

Tensor cos_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxCos{});
    return unary_float_op_kernel_v2(self, CosFunctor());
}

Tensor acos_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAcos{});
    return unary_float_op_kernel_v2(self, AcosFunctor());
}

Tensor acosh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAcosh{});
    return unary_float_op_kernel_v2(self, AcoshFunctor());
}

Tensor asin_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAsin{});
    return unary_float_op_kernel_v2(self, AsinFunctor());
}

Tensor asinh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAsinh{});
    return unary_float_op_kernel_v2(self, AsinhFunctor());
}

Tensor atan_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAtan{});
    return unary_float_op_kernel_v2(self, AtanFunctor());
}

Tensor atanh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxAtanh{});
    return unary_float_op_kernel_v2(self, AtanhFunctor());
}

Tensor cosh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxCosh{});
    return unary_float_op_kernel_v2(self, CoshFunctor());
}

Tensor sinh_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxSinh{});
    return unary_float_op_kernel_v2(self, SinhFunctor());
}

Tensor tan_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxTan{});
    return unary_float_op_kernel_v2(self, TanFunctor());
}

struct AngleFunctor {
    template<typename T> __device__ T operator()(T x) const {
        return x >= T(0) ? T(0) : static_cast<T>(3.14159265358979323846);
    }
};
Tensor angle_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        DType out_dt = toRealValueType(self.dtype());
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), out_dt,
            self.device());
        if (result.numel() == 0) return result;
        switch (self.dtype()) {
            case DType::ComplexHalf:
                complex_angle_loop<tensorplay::complex<Half>,
                                   tensorplay::complex<float>, Half>(self, result);
                break;
            case DType::ComplexFloat:
                complex_angle_loop<tensorplay::complex<float>,
                                   tensorplay::complex<float>, float>(self, result);
                break;
            case DType::ComplexDouble:
                complex_angle_loop<tensorplay::complex<double>,
                                   tensorplay::complex<double>, double>(self, result);
                break;
            case DType::BComplex32:
                complex_angle_loop<tensorplay::complex<BFloat16>,
                                   tensorplay::complex<float>, BFloat16>(self, result);
                break;
            default:
                TP_THROW(NotImplementedError, "CUDA angle: unsupported complex dtype");
        }
        return result;
    }
    return unary_float_op_kernel_v2(self, AngleFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(sin, SinFunctor)
TP_FLOAT_UNARY_OUT(cos, CosFunctor)
TP_FLOAT_UNARY_OUT(acos, AcosFunctor)
TP_FLOAT_UNARY_OUT(acosh, AcoshFunctor)
TP_FLOAT_UNARY_OUT(asin, AsinFunctor)
TP_FLOAT_UNARY_OUT(asinh, AsinhFunctor)
TP_FLOAT_UNARY_OUT(atan, AtanFunctor)
TP_FLOAT_UNARY_OUT(atanh, AtanhFunctor)
TP_FLOAT_UNARY_OUT(cosh, CoshFunctor)
TP_FLOAT_UNARY_OUT(sinh, SinhFunctor)
TP_FLOAT_UNARY_OUT(tan, TanFunctor)
TP_FLOAT_UNARY_OUT(angle, AngleFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryTrigonometricKernels) {
    m.impl("sin", sin_kernel_cuda);
    m.impl("sin.out", sin_out_cuda);
    m.impl("cos", cos_kernel_cuda);
    m.impl("cos.out", cos_out_cuda);
    m.impl("acos", acos_kernel_cuda);
    m.impl("acos.out", acos_out_cuda);
    m.impl("acosh", acosh_kernel_cuda);
    m.impl("acosh.out", acosh_out_cuda);
    m.impl("asin", asin_kernel_cuda);
    m.impl("asin.out", asin_out_cuda);
    m.impl("asinh", asinh_kernel_cuda);
    m.impl("asinh.out", asinh_out_cuda);
    m.impl("atan", atan_kernel_cuda);
    m.impl("atan.out", atan_out_cuda);
    m.impl("atanh", atanh_kernel_cuda);
    m.impl("atanh.out", atanh_out_cuda);
    m.impl("cosh", cosh_kernel_cuda);
    m.impl("cosh.out", cosh_out_cuda);
    m.impl("sinh", sinh_kernel_cuda);
    m.impl("sinh.out", sinh_out_cuda);
    m.impl("tan", tan_kernel_cuda);
    m.impl("tan.out", tan_out_cuda);
    m.impl("angle", angle_kernel_cuda);
    m.impl("angle.out", angle_out_cuda);
}

} // namespace tensorplay::cuda
