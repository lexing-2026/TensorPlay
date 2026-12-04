#pragma once

#include <cublas_v2.h>
#include <cublasLt.h>

namespace tensorplay::cuda {

#if defined(USE_COREX)
using BlasComputeType = cudaDataType_t;
inline constexpr BlasComputeType kBlasCompute16F = CUDA_R_16F;
inline constexpr BlasComputeType kBlasCompute32F = CUDA_R_32F;
inline constexpr BlasComputeType kBlasCompute64F = CUDA_R_64F;
inline constexpr BlasComputeType kBlasCompute32I = CUDA_R_32I;
#else
using BlasComputeType = cublasComputeType_t;
inline constexpr BlasComputeType kBlasCompute16F = CUBLAS_COMPUTE_16F;
inline constexpr BlasComputeType kBlasCompute32F = CUBLAS_COMPUTE_32F;
inline constexpr BlasComputeType kBlasCompute64F = CUBLAS_COMPUTE_64F;
inline constexpr BlasComputeType kBlasCompute32I = CUBLAS_COMPUTE_32I;
#endif

inline cublasStatus_t create_blas_matmul_desc(cublasLtMatmulDesc_t* desc,
                                             BlasComputeType compute_type,
                                             cudaDataType_t scale_type) {
#if defined(USE_COREX)
    const auto status = cublasLtMatmulDescCreate(desc, compute_type);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    return cublasLtMatmulDescSetAttribute(
        *desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_type, sizeof(scale_type));
#else
    return cublasLtMatmulDescCreate(desc, compute_type, scale_type);
#endif
}

} // namespace tensorplay::cuda
