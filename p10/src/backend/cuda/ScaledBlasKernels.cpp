// CUDA kernels for scaled narrow-format matrix multiplication (_scaled_mm).
//
// Dispatches to native cuBLASLt FP8 tensor-core GEMM on compute capability
// >= 8.9 when alignment, layout, and scaling mode are supported by the active
// GPU and cuBLASLt runtime, and falls back to a device-side FP32 cuBLAS path
// on earlier architectures or unsupported scaling combinations.

#include "CudaBlasCompat.h"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Fp8GemmKernels.h"
#include "Tensor.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

#define SCALED_CUBLASLT_CHECK(condition)                                      \
    do {                                                                      \
        const cublasStatus_t _tp_status = (condition);                        \
        if (_tp_status != CUBLAS_STATUS_SUCCESS) {                            \
            TP_THROW(RuntimeError,                                            \
                     "cuBLASLt error in _scaled_mm: status " +                \
                         std::to_string(static_cast<int>(_tp_status)));       \
        }                                                                     \
    } while (0)

enum class ScalingMode {
    TensorWise,
    RowWise,
    BlockWise1x128,
    BlockWise128x128,
};

struct DeviceComputeCapability {
    int major = 0;
    int minor = 0;
};

DeviceComputeCapability current_device_cc(int device) {
    static std::mutex cc_mutex;
    static std::map<int, DeviceComputeCapability> cc_cache;
    std::lock_guard<std::mutex> lock(cc_mutex);
    auto it = cc_cache.find(device);
    if (it != cc_cache.end()) {
        return it->second;
    }
    cudaDeviceProp prop{};
    checkCuda(cudaGetDeviceProperties(&prop, device),
              "cudaGetDeviceProperties");
    DeviceComputeCapability cc{prop.major, prop.minor};
    cc_cache[device] = cc;
    return cc;
}

bool supports_native_fp8(DeviceComputeCapability cc) {
    return cc.major > 8 || (cc.major == 8 && cc.minor >= 9);
}

void* scaled_gemm_workspace(int device, size_t bytes) {
    struct WorkspaceEntry {
        Tensor buffer;
        void* ptr = nullptr;
        size_t size = 0;
    };
    static std::mutex ws_mutex;
    static auto* table =
        new std::map<std::pair<int, void*>, WorkspaceEntry>();
    void* stream = getCurrentCUDAStream().stream();
    std::lock_guard<std::mutex> lock(ws_mutex);
    auto& entry = (*table)[{device, stream}];
    if (entry.size < bytes) {
        entry.buffer = Tensor::empty(
            {static_cast<int64_t>(bytes)},
            DType::UInt8,
            Device(DeviceType::CUDA, device));
        entry.ptr = entry.buffer.data_ptr();
        entry.size = bytes;
    }
    return entry.ptr;
}

class LtMatmulDesc {
public:
    LtMatmulDesc(cublasComputeType_t compute_type, cudaDataType_t scale_type) {
        SCALED_CUBLASLT_CHECK(
            cublasLtMatmulDescCreate(&desc_, compute_type, scale_type));
    }
    ~LtMatmulDesc() {
        if (desc_) {
            cublasLtMatmulDescDestroy(desc_);
        }
    }
    LtMatmulDesc(const LtMatmulDesc&) = delete;
    LtMatmulDesc& operator=(const LtMatmulDesc&) = delete;

    template <typename T>
    void set(cublasLtMatmulDescAttributes_t attr, const T& value) {
        SCALED_CUBLASLT_CHECK(
            cublasLtMatmulDescSetAttribute(desc_, attr, &value, sizeof(T)));
    }

    cublasLtMatmulDesc_t get() const { return desc_; }

private:
    cublasLtMatmulDesc_t desc_ = nullptr;
};

class LtMatrixLayout {
public:
    LtMatrixLayout(
        cudaDataType_t type,
        uint64_t rows,
        uint64_t cols,
        int64_t ld,
        bool transposed = false) {
        SCALED_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(
            &layout_,
            type,
            transposed ? cols : rows,
            transposed ? rows : cols,
            ld));
    }
    ~LtMatrixLayout() {
        if (layout_) {
            cublasLtMatrixLayoutDestroy(layout_);
        }
    }
    LtMatrixLayout(const LtMatrixLayout&) = delete;
    LtMatrixLayout& operator=(const LtMatrixLayout&) = delete;

    cublasLtMatrixLayout_t get() const { return layout_; }

private:
    cublasLtMatrixLayout_t layout_ = nullptr;
};

class LtMatmulPreference {
public:
    LtMatmulPreference() {
        SCALED_CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
    }
    ~LtMatmulPreference() {
        if (pref_) {
            cublasLtMatmulPreferenceDestroy(pref_);
        }
    }
    LtMatmulPreference(const LtMatmulPreference&) = delete;
    LtMatmulPreference& operator=(const LtMatmulPreference&) = delete;

    template <typename T>
    void set(cublasLtMatmulPreferenceAttributes_t attr, const T& value) {
        SCALED_CUBLASLT_CHECK(
            cublasLtMatmulPreferenceSetAttribute(pref_, attr, &value, sizeof(T)));
    }

    cublasLtMatmulPreference_t get() const { return pref_; }

private:
    cublasLtMatmulPreference_t pref_ = nullptr;
};

cudaDataType_t to_cuda_data_type(DType dtype) {
    switch (dtype) {
        case DType::Float8_e4m3fn:
            return CUDA_R_8F_E4M3;
        case DType::Float8_e5m2:
            return CUDA_R_8F_E5M2;
        case DType::Float16:
            return CUDA_R_16F;
        case DType::BFloat16:
            return CUDA_R_16BF;
        case DType::Float32:
            return CUDA_R_32F;
        default:
            TP_THROW(
                NotImplementedError,
                "_scaled_mm: unsupported CUDA dtype ",
                dtype);
            return CUDA_R_32F;
    }
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

std::pair<ScalingMode, ScalingMode> resolve_scaling_modes(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b) {
    TP_CHECK_VALUE(
        scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
        "_scaled_mm: scale_a and scale_b must be float32, got ",
        scale_a.dtype(), " and ", scale_b.dtype());

    if (scale_a.numel() == 1 && scale_b.numel() == 1) {
        return {ScalingMode::TensorWise, ScalingMode::TensorWise};
    }

    const int64_t M = mat1.size(0);
    const int64_t K = mat1.size(1);
    const int64_t N = mat2.size(1);

    const bool a_rowwise =
        scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == 1 &&
        scale_a.stride(1) == 1;
    const bool b_rowwise =
        scale_b.dim() == 2 && scale_b.size(0) == 1 && scale_b.size(1) == N &&
        scale_b.stride(1) == 1;
    if (a_rowwise && b_rowwise) {
        return {ScalingMode::RowWise, ScalingMode::RowWise};
    }

    const int64_t k_blocks = ceil_div(K, 128);
    const int64_t m_blocks = ceil_div(M, 128);
    const int64_t n_blocks = ceil_div(N, 128);

    const bool a_blk_1x128 =
        scale_a.dim() == 2 && scale_a.size(0) == M &&
        scale_a.size(1) == k_blocks;
    const bool b_blk_1x128 =
        scale_b.dim() == 2 && scale_b.size(0) == k_blocks &&
        scale_b.size(1) == N;
    const bool a_blk_128x128 =
        scale_a.dim() == 2 && scale_a.size(0) == m_blocks &&
        scale_a.size(1) == k_blocks;
    const bool b_blk_128x128 =
        scale_b.dim() == 2 && scale_b.size(0) == k_blocks &&
        scale_b.size(1) == n_blocks;

    if (a_blk_128x128 && b_blk_1x128) {
        return {ScalingMode::BlockWise128x128, ScalingMode::BlockWise1x128};
    }
    if (a_blk_1x128 && b_blk_128x128) {
        return {ScalingMode::BlockWise1x128, ScalingMode::BlockWise128x128};
    }
    if (a_blk_1x128 && b_blk_1x128) {
        return {ScalingMode::BlockWise1x128, ScalingMode::BlockWise1x128};
    }

    TP_THROW(
        ValueError,
        "_scaled_mm: unsupported scale shapes for operands (",
        M, "x", K, ") and (", K, "x", N, ")");
}

void check_same_cuda_device(
    const Tensor& ref,
    const Tensor& candidate,
    const char* name) {
    TP_CHECK(
        candidate.device().is_cuda() && candidate.device() == ref.device(),
        "_scaled_mm: expected ", name, " on ", ref.device().toString(),
        ", got ", candidate.device().toString());
}

void check_scaled_mm_cuda_args(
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
        mat1.dtype() != DType::Float8_e5m2 ||
            mat2.dtype() != DType::Float8_e5m2,
        "_scaled_mm: multiplication of two float8_e5m2 matrices is not supported");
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

    if (bias.has_value()) {
        TP_CHECK(
            out.dtype() != DType::Float32,
            "_scaled_mm: bias is not supported when out_dtype is float32");
        TP_CHECK(
            bias->dtype() == DType::BFloat16 ||
                bias->dtype() == DType::Float16,
            "_scaled_mm: bias must be bfloat16 or float16, got ",
            bias->dtype());
        if (out.dtype() == DType::BFloat16) {
            TP_CHECK(
                bias->dtype() == DType::BFloat16,
                "_scaled_mm: bias must be bfloat16 for bfloat16 output, got ",
                bias->dtype());
        } else if (out.dtype() == DType::Float16) {
            TP_CHECK(
                bias->dtype() == DType::Float16,
                "_scaled_mm: bias must be float16 for float16 output, got ",
                bias->dtype());
        }
    }

    TP_CHECK(mat1.device().is_cuda(), "_scaled_mm: expected CUDA tensors");
    check_same_cuda_device(mat1, mat2, "mat2");
    check_same_cuda_device(mat1, scale_a, "scale_a");
    check_same_cuda_device(mat1, scale_b, "scale_b");
    check_same_cuda_device(mat1, out, "out");
    if (bias.has_value()) {
        check_same_cuda_device(mat1, *bias, "bias");
    }
    if (scale_result.has_value()) {
        check_same_cuda_device(mat1, *scale_result, "scale_result");
    }
}

Tensor prepare_matrix_for_cublas(const Tensor& tensor, bool& transpose_flag) {
    const int64_t s0 = tensor.stride(0);
    const int64_t s1 = tensor.stride(1);
    const int64_t d0 = tensor.size(0);
    const int64_t d1 = tensor.size(1);

    if (s1 == 1 && s0 >= std::max<int64_t>(1, d1)) {
        transpose_flag = true;
        return tensor;
    }
    if (s0 == 1 && s1 >= std::max<int64_t>(1, d0)) {
        transpose_flag = false;
        return tensor;
    }
    transpose_flag = true;
    return tensor.contiguous();
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
int to_cublaslt_scale_mode(ScalingMode mode) {
    switch (mode) {
        case ScalingMode::TensorWise:
            return CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
#if CUDA_VERSION >= 12090
        case ScalingMode::RowWise:
            return CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        case ScalingMode::BlockWise1x128:
            return CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
        case ScalingMode::BlockWise128x128:
            return CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
#else
        default:
            return -1;
#endif
    }
    return -1;
}
#endif

// The heuristic walks the algorithm table for the descriptors it is handed, and
// that walk is host work of a few microseconds on every call.  A decoder layer
// runs the same half dozen products on every step, so the answer is kept per
// descriptor set: a hit costs a comparison of ten integers, a miss queries once
// and fills a slot.  Sixty-four slots hold every shape a layer asks for; past
// that the oldest slot is reused.
struct AlgoKey {
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int64_t lda = 0;
    int64_t ldb = 0;
    int64_t ldc = 0;
    int dtype_a = 0;
    int dtype_b = 0;
    int dtype_c = 0;
    int dtype_d = 0;
    int op_a = 0;
    int op_b = 0;
    int scale_a = 0;
    int scale_b = 0;
    int bias_dtype = -1;
    int fast_accum = 0;
    int scale_result = 0;
    int scale_a_align = 0;
    int scale_b_align = 0;

    bool operator==(const AlgoKey& other) const {
        return m == other.m && k == other.k && n == other.n &&
               lda == other.lda && ldb == other.ldb && ldc == other.ldc &&
               dtype_a == other.dtype_a && dtype_b == other.dtype_b &&
               dtype_c == other.dtype_c && dtype_d == other.dtype_d &&
               op_a == other.op_a && op_b == other.op_b &&
               scale_a == other.scale_a && scale_b == other.scale_b &&
               bias_dtype == other.bias_dtype &&
               fast_accum == other.fast_accum &&
               scale_result == other.scale_result &&
               scale_a_align == other.scale_a_align &&
               scale_b_align == other.scale_b_align;
    }
};

constexpr size_t kAlgoSlots = 64;

struct AlgoEntry {
    AlgoKey key;
    cublasLtMatmulAlgo_t algo{};
};

struct AlgoTable {
    std::mutex mutex;
    std::array<AlgoEntry, kAlgoSlots> entries;
    size_t count = 0;
    size_t next = 0;
};

AlgoTable& algo_table() {
    static auto* table = new AlgoTable();
    return *table;
}

// Returns the algorithm for this descriptor set, querying on a miss.  A null
// return means the pipe offered nothing for these operands.
const cublasLtMatmulAlgo_t* resolve_fp8_algo(
    const AlgoKey& key,
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t compute,
    cublasLtMatrixLayout_t a_layout,
    cublasLtMatrixLayout_t b_layout,
    cublasLtMatrixLayout_t c_layout,
    cublasLtMatrixLayout_t d_layout,
    cublasLtMatmulPreference_t preference) {
    AlgoTable& table = algo_table();
    {
        std::lock_guard<std::mutex> lock(table.mutex);
        for (size_t index = 0; index < table.count; ++index) {
            if (table.entries[index].key == key) {
                return &table.entries[index].algo;
            }
        }
    }
    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned_results = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        handle, compute, a_layout, b_layout, c_layout, d_layout, preference, 1,
        &heuristic, &returned_results);
    if (status != CUBLAS_STATUS_SUCCESS || returned_results == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(table.mutex);
    // Another caller may have filled the slot while this one was querying.
    for (size_t index = 0; index < table.count; ++index) {
        if (table.entries[index].key == key) {
            return &table.entries[index].algo;
        }
    }
    const size_t slot =
        table.count < kAlgoSlots ? table.count++ : table.next++ % kAlgoSlots;
    table.entries[slot].key = key;
    table.entries[slot].algo = heuristic.algo;
    return &table.entries[slot].algo;
}

bool can_use_native_cublaslt_fp8(
    DeviceComputeCapability cc,
    const Tensor& mat1,
    const Tensor& mat2,
    ScalingMode mode_a,
    ScalingMode mode_b,
    bool use_fast_accum) {
    if (!supports_native_fp8(cc)) {
        return false;
    }
    if (mat1.dtype() != DType::Float8_e4m3fn &&
        mat1.dtype() != DType::Float8_e5m2) {
        return false;
    }
    if (mat2.dtype() != DType::Float8_e4m3fn &&
        mat2.dtype() != DType::Float8_e5m2) {
        return false;
    }
    if (mat1.size(1) % 16 != 0 || mat2.size(0) % 16 != 0 ||
        mat2.size(1) % 16 != 0) {
        return false;
    }
    if (mode_a == ScalingMode::TensorWise &&
        mode_b == ScalingMode::TensorWise) {
        return true;
    }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12090
    if (cc.major >= 9 && cublasLtGetVersion() >= 120900) {
        if (mode_a == ScalingMode::RowWise && mode_b == ScalingMode::RowWise) {
            // cuBLASLt 1D outer-vector scaling requires SM 9.0 (Hopper);
            // Blackwell uses tiled 1D factor layouts.
            return cc.major == 9;
        }
        if (!use_fast_accum) {
            return true;
        }
    }
#else
    (void)use_fast_accum;
#endif
    return false;
}

bool try_native_cublaslt_fp8(
    DeviceComputeCapability cc,
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    ScalingMode mode_a,
    ScalingMode mode_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    bool use_fast_accum,
    Tensor& out) {
    // On SM 8.9 and SM 9.0, cuBLASLt FP8 requires TN operand order
    // (row-major mat1, column-major mat2 when output is row-major).
    // Materialize matching views only when needed.
    Tensor lhs = mat1;
    Tensor rhs = mat2;
    if (cc.major < 10) {
        if (!(lhs.stride(1) == 1 &&
              lhs.stride(0) >= std::max<int64_t>(1, lhs.size(1)))) {
            lhs = lhs.contiguous();
        }
        if (!(rhs.stride(0) == 1 &&
              rhs.stride(1) >= std::max<int64_t>(1, rhs.size(0)))) {
            rhs = rhs.t().contiguous().t();
        }
    }

    bool transpose_result = false;
    Tensor result_mat = prepare_matrix_for_cublas(out, transpose_result);
    const bool result_was_copied =
        (result_mat.data_ptr() != out.data_ptr());

    bool transpose_a = false;
    bool transpose_b = false;
    Tensor mata = prepare_matrix_for_cublas(
        transpose_result ? rhs : lhs, transpose_a);
    Tensor matb = prepare_matrix_for_cublas(
        transpose_result ? lhs : rhs, transpose_b);

    Tensor scale_mata_holder = (transpose_result ? scale_b : scale_a).contiguous();
    Tensor scale_matb_holder = (transpose_result ? scale_a : scale_b).contiguous();
    const ScalingMode scaling_mata = transpose_result ? mode_b : mode_a;
    const ScalingMode scaling_matb = transpose_result ? mode_a : mode_b;

    if (transpose_result) {
        transpose_a = !transpose_a;
        transpose_b = !transpose_b;
    }

    const int64_t m = mata.size(transpose_result ? 1 : 0);
    const int64_t k = mata.size(transpose_result ? 0 : 1);
    const int64_t n = matb.size(transpose_result ? 0 : 1);
    const int64_t lda = mata.stride((transpose_a == transpose_result) ? 1 : 0);
    const int64_t ldb = matb.stride((transpose_b == transpose_result) ? 1 : 0);
    const int64_t ldc = result_mat.stride(transpose_result ? 0 : 1);

    const cublasOperation_t op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;

    if (cc.major < 10 && !(op_a == CUBLAS_OP_T && op_b == CUBLAS_OP_N)) {
        return false;
    }

    LtMatmulDesc compute_desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    compute_desc.set(CUBLASLT_MATMUL_DESC_TRANSA, op_a);
    compute_desc.set(CUBLASLT_MATMUL_DESC_TRANSB, op_b);

    const void* scale_a_ptr = scale_mata_holder.data_ptr();
    const void* scale_b_ptr = scale_matb_holder.data_ptr();
    compute_desc.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_a_ptr);
    compute_desc.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_b_ptr);

    Tensor scale_res_holder;
    if (isFloat8Type(result_mat.dtype()) && scale_result.has_value()) {
        scale_res_holder = scale_result->contiguous();
        const void* scale_d_ptr = scale_res_holder.data_ptr();
        compute_desc.set(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, scale_d_ptr);
    }

    const int8_t fast_accum = use_fast_accum ? 1 : 0;
    compute_desc.set(CUBLASLT_MATMUL_DESC_FAST_ACCUM, fast_accum);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
    const int a_scale_mode = to_cublaslt_scale_mode(scaling_mata);
    const int b_scale_mode = to_cublaslt_scale_mode(scaling_matb);
    if (a_scale_mode < 0 || b_scale_mode < 0) {
        return false;
    }
    compute_desc.set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, a_scale_mode);
    compute_desc.set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, b_scale_mode);
#endif

    const DType c_dtype = bias.has_value()
        ? bias->dtype()
        : (isFloat8Type(result_mat.dtype()) ? DType::Float16
                                            : result_mat.dtype());

    Tensor bias_holder;
    if (bias.has_value()) {
        bias_holder = bias->contiguous();
        const void* bias_ptr = bias_holder.data_ptr();
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        const cudaDataType_t bias_cuda_type = to_cuda_data_type(bias->dtype());
        compute_desc.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_ptr);
        compute_desc.set(CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue);
        compute_desc.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, bias_cuda_type);
    }

    LtMatrixLayout a_desc(
        to_cuda_data_type(mata.dtype()),
        static_cast<uint64_t>(m),
        static_cast<uint64_t>(k),
        lda,
        op_a == CUBLAS_OP_T);
    LtMatrixLayout b_desc(
        to_cuda_data_type(matb.dtype()),
        static_cast<uint64_t>(k),
        static_cast<uint64_t>(n),
        ldb,
        op_b == CUBLAS_OP_T);
    LtMatrixLayout c_desc(
        to_cuda_data_type(c_dtype),
        static_cast<uint64_t>(m),
        static_cast<uint64_t>(n),
        ldc,
        false);
    LtMatrixLayout d_desc(
        to_cuda_data_type(result_mat.dtype()),
        static_cast<uint64_t>(m),
        static_cast<uint64_t>(n),
        ldc,
        false);

    constexpr size_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
    const int device = mat1.device().index();
    void* workspace = scaled_gemm_workspace(device, kWorkspaceBytes);

    LtMatmulPreference pref;
    pref.set(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, kWorkspaceBytes);

    cublasLtHandle_t handle = CUDAContext::getCublasLtHandle();

    AlgoKey key;
    key.m = m;
    key.k = k;
    key.n = n;
    key.lda = lda;
    key.ldb = ldb;
    key.ldc = ldc;
    key.dtype_a = static_cast<int>(to_cuda_data_type(mata.dtype()));
    key.dtype_b = static_cast<int>(to_cuda_data_type(matb.dtype()));
    key.dtype_c = static_cast<int>(to_cuda_data_type(c_dtype));
    key.dtype_d = static_cast<int>(to_cuda_data_type(result_mat.dtype()));
    key.op_a = static_cast<int>(op_a);
    key.op_b = static_cast<int>(op_b);
    key.scale_a = static_cast<int>(scaling_mata);
    key.scale_b = static_cast<int>(scaling_matb);
    key.bias_dtype =
        bias.has_value() ? static_cast<int>(to_cuda_data_type(bias->dtype())) : -1;
    key.fast_accum = fast_accum;
    key.scale_result = scale_result.has_value() ? 1 : 0;
    // Some algorithms want the scale words on a sixteen-byte boundary; a view
    // into a larger buffer can land elsewhere, so the offset class joins the key.
    key.scale_a_align =
        static_cast<int>(reinterpret_cast<uintptr_t>(scale_a.data_ptr()) % 16);
    key.scale_b_align =
        static_cast<int>(reinterpret_cast<uintptr_t>(scale_b.data_ptr()) % 16);

    const cublasLtMatmulAlgo_t* algo = resolve_fp8_algo(
        key, handle, compute_desc.get(), a_desc.get(), b_desc.get(),
        c_desc.get(), d_desc.get(), pref.get());
    if (algo == nullptr) {
        return false;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    // cuBLASLt requires a non-null C pointer distinct from D even when beta == 0.
    const void* dummy_c_ptr = mata.data_ptr();
    cudaStream_t stream = getCurrentCUDAStream().stream();

    SCALED_CUBLASLT_CHECK(cublasLtMatmul(
        handle,
        compute_desc.get(),
        &alpha,
        mata.data_ptr(),
        a_desc.get(),
        matb.data_ptr(),
        b_desc.get(),
        &beta,
        dummy_c_ptr,
        c_desc.get(),
        result_mat.data_ptr(),
        d_desc.get(),
        algo,
        workspace,
        kWorkspaceBytes,
        stream));

    if (result_was_copied) {
        out.copy_(result_mat);
    }
    return true;
}

Tensor apply_scale_emulated(
    const Tensor& fp32_mat,
    const Tensor& scale,
    ScalingMode mode,
    bool is_lhs) {
    if (mode == ScalingMode::TensorWise) {
        return fp32_mat.mul(scale.reshape({}));
    }
    if (mode == ScalingMode::RowWise) {
        return fp32_mat.mul(scale);
    }

    const int64_t d0 = fp32_mat.size(0);
    const int64_t d1 = fp32_mat.size(1);
    const Device dev = fp32_mat.device();
    auto make_block_idx = [&](int64_t len) {
        return Tensor::arange(0, len, 1, DType::Int64, dev)
            .floor_divide(Scalar(int64_t{128}));
    };

    if (mode == ScalingMode::BlockWise128x128) {
        Tensor expanded = scale.index_select(0, make_block_idx(d0))
                              .index_select(1, make_block_idx(d1));
        return fp32_mat.mul(expanded);
    }

    // BlockWise1x128: blocked along K (axis 1 for lhs, axis 0 for rhs).
    const int64_t blocked_axis = is_lhs ? 1 : 0;
    const int64_t blocked_len = is_lhs ? d1 : d0;
    Tensor expanded =
        scale.index_select(blocked_axis, make_block_idx(blocked_len));
    return fp32_mat.mul(expanded);
}

void run_emulated_cuda_scaled_mm(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    ScalingMode mode_a,
    ScalingMode mode_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    Tensor& out) {
    Tensor fp32_a = apply_scale_emulated(
        mat1.contiguous().to(DType::Float32), scale_a, mode_a, /*is_lhs=*/true);
    Tensor fp32_b = apply_scale_emulated(
        mat2.contiguous().to(DType::Float32), scale_b, mode_b, /*is_lhs=*/false);

    Tensor acc = fp32_a.mm(fp32_b);
    if (bias.has_value()) {
        acc = acc.add(bias->to(DType::Float32).reshape({1, mat2.size(1)}));
    }
    if (isFloat8Type(out.dtype()) && scale_result.has_value()) {
        acc = acc.mul(scale_result->reshape({}));
    }
    out.copy_(acc.to(out.dtype()));
}

}  // namespace

Tensor& _scaled_mm_out_cuda(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool use_fast_accum,
    Tensor& out) {
    check_scaled_mm_cuda_args(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out);
    const auto [mode_a, mode_b] =
        resolve_scaling_modes(self, mat2, scale_a, scale_b);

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

    // A batch of a few rows over eight-bit weights is far below the tile the
    // general kernels target, so it takes a pass built around the weight bytes.
    if (try_fp8_weight_gemv(self, mat2, scale_a, scale_b, bias, scale_result,
                            out)) {
        return out;
    }

    const int device = self.device().index();
    const DeviceComputeCapability cc = current_device_cc(device);
    if (can_use_native_cublaslt_fp8(
            cc, self, mat2, mode_a, mode_b, use_fast_accum)) {
        if (try_native_cublaslt_fp8(
                cc, self, mat2, scale_a, scale_b, mode_a, mode_b, bias,
                scale_result, use_fast_accum, out)) {
            return out;
        }
    }

    run_emulated_cuda_scaled_mm(
        self, mat2, scale_a, scale_b, mode_a, mode_b, bias, scale_result, out);
    return out;
}

Tensor _scaled_mm_cuda(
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
    return _scaled_mm_out_cuda(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
        use_fast_accum, out);
}

#undef SCALED_CUBLASLT_CHECK

TENSORPLAY_LIBRARY_IMPL(CUDA, ScaledBlasKernels) {
    m.impl("_scaled_mm", _scaled_mm_cuda);
    m.impl("_scaled_mm.out", _scaled_mm_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
