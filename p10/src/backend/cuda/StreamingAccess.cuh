#pragma once

// Evict-first ("streaming") loads and stores.  The CUDA toolchain spells the
// cache hint __ldcs / __stcs.  The Iluvatar toolchain lowers those intrinsics
// to inline asm whose address constraint its assembler rejects for the vector
// words these kernels move, so that path takes a plain access instead: every
// value is kept and only the cache hint is dropped.  The AMD toolchain has no
// overload of the intrinsics for these vector words and likewise takes the
// plain access.

namespace tensorplay {
namespace cuda {

template <typename T>
__device__ __forceinline__ T tp_ldcs(const T* p) {
#if defined(USE_ROCM) || defined(USE_COREX)
    return *p;
#else
    return __ldcs(p);
#endif
}

// Keeps a line in the L2 slice while skipping the L1 the reader does not have
// room for.  A pass that will revisit the same bytes prefers this to the
// streaming hint above.
template <typename T>
__device__ __forceinline__ T tp_ldcg(const T* p) {
#if defined(USE_ROCM) || defined(USE_COREX)
    return *p;
#else
    return __ldcg(p);
#endif
}

template <typename T, typename V>
__device__ __forceinline__ void tp_stcs(T* p, const V& value) {
#if defined(USE_ROCM) || defined(USE_COREX)
    *p = value;
#else
    __stcs(p, value);
#endif
}

} // namespace cuda
} // namespace tensorplay
