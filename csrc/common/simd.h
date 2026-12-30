#pragma once

// Keep inline definitions in separate namespaces when both ISAs share a library.
#ifdef __AVX512F__
#include "simd_avx512.h"
namespace simd = simd_avx512;
namespace simd_avx512 {
#else
#include "simd_avx2.h"
namespace simd = simd_avx2;
namespace simd_avx2 {
#endif

constexpr int lanes_f32 = sizeof(F32) / sizeof(float);
constexpr int lanes_f64 = sizeof(F64) / sizeof(double);

// One Newton refinement of the hardware reciprocal estimate.
static inline F32 rcp_nr(F32 x) {
    const F32 r = rcp_seed(x);
    return fmadd(r, fnmadd(x, r, splat(1.f)), r);
}

// Convert before summing. hsum(F32) rounds the reduction in FP32.
static inline double hsum_wide(F32 x) {
    return hsum(widen_lo(x) + widen_hi(x));
}

template<bool add>
static inline void store_wide(double *dst, F32 x) {
    F64 lo = widen_lo(x);
    F64 hi = widen_hi(x);
    if constexpr (add) {
        lo += load(dst);
        hi += load(dst + lanes_f64);
    }
    store(dst, lo);
    store(dst + lanes_f64, hi);
}

} // namespace simd_avx512 or simd_avx2
