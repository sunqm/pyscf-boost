#pragma once
#include <immintrin.h>

namespace simd_avx2 {

using F32 = __m256;
using F64 = __m256d;
using Mask64 = __m256d;

static inline F32 load(const float *p) { return _mm256_loadu_ps(p); }
static inline void store(float *p, F32 x) { _mm256_storeu_ps(p, x); }
static inline F32 splat(float x) { return _mm256_set1_ps(x); }
static inline F32 fmadd(F32 a, F32 b, F32 c) { return _mm256_fmadd_ps(a, b, c); }
static inline F32 fnmadd(F32 a, F32 b, F32 c) { return _mm256_fnmadd_ps(a, b, c); }

static inline F64 load(const double *p) { return _mm256_loadu_pd(p); }
static inline void store(double *p, F64 x) { _mm256_storeu_pd(p, x); }
static inline F64 splat(double x) { return _mm256_set1_pd(x); }
static inline F64 fmadd(F64 a, F64 b, F64 c) { return _mm256_fmadd_pd(a, b, c); }
static inline F64 fnmadd(F64 a, F64 b, F64 c) { return _mm256_fnmadd_pd(a, b, c); }
static inline F64 fmsub(F64 a, F64 b, F64 c) { return _mm256_fmsub_pd(a, b, c); }

static inline F64 min(F64 a, F64 b) { return _mm256_min_pd(a, b); }
static inline F64 max(F64 a, F64 b) { return _mm256_max_pd(a, b); }
static inline F64 sqrt(F64 x) { return _mm256_sqrt_pd(x); }
static inline F32 rcp_seed(F32 x) { return _mm256_rcp_ps(x); }

static inline Mask64 cmp_ge(F64 a, F64 b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
static inline Mask64 cmp_lt(F64 a, F64 b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
static inline F64 select(Mask64 m, F64 yes, F64 no) { return _mm256_blendv_pd(no, yes, m); }
static inline bool any(Mask64 m) { return _mm256_movemask_pd(m) != 0; }
static inline bool all(Mask64 m) { return _mm256_movemask_pd(m) == 0xf; }

static inline F32 pack_f32(F64 lo, F64 hi) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1);
}
static inline F64 widen_lo(F32 x) { return _mm256_cvtps_pd(_mm256_castps256_ps128(x)); }
static inline F64 widen_hi(F32 x) { return _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)); }

static inline float hsum(F32 x) {
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_hadd_ps(v, v));
}
static inline double hsum(F64 x) {
    __m128d v = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_hadd_pd(v, v));
}

static inline double hmax(F64 v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m1 = _mm_max_pd(lo, hi);
    __m128d m2 = _mm_max_pd(m1, _mm_permute_pd(m1, 1));
    return _mm_cvtsd_f64(m2);
}
static inline double hmin(F64 v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m1 = _mm_min_pd(lo, hi);
    __m128d m2 = _mm_min_pd(m1, _mm_permute_pd(m1, 1));
    return _mm_cvtsd_f64(m2);
}

} // namespace simd_avx2
