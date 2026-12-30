#pragma once
#include <immintrin.h>

namespace simd_avx512 {

using F32 = __m512;
using F64 = __m512d;
using Mask64 = __mmask8;

static inline F32 load(const float *p) { return _mm512_loadu_ps(p); }
static inline void store(float *p, F32 x) { _mm512_storeu_ps(p, x); }
static inline F32 splat(float x) { return _mm512_set1_ps(x); }
static inline F32 fmadd(F32 a, F32 b, F32 c) { return _mm512_fmadd_ps(a, b, c); }
static inline F32 fnmadd(F32 a, F32 b, F32 c) { return _mm512_fnmadd_ps(a, b, c); }

static inline F64 load(const double *p) { return _mm512_loadu_pd(p); }
static inline void store(double *p, F64 x) { _mm512_storeu_pd(p, x); }
static inline F64 splat(double x) { return _mm512_set1_pd(x); }
static inline F64 fmadd(F64 a, F64 b, F64 c) { return _mm512_fmadd_pd(a, b, c); }
static inline F64 fnmadd(F64 a, F64 b, F64 c) { return _mm512_fnmadd_pd(a, b, c); }
static inline F64 fmsub(F64 a, F64 b, F64 c) { return _mm512_fmsub_pd(a, b, c); }

static inline F64 min(F64 a, F64 b) { return _mm512_min_pd(a, b); }
static inline F64 max(F64 a, F64 b) { return _mm512_max_pd(a, b); }
static inline F64 sqrt(F64 x) { return _mm512_sqrt_pd(x); }
static inline F32 rcp_seed(F32 x) { return _mm512_rcp14_ps(x); }

static inline Mask64 cmp_ge(F64 a, F64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); }
static inline Mask64 cmp_lt(F64 a, F64 b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
static inline F64 select(Mask64 m, F64 yes, F64 no) { return _mm512_mask_blend_pd(m, no, yes); }
static inline bool any(Mask64 m) { return m != 0; }
static inline bool all(Mask64 m) { return m == 0xff; }

static inline F32 pack_f32(F64 lo, F64 hi) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi), 1);
}
static inline F64 widen_lo(F32 x) { return _mm512_cvtps_pd(_mm512_castps512_ps256(x)); }
static inline F64 widen_hi(F32 x) { return _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1)); }

static inline float hsum(F32 x) { return _mm512_reduce_add_ps(x); }
static inline double hsum(F64 x) { return _mm512_reduce_add_pd(x); }

static inline double hmax(F64 v) { return _mm512_reduce_max_pd(v); }
static inline double hmin(F64 v) { return _mm512_reduce_min_pd(v); }

} // namespace simd_avx512
