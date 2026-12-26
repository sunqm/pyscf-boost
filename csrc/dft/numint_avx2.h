#pragma once
#include "dispatch.h"
#include <algorithm>
#include <immintrin.h>

using Vec = __m256d;
using Vecf = __m256;
// scatter_rows = 6 matches the 6-column ket tile so all six rows share each
// pocket column index load over their common prefix.
constexpr int lanes=4, rows=2, cols=6, scatter_rows=6;
static inline Vec loadv(const double *a) { return _mm256_loadu_pd(a); }
static inline void storev(double *a, Vec x) { _mm256_storeu_pd(a,x); }
static inline Vecf loadv(const float *a) { return _mm256_loadu_ps(a); }

template<bool add>
static inline void store_wide(double *dst, Vecf x) {
    Vec lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    Vec hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
    if constexpr (add) {
        lo += loadv(dst);
        hi += loadv(dst + lanes);
    }
    storev(dst, lo);
    storev(dst + lanes, hi);
}

static inline double hsum(Vec x) {
    __m128d v = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_hadd_pd(v, v));
}

static inline bool any_negative(const double *field) {
    Vec mask = _mm256_setzero_pd();
    for (int i = 0; i < DFT_PANEL_SIZE; i += lanes) {
        Vec negative = _mm256_cmp_pd(loadv(field + i), _mm256_setzero_pd(), _CMP_LT_OQ);
        mask = _mm256_or_pd(mask, negative);
    }
    return _mm256_movemask_pd(mask) != 0;
}

constexpr bool clip_to_diagonal_first=true;

// Transpose whole SIMD tiles from AO-major into point-major storage.
// Duplicate only unused lanes of the last tile. When perm is non-null, gather
// AO rows in Cauchy-Schwarz sorted order without permuting src.
static void transpose_ao(int n, int m, const double *src, double *dst, int ld,
                         int pitch=DFT_PANEL_SIZE, const int *perm=nullptr) {
    for (int j=0; j<n; j+=4) {
        const double *col[4];
        for (int r=0; r<4; ++r) {
            const int idx = std::min(j+r, n-1);
            col[r] = src + size_t(perm ? perm[idx] : idx) * pitch;
        }
        for (int i=0; i<m; i+=4) {
            __m256d a=_mm256_loadu_pd(col[0]+i), b=_mm256_loadu_pd(col[1]+i);
            __m256d c=_mm256_loadu_pd(col[2]+i), d=_mm256_loadu_pd(col[3]+i);
            __m256d x=_mm256_unpacklo_pd(a,b), y=_mm256_unpackhi_pd(a,b);
            __m256d z=_mm256_unpacklo_pd(c,d), w=_mm256_unpackhi_pd(c,d);
            _mm256_storeu_pd(dst+i*ld+j,_mm256_permute2f128_pd(x,z,0x20));
            _mm256_storeu_pd(dst+(i+1)*ld+j,_mm256_permute2f128_pd(y,w,0x20));
            _mm256_storeu_pd(dst+(i+2)*ld+j,_mm256_permute2f128_pd(x,z,0x31));
            _mm256_storeu_pd(dst+(i+3)*ld+j,_mm256_permute2f128_pd(y,w,0x31));
        }
    }
}

static inline double hsum(Vecf x) {
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_hadd_ps(v, v));
}
