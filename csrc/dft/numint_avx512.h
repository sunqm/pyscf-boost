#pragma once
#include "dispatch.h"
#include <algorithm>
#include <immintrin.h>

using Vec = __m512d;
using Vecf = __m512;
// scatter_rows = 4 splits the 8-column ket tile into two 4-row groups so each
// pocket column index is loaded once per four rows over their common prefix.
constexpr int lanes=8, rows=2, cols=8, scatter_rows=4;
static inline Vec loadv(const double *a) { return _mm512_loadu_pd(a); }
static inline void storev(double *a, Vec x) { _mm512_storeu_pd(a,x); }
static inline Vecf loadv(const float *a) { return _mm512_loadu_ps(a); }

template<bool add>
static inline void store_wide(double *dst, Vecf x) {
    Vec lo = _mm512_cvtps_pd(_mm512_castps512_ps256(x));
    Vec hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1));
    if constexpr (add) {
        lo += loadv(dst);
        hi += loadv(dst + lanes);
    }
    storev(dst, lo);
    storev(dst + lanes, hi);
}

static inline double hsum(Vec x) { return _mm512_reduce_add_pd(x); }

static inline bool any_negative(const double *field) {
    __mmask8 mask = 0;
    for (int i = 0; i < DFT_PANEL_SIZE; i += lanes)
        mask |= _mm512_cmp_pd_mask(loadv(field + i), _mm512_setzero_pd(), _CMP_LT_OQ);
    return mask != 0;
}

constexpr bool clip_to_diagonal_first=false;

// Transpose whole SIMD tiles from AO-major into point-major storage.
// Duplicate only unused lanes of the last tile. When perm is non-null, gather
// AO rows in Cauchy-Schwarz sorted order without permuting src.
static void transpose_ao(int n, int m, const double *src, double *dst, int ld,
                         int pitch=DFT_PANEL_SIZE, const int *perm=nullptr) {
    for (int j=0; j<n; j+=8) {
        const double *col[8];
        for (int r=0; r<8; ++r) {
            const int idx = std::min(j+r, n-1);
            col[r] = src + size_t(perm ? perm[idx] : idx) * pitch;
        }
        for (int i=0; i<m; i+=8) {
            __m512d t[8];
#pragma GCC unroll 4
            for (int r=0; r<8; r+=2) {
                __m512d a=_mm512_loadu_pd(col[r]+i), b=_mm512_loadu_pd(col[r+1]+i);
                t[r]=_mm512_unpacklo_pd(a,b);
                t[r+1]=_mm512_unpackhi_pd(a,b);
            }
#pragma GCC unroll 2
            for (int r=0; r<2; ++r) {
                __m512d a=_mm512_shuffle_f64x2(t[r],t[r+2],0x88);
                __m512d b=_mm512_shuffle_f64x2(t[r+4],t[r+6],0x88);
                __m512d c=_mm512_shuffle_f64x2(t[r],t[r+2],0xdd);
                __m512d d=_mm512_shuffle_f64x2(t[r+4],t[r+6],0xdd);
                _mm512_storeu_pd(dst+(i+r)*ld+j,_mm512_shuffle_f64x2(a,b,0x88));
                _mm512_storeu_pd(dst+(i+r+2)*ld+j,_mm512_shuffle_f64x2(c,d,0x88));
                _mm512_storeu_pd(dst+(i+r+4)*ld+j,_mm512_shuffle_f64x2(a,b,0xdd));
                _mm512_storeu_pd(dst+(i+r+6)*ld+j,_mm512_shuffle_f64x2(c,d,0xdd));
            }
        }
    }
}

static inline double hsum(Vecf x) { return _mm512_reduce_add_ps(x); }
