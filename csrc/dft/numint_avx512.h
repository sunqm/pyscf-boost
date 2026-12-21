#pragma once
#include "dispatch.h"
#include <algorithm>
#include <immintrin.h>

using Vec = __m512d;
constexpr int lanes=8, rows=3, cols=8;
static inline Vec loadv(const double *a) { return _mm512_loadu_pd(a); }
static inline void storev(double *a, Vec x) { _mm512_storeu_pd(a,x); }

static inline bool any_negative(const double *field) {
    __mmask8 mask = 0;
    for (int i = 0; i < DFT_PANEL_SIZE; i += lanes)
        mask |= _mm512_cmp_pd_mask(loadv(field + i), _mm512_setzero_pd(), _CMP_LT_OQ);
    return mask != 0;
}

// Add prior partial sums when storing the completed tile.
constexpr bool preload_reflected=false;
constexpr bool clip_to_diagonal_first=false;

// Transpose whole SIMD tiles from AO-major into point-major storage.
// Duplicate only unused lanes of the last tile.
static void transpose_ao(int n, int m, const double *src, double *dst, int ld, int pitch=DFT_PANEL_SIZE) {
    for (int j=0; j<n; j+=8) {
        const double *col[8];
        for (int r=0; r<8; ++r) col[r]=src+std::min(j+r,n-1)*pitch;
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

static inline void scatter_row(double *row, const int *idx, const double *values,
                               int stop, bool shared) {
    int j=0;
    // Use scatter for private rows. Scalar stores are faster under row locks.
    for (; !shared && j+8<=stop; j+=8) {
        __m256i indices=_mm256_loadu_si256((const __m256i *)(idx+j));
        __m512d old=_mm512_i32gather_pd(indices,row,8);
        __m512d add=_mm512_loadu_pd(values+j);
        _mm512_i32scatter_pd(row,indices,_mm512_add_pd(old,add),8);
    }
    for (; j<stop; ++j) row[idx[j]]+=values[j];
}
