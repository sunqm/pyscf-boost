#pragma once
#include "dispatch.h"
#include <algorithm>
#include <immintrin.h>

using Vec = __m256d;
constexpr int lanes=4, rows=2, cols=6;
static inline Vec loadv(const double *a) { return _mm256_loadu_pd(a); }
static inline void storev(double *a, Vec x) { _mm256_storeu_pd(a,x); }

static inline bool any_negative(const double *field) {
    Vec mask = _mm256_setzero_pd();
    for (int i = 0; i < DFT_PANEL_SIZE; i += lanes) {
        Vec negative = _mm256_cmp_pd(loadv(field + i), _mm256_setzero_pd(), _CMP_LT_OQ);
        mask = _mm256_or_pd(mask, negative);
    }
    return _mm256_movemask_pd(mask) != 0;
}

// Fold prior partial sums into the FMAs on AVX2.
constexpr bool preload_reflected=true;
constexpr bool clip_to_diagonal_first=true;

// Transpose whole SIMD tiles from AO-major into point-major storage.
// Duplicate only unused lanes of the last tile.
static void transpose_ao(int n, int m, const double *src, double *dst, int ld, int pitch=DFT_PANEL_SIZE) {
    for (int j=0; j<n; j+=4) {
        const double *col[4];
        for (int r=0; r<4; ++r) col[r]=src+std::min(j+r,n-1)*pitch;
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

static inline void scatter_row(double *row, const int *idx, const double *values,
                               int stop, bool) {
    for (int j=0; j<stop; ++j) row[idx[j]]+=values[j];
}
