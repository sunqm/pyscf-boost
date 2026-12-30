#pragma once
#include "dispatch.h"
#include "../common/simd.h"
#include <algorithm>

using Vec = simd::F64;
using Vecf = simd::F32;
constexpr int lanes = simd::lanes_f64;
// scatter_rows = 6 matches the 6-column ket tile so all six rows share each
// pocket column index load over their common prefix.
constexpr int rows=2, cols=6, scatter_rows=6;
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
