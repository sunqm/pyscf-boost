#pragma once

#include "md.h"
#ifdef __AVX512F__
#define JK_SIMD_WIDTH 8
#define MD_SIMD jk_avx512
#else
#define JK_SIMD_WIDTH 4
#define MD_SIMD jk_avx2
#endif
#include "special_simd.h"

namespace MD_SIMD {
#ifdef __AVX512F__
using F32 = __m512;
#else
using F32 = __m256;
#endif
constexpr int kFloatWidth = 2*kSimdW;

// A packed FP32 ket block has the same field order as two FP64 blocks.
inline F32 pack_f32(Vec lo, Vec hi)
{
#ifdef __AVX512F__
        return _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi), 1);
#else
        return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1);
#endif
}

inline Vec widen_lo(F32 v)
{
#ifdef __AVX512F__
        return _mm512_cvtps_pd(_mm512_castps512_ps256(v));
#else
        return _mm256_cvtps_pd(_mm256_castps256_ps128(v));
#endif
}

inline Vec widen_hi(F32 v)
{
#ifdef __AVX512F__
        return _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
#else
        return _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
#endif
}

using md::MDPair;
using md::hermite_count;

// Both row kernels contract one bra product against n consecutive ket
// products. All indices count products relative to the supplied ket pointer,
// even when the caller splits a row between precisions.
//
// last     diagonal index, possibly beyond this segment
// to_bra  exclusive end of ket sources needed by the bra potential jvec
// to_ket  exclusive end of ket targets needing the bra density rho
//
// A direction can end before this segment starts. Kernels that share
// intermediates for both directions can evaluate the union up to n.
void MD_j_row_fp64(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket,
                   Vec *ket, Vec *ket_j, double *rho, double *jvec, Vec *buf, const uint16_t *idx);
// MD_j_row_fp32 handles the weak suffix for pair orders up to three.
// It widens bra sums into jvec. The caller widens the worker-private ket
// sums in out after a block of bra rows, amortizing the conversion.
void MD_j_row_fp32(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket,
                   const F32 *ket, const double *origin, F32 *out, double *rho, double *jvec);
void get_R_tensor_simd(Vec *rt, int l, Vec theta, Vec fac, Vec *pq, Vec *buf);
} // namespace MD_SIMD
