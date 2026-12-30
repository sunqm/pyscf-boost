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
using simd::F32;
using simd::pack_f32;
using simd::widen_lo;
using simd::widen_hi;
constexpr int kFloatWidth = simd::lanes_f32;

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
