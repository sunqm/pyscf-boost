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
using md::MDPair;
using md::hermite_count;

void MD_j_row(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket, Vec *ket, Vec *ket_j,
              double *rho, double *jvec, Vec *buf, const uint16_t *idx);
void get_R_tensor_simd(Vec *rt, int l, Vec theta, Vec fac, Vec *pq, Vec *buf);
} // namespace MD_SIMD
