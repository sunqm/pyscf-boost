#pragma once
#include <cstddef>
#include <cstdint>
#include "../common/simd.h"

using BVec = simd::F64;
constexpr int BLANES = simd::lanes_f64;
static inline BVec bsqrt_fast(BVec x) { return simd::sqrt(x); }
static inline bool bvec_any_gt(BVec a, BVec b) {
    return _mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_GT_OQ)) != 0;
}
static inline bool bvec2_any_gt(BVec a0, BVec a1, BVec t0, BVec t1) {
    return _mm256_movemask_pd(_mm256_or_pd(_mm256_cmp_pd(a0, t0, _CMP_GT_OQ),
                                           _mm256_cmp_pd(a1, t1, _CMP_GT_OQ))) != 0;
}
using IVec = __m256i;
constexpr int HILB_W = 8;
static inline IVec iv_set1_32(int x) { return _mm256_set1_epi32(x); }
static inline IVec iv_and(IVec a, IVec b) { return _mm256_and_si256(a, b); }
static inline IVec iv_or(IVec a, IVec b) { return _mm256_or_si256(a, b); }
static inline IVec iv_xor(IVec a, IVec b) { return _mm256_xor_si256(a, b); }
static inline IVec iv_sub32(IVec a, IVec b) { return _mm256_sub_epi32(a, b); }
template <int Shift> static inline IVec iv_srli32(IVec a) { return _mm256_srli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli32(IVec a) { return _mm256_slli_epi32(a, Shift); }
static inline IVec pack_hilb_coord10(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = simd::splat(0.0), vmax10 = simd::splat(1023.0);
    BVec d0 = simd::min(vmax10, simd::max(vzero, ((simd::load(u) + va) - vo) * vs));
    BVec d1 = simd::min(vmax10, simd::max(vzero, ((simd::load(u + 4) + va) - vo) * vs));
    __m128i i0 = _mm256_cvttpd_epi32(d0);
    __m128i i1 = _mm256_cvttpd_epi32(d1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(i0), i1, 1);
}
static inline void iv_storeu32(uint32_t *p, IVec v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v);
}

static inline bool all_owned_by(const int32_t *own, int atom) {
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(own)), _mm256_set1_epi32(atom))) == -1;
}

#include "grids_common.h"

// Finish the six near-atom products and accumulate their contribution to sigma.
__attribute__((always_inline)) static inline void becke_near_products(
        int n, const PairParam *pairs, const double *r, double *p,
        const int *S, const int *rest, int n_rest, BVec &vsig0, BVec &vsig1) {
    constexpr int B2 = 2 * BLANES;
    // AVX2 (16 YMM registers): 3 passes of 2 S atoms (8 YMMs pinned -> zero YMM spills).
    vsig0 = simd::splat(0.0);
    vsig1 = simd::splat(0.0);
    for (int pass = 0; pass < 3; ++pass) {
        const int sa = S[2 * pass], sb = S[2 * pass + 1];
        const PairParam *row_sa = pairs + size_t(sa) * n;
        const PairParam *row_sb = pairs + size_t(sb) * n;
        BVec rsa0 = simd::load(r + size_t(sa)*B2), rsa1 = simd::load(r + size_t(sa)*B2 + BLANES);
        BVec rsb0 = simd::load(r + size_t(sb)*B2), rsb1 = simd::load(r + size_t(sb)*B2 + BLANES);
        BVec psa0 = simd::load(p + size_t(sa)*B2), psa1 = simd::load(p + size_t(sa)*B2 + BLANES);
        BVec psb0 = simd::load(p + size_t(sb)*B2), psb1 = simd::load(p + size_t(sb)*B2 + BLANES);
        for (int idx = 0; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = simd::load(r + size_t(ia)*B2), ra1 = simd::load(r + size_t(ia)*B2 + BLANES);
            BVec fa0 = becke_pair_switch_rev(ra0, rsa0, row_sa[ia]), fa1 = becke_pair_switch_rev(ra1, rsa1, row_sa[ia]);
            psa0 = complement_product(psa0, fa0); psa1 = complement_product(psa1, fa1);
            BVec fb0 = becke_pair_switch_rev(ra0, rsb0, row_sb[ia]), fb1 = becke_pair_switch_rev(ra1, rsb1, row_sb[ia]);
            psb0 = complement_product(psb0, fb0); psb1 = complement_product(psb1, fb1);
            double *pi_p = p + size_t(ia)*B2;
            if (pass == 0) {
                simd::store(pi_p, fa0 * fb0);
                simd::store(pi_p + BLANES, fa1 * fb1);
            } else {
                simd::store(pi_p, simd::load(pi_p) * (fa0 * fb0));
                simd::store(pi_p + BLANES, simd::load(pi_p + BLANES) * (fa1 * fb1));
            }
        }
        simd::store(p + size_t(sa)*B2, psa0); simd::store(p + size_t(sa)*B2 + BLANES, psa1);
        simd::store(p + size_t(sb)*B2, psb0); simd::store(p + size_t(sb)*B2 + BLANES, psb1);
        vsig0 += psa0 + psb0;
        vsig1 += psa1 + psb1;
    }
}

// Padded radii fill the final vector, but only cnt points advance the output.
inline void AtomicGrid::expand(int cnt, const double *rv_pad, const double *rw_pad,
                               int n_a, const double *ang) {
    const BVec vrv0 = simd::load(rv_pad),     vrw0 = simd::load(rw_pad);
    const BVec vrv1 = simd::load(rv_pad + 4), vrw1 = simd::load(rw_pad + 4);
    const BVec vrv2 = simd::load(rv_pad + 8), vrw2 = simd::load(rw_pad + 8);
    for (int j = 0; j < n_a; ++j) {
        BVec vgx = simd::splat(ang[4 * j]),     vgy = simd::splat(ang[4 * j + 1]);
        BVec vgz = simd::splat(ang[4 * j + 2]), vgw = simd::splat(ang[4 * j + 3]);
        BVec vx0 = vrv0 * vgx, vy0 = vrv0 * vgy, vz0 = vrv0 * vgz;
        simd::store(x + out, vx0);
        simd::store(y + out, vy0);
        simd::store(z + out, vz0);
        simd::store(vol + out, vrw0 * vgw);
        xmin = simd::min(xmin, vx0); xmax = simd::max(xmax, vx0);
        ymin = simd::min(ymin, vy0); ymax = simd::max(ymax, vy0);
        zmin = simd::min(zmin, vz0); zmax = simd::max(zmax, vz0);
        if (cnt > 4) {
            BVec vx1 = vrv1 * vgx, vy1 = vrv1 * vgy, vz1 = vrv1 * vgz;
            simd::store(x + out + 4, vx1);
            simd::store(y + out + 4, vy1);
            simd::store(z + out + 4, vz1);
            simd::store(vol + out + 4, vrw1 * vgw);
            xmin = simd::min(xmin, vx1); xmax = simd::max(xmax, vx1);
            ymin = simd::min(ymin, vy1); ymax = simd::max(ymax, vy1);
            zmin = simd::min(zmin, vz1); zmax = simd::max(zmax, vz1);
        }
        if (cnt > 8) {
            BVec vx2 = vrv2 * vgx, vy2 = vrv2 * vgy, vz2 = vrv2 * vgz;
            simd::store(x + out + 8, vx2);
            simd::store(y + out + 8, vy2);
            simd::store(z + out + 8, vz2);
            simd::store(vol + out + 8, vrw2 * vgw);
            xmin = simd::min(xmin, vx2); xmax = simd::max(xmax, vx2);
            ymin = simd::min(ymin, vy2); ymax = simd::max(ymax, vy2);
            zmin = simd::min(zmin, vz2); zmax = simd::max(zmax, vz2);
        }
        out += cnt;
    }
}
