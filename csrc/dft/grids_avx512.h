#pragma once
#include <cstddef>
#include <cstdint>
#include "../common/simd.h"

using BVec = simd::F64;
constexpr int BLANES = simd::lanes_f64;
__attribute__((always_inline)) static inline BVec bsqrt_fast(BVec d) {
    __mmask8 nz = _mm512_cmp_pd_mask(d, simd::splat(0.0), _CMP_GT_OQ);
    BVec y = _mm512_maskz_rsqrt14_pd(nz, d);
    BVec t = d * y;
    // sqrt(d) = t / sqrt(1-e). With the 14-bit seed, the omitted
    // fourth-order term is smaller than 7e-17 for positive distances.
    BVec e = simd::fnmadd(t, y, simd::splat(1.0));
    BVec c = simd::fmadd(e, simd::splat(5./16), simd::splat(3./8));
    return simd::fmadd(t * e, simd::fmadd(e, c, simd::splat(0.5)), t);
}
static inline bool bvec_any_gt(BVec a, BVec b) {
    return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ) != 0;
}
static inline bool bvec2_any_gt(BVec a0, BVec a1, BVec t0, BVec t1) {
    return (_mm512_cmp_pd_mask(a0, t0, _CMP_GT_OQ) |
            _mm512_cmp_pd_mask(a1, t1, _CMP_GT_OQ)) != 0;
}
using IVec = __m512i;
constexpr int HILB_W = 16;
static inline IVec iv_set1_32(int x) { return _mm512_set1_epi32(x); }
static inline IVec iv_and(IVec a, IVec b) { return _mm512_and_si512(a, b); }
static inline IVec iv_or(IVec a, IVec b) { return _mm512_or_si512(a, b); }
static inline IVec iv_xor(IVec a, IVec b) { return _mm512_xor_si512(a, b); }
static inline IVec iv_sub32(IVec a, IVec b) { return _mm512_sub_epi32(a, b); }
template <int Shift> static inline IVec iv_srli32(IVec a) { return _mm512_srli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli32(IVec a) { return _mm512_slli_epi32(a, Shift); }
static inline IVec pack_hilb_coord10(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = simd::splat(0.0), vmax10 = simd::splat(1023.0);
    BVec d0 = simd::min(vmax10, simd::max(vzero, ((simd::load(u) + va) - vo) * vs));
    BVec d1 = simd::min(vmax10, simd::max(vzero, ((simd::load(u + 8) + va) - vo) * vs));
    __m256i i0 = _mm512_cvttpd_epi32(d0);
    __m256i i1 = _mm512_cvttpd_epi32(d1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1);
}
static inline void iv_storeu32(uint32_t *p, IVec v) {
    _mm512_storeu_si512(reinterpret_cast<void *>(p), v);
}

static inline bool all_owned_by(const int32_t *own, int atom) {
    return _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(own), _mm512_set1_epi32(atom)) == 0xffff;
}

#include "grids_common.h"

// Finish the six near-atom products and accumulate their contribution to sigma.
__attribute__((always_inline)) static inline void becke_near_products(
        int n, const PairParam *pairs, const double *r, double *p,
        const int *S, const int *rest, int n_rest, BVec &vsig0, BVec &vsig1) {
    constexpr int B2 = 2 * BLANES;
    const int s0 = S[0], s1 = S[1], s2 = S[2], s3 = S[3], s4 = S[4], s5 = S[5];
    // Pass A: S[0..2] pinned (12 ZMMs), 2 atoms x 2 vectors = 4 simultaneous chains.
    {
        const PairParam *row_s0 = pairs + size_t(s0) * n;
        const PairParam *row_s1 = pairs + size_t(s1) * n;
        const PairParam *row_s2 = pairs + size_t(s2) * n;
        BVec rs0_0 = simd::load(r + size_t(s0)*B2), rs0_1 = simd::load(r + size_t(s0)*B2 + BLANES);
        BVec rs1_0 = simd::load(r + size_t(s1)*B2), rs1_1 = simd::load(r + size_t(s1)*B2 + BLANES);
        BVec rs2_0 = simd::load(r + size_t(s2)*B2), rs2_1 = simd::load(r + size_t(s2)*B2 + BLANES);
        BVec ps0_0 = simd::load(p + size_t(s0)*B2), ps0_1 = simd::load(p + size_t(s0)*B2 + BLANES);
        BVec ps1_0 = simd::load(p + size_t(s1)*B2), ps1_1 = simd::load(p + size_t(s1)*B2 + BLANES);
        BVec ps2_0 = simd::load(p + size_t(s2)*B2), ps2_1 = simd::load(p + size_t(s2)*B2 + BLANES);

        int idx = 0;
        for (; idx + 2 <= n_rest; idx += 2) {
            const int ia = rest[idx], ib = rest[idx + 1];
            BVec ra0 = simd::load(r + size_t(ia)*B2), ra1 = simd::load(r + size_t(ia)*B2 + BLANES);
            BVec rb0 = simd::load(r + size_t(ib)*B2), rb1 = simd::load(r + size_t(ib)*B2 + BLANES);

            BVec f0a_0 = becke_pair_switch_rev(ra0, rs0_0, row_s0[ia]);
            BVec f0a_1 = becke_pair_switch_rev(ra1, rs0_1, row_s0[ia]);
            BVec f0b_0 = becke_pair_switch_rev(rb0, rs0_0, row_s0[ib]);
            BVec f0b_1 = becke_pair_switch_rev(rb1, rs0_1, row_s0[ib]);
            ps0_0 = complement_product(complement_product(ps0_0, f0a_0), f0b_0);
            ps0_1 = complement_product(complement_product(ps0_1, f0a_1), f0b_1);

            BVec f1a_0 = becke_pair_switch_rev(ra0, rs1_0, row_s1[ia]);
            BVec f1a_1 = becke_pair_switch_rev(ra1, rs1_1, row_s1[ia]);
            BVec f1b_0 = becke_pair_switch_rev(rb0, rs1_0, row_s1[ib]);
            BVec f1b_1 = becke_pair_switch_rev(rb1, rs1_1, row_s1[ib]);
            ps1_0 = complement_product(complement_product(ps1_0, f1a_0), f1b_0);
            ps1_1 = complement_product(complement_product(ps1_1, f1a_1), f1b_1);
            BVec pa0 = f0a_0 * f1a_0, pa1 = f0a_1 * f1a_1;
            BVec pb0 = f0b_0 * f1b_0, pb1 = f0b_1 * f1b_1;

            BVec f2a_0 = becke_pair_switch_rev(ra0, rs2_0, row_s2[ia]);
            BVec f2a_1 = becke_pair_switch_rev(ra1, rs2_1, row_s2[ia]);
            BVec f2b_0 = becke_pair_switch_rev(rb0, rs2_0, row_s2[ib]);
            BVec f2b_1 = becke_pair_switch_rev(rb1, rs2_1, row_s2[ib]);
            ps2_0 = complement_product(complement_product(ps2_0, f2a_0), f2b_0);
            ps2_1 = complement_product(complement_product(ps2_1, f2a_1), f2b_1);

            simd::store(p + size_t(ia)*B2,          pa0 * f2a_0);
            simd::store(p + size_t(ia)*B2 + BLANES, pa1 * f2a_1);
            simd::store(p + size_t(ib)*B2,          pb0 * f2b_0);
            simd::store(p + size_t(ib)*B2 + BLANES, pb1 * f2b_1);
        }
        for (; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = simd::load(r + size_t(ia)*B2), ra1 = simd::load(r + size_t(ia)*B2 + BLANES);
            BVec f0_0 = becke_pair_switch_rev(ra0, rs0_0, row_s0[ia]), f0_1 = becke_pair_switch_rev(ra1, rs0_1, row_s0[ia]);
            ps0_0 = complement_product(ps0_0, f0_0); ps0_1 = complement_product(ps0_1, f0_1);
            BVec f1_0 = becke_pair_switch_rev(ra0, rs1_0, row_s1[ia]), f1_1 = becke_pair_switch_rev(ra1, rs1_1, row_s1[ia]);
            ps1_0 = complement_product(ps1_0, f1_0); ps1_1 = complement_product(ps1_1, f1_1);
            BVec f2_0 = becke_pair_switch_rev(ra0, rs2_0, row_s2[ia]), f2_1 = becke_pair_switch_rev(ra1, rs2_1, row_s2[ia]);
            ps2_0 = complement_product(ps2_0, f2_0); ps2_1 = complement_product(ps2_1, f2_1);
            simd::store(p + size_t(ia)*B2,          (f0_0 * f1_0) * f2_0);
            simd::store(p + size_t(ia)*B2 + BLANES, (f0_1 * f1_1) * f2_1);
        }
        simd::store(p + size_t(s0)*B2, ps0_0); simd::store(p + size_t(s0)*B2 + BLANES, ps0_1);
        simd::store(p + size_t(s1)*B2, ps1_0); simd::store(p + size_t(s1)*B2 + BLANES, ps1_1);
        simd::store(p + size_t(s2)*B2, ps2_0); simd::store(p + size_t(s2)*B2 + BLANES, ps2_1);
        vsig0 = (ps0_0 + ps1_0) + ps2_0;
        vsig1 = (ps0_1 + ps1_1) + ps2_1;
    }
    // Pass B: S[3..5] pinned (12 ZMMs), 2 atoms x 2 vectors = 4 simultaneous chains.
    {
        const PairParam *row_s3 = pairs + size_t(s3) * n;
        const PairParam *row_s4 = pairs + size_t(s4) * n;
        const PairParam *row_s5 = pairs + size_t(s5) * n;
        BVec rs3_0 = simd::load(r + size_t(s3)*B2), rs3_1 = simd::load(r + size_t(s3)*B2 + BLANES);
        BVec rs4_0 = simd::load(r + size_t(s4)*B2), rs4_1 = simd::load(r + size_t(s4)*B2 + BLANES);
        BVec rs5_0 = simd::load(r + size_t(s5)*B2), rs5_1 = simd::load(r + size_t(s5)*B2 + BLANES);
        BVec ps3_0 = simd::load(p + size_t(s3)*B2), ps3_1 = simd::load(p + size_t(s3)*B2 + BLANES);
        BVec ps4_0 = simd::load(p + size_t(s4)*B2), ps4_1 = simd::load(p + size_t(s4)*B2 + BLANES);
        BVec ps5_0 = simd::load(p + size_t(s5)*B2), ps5_1 = simd::load(p + size_t(s5)*B2 + BLANES);

        int idx = 0;
        for (; idx + 2 <= n_rest; idx += 2) {
            const int ia = rest[idx], ib = rest[idx + 1];
            BVec ra0 = simd::load(r + size_t(ia)*B2), ra1 = simd::load(r + size_t(ia)*B2 + BLANES);
            BVec rb0 = simd::load(r + size_t(ib)*B2), rb1 = simd::load(r + size_t(ib)*B2 + BLANES);

            BVec f3a_0 = becke_pair_switch_rev(ra0, rs3_0, row_s3[ia]);
            BVec f3a_1 = becke_pair_switch_rev(ra1, rs3_1, row_s3[ia]);
            BVec f3b_0 = becke_pair_switch_rev(rb0, rs3_0, row_s3[ib]);
            BVec f3b_1 = becke_pair_switch_rev(rb1, rs3_1, row_s3[ib]);
            ps3_0 = complement_product(complement_product(ps3_0, f3a_0), f3b_0);
            ps3_1 = complement_product(complement_product(ps3_1, f3a_1), f3b_1);

            BVec f4a_0 = becke_pair_switch_rev(ra0, rs4_0, row_s4[ia]);
            BVec f4a_1 = becke_pair_switch_rev(ra1, rs4_1, row_s4[ia]);
            BVec f4b_0 = becke_pair_switch_rev(rb0, rs4_0, row_s4[ib]);
            BVec f4b_1 = becke_pair_switch_rev(rb1, rs4_1, row_s4[ib]);
            ps4_0 = complement_product(complement_product(ps4_0, f4a_0), f4b_0);
            ps4_1 = complement_product(complement_product(ps4_1, f4a_1), f4b_1);
            BVec pa0 = simd::load(p + size_t(ia)*B2) * (f3a_0 * f4a_0);
            BVec pa1 = simd::load(p + size_t(ia)*B2 + BLANES) * (f3a_1 * f4a_1);
            BVec pb0 = simd::load(p + size_t(ib)*B2) * (f3b_0 * f4b_0);
            BVec pb1 = simd::load(p + size_t(ib)*B2 + BLANES) * (f3b_1 * f4b_1);

            BVec f5a_0 = becke_pair_switch_rev(ra0, rs5_0, row_s5[ia]);
            BVec f5a_1 = becke_pair_switch_rev(ra1, rs5_1, row_s5[ia]);
            BVec f5b_0 = becke_pair_switch_rev(rb0, rs5_0, row_s5[ib]);
            BVec f5b_1 = becke_pair_switch_rev(rb1, rs5_1, row_s5[ib]);
            ps5_0 = complement_product(complement_product(ps5_0, f5a_0), f5b_0);
            ps5_1 = complement_product(complement_product(ps5_1, f5a_1), f5b_1);

            simd::store(p + size_t(ia)*B2,          pa0 * f5a_0);
            simd::store(p + size_t(ia)*B2 + BLANES, pa1 * f5a_1);
            simd::store(p + size_t(ib)*B2,          pb0 * f5b_0);
            simd::store(p + size_t(ib)*B2 + BLANES, pb1 * f5b_1);
        }
        for (; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = simd::load(r + size_t(ia)*B2), ra1 = simd::load(r + size_t(ia)*B2 + BLANES);
            BVec f3_0 = becke_pair_switch_rev(ra0, rs3_0, row_s3[ia]), f3_1 = becke_pair_switch_rev(ra1, rs3_1, row_s3[ia]);
            ps3_0 = complement_product(ps3_0, f3_0); ps3_1 = complement_product(ps3_1, f3_1);
            BVec f4_0 = becke_pair_switch_rev(ra0, rs4_0, row_s4[ia]), f4_1 = becke_pair_switch_rev(ra1, rs4_1, row_s4[ia]);
            ps4_0 = complement_product(ps4_0, f4_0); ps4_1 = complement_product(ps4_1, f4_1);
            BVec f5_0 = becke_pair_switch_rev(ra0, rs5_0, row_s5[ia]), f5_1 = becke_pair_switch_rev(ra1, rs5_1, row_s5[ia]);
            ps5_0 = complement_product(ps5_0, f5_0); ps5_1 = complement_product(ps5_1, f5_1);
            simd::store(p + size_t(ia)*B2,          simd::load(p + size_t(ia)*B2) * ((f3_0 * f4_0) * f5_0));
            simd::store(p + size_t(ia)*B2 + BLANES, simd::load(p + size_t(ia)*B2 + BLANES) * ((f3_1 * f4_1) * f5_1));
        }
        simd::store(p + size_t(s3)*B2, ps3_0); simd::store(p + size_t(s3)*B2 + BLANES, ps3_1);
        simd::store(p + size_t(s4)*B2, ps4_0); simd::store(p + size_t(s4)*B2 + BLANES, ps4_1);
        simd::store(p + size_t(s5)*B2, ps5_0); simd::store(p + size_t(s5)*B2 + BLANES, ps5_1);
        vsig0 += (ps3_0 + ps4_0) + ps5_0;
        vsig1 += (ps3_1 + ps4_1) + ps5_1;
    }
}

// Padded radii fill the final vector, but only cnt points advance the output.
inline void AtomicGrid::expand(int cnt, const double *rv_pad, const double *rw_pad,
                               int n_a, const double *ang) {
    const BVec vrv0 = simd::load(rv_pad), vrw0 = simd::load(rw_pad);
    if (cnt <= 8) {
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
            out += cnt;
        }
    } else {
        const BVec vrv1 = simd::load(rv_pad + 8), vrw1 = simd::load(rw_pad + 8);
        for (int j = 0; j < n_a; ++j) {
            BVec vgx = simd::splat(ang[4 * j]),     vgy = simd::splat(ang[4 * j + 1]);
            BVec vgz = simd::splat(ang[4 * j + 2]), vgw = simd::splat(ang[4 * j + 3]);
            BVec vx0 = vrv0 * vgx, vy0 = vrv0 * vgy, vz0 = vrv0 * vgz;
            BVec vx1 = vrv1 * vgx, vy1 = vrv1 * vgy, vz1 = vrv1 * vgz;
            simd::store(x + out, vx0);     simd::store(x + out + 8, vx1);
            simd::store(y + out, vy0);     simd::store(y + out + 8, vy1);
            simd::store(z + out, vz0);     simd::store(z + out + 8, vz1);
            simd::store(vol + out, vrw0 * vgw);
            simd::store(vol + out + 8, vrw1 * vgw);
            xmin = simd::min(xmin, simd::min(vx0, vx1)); xmax = simd::max(xmax, simd::max(vx0, vx1));
            ymin = simd::min(ymin, simd::min(vy0, vy1)); ymax = simd::max(ymax, simd::max(vy0, vy1));
            zmin = simd::min(zmin, simd::min(vz0, vz1)); zmax = simd::max(zmax, simd::max(vz0, vz1));
            out += cnt;
        }
    }
}
