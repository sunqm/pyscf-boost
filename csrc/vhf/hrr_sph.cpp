// Shared AVX2 spherical HRR & cart_to_sph transforms (l <= 3).
#include "jk_data.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>

namespace jk {
namespace {

static constexpr double kSqrt3 = 1.73205080756887729353;
static constexpr double kHalfSqrt3 = 0.86602540378443864676;
static constexpr double kSqrt5_8 = 0.79056941504209483300;
static constexpr double kSqrt15 = 3.87298334620741688518;
static constexpr double kHalfSqrt15 = 1.93649167310370844259;
static constexpr double kSqrt3_8 = 0.61237243569579452455;

static inline void transpose4x4(__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
    __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
    r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
    r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
    r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

static inline void c2s_l2_s1(const double* __restrict__ in, double* __restrict__ out, int n_outer) {
    #pragma GCC unroll 4
    for (int o = 0; o < n_outer; ++o) {
        const double* c = in + o * 6;
        double* s = out + o * 5;
        s[0] = kSqrt3 * c[1];
        s[1] = kSqrt3 * c[4];
        s[2] = std::fma(-0.5, c[0] + c[3], c[5]);
        s[3] = kSqrt3 * c[2];
        s[4] = kHalfSqrt3 * (c[0] - c[3]);
    }
}

static inline void c2s_l2_sn(const double* __restrict__ in, double* __restrict__ out, int n_outer, int stride) {
    const __m256d vs3 = _mm256_set1_pd(kSqrt3);
    const __m256d vhs3 = _mm256_set1_pd(kHalfSqrt3);
    const __m256d vmh = _mm256_set1_pd(-0.5);
    for (int o = 0; o < n_outer; ++o) {
        const double* c0 = in + (o * 6 + 0) * stride;
        const double* c1 = in + (o * 6 + 1) * stride;
        const double* c2 = in + (o * 6 + 2) * stride;
        const double* c3 = in + (o * 6 + 3) * stride;
        const double* c4 = in + (o * 6 + 4) * stride;
        const double* c5 = in + (o * 6 + 5) * stride;
        double* s0 = out + (o * 5 + 0) * stride;
        double* s1 = out + (o * 5 + 1) * stride;
        double* s2 = out + (o * 5 + 2) * stride;
        double* s3 = out + (o * 5 + 3) * stride;
        double* s4 = out + (o * 5 + 4) * stride;
        int k = 0;
        for (; k + 4 <= stride; k += 4) {
            __m256d v0 = _mm256_loadu_pd(c0 + k);
            __m256d v1 = _mm256_loadu_pd(c1 + k);
            __m256d v2 = _mm256_loadu_pd(c2 + k);
            __m256d v3 = _mm256_loadu_pd(c3 + k);
            __m256d v4 = _mm256_loadu_pd(c4 + k);
            __m256d v5 = _mm256_loadu_pd(c5 + k);
            _mm256_storeu_pd(s0 + k, _mm256_mul_pd(vs3, v1));
            _mm256_storeu_pd(s1 + k, _mm256_mul_pd(vs3, v4));
            _mm256_storeu_pd(s2 + k, _mm256_fmadd_pd(vmh, _mm256_add_pd(v0, v3), v5));
            _mm256_storeu_pd(s3 + k, _mm256_mul_pd(vs3, v2));
            _mm256_storeu_pd(s4 + k, _mm256_mul_pd(vhs3, _mm256_sub_pd(v0, v3)));
        }
        for (; k < stride; ++k) {
            s0[k] = kSqrt3 * c1[k];
            s1[k] = kSqrt3 * c4[k];
            s2[k] = std::fma(-0.5, c0[k] + c3[k], c5[k]);
            s3[k] = kSqrt3 * c2[k];
            s4[k] = kHalfSqrt3 * (c0[k] - c3[k]);
        }
    }
}

static inline void c2s_l3_s1(const double* __restrict__ in, double* __restrict__ out, int n_outer) {
    #pragma GCC unroll 4
    for (int o = 0; o < n_outer; ++o) {
        const double* c = in + o * 10;
        double* s = out + o * 7;
        s[0] = kSqrt5_8 * (3.0 * c[1] - c[6]);
        s[1] = kSqrt15 * c[4];
        s[2] = kSqrt3_8 * (4.0 * c[8] - (c[1] + c[6]));
        s[3] = std::fma(-1.5, c[2] + c[7], c[9]);
        s[4] = kSqrt3_8 * (4.0 * c[5] - (c[0] + c[3]));
        s[5] = kHalfSqrt15 * (c[2] - c[7]);
        s[6] = kSqrt5_8 * (c[0] - 3.0 * c[3]);
    }
}

static inline void c2s_l3_sn(const double* __restrict__ in, double* __restrict__ out, int n_outer, int stride) {
    const __m256d v58 = _mm256_set1_pd(kSqrt5_8);
    const __m256d v15 = _mm256_set1_pd(kSqrt15);
    const __m256d vh15 = _mm256_set1_pd(kHalfSqrt15);
    const __m256d v38 = _mm256_set1_pd(kSqrt3_8);
    const __m256d v3 = _mm256_set1_pd(3.0);
    const __m256d v4 = _mm256_set1_pd(4.0);
    const __m256d vm15 = _mm256_set1_pd(-1.5);
    for (int o = 0; o < n_outer; ++o) {
        const double* base = in + o * 10 * stride;
        double* dst = out + o * 7 * stride;
        int k = 0;
        for (; k + 4 <= stride; k += 4) {
            __m256d c0 = _mm256_loadu_pd(base + 0 * stride + k);
            __m256d c1 = _mm256_loadu_pd(base + 1 * stride + k);
            __m256d c2 = _mm256_loadu_pd(base + 2 * stride + k);
            __m256d c3 = _mm256_loadu_pd(base + 3 * stride + k);
            __m256d c4 = _mm256_loadu_pd(base + 4 * stride + k);
            __m256d c5 = _mm256_loadu_pd(base + 5 * stride + k);
            __m256d c6 = _mm256_loadu_pd(base + 6 * stride + k);
            __m256d c7 = _mm256_loadu_pd(base + 7 * stride + k);
            __m256d c8 = _mm256_loadu_pd(base + 8 * stride + k);
            __m256d c9 = _mm256_loadu_pd(base + 9 * stride + k);
            _mm256_storeu_pd(dst + 0 * stride + k, _mm256_mul_pd(v58, _mm256_fmsub_pd(v3, c1, c6)));
            _mm256_storeu_pd(dst + 1 * stride + k, _mm256_mul_pd(v15, c4));
            _mm256_storeu_pd(dst + 2 * stride + k, _mm256_mul_pd(v38, _mm256_fmsub_pd(v4, c8, _mm256_add_pd(c1, c6))));
            _mm256_storeu_pd(dst + 3 * stride + k, _mm256_fmadd_pd(vm15, _mm256_add_pd(c2, c7), c9));
            _mm256_storeu_pd(dst + 4 * stride + k, _mm256_mul_pd(v38, _mm256_fmsub_pd(v4, c5, _mm256_add_pd(c0, c3))));
            _mm256_storeu_pd(dst + 5 * stride + k, _mm256_mul_pd(vh15, _mm256_sub_pd(c2, c7)));
            _mm256_storeu_pd(dst + 6 * stride + k, _mm256_mul_pd(v58, _mm256_fnmadd_pd(v3, c3, c0)));
        }
        for (; k < stride; ++k) {
            double c0 = base[0*stride+k], c1 = base[1*stride+k], c2 = base[2*stride+k];
            double c3 = base[3*stride+k], c4 = base[4*stride+k], c5 = base[5*stride+k];
            double c6 = base[6*stride+k], c7 = base[7*stride+k], c8 = base[8*stride+k], c9 = base[9*stride+k];
            dst[0*stride+k] = kSqrt5_8 * (3.0 * c1 - c6);
            dst[1*stride+k] = kSqrt15 * c4;
            dst[2*stride+k] = kSqrt3_8 * (4.0 * c8 - (c1 + c6));
            dst[3*stride+k] = std::fma(-1.5, c2 + c7, c9);
            dst[4*stride+k] = kSqrt3_8 * (4.0 * c5 - (c0 + c3));
            dst[5*stride+k] = kHalfSqrt15 * (c2 - c7);
            dst[6*stride+k] = kSqrt5_8 * (c0 - 3.0 * c3);
        }
    }
}

#include "generated/pair_hrr_avx2.h"

static inline constexpr int pair_ne(int la, int lb) {
    int n = 0;
    for (int L = la; L <= la + lb; ++L) n += ncart(L);
    return n;
}

template <int L, int Stride>
static inline void c2s_apply(const double* __restrict__ in, double* __restrict__ out, int n_outer) {
    if constexpr (L == 2) {
        if constexpr (Stride == 1) c2s_l2_s1(in, out, n_outer);
        else c2s_l2_sn(in, out, n_outer, Stride);
    } else if constexpr (L == 3) {
        if constexpr (Stride == 1) c2s_l3_s1(in, out, n_outer);
        else c2s_l3_sn(in, out, n_outer, Stride);
    }
}

template <int LA, int LB, int NCols>
static inline void pair_hrr_bra(const double* __restrict__ in, const double* __restrict__ AB, double* __restrict__ out) {
    if constexpr (LA == 1 && LB == 1) {
        if constexpr (NCols == 1) pair_hrr_1row_11(in, AB, out); else pair_hrr_cols_11(in, AB, out, NCols);
    } else if constexpr (LA == 2 && LB == 1) {
        if constexpr (NCols == 1) pair_hrr_1row_21(in, AB, out); else pair_hrr_cols_21(in, AB, out, NCols);
    } else if constexpr (LA == 2 && LB == 2) {
        if constexpr (NCols == 1) pair_hrr_1row_22(in, AB, out); else pair_hrr_cols_22(in, AB, out, NCols);
    } else if constexpr (LA == 3 && LB == 1) {
        if constexpr (NCols == 1) pair_hrr_1row_31(in, AB, out); else pair_hrr_cols_31(in, AB, out, NCols);
    } else if constexpr (LA == 3 && LB == 2) {
        if constexpr (NCols == 1) pair_hrr_1row_32(in, AB, out); else pair_hrr_cols_32(in, AB, out, NCols);
    } else if constexpr (LA == 3 && LB == 3) {
        if constexpr (NCols == 1) pair_hrr_1row_33(in, AB, out); else pair_hrr_cols_33(in, AB, out, NCols);
    }
}

template <int LC, int LD>
static inline void pair_hrr_ket(const double* __restrict__ in, const double* __restrict__ CD, double* __restrict__ out, int n_rows) {
    if constexpr (LC == 1 && LD == 1) pair_hrr_rows_11(in, CD, out, n_rows);
    else if constexpr (LC == 2 && LD == 1) pair_hrr_rows_21(in, CD, out, n_rows);
    else if constexpr (LC == 2 && LD == 2) pair_hrr_rows_22(in, CD, out, n_rows);
    else if constexpr (LC == 3 && LD == 1) pair_hrr_rows_31(in, CD, out, n_rows);
    else if constexpr (LC == 3 && LD == 2) pair_hrr_rows_32(in, CD, out, n_rows);
    else if constexpr (LC == 3 && LD == 3) pair_hrr_rows_33(in, CD, out, n_rows);
}

// Routes the final active stage directly into sph_out (zero trailing memcpy).
template <int LA, int LB, int LC, int LD>
static void hrr_sph_tpl(const double* __restrict__ e0f0,
                        const double* __restrict__ AB,
                        const double* __restrict__ CD,
                        double* __restrict__ sph_out,
                        double* __restrict__ scratch) {
    constexpr int ne = pair_ne(LA, LB);
    constexpr int nf = pair_ne(LC, LD);
    constexpr int nca = ncart(LA), ncb = ncart(LB), ncc = ncart(LC), ncd = ncart(LD);
    constexpr int nsa = nsph(LA), nsb = nsph(LB), nsc = nsph(LC), nsd = nsph(LD);
    constexpr int n_ops = (LB > 0) + (LA >= 2) + (LB >= 2) + (LD > 0) + (LC >= 2) + (LD >= 2);

    if constexpr (n_ops == 0) {
        (void)AB; (void)CD; (void)scratch;
        std::memcpy(sph_out, e0f0, nsa * nsb * nsc * nsd * sizeof(double));
        return;
    }

    constexpr int bra_cost =
        (LB > 0 ? ne * nf : 0) +
        (LA >= 2 ? nca * ncb * nf : 0) +
        (LB >= 2 ? nsa * ncb * nf : 0) +
        nsa * nsb * (nf + (LD > 0 ? 16 : 0));
    constexpr int ket_cost =
        ne * (nf + (LD > 0 ? 16 : 0)) +
        (LC >= 2 ? ne * ncc * ncd : 0) +
        (LD >= 2 ? ne * nsc * ncd : 0) +
        (LB > 0 ? ne * nsc * nsd : 0);
    constexpr bool bra_first = (bra_cost <= ket_cost);

    (void)AB; (void)CD; (void)scratch;
    const double* cur = e0f0;
    int step = 0;
    auto next_dst = [&]() -> double* {
        double* d = (step == n_ops - 1) ? sph_out : ((step & 1) == 0 ? scratch : scratch + 8192);
        ++step;
        return d;
    };

    if constexpr (bra_first) {
        if constexpr (LB > 0) { double* d = next_dst(); pair_hrr_bra<LA, LB, nf>(cur, AB, d); cur = d; }
        if constexpr (LA >= 2) { double* d = next_dst(); c2s_apply<LA, ncb * nf>(cur, d, 1); cur = d; }
        if constexpr (LB >= 2) { double* d = next_dst(); c2s_apply<LB, nf>(cur, d, nsa); cur = d; }
        if constexpr (LD > 0) { double* d = next_dst(); pair_hrr_ket<LC, LD>(cur, CD, d, nsa * nsb); cur = d; }
        if constexpr (LC >= 2) { double* d = next_dst(); c2s_apply<LC, ncd>(cur, d, nsa * nsb); cur = d; }
        if constexpr (LD >= 2) { double* d = next_dst(); c2s_apply<LD, 1>(cur, d, nsa * nsb * nsc); cur = d; }
    } else {
        if constexpr (LD > 0) { double* d = next_dst(); pair_hrr_ket<LC, LD>(cur, CD, d, ne); cur = d; }
        if constexpr (LC >= 2) { double* d = next_dst(); c2s_apply<LC, ncd>(cur, d, ne); cur = d; }
        if constexpr (LD >= 2) { double* d = next_dst(); c2s_apply<LD, 1>(cur, d, ne * nsc); cur = d; }
        if constexpr (LB > 0) { double* d = next_dst(); pair_hrr_bra<LA, LB, nsc * nsd>(cur, AB, d); cur = d; }
        if constexpr (LA >= 2) { double* d = next_dst(); c2s_apply<LA, ncb * nsc * nsd>(cur, d, 1); cur = d; }
        if constexpr (LB >= 2) { double* d = next_dst(); c2s_apply<LB, nsc * nsd>(cur, d, nsa); cur = d; }
    }
}

template <int LA, int LB, int LC, int LD>
static void abcd_to_sph_tpl(const double* __restrict__ abcd,
                            double* __restrict__ sph_out,
                            double* __restrict__ scratch) {
    constexpr int ncb = ncart(LB), ncc = ncart(LC), ncd = ncart(LD);
    constexpr int nsa = nsph(LA), nsb = nsph(LB), nsc = nsph(LC), nsd = nsph(LD);
    constexpr int n_ops = (LA >= 2) + (LB >= 2) + (LC >= 2) + (LD >= 2);

    if constexpr (n_ops == 0) {
        (void)scratch;
        std::memcpy(sph_out, abcd, nsa * nsb * nsc * nsd * sizeof(double));
        return;
    }

    (void)scratch;
    const double* cur = abcd;
    int step = 0;
    auto next_dst = [&]() -> double* {
        double* d = (step == n_ops - 1) ? sph_out : ((step & 1) == 0 ? scratch : scratch + 8192);
        ++step;
        return d;
    };

    if constexpr (LA >= 2) { double* d = next_dst(); c2s_apply<LA, ncb * ncc * ncd>(cur, d, 1); cur = d; }
    if constexpr (LB >= 2) { double* d = next_dst(); c2s_apply<LB, ncc * ncd>(cur, d, nsa); cur = d; }
    if constexpr (LC >= 2) { double* d = next_dst(); c2s_apply<LC, ncd>(cur, d, nsa * nsb); cur = d; }
    if constexpr (LD >= 2) { double* d = next_dst(); c2s_apply<LD, 1>(cur, d, nsa * nsb * nsc); cur = d; }
}

} // namespace

#define FOR_EACH_CANON_CLASS(F) \
    F(0,0,0,0), \
    F(1,0,0,0), F(1,0,1,0), \
    F(1,1,0,0), F(1,1,1,0), F(1,1,1,1), \
    F(2,0,0,0), F(2,0,1,0), F(2,0,1,1), F(2,0,2,0), \
    F(2,1,0,0), F(2,1,1,0), F(2,1,1,1), F(2,1,2,0), F(2,1,2,1), \
    F(2,2,0,0), F(2,2,1,0), F(2,2,1,1), F(2,2,2,0), F(2,2,2,1), F(2,2,2,2), \
    F(3,0,0,0), F(3,0,1,0), F(3,0,1,1), F(3,0,2,0), F(3,0,2,1), F(3,0,2,2), F(3,0,3,0), \
    F(3,1,0,0), F(3,1,1,0), F(3,1,1,1), F(3,1,2,0), F(3,1,2,1), F(3,1,2,2), F(3,1,3,0), F(3,1,3,1), \
    F(3,2,0,0), F(3,2,1,0), F(3,2,1,1), F(3,2,2,0), F(3,2,2,1), F(3,2,2,2), F(3,2,3,0), F(3,2,3,1), F(3,2,3,2), \
    F(3,3,0,0), F(3,3,1,0), F(3,3,1,1), F(3,3,2,0), F(3,3,2,1), F(3,3,2,2), F(3,3,3,0), F(3,3,3,1), F(3,3,3,2), F(3,3,3,3)

#define HRR_SPH_ENTRY(la, lb, lc, ld) hrr_sph_tpl<la, lb, lc, ld>
const HrrSphFn kHrrSphTable[55] = {
    FOR_EACH_CANON_CLASS(HRR_SPH_ENTRY)
};
#undef HRR_SPH_ENTRY

#define ABCD_TO_SPH_ENTRY(la, lb, lc, ld) abcd_to_sph_tpl<la, lb, lc, ld>
const AbcdToSphFn kAbcdToSphTable[55] = {
    FOR_EACH_CANON_CLASS(ABCD_TO_SPH_ENTRY)
};
#undef ABCD_TO_SPH_ENTRY
#undef FOR_EACH_CANON_CLASS

} // namespace jk
