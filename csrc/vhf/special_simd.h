// SIMD Boys (m = 0..12, < 4 ULP) and Rys (N_r = 1..13) evaluation,
// plus in-register 4x4 / 8x8 SIMD lane transpose helpers.
// Defines symbols strictly inside namespace jk_avx2 (JK_SIMD_WIDTH == 4)
// or namespace jk_avx512 (JK_SIMD_WIDTH == 8) to prevent cross-ISA ODR/COMDAT leaks.
#pragma once

#include <immintrin.h>
#include <cstdint>
#include "special_tables.h"
#include "rsh.h"

#if !defined(JK_SIMD_WIDTH) || (JK_SIMD_WIDTH != 4 && JK_SIMD_WIDTH != 8)
#error "Define JK_SIMD_WIDTH to 4 (AVX2) or 8 (AVX-512) before including special_simd.h"
#endif

#if JK_SIMD_WIDTH == 4
namespace jk_avx2 {
#else
namespace jk_avx512 {
#endif

static inline void v_transpose4x4_256(__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
    __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
    r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
    r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
    r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

#if JK_SIMD_WIDTH == 4

using Vec = __m256d;
using Mask = __m256d;
static constexpr int kSimdW = 4;

static inline Vec v_set1(double x) { return _mm256_set1_pd(x); }
static inline Vec v_zero() { return _mm256_setzero_pd(); }
static inline Vec v_loadu(const double* p) { return _mm256_loadu_pd(p); }
static inline void v_storeu(double* p, Vec v) { _mm256_storeu_pd(p, v); }
static inline Vec v_add(Vec a, Vec b) { return _mm256_add_pd(a, b); }
static inline Vec v_sub(Vec a, Vec b) { return _mm256_sub_pd(a, b); }
static inline Vec v_mul(Vec a, Vec b) { return _mm256_mul_pd(a, b); }
static inline Vec v_div(Vec a, Vec b) { return _mm256_div_pd(a, b); }
static inline Vec v_sqrt(Vec a) { return _mm256_sqrt_pd(a); }
static inline Vec v_rsqrt(Vec x) { return _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(x)); }
static inline Vec v_rcp(Vec x) { return _mm256_div_pd(_mm256_set1_pd(1.0), x); }
static inline Vec v_fmadd(Vec a, Vec b, Vec c) { return _mm256_fmadd_pd(a, b, c); }
static inline Vec v_fmsub(Vec a, Vec b, Vec c) { return _mm256_fmsub_pd(a, b, c); }
static inline Vec v_fnmadd(Vec a, Vec b, Vec c) { return _mm256_fnmadd_pd(a, b, c); }
static inline Vec v_min(Vec a, Vec b) { return _mm256_min_pd(a, b); }
static inline Vec v_max(Vec a, Vec b) { return _mm256_max_pd(a, b); }
static inline Vec v_neg(Vec a) { return _mm256_xor_pd(a, _mm256_set1_pd(-0.0)); }
static inline Mask v_cmp_ge(Vec a, Vec b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
static inline Mask v_cmp_lt(Vec a, Vec b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
static inline Vec v_blend(Vec a, Vec b, Mask m) { return _mm256_blendv_pd(a, b, m); }
static inline bool v_any(Mask m) { return _mm256_movemask_pd(m) != 0; }
static inline bool v_all(Mask m) { return _mm256_movemask_pd(m) == 0xF; }
static inline void v_transpose4x4(__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
    v_transpose4x4_256(r0, r1, r2, r3);
}

static inline void v_store_lanes_4(double* __restrict__ lane_out, int lane_stride, int off,
                                   __m256d a0, __m256d a1, __m256d a2, __m256d a3) {
    v_transpose4x4_256(a0, a1, a2, a3);
    const std::ptrdiff_t ls = lane_stride;
    _mm256_storeu_pd(lane_out + 0 * ls + off, a0);
    _mm256_storeu_pd(lane_out + 1 * ls + off, a1);
    _mm256_storeu_pd(lane_out + 2 * ls + off, a2);
    _mm256_storeu_pd(lane_out + 3 * ls + off, a3);
}

static inline void v_unpack_lanes(const Vec* __restrict__ src,
                                  double* __restrict__ lane_out,
                                  int lane_stride, int n) {
    const int n4 = n & ~3;
    for (int i = 0; i < n4; i += 4) {
        v_store_lanes_4(lane_out, lane_stride, i, src[i], src[i + 1], src[i + 2], src[i + 3]);
    }
    if (n4 < n) {
        const std::ptrdiff_t ls = lane_stride;
        alignas(32) double tmp[4];
        for (int i = n4; i < n; ++i) {
            _mm256_store_pd(tmp, src[i]);
            lane_out[0 * ls + i] = tmp[0];
            lane_out[1 * ls + i] = tmp[1];
            lane_out[2 * ls + i] = tmp[2];
            lane_out[3 * ls + i] = tmp[3];
        }
    }
}

static inline double v_hsum(Vec v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

#else // JK_SIMD_WIDTH == 8

using Vec = __m512d;
using Mask = __mmask8;
static constexpr int kSimdW = 8;

static inline Vec v_set1(double x) { return _mm512_set1_pd(x); }
static inline Vec v_zero() { return _mm512_setzero_pd(); }
static inline Vec v_loadu(const double* p) { return _mm512_loadu_pd(p); }
static inline void v_storeu(double* p, Vec v) { _mm512_storeu_pd(p, v); }
static inline Vec v_add(Vec a, Vec b) { return _mm512_add_pd(a, b); }
static inline Vec v_sub(Vec a, Vec b) { return _mm512_sub_pd(a, b); }
static inline Vec v_mul(Vec a, Vec b) { return _mm512_mul_pd(a, b); }
static inline Vec v_div(Vec a, Vec b) { return _mm512_div_pd(a, b); }
static inline Vec v_sqrt(Vec a) { return _mm512_sqrt_pd(a); }
static inline Vec v_rsqrt(Vec x) {
    const Vec half_x = _mm512_mul_pd(_mm512_set1_pd(0.5), x);
    const Vec three_half = _mm512_set1_pd(1.5);
    Vec y = _mm512_rsqrt14_pd(x);
    y = _mm512_mul_pd(y, _mm512_fnmadd_pd(half_x, _mm512_mul_pd(y, y), three_half));
    y = _mm512_mul_pd(y, _mm512_fnmadd_pd(half_x, _mm512_mul_pd(y, y), three_half));
    return y;
}
static inline Vec v_rcp(Vec x) {
    const Vec one = _mm512_set1_pd(1.0);
    Vec r = _mm512_rcp14_pd(x);
    r = _mm512_fmadd_pd(r, _mm512_fnmadd_pd(x, r, one), r);
    r = _mm512_fmadd_pd(r, _mm512_fnmadd_pd(x, r, one), r);
    return r;
}
static inline Vec v_fmadd(Vec a, Vec b, Vec c) { return _mm512_fmadd_pd(a, b, c); }
static inline Vec v_fmsub(Vec a, Vec b, Vec c) { return _mm512_fmsub_pd(a, b, c); }
static inline Vec v_fnmadd(Vec a, Vec b, Vec c) { return _mm512_fnmadd_pd(a, b, c); }
static inline Vec v_min(Vec a, Vec b) { return _mm512_min_pd(a, b); }
static inline Vec v_max(Vec a, Vec b) { return _mm512_max_pd(a, b); }
static inline Vec v_neg(Vec a) { return _mm512_xor_pd(a, _mm512_set1_pd(-0.0)); }
static inline Mask v_cmp_ge(Vec a, Vec b) { return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); }
static inline Mask v_cmp_lt(Vec a, Vec b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
static inline Vec v_blend(Vec a, Vec b, Mask m) { return _mm512_mask_blend_pd(m, a, b); }
static inline bool v_any(Mask m) { return m != 0; }
static inline bool v_all(Mask m) { return m == __mmask8(0xFF); }
static inline void v_transpose8x8(__m512d& r0, __m512d& r1, __m512d& r2, __m512d& r3,
                                  __m512d& r4, __m512d& r5, __m512d& r6, __m512d& r7) {
    __m512d t0 = _mm512_unpacklo_pd(r0, r1);
    __m512d t1 = _mm512_unpackhi_pd(r0, r1);
    __m512d t2 = _mm512_unpacklo_pd(r2, r3);
    __m512d t3 = _mm512_unpackhi_pd(r2, r3);
    __m512d t4 = _mm512_unpacklo_pd(r4, r5);
    __m512d t5 = _mm512_unpackhi_pd(r4, r5);
    __m512d t6 = _mm512_unpacklo_pd(r6, r7);
    __m512d t7 = _mm512_unpackhi_pd(r6, r7);

    __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
    __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
    __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xdd);
    __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xdd);
    __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
    __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
    __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xdd);
    __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xdd);

    r0 = _mm512_shuffle_f64x2(s0, s4, 0x88);
    r1 = _mm512_shuffle_f64x2(s1, s5, 0x88);
    r2 = _mm512_shuffle_f64x2(s2, s6, 0x88);
    r3 = _mm512_shuffle_f64x2(s3, s7, 0x88);
    r4 = _mm512_shuffle_f64x2(s0, s4, 0xdd);
    r5 = _mm512_shuffle_f64x2(s1, s5, 0xdd);
    r6 = _mm512_shuffle_f64x2(s2, s6, 0xdd);
    r7 = _mm512_shuffle_f64x2(s3, s7, 0xdd);
}

static inline void v_store_lanes_8(double* __restrict__ lane_out, int lane_stride, int off,
                                   __m512d a0, __m512d a1, __m512d a2, __m512d a3,
                                   __m512d a4, __m512d a5, __m512d a6, __m512d a7) {
    v_transpose8x8(a0, a1, a2, a3, a4, a5, a6, a7);
    const std::ptrdiff_t ls = lane_stride;
    _mm512_storeu_pd(lane_out + 0 * ls + off, a0);
    _mm512_storeu_pd(lane_out + 1 * ls + off, a1);
    _mm512_storeu_pd(lane_out + 2 * ls + off, a2);
    _mm512_storeu_pd(lane_out + 3 * ls + off, a3);
    _mm512_storeu_pd(lane_out + 4 * ls + off, a4);
    _mm512_storeu_pd(lane_out + 5 * ls + off, a5);
    _mm512_storeu_pd(lane_out + 6 * ls + off, a6);
    _mm512_storeu_pd(lane_out + 7 * ls + off, a7);
}

static inline void v_store_lanes_4(double* __restrict__ lane_out, int lane_stride, int off,
                                   __m512d a0, __m512d a1, __m512d a2, __m512d a3) {
    __m256d b0 = _mm512_castpd512_pd256(a0), h0 = _mm512_extractf64x4_pd(a0, 1);
    __m256d b1 = _mm512_castpd512_pd256(a1), h1 = _mm512_extractf64x4_pd(a1, 1);
    __m256d b2 = _mm512_castpd512_pd256(a2), h2 = _mm512_extractf64x4_pd(a2, 1);
    __m256d b3 = _mm512_castpd512_pd256(a3), h3 = _mm512_extractf64x4_pd(a3, 1);
    v_transpose4x4_256(b0, b1, b2, b3);
    v_transpose4x4_256(h0, h1, h2, h3);
    const std::ptrdiff_t ls = lane_stride;
    _mm256_storeu_pd(lane_out + 0 * ls + off, b0);
    _mm256_storeu_pd(lane_out + 1 * ls + off, b1);
    _mm256_storeu_pd(lane_out + 2 * ls + off, b2);
    _mm256_storeu_pd(lane_out + 3 * ls + off, b3);
    _mm256_storeu_pd(lane_out + 4 * ls + off, h0);
    _mm256_storeu_pd(lane_out + 5 * ls + off, h1);
    _mm256_storeu_pd(lane_out + 6 * ls + off, h2);
    _mm256_storeu_pd(lane_out + 7 * ls + off, h3);
}

static inline void v_unpack_lanes(const Vec* __restrict__ src,
                                  double* __restrict__ lane_out,
                                  int lane_stride, int n) {
    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        v_store_lanes_8(lane_out, lane_stride, i,
                        src[i + 0], src[i + 1], src[i + 2], src[i + 3],
                        src[i + 4], src[i + 5], src[i + 6], src[i + 7]);
    }
    int i = n8;
    if (i + 4 <= n) {
        v_store_lanes_4(lane_out, lane_stride, i,
                        src[i + 0], src[i + 1], src[i + 2], src[i + 3]);
        i += 4;
    }
    if (i < n) {
        const std::ptrdiff_t ls = lane_stride;
        alignas(64) double tmp[8];
        for (; i < n; ++i) {
            _mm512_store_pd(tmp, src[i]);
            for (int l = 0; l < 8; ++l) lane_out[l * ls + i] = tmp[l];
        }
    }
}

static inline double v_hsum(Vec v) {
    return _mm512_reduce_add_pd(v);
}

static inline __m512d pack2x4_pd(const double* p_lo, const double* p_hi) {
    return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(p_lo)),
                              _mm256_loadu_pd(p_hi), 1);
}

static inline __m512d bcast2x4_pd(double s_lo, double s_hi) {
    return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(s_lo)),
                              _mm256_set1_pd(s_hi), 1);
}

#endif // JK_SIMD_WIDTH

// Keep the product and its residual separate until the final rounding.
// At most twelve successive multiplications contribute to the residual.
static inline void mul_with_error(Vec a_hi, Vec a_lo, Vec b_hi, Vec b_lo, Vec& hi, Vec& lo) {
    hi = v_mul(a_hi, b_hi);
    lo = v_fmadd(a_hi, b_lo, v_fmadd(a_lo, b_hi, v_fmsub(a_hi, b_hi, hi)));
}

template <int MAX_M, bool ShortRow = false>
static inline void eval_boys_grid_at(Vec tg, Vec scaled, Vec* __restrict__ dst) {
#if JK_SIMD_WIDTH == 8
    alignas(32) int32_t grid[kSimdW];
    const __m256i indices = _mm512_cvtpd_epi32(scaled);
    _mm256_store_si256(reinterpret_cast<__m256i*>(grid), indices);
    const Vec center = _mm512_cvtepi32_pd(indices);
#else
    alignas(16) uint32_t grid[kSimdW];
    const __m128i indices = _mm256_cvtpd_epi32(scaled);
    _mm_store_si128(reinterpret_cast<__m128i*>(grid), indices);
    const Vec center = _mm256_cvtepi32_pd(indices);
#endif
    const Vec delta = v_fmsub(center, v_set1(jk_tables::kBoysGridStep), tg);

    // Adjacent Taylor polynomials share six Boys values at the grid point.
    // Load each row in contiguous blocks, then reuse its values across orders.
    constexpr int count = ShortRow ? 8 : ((MAX_M + 7 + kSimdW - 1) / kSimdW) * kSimdW;
    static_assert(MAX_M <= 12);
    Vec f[ShortRow ? MAX_M + 7 : count];
    constexpr bool half_tail = kSimdW == 8 && !ShortRow && (MAX_M+7)%8 > 0 && (MAX_M+7)%8 <= 4;
    constexpr int full = half_tail ? count - 8 : count;
    for (int i = 0; i < full; i += kSimdW) {
        for (int lane = 0; lane < kSimdW; ++lane)
            f[i + lane] = i < 8 ? v_loadu(jk_tables::kBoysGrid[grid[lane]] + i)
                : i < 16 ? v_loadu(jk_tables::kBoysGridMid[grid[lane]] + (i-8))
                         : v_loadu(jk_tables::kBoysGridHigh[grid[lane]] + (i-16));
#if JK_SIMD_WIDTH == 8
        v_transpose8x8(f[i], f[i + 1], f[i + 2], f[i + 3], f[i + 4], f[i + 5], f[i + 6], f[i + 7]);
#else
        v_transpose4x4(f[i], f[i + 1], f[i + 2], f[i + 3]);
#endif
    }
#if JK_SIMD_WIDTH == 8
    if constexpr (half_tail) {
        // Interleave two pairs of rows at a time for the last four columns.
        auto row = [&](int l) {
            if constexpr (MAX_M <= 5) return jk_tables::kBoysGridMid[grid[l]];
            else return jk_tables::kBoysGridHigh[grid[l]];
        };
        Vec a = pack2x4_pd(row(0), row(2)), b = pack2x4_pd(row(1), row(3));
        Vec c = pack2x4_pd(row(4), row(6)), d = pack2x4_pd(row(5), row(7));
        Vec x = _mm512_unpacklo_pd(a,b), y = _mm512_unpackhi_pd(a,b);
        Vec z = _mm512_unpacklo_pd(c,d), w = _mm512_unpackhi_pd(c,d);
        f[full]   = _mm512_shuffle_f64x2(x,z,0x88);
        f[full+1] = _mm512_shuffle_f64x2(y,w,0x88);
        f[full+2] = _mm512_shuffle_f64x2(x,z,0xdd);
        f[full+3] = _mm512_shuffle_f64x2(y,w,0xdd);
    }
#endif
    if constexpr (ShortRow) {
        static_assert(MAX_M == 1 || ((MAX_M == 2 || MAX_M == 3) && kSimdW == 8));
#if JK_SIMD_WIDTH == 8
        if constexpr (MAX_M >= 2) {
            // F8 enters at degree five or six. x(F8-F7) = 7.5 F7 - 6.5 F6.
            Vec x = center * jk_tables::kBoysGridStep;
            Vec r = _mm512_rcp14_pd(v_max(x, v_set1(jk_tables::kBoysGridStep)));
            Vec f8 = f[7] + (7.5*f[7] - 6.5*f[6])*r;
            f[8] = v_blend(f8, v_set1(1./17.), v_cmp_lt(x, v_set1(jk_tables::kBoysGridStep)));
            if constexpr (MAX_M == 3) f[9] = f[8] + (f[8]-f[7]) * (15./19.);
        }
#endif
    }
#if JK_SIMD_WIDTH == 8
    // More independent FMAs fit the AVX-512 register file. AVX2
    // favors a single Horner chain per order.
    const Vec delta2 = v_mul(delta, delta);
    for (int m = 0; m <= MAX_M; ++m) {
        Vec even = f[m + 6], odd = f[m + 5];
        for (int j = 6; j >= 2; j -= 2) {
            even = v_fmadd(even, v_mul(delta2, v_set1(1. / (j*(j-1)))), f[m + j - 2]);
            if (j < 6) odd = v_fmadd(odd, v_mul(delta2, v_set1(1. / (j*(j+1)))), f[m + j - 1]);
        }
        dst[m] = v_fmadd(odd, delta, even);
    }
#else
    for (int m = 0; m <= MAX_M; ++m) {
        Vec p = f[m + 6];
        for (int j = 6; j >= 2; --j)
            p = v_fmadd(p, v_mul(delta, v_set1(1.0 / j)), f[m + j - 1]);
        dst[m] = v_fmadd(p, delta, f[m]);
    }
#endif
}

template <int MAX_M, bool ShortRow = false>
static inline void eval_boys_grid(Vec tg, Vec* __restrict__ dst) {
    eval_boys_grid_at<MAX_M, ShortRow>(tg, v_mul(tg, v_set1(1./jk_tables::kBoysGridStep)), dst);
}

// Both recurrences use F_m(num/den) / den^(m+1/2). Beyond the
// cutoff this is independent of den to double precision. Clamp den
// so that even mixed batches need only a single grid interpolation.
template <int MAX_M>
struct BoysScale {
    static constexpr int end = jk_tables::kBoysTailCutoff[MAX_M];
    static_assert(end*32 < jk_tables::kBoysGridPts);
    Vec num, inv, root, scaled;
    Mask far;

    BoysScale(Vec x, Vec den) : num(x) {
#if JK_SIMD_WIDTH == 8
        // Form the approximate grid index before the denominator clamp.
        // The reciprocal estimate can increase the Taylor radius by up to
        // 69/16384. Both the polynomial and the prefactor use refined values.
        Vec step = v_mul(_mm512_rcp14_pd(den), v_set1(1./jk_tables::kBoysGridStep));
        scaled = v_min(v_mul(step, num), v_set1(end/jk_tables::kBoysGridStep));
#endif
        Vec tail = v_mul(num, v_set1(1./end));
        far = v_cmp_ge(tail, den);
        den = v_max(den, tail);
        inv = v_rcp(den);
#if JK_SIMD_WIDTH == 8
        root = v_rsqrt(den);
#else
        root = v_sqrt(inv);
        scaled = v_mul(v_mul(inv, num), v_set1(1./jk_tables::kBoysGridStep));
#endif
    }

    void eval(Vec* __restrict__ dst) const {
        if (v_all(far)) {
            for (int m = 0; m <= MAX_M; ++m)
                dst[m] = v_set1(m < 8 ? jk_tables::kBoysGrid[32*end][m]
                                      : jk_tables::kBoysGridMid[32*end][m-8]);
        } else {
            constexpr bool short_row = MAX_M == 1 || ((MAX_M == 2 || MAX_M == 3) && kSimdW == 8);
            eval_boys_grid_at<MAX_M, short_row>(v_mul(inv, num), scaled, dst);
        }
    }
};

template <int MAX_M>
static inline void eval_boys_asym(Vec ta, Vec* __restrict__ dst) {
    Vec one = v_set1(1.0);
    // On AVX-512 the two estimates can run independently. The FMA
    // residuals below correct both before forming higher powers.
    // Use (8/t)^m / sqrt(t), leaving all the tabulated multipliers
    // below one. This avoids premature underflow of the raw powers.
    Vec eighth = v_mul(ta, v_set1(.125));
    Vec u_hi = v_rcp(eighth);
    Vec u_lo = v_mul(u_hi, v_fnmadd(eighth, u_hi, one));
#if JK_SIMD_WIDTH == 8
    Vec s_hi = v_rsqrt(ta);
#else
    Vec s_hi = v_sqrt(v_mul(u_hi, v_set1(.125)));
#endif
    // Evaluate the residual 1 - t*s*s without forming a subnormal s*s.
    Vec ts = v_mul(ta, s_hi);
    Vec residual = v_fmadd(v_fnmadd(ta, s_hi, ts), s_hi, v_fnmadd(ts, s_hi, one));
    Vec s_lo = v_mul(residual, v_mul(v_set1(.5), s_hi));
    Vec pw_hi = s_hi, pw_lo = s_lo;
    for (int m = 0; m <= MAX_M; ++m) {
        dst[m] = v_mul(v_add(pw_hi, pw_lo), v_set1(jk_tables::kBoysAsym[m]));
        if (m < MAX_M) {
            Vec nh, nl;
            mul_with_error(pw_hi, pw_lo, u_hi, u_lo, nh, nl);
            pw_hi = nh;
            pw_lo = nl;
        }
    }
}

template <int MAX_M>
static inline void eval_boys(Vec t, Vec* __restrict__ out) {
    static_assert(MAX_M >= 0 && MAX_M <= 12, "Boys supports m = 0..12");
    // At the cutoff the exponential tail is negligible at every required order.
    constexpr int end = jk_tables::kBoysTailCutoff[MAX_M];
    static_assert(end*32 < jk_tables::kBoysGridPts);
    const Vec cutoff = v_set1(end);
    const Mask m_asym = v_cmp_ge(t, cutoff);
    if (__builtin_expect(!v_any(m_asym), 1)) {
        eval_boys_grid<MAX_M>(t, out);
        return;
    }
    if (v_all(m_asym)) {
        eval_boys_asym<MAX_M>(t, out);
        return;
    }
    Vec grid_out[MAX_M + 1], asym_out[MAX_M + 1];
    eval_boys_grid<MAX_M>(v_min(t, cutoff), grid_out);
    eval_boys_asym<MAX_M>(v_max(t, cutoff), asym_out);
    for (int m = 0; m <= MAX_M; ++m) {
        out[m] = v_blend(grid_out[m], asym_out[m], m_asym);
    }
}

template <int N>
static inline void eval_rys_poly(Vec xp, Vec w_scale,
                                 Vec* __restrict__ roots, Vec* __restrict__ weights) {
    constexpr int vecw = jk_tables::kRysVecW[N];
    const double* tab_base = jk_tables::kRysTabPtr[N];
    constexpr int stride_it = 12 * vecw;

#if JK_SIMD_WIDTH == 4
    __m128i it_v = _mm256_cvttpd_epi32(xp);
    __m256d it_f = _mm256_cvtepi32_pd(it_v);
    __m256d dx = _mm256_sub_pd(xp, _mm256_add_pd(it_f, _mm256_set1_pd(0.5)));
    const int it0 = _mm_cvtsi128_si32(it_v);
    const int it1 = _mm_extract_epi32(it_v, 1);
    const int it2 = _mm_extract_epi32(it_v, 2);
    const int it3 = _mm_extract_epi32(it_v, 3);
    const double* r0 = tab_base + size_t(it0) * stride_it;
    const double* r1 = tab_base + size_t(it1) * stride_it;
    const double* r2 = tab_base + size_t(it2) * stride_it;
    const double* r3 = tab_base + size_t(it3) * stride_it;
    const __m256d s0 = _mm256_permute4x64_pd(dx, 0x00);
    const __m256d s1 = _mm256_permute4x64_pd(dx, 0x55);
    const __m256d s2 = _mm256_permute4x64_pd(dx, 0xAA);
    const __m256d s3 = _mm256_permute4x64_pd(dx, 0xFF);

    constexpr int kChunks = vecw / 4;
    for (int c = 0; c < kChunks; ++c) {
        const int off = 4 * c;
        __m256d a0 = _mm256_load_pd(r0 + 11 * vecw + off);
        __m256d a1 = _mm256_load_pd(r1 + 11 * vecw + off);
        __m256d a2 = _mm256_load_pd(r2 + 11 * vecw + off);
        __m256d a3 = _mm256_load_pd(r3 + 11 * vecw + off);
        #pragma GCC unroll 11
        for (int p = 10; p >= 0; --p) {
            a0 = _mm256_fmadd_pd(a0, s0, _mm256_load_pd(r0 + p * vecw + off));
            a1 = _mm256_fmadd_pd(a1, s1, _mm256_load_pd(r1 + p * vecw + off));
            a2 = _mm256_fmadd_pd(a2, s2, _mm256_load_pd(r2 + p * vecw + off));
            a3 = _mm256_fmadd_pd(a3, s3, _mm256_load_pd(r3 + p * vecw + off));
        }
        v_transpose4x4_256(a0, a1, a2, a3);
        const int k0 = 2 * c;
        roots[k0] = a0;
        weights[k0] = _mm256_mul_pd(a1, w_scale);
        if (k0 + 1 < N) {
            roots[k0 + 1] = a2;
            weights[k0 + 1] = _mm256_mul_pd(a3, w_scale);
        }
    }
#else // JK_SIMD_WIDTH == 8
    __m256i it_v = _mm512_cvttpd_epi32(xp);
    alignas(32) int32_t it[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(it), it_v);
    __m512d it_f = _mm512_cvtepi32_pd(it_v);
    __m512d dx = _mm512_sub_pd(xp, _mm512_add_pd(it_f, _mm512_set1_pd(0.5)));
    alignas(64) double dxa[8];
    _mm512_store_pd(dxa, dx);

    const double* r0 = tab_base + size_t(it[0]) * stride_it;
    const double* r1 = tab_base + size_t(it[1]) * stride_it;
    const double* r2 = tab_base + size_t(it[2]) * stride_it;
    const double* r3 = tab_base + size_t(it[3]) * stride_it;
    const double* r4 = tab_base + size_t(it[4]) * stride_it;
    const double* r5 = tab_base + size_t(it[5]) * stride_it;
    const double* r6 = tab_base + size_t(it[6]) * stride_it;
    const double* r7 = tab_base + size_t(it[7]) * stride_it;

    constexpr int kFull8 = vecw / 8;
    constexpr bool kRem4 = (vecw % 8) == 4;

    if constexpr (kFull8 > 0) {
        const __m512d s0 = _mm512_set1_pd(dxa[0]), s1 = _mm512_set1_pd(dxa[1]);
        const __m512d s2 = _mm512_set1_pd(dxa[2]), s3 = _mm512_set1_pd(dxa[3]);
        const __m512d s4 = _mm512_set1_pd(dxa[4]), s5 = _mm512_set1_pd(dxa[5]);
        const __m512d s6 = _mm512_set1_pd(dxa[6]), s7 = _mm512_set1_pd(dxa[7]);

        for (int c8 = 0; c8 < kFull8; ++c8) {
            const int off = 8 * c8;
            __m512d a0 = _mm512_loadu_pd(r0 + 11 * vecw + off);
            __m512d a1 = _mm512_loadu_pd(r1 + 11 * vecw + off);
            __m512d a2 = _mm512_loadu_pd(r2 + 11 * vecw + off);
            __m512d a3 = _mm512_loadu_pd(r3 + 11 * vecw + off);
            __m512d a4 = _mm512_loadu_pd(r4 + 11 * vecw + off);
            __m512d a5 = _mm512_loadu_pd(r5 + 11 * vecw + off);
            __m512d a6 = _mm512_loadu_pd(r6 + 11 * vecw + off);
            __m512d a7 = _mm512_loadu_pd(r7 + 11 * vecw + off);
            #pragma GCC unroll 11
            for (int p = 10; p >= 0; --p) {
                const int poff = p * vecw + off;
                a0 = _mm512_fmadd_pd(a0, s0, _mm512_loadu_pd(r0 + poff));
                a1 = _mm512_fmadd_pd(a1, s1, _mm512_loadu_pd(r1 + poff));
                a2 = _mm512_fmadd_pd(a2, s2, _mm512_loadu_pd(r2 + poff));
                a3 = _mm512_fmadd_pd(a3, s3, _mm512_loadu_pd(r3 + poff));
                a4 = _mm512_fmadd_pd(a4, s4, _mm512_loadu_pd(r4 + poff));
                a5 = _mm512_fmadd_pd(a5, s5, _mm512_loadu_pd(r5 + poff));
                a6 = _mm512_fmadd_pd(a6, s6, _mm512_loadu_pd(r6 + poff));
                a7 = _mm512_fmadd_pd(a7, s7, _mm512_loadu_pd(r7 + poff));
            }
            v_transpose8x8(a0, a1, a2, a3, a4, a5, a6, a7);
            const int k0 = 4 * c8;
            roots[k0] = a0;
            weights[k0] = _mm512_mul_pd(a1, w_scale);
            if (k0 + 1 < N) {
                roots[k0 + 1] = a2;
                weights[k0 + 1] = _mm512_mul_pd(a3, w_scale);
            }
            if (k0 + 2 < N) {
                roots[k0 + 2] = a4;
                weights[k0 + 2] = _mm512_mul_pd(a5, w_scale);
            }
            if (k0 + 3 < N) {
                roots[k0 + 3] = a6;
                weights[k0 + 3] = _mm512_mul_pd(a7, w_scale);
            }
        }
    }

    if constexpr (vecw == 4) {
        // One cache line holds the even and odd coefficients for two degrees.
        // Evaluate both polynomials in dx^2, then combine them at dx.
        __m256d value[8];
        for (int lane = 0; lane < 8; ++lane) {
            const double* row = tab_base + size_t(it[lane]) * stride_it;
            const Vec dx2 = v_set1(dxa[lane] * dxa[lane]);
            Vec pair = v_loadu(row + 10 * vecw);
            #pragma GCC unroll 5
            for (int j = 8; j >= 0; j -= 2)
                pair = v_fmadd(pair, dx2, v_loadu(row + j * vecw));
            value[lane] = _mm256_fmadd_pd(_mm512_extractf64x4_pd(pair, 1),
                                          _mm256_set1_pd(dxa[lane]),
                                          _mm512_castpd512_pd256(pair));
        }
        v_transpose4x4_256(value[0], value[1], value[2], value[3]);
        v_transpose4x4_256(value[4], value[5], value[6], value[7]);
        roots[0] = _mm512_insertf64x4(_mm512_castpd256_pd512(value[0]), value[4], 1);
        weights[0] = v_mul(_mm512_insertf64x4(_mm512_castpd256_pd512(value[1]), value[5], 1), w_scale);
        if constexpr (N == 2) {
            roots[1] = _mm512_insertf64x4(_mm512_castpd256_pd512(value[2]), value[6], 1);
            weights[1] = v_mul(_mm512_insertf64x4(_mm512_castpd256_pd512(value[3]), value[7], 1), w_scale);
        }
    } else if constexpr (kRem4) {
        constexpr int off = 8 * kFull8;
        const __m512d s01 = bcast2x4_pd(dxa[0], dxa[1]);
        const __m512d s23 = bcast2x4_pd(dxa[2], dxa[3]);
        const __m512d s45 = bcast2x4_pd(dxa[4], dxa[5]);
        const __m512d s67 = bcast2x4_pd(dxa[6], dxa[7]);

        __m512d a01 = pack2x4_pd(r0 + 11 * vecw + off, r1 + 11 * vecw + off);
        __m512d a23 = pack2x4_pd(r2 + 11 * vecw + off, r3 + 11 * vecw + off);
        __m512d a45 = pack2x4_pd(r4 + 11 * vecw + off, r5 + 11 * vecw + off);
        __m512d a67 = pack2x4_pd(r6 + 11 * vecw + off, r7 + 11 * vecw + off);
        #pragma GCC unroll 11
        for (int p = 10; p >= 0; --p) {
            const int poff = p * vecw + off;
            a01 = _mm512_fmadd_pd(a01, s01, pack2x4_pd(r0 + poff, r1 + poff));
            a23 = _mm512_fmadd_pd(a23, s23, pack2x4_pd(r2 + poff, r3 + poff));
            a45 = _mm512_fmadd_pd(a45, s45, pack2x4_pd(r4 + poff, r5 + poff));
            a67 = _mm512_fmadd_pd(a67, s67, pack2x4_pd(r6 + poff, r7 + poff));
        }

        __m256d lo0 = _mm512_castpd512_pd256(a01), lo1 = _mm512_extractf64x4_pd(a01, 1);
        __m256d lo2 = _mm512_castpd512_pd256(a23), lo3 = _mm512_extractf64x4_pd(a23, 1);
        __m256d hi0 = _mm512_castpd512_pd256(a45), hi1 = _mm512_extractf64x4_pd(a45, 1);
        __m256d hi2 = _mm512_castpd512_pd256(a67), hi3 = _mm512_extractf64x4_pd(a67, 1);
        v_transpose4x4_256(lo0, lo1, lo2, lo3);
        v_transpose4x4_256(hi0, hi1, hi2, hi3);

        constexpr int k0 = 4 * kFull8;
        roots[k0] = _mm512_insertf64x4(_mm512_castpd256_pd512(lo0), hi0, 1);
        weights[k0] = _mm512_mul_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(lo1), hi1, 1), w_scale);
        if constexpr (k0 + 1 < N) {
            roots[k0 + 1] = _mm512_insertf64x4(_mm512_castpd256_pd512(lo2), hi2, 1);
            weights[k0 + 1] = _mm512_mul_pd(_mm512_insertf64x4(_mm512_castpd256_pd512(lo3), hi3, 1), w_scale);
        }
    }
#endif
}

template <int N>
static inline void eval_rys_asym(Vec xa, Vec w_scale,
                                 Vec* __restrict__ roots, Vec* __restrict__ weights) {
    const double* gh_z2 = jk_tables::kGHZ2[N];
    const double* gh_om = jk_tables::kGHOmega[N];
    Vec inv_x = v_rcp(xa);
    Vec inv_sx = v_sqrt(inv_x);
    Vec ws = v_mul(w_scale, inv_sx);
    for (int k = 0; k < N; ++k) {
        roots[k] = v_mul(v_set1(gh_z2[k]), inv_x);
        weights[k] = v_mul(v_set1(gh_om[k]), ws);
    }
}

template <int N>
static inline void eval_full_rys(Vec x, Vec w_scale, Vec* __restrict__ roots, Vec* __restrict__ weights) {
    static_assert(N >= 1 && N <= 13, "Rys supports N_r = 1..13");
    constexpr double xmax = double(jk_tables::kRysXmax[N]);
    const Vec v_xmax = v_set1(xmax);
    const Mask m_asym = v_cmp_ge(x, v_xmax);
    if (__builtin_expect(!v_any(m_asym), 1)) {
        eval_rys_poly<N>(x, w_scale, roots, weights);
        return;
    }
    if (v_all(m_asym)) {
        eval_rys_asym<N>(x, w_scale, roots, weights);
        return;
    }
    Vec r_poly[N], w_poly[N], r_asym[N], w_asym[N];
    eval_rys_poly<N>(v_min(x, v_set1(xmax - 1e-12)), w_scale, r_poly, w_poly);
    eval_rys_asym<N>(v_max(x, v_xmax), w_scale, r_asym, w_asym);
    for (int k = 0; k < N; ++k) {
        roots[k] = v_blend(r_poly[k], r_asym[k], m_asym);
        weights[k] = v_blend(w_poly[k], w_asym[k], m_asym);
    }
}

// A lane can have a different SR interval or mixed table cell from its
// neighbors. Evaluate those rules separately, then transpose the results
// so the same SIMD recurrence can consume every operator. A null roots
// pointer selects direct SR Boys moments instead of nodes and weights.
static inline void range_batch(int n, Vec x, Vec rho, Vec* roots, Vec* weights) {
    double xs[kSimdW], rhos[kSimdW], r[13], w[13];
    v_storeu(xs, x);
    v_storeu(rhos, rho);
    for (int i = 0; i < kSimdW; ++i) {
        jk::range_quadrature(n, xs[i], rhos[i], roots ? r : nullptr, w);
        for (int m = 0; m < n; ++m) {
            if (roots) roots[m][i] = r[m];
            weights[m][i] = w[m];
        }
    }
}

// The recurrence supplies the remaining denominator factors for order m
// as root * inv^m. F[m] must use the same scale, including tail clamping.
struct KScale { Vec inv, root; };

template<int M>
static inline KScale eval_k_boys(Vec p, Vec q, Vec d2, Vec* F) {
    Vec den = v_add(p, q);
    Vec pq = v_mul(p, q);
    if (jk::rsh.omega != 0) {
        if (jk::rsh.ratio != 0) {
            // SR + ratio*LR = full + (ratio-1)*LR. Return the full scale
            // and multiply the LR term of order m by (d/d_lr)^(m+1/2),
            // using the clamped denominators of the two Boys evaluations.
            Vec num = v_mul(pq, d2);
            BoysScale<M> full(num, den);
            Vec lr_den = v_fmadd(pq, v_set1(1 / (jk::rsh.omega * jk::rsh.omega)), den);
            Vec tail = v_mul(num, v_set1(1. / BoysScale<M>::end));
            // num/lr_den <= num/den. If even the LR argument is in the
            // tail in every lane, both denominators clamp to the same
            // value and only the factor ratio remains.
            if (v_all(v_cmp_ge(tail, lr_den))) {
                full.eval(F);
                for (int m = 0; m <= M; ++m)
                    F[m] = v_mul(F[m], v_set1(jk::rsh.ratio));
                return {full.inv, full.root};
            }
            BoysScale<M> lr(num, lr_den);
            Vec L[M+1];
            full.eval(F);
            lr.eval(L);
            Vec d = v_max(den, tail);
            Vec a = v_mul(v_mul(v_set1(jk::rsh.ratio - 1), lr.root), v_mul(d, full.root));
            Vec b = v_mul(lr.inv, d);
            for (int m = 0; m <= M; ++m) {
                F[m] = v_fmadd(a, L[m], F[m]);
                a = v_mul(a, b);
            }
            return {full.inv, full.root};
        }
        if (jk::rsh.omega < 0) {
            // Integrate pure SR directly to avoid cancellation.
            Vec inv = v_rcp(den);
            Vec rho = v_mul(pq, inv);
            range_batch(M+1, v_mul(rho, d2), rho, nullptr, F);
            return {inv, v_rsqrt(den)};
        }
        // LR rescales each moment by low^(2m+1), low^2 = den / new_den.
        den = v_fmadd(pq, v_set1(1 / (jk::rsh.omega * jk::rsh.omega)), den);
    }
    BoysScale<M> scale(v_mul(pq, d2), den);
    scale.eval(F);
    return {scale.inv, scale.root};
}

template<int N>
static inline void eval_rys(Vec x, Vec rho, Vec pref, Vec* roots, Vec* weights) {
    if (jk::rsh.omega == 0) {
        eval_full_rys<N>(x, pref, roots, weights);
    } else if (jk::rsh.omega > 0) {
        Vec low = v_rsqrt(v_fmadd(rho, v_set1(1 / (jk::rsh.omega * jk::rsh.omega)), v_set1(1)));
        Vec low2 = v_mul(low, low);
        eval_full_rys<N>(v_mul(x, low2), v_mul(pref, low), roots, weights);
        for (int k = 0; k < N; ++k) roots[k] = v_mul(roots[k], low2);
    } else {
        range_batch(N, x, rho, roots, weights);
        for (int k = 0; k < N; ++k) weights[k] = v_mul(weights[k], pref);
    }
}

// Shared 1D Rys table g[axis][b][a][d][c][root]. Strides count SIMD
// vectors for a, b, c and d (si, sj, nr and sl respectively). For
// derivatives la and lc include the extra raised power.
struct RysStrides { int nr, si, sj, sl, axis; };

inline RysStrides rys_strides(int la, int lb, int lc, int ld, int nr) {
    const int sl = (lc+1)*nr, si = (ld+1)*sl, sj = (la+1)*si;
    return {nr, si, sj, sl, (lb+1)*sj};
}

void compute_1d_rys_vrr_vec(
    int LAB, int LCD, RysStrides strides,
    Vec vp, Vec vq, Vec vh2p, Vec vh2q,
    const Vec PA[3], const Vec QC[3], const Vec PQ[3],
    Vec raw_g, Vec* __restrict__ vrr_1d);

// VRR stores the extra powers of a and c in the space reserved for b
// and d. Transfer from high powers to low so those inputs are read
// before they are overwritten.
inline void apply_1d_hrr(Vec* h, int la, int lb, int lc, int ld,
                         RysStrides strides, Vec ab, Vec cd) {
    const auto [nr, si, sj, sl, axis] = strides;
    for (int j = 1; j <= lb; ++j)
    for (int i = la+lb-j; i >= 0; --i) {
        Vec* row = h + j*sj + i*si;
        for (int u = 0; u < (lc+ld+1)*nr; ++u)
            row[u] = v_fmadd(ab, row[u-sj], row[u-sj+si]);
    }
    for (int ij = 0; ij < (la+1)*(lb+1); ++ij)
    for (int l = 1; l <= ld; ++l) {
        Vec* row = h + ij*si + l*sl;
        for (int u = (lc+ld+1-l)*nr-1; u >= 0; --u)
            row[u] = v_fmadd(cd, row[u-sl], row[u-sl+nr]);
    }
}

#if JK_SIMD_WIDTH == 4
} // namespace jk_avx2
#else
} // namespace jk_avx512
#endif
