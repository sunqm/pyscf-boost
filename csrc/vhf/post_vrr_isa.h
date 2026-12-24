// Cross-quartet W-wide (W=4 AVX2, W=8 AVX-512) spherical HRR + C2S + 4-term K-contraction (l <= 3).
// Included inside namespace jk_avx2 or jk_avx512 from driver_impl.h (zero cross-ISA ODR leaks).
#pragma once

#include "generated/pair_hrr_vec.h"

static constexpr int kPairLA[10]    = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
static constexpr int kPairLB[10]    = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};
static constexpr int kPairNe[10]    = {1, 3, 9, 6, 16, 31, 10, 25, 46, 74};
static constexpr int kPairNcartA[10]= {1, 3, 3, 6, 6, 6, 10, 10, 10, 10};
static constexpr int kPairNcartB[10]= {1, 1, 3, 1, 3, 6, 1, 3, 6, 10};
static constexpr int kPairNsphA[10] = {1, 3, 3, 5, 5, 5, 7, 7, 7, 7};
static constexpr int kPairNsphB[10] = {1, 1, 3, 1, 3, 5, 1, 3, 5, 7};
static constexpr int kPairNsph[10]  = {1, 3, 9, 5, 15, 25, 7, 21, 35, 49};

struct PostVrrWork {
    alignas(64) Vec cart_pair[100];      // max 10 * 10
    alignas(64) Vec c2s_tmp[70];         // max 10 * 7
    alignas(64) Vec ket_sph[74 * 49];    // max ne * ns_cd = 3626 Vecs
    alignas(64) Vec eri_sph[49 * 49];    // max 2401 Vecs
    alignas(64) Vec D_bc[49], D_bd[49], D_ac[49], D_ad[49];
    alignas(64) Vec V_ad[49], V_ac[49], V_bd[49], V_bc[49];
};

// Boost's exact solid-harmonic C2S (sph_fac(l) already folded into c_rad in prepare_k_cache!)
static inline void c2s_d_vec(const Vec* __restrict__ c, Vec* __restrict__ s,
                             int stride_in, int stride_out) {
    const Vec c0 = c[0 * stride_in], c1 = c[1 * stride_in], c2 = c[2 * stride_in];
    const Vec c3 = c[3 * stride_in], c4 = c[4 * stride_in], c5 = c[5 * stride_in];
    const Vec vs3 = v_set1(1.73205080756887729353);
    const Vec vhs3 = v_set1(0.86602540378443864676);
    const Vec vmh = v_set1(-0.5);
    s[0 * stride_out] = v_mul(vs3, c1);
    s[1 * stride_out] = v_mul(vs3, c4);
    s[2 * stride_out] = v_fmadd(vmh, v_add(c0, c3), c5);
    s[3 * stride_out] = v_mul(vs3, c2);
    s[4 * stride_out] = v_mul(vhs3, v_sub(c0, c3));
}

static inline void c2s_f_vec(const Vec* __restrict__ c, Vec* __restrict__ s,
                             int stride_in, int stride_out) {
    const Vec c0 = c[0 * stride_in], c1 = c[1 * stride_in], c2 = c[2 * stride_in];
    const Vec c3 = c[3 * stride_in], c4 = c[4 * stride_in], c5 = c[5 * stride_in];
    const Vec c6 = c[6 * stride_in], c7 = c[7 * stride_in], c8 = c[8 * stride_in], c9 = c[9 * stride_in];
    const Vec v58 = v_set1(0.79056941504209483300);
    const Vec v15 = v_set1(3.87298334620741688518);
    const Vec vh15 = v_set1(1.93649167310370844259);
    const Vec v38 = v_set1(0.61237243569579452455);
    const Vec v3 = v_set1(3.0);
    const Vec v4 = v_set1(4.0);
    const Vec vm15 = v_set1(-1.5);
    s[0 * stride_out] = v_mul(v58, v_fmsub(v3, c1, c6));
    s[1 * stride_out] = v_mul(v15, c4);
    s[2 * stride_out] = v_mul(v38, v_fmsub(v4, c8, v_add(c1, c6)));
    s[3 * stride_out] = v_fmadd(vm15, v_add(c2, c7), c9);
    s[4 * stride_out] = v_mul(v38, v_fmsub(v4, c5, v_add(c0, c3)));
    s[5 * stride_out] = v_mul(vh15, v_sub(c2, c7));
    s[6 * stride_out] = v_mul(v58, v_fnmadd(v3, c3, c0));
}

static inline void pair_c2s_vec(int pair_cls, const Vec* __restrict__ cart_ab,
                                Vec* __restrict__ sph_ab, Vec* __restrict__ tmp, int stride = 1) {
    const int la = kPairLA[pair_cls], lb = kPairLB[pair_cls];
    const int na = kPairNcartA[pair_cls], nb = kPairNcartB[pair_cls];
    const int nsa = kPairNsphA[pair_cls], nsb = kPairNsphB[pair_cls];
    const Vec* src = cart_ab;
    if (lb == 2) {
        for (int ia = 0; ia < na; ++ia) c2s_d_vec(cart_ab + ia * nb, tmp + ia * nsb, 1, 1);
        src = tmp;
    } else if (lb == 3) {
        for (int ia = 0; ia < na; ++ia) c2s_f_vec(cart_ab + ia * nb, tmp + ia * nsb, 1, 1);
        src = tmp;
    }
    if (la == 2) {
        for (int mb = 0; mb < nsb; ++mb) c2s_d_vec(src + mb, sph_ab + mb*stride, nsb, nsb*stride);
    } else if (la == 3) {
        for (int mb = 0; mb < nsb; ++mb) c2s_f_vec(src + mb, sph_ab + mb*stride, nsb, nsb*stride);
    } else {
        for (int k = 0; k < nsa * nsb; ++k) sph_ab[k*stride] = src[k];
    }
}

static inline void pair_hrr_vec_11_strided(const Vec* __restrict__ in_e, const Vec AB[3],
                                           Vec* __restrict__ out_ab, int stride_in, int stride_out) {
    const Vec ab0 = AB[0], ab1 = AB[1], ab2 = AB[2];
    const Vec e0 = in_e[0 * stride_in], e1 = in_e[1 * stride_in], e2 = in_e[2 * stride_in];
    const Vec e4 = in_e[4 * stride_in], e5 = in_e[5 * stride_in], e7 = in_e[7 * stride_in];
    out_ab[0 * stride_out] = v_fmadd(ab0, e0, in_e[3 * stride_in]);
    out_ab[1 * stride_out] = v_fmadd(ab1, e0, e4);
    out_ab[2 * stride_out] = v_fmadd(ab2, e0, e5);
    out_ab[3 * stride_out] = v_fmadd(ab0, e1, e4);
    out_ab[4 * stride_out] = v_fmadd(ab1, e1, in_e[6 * stride_in]);
    out_ab[5 * stride_out] = v_fmadd(ab2, e1, e7);
    out_ab[6 * stride_out] = v_fmadd(ab0, e2, e5);
    out_ab[7 * stride_out] = v_fmadd(ab1, e2, e7);
    out_ab[8 * stride_out] = v_fmadd(ab2, e2, in_e[8 * stride_in]);
}

static inline void pair_hrr_c2s_vec(int pair_cls, const Vec* __restrict__ e_in,
                                    const Vec AB[3], Vec* __restrict__ sph_out,
                                    PostVrrWork& wk) {
    switch (pair_cls) {
        case 0: sph_out[0] = e_in[0]; return;
        case 1: sph_out[0] = e_in[0]; sph_out[1] = e_in[1]; sph_out[2] = e_in[2]; return;
        case 2: pair_hrr_vec_11(e_in, AB, sph_out); return;
        case 3: c2s_d_vec(e_in, sph_out, 1, 1); return;
        case 4: pair_hrr_vec_21(e_in, AB, wk.cart_pair); pair_c2s_vec(4, wk.cart_pair, sph_out, wk.c2s_tmp); return;
        case 5: pair_hrr_vec_22(e_in, AB, wk.cart_pair); pair_c2s_vec(5, wk.cart_pair, sph_out, wk.c2s_tmp); return;
        case 6: c2s_f_vec(e_in, sph_out, 1, 1); return;
        case 7: pair_hrr_vec_31(e_in, AB, wk.cart_pair); pair_c2s_vec(7, wk.cart_pair, sph_out, wk.c2s_tmp); return;
        case 8: pair_hrr_vec_32(e_in, AB, wk.cart_pair); pair_c2s_vec(8, wk.cart_pair, sph_out, wk.c2s_tmp); return;
        case 9: pair_hrr_vec_33(e_in, AB, wk.cart_pair); pair_c2s_vec(9, wk.cart_pair, sph_out, wk.c2s_tmp); return;
        default: return;
    }
}

static inline const Vec* quartet_hrr_c2s_vec(int cls_p, int cls_q,
                                             const Vec* __restrict__ e0f0,
                                             const Vec AB[3], const Vec CD[3],
                                             PostVrrWork& wk) {
    if (cls_p <= 1 && cls_q <= 1) return e0f0;
    const int ne = kPairNe[cls_p], nf = kPairNe[cls_q];
    const int ns_cd = kPairNsph[cls_q];

    const Vec* ket_ptr;
    if (cls_q == 0) {
        pair_hrr_c2s_vec(cls_p, e0f0, AB, wk.eri_sph, wk);
        return wk.eri_sph;
    } else if (cls_q == 1) {
        ket_ptr = e0f0;
    } else {
        for (int ie = 0; ie < ne; ++ie) {
            pair_hrr_c2s_vec(cls_q, e0f0 + ie * nf, CD, wk.ket_sph + ie * ns_cd, wk);
        }
        if (cls_p <= 1) return wk.ket_sph;
        ket_ptr = wk.ket_sph;
    }

    if (cls_p == 2) {
        for (int m = 0; m < ns_cd; ++m) {
            pair_hrr_vec_11_strided(ket_ptr + m, AB, wk.eri_sph + m, ns_cd, ns_cd);
        }
        return wk.eri_sph;
    }
    if (cls_p == 3) {
        for (int m = 0; m < ns_cd; ++m) {
            c2s_d_vec(ket_ptr + m, wk.eri_sph + m, ns_cd, ns_cd);
        }
        return wk.eri_sph;
    }
    if (cls_p == 6) {
        for (int m = 0; m < ns_cd; ++m) {
            c2s_f_vec(ket_ptr + m, wk.eri_sph + m, ns_cd, ns_cd);
        }
        return wk.eri_sph;
    }

    for (int m = 0; m < ns_cd; ++m) {
        const Vec* src = ket_ptr + m;
        switch (cls_p) {
        case 4: pair_hrr_vec_21(src, AB, wk.cart_pair, ns_cd); break;
        case 5: pair_hrr_vec_22(src, AB, wk.cart_pair, ns_cd); break;
        case 7: pair_hrr_vec_31(src, AB, wk.cart_pair, ns_cd); break;
        case 8: pair_hrr_vec_32(src, AB, wk.cart_pair, ns_cd); break;
        case 9: pair_hrr_vec_33(src, AB, wk.cart_pair, ns_cd); break;
        }
        pair_c2s_vec(cls_p, wk.cart_pair, wk.eri_sph + m, wk.c2s_tmp, ns_cd);
    }
    return wk.eri_sph;
}

#if JK_SIMD_WIDTH == 8

static inline void gather_dm_sub_vec(const double* __restrict__ dm, int nao,
                                     const int ao_r[8], const int ao_c[8],
                                     int dr, int dc, Vec* __restrict__ out_D,
                                     bool dm_sym) {
    // When D is symmetric (hermi == 1) and dr > dc, gather dc contiguous rows of length dr
    // from D[ao_c + c, ao_r + 0..dr-1] instead of dr strided rows of length dc.
    // For dc == 1, dr in {3,5,7}, this replaces dr vgatherdpd (24..56 cache lines) with 8 loads (8 cache lines).
    if (dm_sym && dr > dc) {
        const __mmask8 mask_r = __mmask8((1u << dr) - 1u);
        const double* q0 = dm + size_t(ao_c[0]) * nao + ao_r[0];
        const double* q1 = dm + size_t(ao_c[1]) * nao + ao_r[1];
        const double* q2 = dm + size_t(ao_c[2]) * nao + ao_r[2];
        const double* q3 = dm + size_t(ao_c[3]) * nao + ao_r[3];
        const double* q4 = dm + size_t(ao_c[4]) * nao + ao_r[4];
        const double* q5 = dm + size_t(ao_c[5]) * nao + ao_r[5];
        const double* q6 = dm + size_t(ao_c[6]) * nao + ao_r[6];
        const double* q7 = dm + size_t(ao_c[7]) * nao + ao_r[7];
        if (dc == 1) {
            __m512d v0 = _mm512_maskz_loadu_pd(mask_r, q0);
            __m512d v1 = _mm512_maskz_loadu_pd(mask_r, q1);
            __m512d v2 = _mm512_maskz_loadu_pd(mask_r, q2);
            __m512d v3 = _mm512_maskz_loadu_pd(mask_r, q3);
            __m512d v4 = _mm512_maskz_loadu_pd(mask_r, q4);
            __m512d v5 = _mm512_maskz_loadu_pd(mask_r, q5);
            __m512d v6 = _mm512_maskz_loadu_pd(mask_r, q6);
            __m512d v7 = _mm512_maskz_loadu_pd(mask_r, q7);
            v_transpose8x8(v0, v1, v2, v3, v4, v5, v6, v7);
            out_D[0] = v0; out_D[1] = v1; out_D[2] = v2;
            if (dr >= 5) { out_D[3] = v3; out_D[4] = v4; }
            if (dr >= 7) { out_D[5] = v5; out_D[6] = v6; }
            return;
        }
        for (int c = 0; c < dc; ++c) {
            __m512d v0 = _mm512_maskz_loadu_pd(mask_r, q0); q0 += nao;
            __m512d v1 = _mm512_maskz_loadu_pd(mask_r, q1); q1 += nao;
            __m512d v2 = _mm512_maskz_loadu_pd(mask_r, q2); q2 += nao;
            __m512d v3 = _mm512_maskz_loadu_pd(mask_r, q3); q3 += nao;
            __m512d v4 = _mm512_maskz_loadu_pd(mask_r, q4); q4 += nao;
            __m512d v5 = _mm512_maskz_loadu_pd(mask_r, q5); q5 += nao;
            __m512d v6 = _mm512_maskz_loadu_pd(mask_r, q6); q6 += nao;
            __m512d v7 = _mm512_maskz_loadu_pd(mask_r, q7); q7 += nao;
            v_transpose8x8(v0, v1, v2, v3, v4, v5, v6, v7);
            out_D[0 * dc + c] = v0; out_D[1 * dc + c] = v1; out_D[2 * dc + c] = v2;
            if (dr >= 5) { out_D[3 * dc + c] = v3; out_D[4 * dc + c] = v4; }
            if (dr >= 7) { out_D[5 * dc + c] = v5; out_D[6 * dc + c] = v6; }
        }
        return;
    }
    if (dc == 1) {
        const bool same_r = (((ao_r[0] ^ ao_r[1]) | (ao_r[0] ^ ao_r[2]) |
                              (ao_r[0] ^ ao_r[3]) | (ao_r[0] ^ ao_r[4]) |
                              (ao_r[0] ^ ao_r[5]) | (ao_r[0] ^ ao_r[6]) |
                              (ao_r[0] ^ ao_r[7])) == 0);
        if (same_r) {
            const __m256i v_c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ao_c));
            const double* row = dm + size_t(ao_r[0]) * nao;
            for (int r = 0; r < dr; ++r, row += nao) {
                out_D[r] = _mm512_i32gather_pd(v_c, row, 8);
            }
            return;
        }
        if (size_t(nao) * size_t(nao) < 2000000000ULL) {
            int off[8] = {
                ao_r[0] * nao + ao_c[0], ao_r[1] * nao + ao_c[1],
                ao_r[2] * nao + ao_c[2], ao_r[3] * nao + ao_c[3],
                ao_r[4] * nao + ao_c[4], ao_r[5] * nao + ao_c[5],
                ao_r[6] * nao + ao_c[6], ao_r[7] * nao + ao_c[7]
            };
            __m256i v_off = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(off));
            __m256i v_nao = _mm256_set1_epi32(nao);
            for (int r = 0; r < dr; ++r) {
                out_D[r] = _mm512_i32gather_pd(v_off, dm, 8);
                v_off = _mm256_add_epi32(v_off, v_nao);
            }
            return;
        }
    }
    const __mmask8 mask = __mmask8((1u << dc) - 1u);
    const double* p0 = dm + size_t(ao_r[0]) * nao + ao_c[0];
    const double* p1 = dm + size_t(ao_r[1]) * nao + ao_c[1];
    const double* p2 = dm + size_t(ao_r[2]) * nao + ao_c[2];
    const double* p3 = dm + size_t(ao_r[3]) * nao + ao_c[3];
    const double* p4 = dm + size_t(ao_r[4]) * nao + ao_c[4];
    const double* p5 = dm + size_t(ao_r[5]) * nao + ao_c[5];
    const double* p6 = dm + size_t(ao_r[6]) * nao + ao_c[6];
    const double* p7 = dm + size_t(ao_r[7]) * nao + ao_c[7];
    for (int r = 0; r < dr; ++r) {
        __m512d v0 = _mm512_maskz_loadu_pd(mask, p0); p0 += nao;
        __m512d v1 = _mm512_maskz_loadu_pd(mask, p1); p1 += nao;
        __m512d v2 = _mm512_maskz_loadu_pd(mask, p2); p2 += nao;
        __m512d v3 = _mm512_maskz_loadu_pd(mask, p3); p3 += nao;
        __m512d v4 = _mm512_maskz_loadu_pd(mask, p4); p4 += nao;
        __m512d v5 = _mm512_maskz_loadu_pd(mask, p5); p5 += nao;
        __m512d v6 = _mm512_maskz_loadu_pd(mask, p6); p6 += nao;
        __m512d v7 = _mm512_maskz_loadu_pd(mask, p7); p7 += nao;
        v_transpose8x8(v0, v1, v2, v3, v4, v5, v6, v7);
        Vec* dst = out_D + r * dc;
        dst[0] = v0;
        if (dc >= 3) { dst[1] = v1; dst[2] = v2; }
        if (dc >= 5) { dst[3] = v3; dst[4] = v4; }
        if (dc >= 7) { dst[5] = v5; dst[6] = v6; }
    }
}

static inline void accum3_exact_512(double* __restrict__ dst, __m512d acc) {
    __m128d lo = _mm512_castpd512_pd128(acc);
    __m128d hi = _mm512_extractf64x2_pd(acc, 1);
    _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), lo));
    _mm_store_sd(dst + 2, _mm_add_sd(_mm_load_sd(dst + 2), hi));
}

static inline void accum5_exact_512(double* __restrict__ dst, __m512d acc) {
    __m256d lo = _mm512_castpd512_pd256(acc);
    __m128d hi = _mm512_extractf64x2_pd(acc, 2);
    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), lo));
    _mm_store_sd(dst + 4, _mm_add_sd(_mm_load_sd(dst + 4), hi));
}

static inline void accum7_exact_512(double* __restrict__ dst, __m512d acc) {
    __m256d lo = _mm512_castpd512_pd256(acc);
    __m128d mid = _mm512_extractf64x2_pd(acc, 2);
    __m128d hi = _mm512_extractf64x2_pd(acc, 3);
    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), lo));
    _mm_storeu_pd(dst + 4, _mm_add_pd(_mm_loadu_pd(dst + 4), mid));
    _mm_store_sd(dst + 6, _mm_add_sd(_mm_load_sd(dst + 6), hi));
}

template <int DC>
static inline void accum_dc_exact_512(double* __restrict__ dst, __m512d acc) {
    if constexpr (DC == 3) accum3_exact_512(dst, acc);
    else if constexpr (DC == 5) accum5_exact_512(dst, acc);
    else accum7_exact_512(dst, acc);
}

template <int DC>
static inline void scatter_m_sub_dc_512(double* __restrict__ M, int nao, int cnt,
                                        const int ao_r[8], const int ao_c[8],
                                        int dr, const Vec* __restrict__ in_V) {
    double* run_ptr[8];
    uint8_t run_end[8];
    int n_runs = 0;
    {
        int cur_r = ao_r[0], cur_c = ao_c[0];
        run_ptr[0] = M + size_t(cur_r) * nao + cur_c;
        for (int l = 1; l < cnt; ++l) {
            if (ao_r[l] != cur_r || ao_c[l] != cur_c) {
                run_end[n_runs++] = uint8_t(l);
                cur_r = ao_r[l]; cur_c = ao_c[l];
                run_ptr[n_runs] = M + size_t(cur_r) * nao + cur_c;
            }
        }
        run_end[n_runs++] = uint8_t(cnt);
    }
    const __m512d zero = _mm512_setzero_pd();
    const bool no_coal = (n_runs == cnt);
    for (int r = 0; r < dr; ++r) {
        const __m512d* src = in_V + r * DC;
        __m512d v0 = src[0];
        __m512d v1 = (DC >= 3) ? src[1] : zero;
        __m512d v2 = (DC >= 3) ? src[2] : zero;
        __m512d v3 = (DC >= 5) ? src[3] : zero;
        __m512d v4 = (DC >= 5) ? src[4] : zero;
        __m512d v5 = (DC >= 7) ? src[5] : zero;
        __m512d v6 = (DC >= 7) ? src[6] : zero;
        __m512d v7 = zero;
        v_transpose8x8(v0, v1, v2, v3, v4, v5, v6, v7);
        __m512d lv[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
        if (no_coal) {
            for (int l = 0; l < cnt; ++l) {
                accum_dc_exact_512<DC>(run_ptr[l], lv[l]);
                run_ptr[l] += nao;
            }
        } else {
            int l = 0;
            for (int g = 0; g < n_runs; ++g) {
                __m512d acc = lv[l++];
                const int lend = run_end[g];
                while (l < lend) acc = _mm512_add_pd(acc, lv[l++]);
                accum_dc_exact_512<DC>(run_ptr[g], acc);
                run_ptr[g] += nao;
            }
        }
    }
}

static inline void scatter_m_sub_vec(double* __restrict__ M, int nao, int cnt,
                                     const int ao_r[8], const int ao_c[8],
                                     int dr, int dc, const Vec* __restrict__ in_V) {
    if (dc == 1) {
        double* ptrs[8];
        for (int l = 0; l < cnt; ++l) ptrs[l] = M + size_t(ao_r[l]) * nao + ao_c[l];
        alignas(64) double tmp[8];
        for (int r = 0; r < dr; ++r) {
            _mm512_store_pd(tmp, in_V[r]);
            for (int l = 0; l < cnt; ++l) {
                *(ptrs[l]) += tmp[l];
                ptrs[l] += nao;
            }
        }
        return;
    }
    if (dc == 3) scatter_m_sub_dc_512<3>(M, nao, cnt, ao_r, ao_c, dr, in_V);
    else if (dc == 5) scatter_m_sub_dc_512<5>(M, nao, cnt, ao_r, ao_c, dr, in_V);
    else scatter_m_sub_dc_512<7>(M, nao, cnt, ao_r, ao_c, dr, in_V);
}

#else // JK_SIMD_WIDTH == 4 (AVX2)

static inline __m256d load3_safe_256(const double* ptr) {
    __m128d lo = _mm_loadu_pd(ptr);
    __m128d hi = _mm_load_sd(ptr + 2);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
}

static inline void accum3_exact_256(double* __restrict__ dst, __m256d acc) {
    __m128d lo = _mm256_castpd256_pd128(acc);
    _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), lo));
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    dst[2] += _mm_cvtsd_f64(hi);
}

static inline void gather_dm_sub_vec(const double* __restrict__ dm, int nao,
                                     const int ao_r[4], const int ao_c[4],
                                     int dr, int dc, Vec* __restrict__ out_D,
                                     bool dm_sym) {
    if (dm_sym && dc == 1 && dr > 1) {
        const double* q0 = dm + size_t(ao_c[0]) * nao + ao_r[0];
        const double* q1 = dm + size_t(ao_c[1]) * nao + ao_r[1];
        const double* q2 = dm + size_t(ao_c[2]) * nao + ao_r[2];
        const double* q3 = dm + size_t(ao_c[3]) * nao + ao_r[3];
        if (dr == 3) {
            __m256d v0 = load3_safe_256(q0), v1 = load3_safe_256(q1);
            __m256d v2 = load3_safe_256(q2), v3 = load3_safe_256(q3);
            v_transpose4x4_256(v0, v1, v2, v3);
            out_D[0] = v0; out_D[1] = v1; out_D[2] = v2;
            return;
        }
        __m256d v0 = _mm256_loadu_pd(q0), v1 = _mm256_loadu_pd(q1);
        __m256d v2 = _mm256_loadu_pd(q2), v3 = _mm256_loadu_pd(q3);
        v_transpose4x4_256(v0, v1, v2, v3);
        out_D[0] = v0; out_D[1] = v1; out_D[2] = v2; out_D[3] = v3;
        if (dr == 5) {
            out_D[4] = _mm256_set_pd(q3[4], q2[4], q1[4], q0[4]);
        } else {
            __m256d u0 = load3_safe_256(q0 + 4), u1 = load3_safe_256(q1 + 4);
            __m256d u2 = load3_safe_256(q2 + 4), u3 = load3_safe_256(q3 + 4);
            v_transpose4x4_256(u0, u1, u2, u3);
            out_D[4] = u0; out_D[5] = u1; out_D[6] = u2;
        }
        return;
    }
    if (dc == 1) {
        const bool same_r = (((ao_r[0] ^ ao_r[1]) | (ao_r[0] ^ ao_r[2]) | (ao_r[0] ^ ao_r[3])) == 0);
        if (same_r) {
            const __m128i v_c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ao_c));
            const double* row = dm + size_t(ao_r[0]) * nao;
            for (int r = 0; r < dr; ++r, row += nao) {
                out_D[r] = _mm256_i32gather_pd(row, v_c, 8);
            }
            return;
        }
        if (size_t(nao) * size_t(nao) < 2000000000ULL) {
            int off[4] = {
                ao_r[0] * nao + ao_c[0], ao_r[1] * nao + ao_c[1],
                ao_r[2] * nao + ao_c[2], ao_r[3] * nao + ao_c[3]
            };
            __m128i v_off = _mm_loadu_si128(reinterpret_cast<const __m128i*>(off));
            __m128i v_nao = _mm_set1_epi32(nao);
            for (int r = 0; r < dr; ++r) {
                out_D[r] = _mm256_i32gather_pd(dm, v_off, 8);
                v_off = _mm_add_epi32(v_off, v_nao);
            }
        } else {
            for (int r = 0; r < dr; ++r) {
                out_D[r] = _mm256_set_pd(
                    dm[size_t(ao_r[3] + r) * nao + ao_c[3]],
                    dm[size_t(ao_r[2] + r) * nao + ao_c[2]],
                    dm[size_t(ao_r[1] + r) * nao + ao_c[1]],
                    dm[size_t(ao_r[0] + r) * nao + ao_c[0]]);
            }
        }
        return;
    }
    if (dc == 3) {
        for (int r = 0; r < dr; ++r) {
            __m256d v0 = load3_safe_256(dm + size_t(ao_r[0] + r) * nao + ao_c[0]);
            __m256d v1 = load3_safe_256(dm + size_t(ao_r[1] + r) * nao + ao_c[1]);
            __m256d v2 = load3_safe_256(dm + size_t(ao_r[2] + r) * nao + ao_c[2]);
            __m256d v3 = load3_safe_256(dm + size_t(ao_r[3] + r) * nao + ao_c[3]);
            v_transpose4x4_256(v0, v1, v2, v3);
            Vec* dst = out_D + r * 3;
            dst[0] = v0; dst[1] = v1; dst[2] = v2;
        }
        return;
    }
    // dc == 5 or dc == 7: first 4 cols + remaining (1 or 3) cols safely
    for (int r = 0; r < dr; ++r) {
        const double* p0 = dm + size_t(ao_r[0] + r) * nao + ao_c[0];
        const double* p1 = dm + size_t(ao_r[1] + r) * nao + ao_c[1];
        const double* p2 = dm + size_t(ao_r[2] + r) * nao + ao_c[2];
        const double* p3 = dm + size_t(ao_r[3] + r) * nao + ao_c[3];
        __m256d v0 = _mm256_loadu_pd(p0), v1 = _mm256_loadu_pd(p1);
        __m256d v2 = _mm256_loadu_pd(p2), v3 = _mm256_loadu_pd(p3);
        v_transpose4x4_256(v0, v1, v2, v3);
        Vec* dst = out_D + r * dc;
        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        if (dc == 5) {
            dst[4] = _mm256_set_pd(p3[4], p2[4], p1[4], p0[4]);
        } else {
            __m256d u0 = load3_safe_256(p0 + 4), u1 = load3_safe_256(p1 + 4);
            __m256d u2 = load3_safe_256(p2 + 4), u3 = load3_safe_256(p3 + 4);
            v_transpose4x4_256(u0, u1, u2, u3);
            dst[4] = u0; dst[5] = u1; dst[6] = u2;
        }
    }
}

static inline void scatter_m_sub_vec(double* __restrict__ M, int nao, int cnt,
                                     const int ao_r[4], const int ao_c[4],
                                     int dr, int dc, const Vec* __restrict__ in_V) {
    if (dc == 1) {
        alignas(32) double tmp[4];
        for (int r = 0; r < dr; ++r) {
            _mm256_store_pd(tmp, in_V[r]);
            for (int l = 0; l < cnt; ++l) M[size_t(ao_r[l] + r) * nao + ao_c[l]] += tmp[l];
        }
        return;
    }
    const __m256d zero = _mm256_setzero_pd();
    if (dc == 3) {
        for (int r = 0; r < dr; ++r) {
            const __m256d* src = in_V + r * 3;
            __m256d v0 = src[0], v1 = src[1], v2 = src[2], v3 = zero;
            v_transpose4x4_256(v0, v1, v2, v3);
            __m256d lv[4] = {v0, v1, v2, v3};
            __m256d acc = lv[0];
            int cur_r = ao_r[0], cur_c = ao_c[0];
            for (int l = 1; l < cnt; ++l) {
                if (ao_r[l] == cur_r && ao_c[l] == cur_c) {
                    acc = _mm256_add_pd(acc, lv[l]);
                } else {
                    accum3_exact_256(M + size_t(cur_r + r) * nao + cur_c, acc);
                    cur_r = ao_r[l]; cur_c = ao_c[l]; acc = lv[l];
                }
            }
            accum3_exact_256(M + size_t(cur_r + r) * nao + cur_c, acc);
        }
        return;
    }
    // dc == 5 or dc == 7 with consecutive-lane run coalescing
    double* run_ptr[4];
    uint8_t run_end[4];
    int n_runs = 0;
    {
        int cur_r = ao_r[0], cur_c = ao_c[0];
        run_ptr[0] = M + size_t(cur_r) * nao + cur_c;
        for (int l = 1; l < cnt; ++l) {
            if (ao_r[l] != cur_r || ao_c[l] != cur_c) {
                run_end[n_runs++] = uint8_t(l);
                cur_r = ao_r[l]; cur_c = ao_c[l];
                run_ptr[n_runs] = M + size_t(cur_r) * nao + cur_c;
            }
        }
        run_end[n_runs++] = uint8_t(cnt);
    }
    const bool no_coal = (n_runs == cnt);
    for (int r = 0; r < dr; ++r) {
        const __m256d* src = in_V + r * dc;
        __m256d v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
        v_transpose4x4_256(v0, v1, v2, v3);
        __m256d lv[4] = {v0, v1, v2, v3};
        if (dc == 5) {
            alignas(32) double tail4[4];
            _mm256_store_pd(tail4, src[4]);
            if (no_coal) {
                for (int l = 0; l < cnt; ++l) {
                    double* dst = run_ptr[l];
                    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), lv[l]));
                    dst[4] += tail4[l];
                    run_ptr[l] += nao;
                }
            } else {
                int l = 0;
                for (int g = 0; g < n_runs; ++g) {
                    __m256d acc = lv[l];
                    double tacc = tail4[l++];
                    const int lend = run_end[g];
                    while (l < lend) { acc = _mm256_add_pd(acc, lv[l]); tacc += tail4[l++]; }
                    double* dst = run_ptr[g];
                    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), acc));
                    dst[4] += tacc;
                    run_ptr[g] += nao;
                }
            }
        } else {
            __m256d u0 = src[4], u1 = src[5], u2 = src[6], u3 = zero;
            v_transpose4x4_256(u0, u1, u2, u3);
            __m256d uv[4] = {u0, u1, u2, u3};
            if (no_coal) {
                for (int l = 0; l < cnt; ++l) {
                    double* dst = run_ptr[l];
                    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), lv[l]));
                    accum3_exact_256(dst + 4, uv[l]);
                    run_ptr[l] += nao;
                }
            } else {
                int l = 0;
                for (int g = 0; g < n_runs; ++g) {
                    __m256d acc_lo = lv[l], acc_hi = uv[l++];
                    const int lend = run_end[g];
                    while (l < lend) { acc_lo = _mm256_add_pd(acc_lo, lv[l]); acc_hi = _mm256_add_pd(acc_hi, uv[l++]); }
                    double* dst = run_ptr[g];
                    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), acc_lo));
                    accum3_exact_256(dst + 4, acc_hi);
                    run_ptr[g] += nao;
                }
            }
        }
    }
}

#endif // JK_SIMD_WIDTH

template <int DD>
static inline void contract_k4_dd(int da, int db, int dc,
                                  const Vec* __restrict__ eri_sph,
                                  const Vec* __restrict__ D_bc,
                                  const Vec* __restrict__ D_bd,
                                  const Vec* __restrict__ D_ac,
                                  const Vec* __restrict__ D_ad,
                                  Vec* __restrict__ V_ad,
                                  Vec* __restrict__ V_ac,
                                  Vec* __restrict__ V_bd,
                                  Vec* __restrict__ V_bc) {
    const Vec zero = v_zero();
    int idx = 0;
    for (int a = 0; a < da; ++a) {
        const bool first_a = (a == 0);
        Vec vad[DD];
        for (int d = 0; d < DD; ++d) vad[d] = zero;
        const Vec* __restrict__ dad_ptr = D_ad + a * DD;
#if JK_SIMD_WIDTH == 8
        Vec dad[DD];
        for (int d = 0; d < DD; ++d) dad[d] = dad_ptr[d];
#else
        const Vec* __restrict__ dad = dad_ptr;
#endif
        const Vec* __restrict__ D_ac_a = D_ac + a * dc;
        Vec* __restrict__ V_ac_a = V_ac + a * dc;

        for (int b = 0; b < db; ++b) {
            const bool first_b = (b == 0);
            Vec vbd[DD];
            if (first_a) {
                for (int d = 0; d < DD; ++d) vbd[d] = zero;
            } else {
                for (int d = 0; d < DD; ++d) vbd[d] = V_bd[b * DD + d];
            }
            const Vec* __restrict__ dbd_ptr = D_bd + b * DD;
#if JK_SIMD_WIDTH == 8
            Vec dbd[DD];
            for (int d = 0; d < DD; ++d) dbd[d] = dbd_ptr[d];
#else
            const Vec* __restrict__ dbd = dbd_ptr;
#endif
            const Vec* __restrict__ D_bc_b = D_bc + b * dc;
            Vec* __restrict__ V_bc_b = V_bc + b * dc;

            for (int c = 0; c < dc; ++c) {
                const Vec dbc = D_bc_b[c];
                const Vec dac = D_ac_a[c];
                Vec vac = first_b ? zero : V_ac_a[c];
                Vec vbc = first_a ? zero : V_bc_b[c];
                for (int d = 0; d < DD; ++d, ++idx) {
                    const Vec iv = eri_sph[idx];
                    vad[d] = v_fmadd(iv, dbc, vad[d]);
                    vbd[d] = v_fmadd(iv, dac, vbd[d]);
                    vac = v_fmadd(iv, dbd[d], vac);
                    vbc = v_fmadd(iv, dad[d], vbc);
                }
                V_ac_a[c] = vac;
                V_bc_b[c] = vbc;
            }
            for (int d = 0; d < DD; ++d) V_bd[b * DD + d] = vbd[d];
        }
        for (int d = 0; d < DD; ++d) V_ad[a * DD + d] = vad[d];
    }
}

template <int DD>
static inline void contract_k1_dd(int da, int db, int dc,
                                  const Vec* __restrict__ eri_sph,
                                  const Vec* __restrict__ D_bc,
                                  Vec* __restrict__ V_ad) {
    const Vec zero = v_zero();
    const Vec v4 = v_set1(4.0);
    int idx = 0;
    for (int a = 0; a < da; ++a) {
        Vec vad[DD];
        for (int d = 0; d < DD; ++d) vad[d] = zero;
        for (int b = 0; b < db; ++b) {
            const Vec* __restrict__ D_bc_b = D_bc + b * dc;
            for (int c = 0; c < dc; ++c) {
                const Vec dbc = D_bc_b[c];
                for (int d = 0; d < DD; ++d, ++idx) {
                    vad[d] = v_fmadd(eri_sph[idx], dbc, vad[d]);
                }
            }
        }
        for (int d = 0; d < DD; ++d) V_ad[a * DD + d] = v_mul(v4, vad[d]);
    }
}

template <int DD>
static inline void contract_k2_ab_dd(int da, int db, int dc,
                                     const Vec* __restrict__ eri_sph,
                                     const Vec* __restrict__ D_bc,
                                     const Vec* __restrict__ D_bd,
                                     Vec* __restrict__ V_ad,
                                     Vec* __restrict__ V_ac) {
    const Vec zero = v_zero();
    const Vec v2 = v_set1(2.0);
    int idx = 0;
    for (int a = 0; a < da; ++a) {
        Vec vad[DD];
        for (int d = 0; d < DD; ++d) vad[d] = zero;
        Vec* __restrict__ V_ac_a = V_ac + a * dc;
        for (int b = 0; b < db; ++b) {
            const bool first_b = (b == 0);
            const Vec* __restrict__ dbd = D_bd + b * DD;
            const Vec* __restrict__ D_bc_b = D_bc + b * dc;
            for (int c = 0; c < dc; ++c) {
                const Vec dbc = D_bc_b[c];
                Vec vac = first_b ? zero : V_ac_a[c];
                for (int d = 0; d < DD; ++d, ++idx) {
                    const Vec iv = eri_sph[idx];
                    vad[d] = v_fmadd(iv, dbc, vad[d]);
                    vac = v_fmadd(iv, dbd[d], vac);
                }
                V_ac_a[c] = vac;
            }
        }
        for (int d = 0; d < DD; ++d) V_ad[a * DD + d] = v_mul(v2, vad[d]);
        for (int c = 0; c < dc; ++c) V_ac_a[c] = v_mul(v2, V_ac_a[c]);
    }
}

template <int DD>
static inline void contract_k2_cd_dd(int da, int db, int dc,
                                     const Vec* __restrict__ eri_sph,
                                     const Vec* __restrict__ D_bc,
                                     const Vec* __restrict__ D_ac,
                                     Vec* __restrict__ V_ad,
                                     Vec* __restrict__ V_bd) {
    const Vec zero = v_zero();
    const Vec v2 = v_set1(2.0);
    int idx = 0;
    for (int a = 0; a < da; ++a) {
        const bool first_a = (a == 0);
        Vec vad[DD];
        for (int d = 0; d < DD; ++d) vad[d] = zero;
        const Vec* __restrict__ D_ac_a = D_ac + a * dc;
        for (int b = 0; b < db; ++b) {
            Vec vbd[DD];
            if (first_a) {
                for (int d = 0; d < DD; ++d) vbd[d] = zero;
            } else {
                for (int d = 0; d < DD; ++d) vbd[d] = V_bd[b * DD + d];
            }
            const Vec* __restrict__ D_bc_b = D_bc + b * dc;
            for (int c = 0; c < dc; ++c) {
                const Vec dbc = D_bc_b[c];
                const Vec dac = D_ac_a[c];
                for (int d = 0; d < DD; ++d, ++idx) {
                    const Vec iv = eri_sph[idx];
                    vad[d] = v_fmadd(iv, dbc, vad[d]);
                    vbd[d] = v_fmadd(iv, dac, vbd[d]);
                }
            }
            for (int d = 0; d < DD; ++d) V_bd[b * DD + d] = vbd[d];
        }
        for (int d = 0; d < DD; ++d) V_ad[a * DD + d] = v_mul(v2, vad[d]);
    }
    for (int i = 0; i < db * DD; ++i) V_bd[i] = v_mul(v2, V_bd[i]);
}

// Shared by single quartets and SIMD batches. The batches already
// include symmetry factors in the integrals.
template<int DA, int DB, int DC, typename Load>
static inline __attribute__((always_inline)) void contract_lane(
        int ao_a, int ao_b, int c, int d, Load load,
        const double* __restrict__ dm, double* __restrict__ M, int nao) {
    const size_t a0 = size_t(ao_a)*nao, b0 = size_t(ao_b)*nao;
    double bd[DB] = {}, bc[DB][DC] = {};
    #pragma GCC unroll 7
    for (int i = 0; i < DA; ++i) {
        const size_t a = a0 + size_t(i)*nao;
        double ad = 0., ac[DC] = {};
        #pragma GCC unroll 3
        for (int j = 0; j < DB; ++j) {
            const size_t b = b0 + size_t(j)*nao;
            #pragma GCC unroll 5
            for (int k = 0; k < DC; ++k) {
                const double v = load((i*DB+j)*DC+k);
                ad += v*dm[b+c+k];
                ac[k] += v*dm[b+d];
                bd[j] += v*dm[a+c+k];
                bc[j][k] += v*dm[a+d];
            }
        }
        M[a+d] += ad;
        for (int k = 0; k < DC; ++k) M[a+c+k] += ac[k];
    }
    for (int j = 0; j < DB; ++j) {
        const size_t b = b0 + size_t(j)*nao;
        M[b+d] += bd[j];
        for (int k = 0; k < DC; ++k) M[b+c+k] += bc[j][k];
    }
}

// For small integrals with one s ket, update all four destinations from
// one lane at a time. The symmetry factors are already in the integrals.
template<int DA, int DB, int DC>
static inline void contract_small(int cnt, const int* ao_a, const int* ao_b,
                                  const int* ao_c, const int* ao_d, const Vec* eri,
                                  const double* __restrict__ dm, double* __restrict__ M, int nao) {
    for (int l = 0; l < cnt; ++l) {
        auto load = [&](int i) { return eri[i][l]; };
        contract_lane<DA,DB,DC>(ao_a[l], ao_b[l], ao_c[l], ao_d[l], load, dm, M, nao);
    }
}

static inline void contract_k4_vec(int cid,
                                   int cnt,
                                   const int ao_a[kSimdW], const int ao_b[kSimdW],
                                   const int ao_c[kSimdW], const int ao_d[kSimdW],
                                   const Vec* __restrict__ eri_sph,
                                   const double* __restrict__ dm,
                                   double* __restrict__ M, int nao,
                                   PostVrrWork& wk, bool dm_sym) {
    // Use the canonical quartet ID (jk::kClassL) already known by the caller.
    switch (cid) {
    case  0: return contract_small<1,1,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  1: return contract_small<3,1,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  2: return contract_small<3,1,3>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  3: return contract_small<3,3,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  4: return contract_small<3,3,3>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  6: return contract_small<5,1,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  7: return contract_small<5,1,3>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case  9: return contract_small<5,1,5>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 10: return contract_small<5,3,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 11: return contract_small<5,3,3>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 15: return contract_small<5,5,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 21: return contract_small<7,1,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 22: return contract_small<7,1,3>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 24: return contract_small<7,1,5>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 27: return contract_small<7,1,7>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 28: return contract_small<7,3,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 36: return contract_small<7,5,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    case 45: return contract_small<7,7,1>(cnt, ao_a, ao_b, ao_c, ao_d, eri_sph, dm, M, nao);
    }

    const auto* cls = jk::kClassL[cid];
    const int da = jk::nsph(cls[0]), db = jk::nsph(cls[1]);
    const int dc = jk::nsph(cls[2]), dd = jk::nsph(cls[3]);
    int diff_ab = 0, diff_cd = 0;
    for (int l = 0; l < cnt; ++l) {
        diff_ab |= (ao_a[l] ^ ao_b[l]);
        diff_cd |= (ao_c[l] ^ ao_d[l]);
    }

    Vec* __restrict__ D_bc = wk.D_bc;
    Vec* __restrict__ D_bd = wk.D_bd;
    Vec* __restrict__ D_ac = wk.D_ac;
    Vec* __restrict__ D_ad = wk.D_ad;
    Vec* __restrict__ V_ad = wk.V_ad;
    Vec* __restrict__ V_ac = wk.V_ac;
    Vec* __restrict__ V_bd = wk.V_bd;
    Vec* __restrict__ V_bc = wk.V_bc;

    if (diff_ab == 0 && diff_cd == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        switch (dd) {
            case 1: contract_k1_dd<1>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 3: contract_k1_dd<3>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 5: contract_k1_dd<5>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 7: contract_k1_dd<7>(da, db, dc, eri_sph, D_bc, V_ad); break;
            default: break;
        }
        scatter_m_sub_vec(M, nao, cnt, ao_a, ao_d, da, dd, V_ad);
        return;
    }
    if (diff_ab == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        gather_dm_sub_vec(dm, nao, ao_b, ao_d, db, dd, D_bd, dm_sym);
        switch (dd) {
            case 1: contract_k2_ab_dd<1>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 3: contract_k2_ab_dd<3>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 5: contract_k2_ab_dd<5>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 7: contract_k2_ab_dd<7>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            default: break;
        }
        scatter_m_sub_vec(M, nao, cnt, ao_a, ao_d, da, dd, V_ad);
        scatter_m_sub_vec(M, nao, cnt, ao_a, ao_c, da, dc, V_ac);
        return;
    }
    if (diff_cd == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        gather_dm_sub_vec(dm, nao, ao_a, ao_c, da, dc, D_ac, dm_sym);
        switch (dd) {
            case 1: contract_k2_cd_dd<1>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 3: contract_k2_cd_dd<3>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 5: contract_k2_cd_dd<5>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 7: contract_k2_cd_dd<7>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            default: break;
        }
        scatter_m_sub_vec(M, nao, cnt, ao_a, ao_d, da, dd, V_ad);
        scatter_m_sub_vec(M, nao, cnt, ao_b, ao_d, db, dd, V_bd);
        return;
    }

    gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_b, ao_d, db, dd, D_bd, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_a, ao_c, da, dc, D_ac, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_a, ao_d, da, dd, D_ad, dm_sym);

    switch (dd) {
        case 1: contract_k4_dd<1>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 3: contract_k4_dd<3>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 5: contract_k4_dd<5>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 7: contract_k4_dd<7>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        default: break;
    }

    scatter_m_sub_vec(M, nao, cnt, ao_a, ao_d, da, dd, V_ad);
    scatter_m_sub_vec(M, nao, cnt, ao_a, ao_c, da, dc, V_ac);
    scatter_m_sub_vec(M, nao, cnt, ao_b, ao_d, db, dd, V_bd);
    scatter_m_sub_vec(M, nao, cnt, ao_b, ao_c, db, dc, V_bc);
}

__attribute__((noinline)) static void scatter_block_tiled(KTileCache& cache, int h, int r0, int c0,
                                                          int dr, int dc, const double* __restrict__ blk) {
    constexpr int tile_size = KTileCache::kTile;
    const int rr = r0 % tile_size, cc = c0 % tile_size;
    if (__builtin_expect(rr + dr <= tile_size && cc + dc <= tile_size, 1)) {
        double* __restrict__ tile = cache.get_tile(h, r0 / tile_size, c0 / tile_size) + (rr * tile_size) + cc;
        for (int r = 0; r < dr; ++r) {
            double* dst = tile + (r * tile_size);
            const double* src = blk + r * dc;
            for (int c = 0; c < dc; ++c) dst[c] += src[c];
        }
        return;
    }
    // A high angular momentum block can span three tiles in either axis.
    for (int i = 0; i < dr;) {
        const int ri = (r0+i) % tile_size;
        const int nr = std::min(dr-i, tile_size-ri);
        for (int j = 0; j < dc;) {
            const int cj = (c0+j) % tile_size;
            const int nc = std::min(dc-j, tile_size-cj);
            double* tile = cache.get_tile(h, (r0+i) / tile_size, (c0+j) / tile_size);
            for (int r = 0; r < nr; ++r) {
                double* dst = tile + (ri+r)*tile_size + cj;
                const double* src = blk + (i+r)*dc + j;
                for (int c = 0; c < nc; ++c) dst[c] += src[c];
            }
            j += nc;
        }
        i += nr;
    }
}

__attribute__((noinline)) static void scatter_m_sub_vec_tiled(KTileCache& cache, int h, int cnt,
                                                              const int ao_r[kSimdW], const int ao_c[kSimdW],
                                                              int dr, int dc,
                                                              const Vec* __restrict__ in_V) {
    if (dr == 1 && dc == 1) {
        alignas(64) double vals[kSimdW];
        v_storeu(vals, in_V[0]);
        for (int l = 0; l < cnt; ++l) {
            cache.add_val(h, ao_r[l], ao_c[l], vals[l]);
        }
        return;
    }
    constexpr int kStr = 56;
    alignas(64) double lane_buf[kSimdW * kStr];
    v_unpack_lanes(in_V, lane_buf, kStr, dr * dc);
    for (int l = 0; l < cnt; ++l) {
        scatter_block_tiled(cache, h, ao_r[l], ao_c[l], dr, dc, lane_buf + l * kStr);
    }
}

__attribute__((noinline)) static void contract_k4_vec_tiled(int da, int db, int dc, int dd,
                                                            int cnt,
                                                            const int ao_a[kSimdW], const int ao_b[kSimdW],
                                                            const int ao_c[kSimdW], const int ao_d[kSimdW],
                                                            const Vec* __restrict__ eri_sph,
                                                            const double* __restrict__ dm,
                                                            KTileCache& cache, int h, int nao,
                                                            PostVrrWork& wk, bool dm_sym) {
    if (da == 1 && db == 1 && dc == 1 && dd == 1) {
        alignas(64) double iv[kSimdW];
        v_storeu(iv, eri_sph[0]);
        for (int l = 0; l < cnt; ++l) {
            const double v = iv[l];
            const int a = ao_a[l], b = ao_b[l], c = ao_c[l], d = ao_d[l];
            cache.add_val(h, a, d, v * dm[size_t(b) * nao + c]);
            cache.add_val(h, a, c, v * dm[size_t(b) * nao + d]);
            cache.add_val(h, b, d, v * dm[size_t(a) * nao + c]);
            cache.add_val(h, b, c, v * dm[size_t(a) * nao + d]);
        }
        return;
    }

    int diff_ab = 0, diff_cd = 0;
    for (int l = 0; l < cnt; ++l) {
        diff_ab |= (ao_a[l] ^ ao_b[l]);
        diff_cd |= (ao_c[l] ^ ao_d[l]);
    }

    Vec* __restrict__ D_bc = wk.D_bc;
    Vec* __restrict__ D_bd = wk.D_bd;
    Vec* __restrict__ D_ac = wk.D_ac;
    Vec* __restrict__ D_ad = wk.D_ad;
    Vec* __restrict__ V_ad = wk.V_ad;
    Vec* __restrict__ V_ac = wk.V_ac;
    Vec* __restrict__ V_bd = wk.V_bd;
    Vec* __restrict__ V_bc = wk.V_bc;

    if (diff_ab == 0 && diff_cd == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        switch (dd) {
            case 1: contract_k1_dd<1>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 3: contract_k1_dd<3>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 5: contract_k1_dd<5>(da, db, dc, eri_sph, D_bc, V_ad); break;
            case 7: contract_k1_dd<7>(da, db, dc, eri_sph, D_bc, V_ad); break;
            default: break;
        }
        scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_d, da, dd, V_ad);
        return;
    }
    if (diff_ab == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        gather_dm_sub_vec(dm, nao, ao_b, ao_d, db, dd, D_bd, dm_sym);
        switch (dd) {
            case 1: contract_k2_ab_dd<1>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 3: contract_k2_ab_dd<3>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 5: contract_k2_ab_dd<5>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            case 7: contract_k2_ab_dd<7>(da, db, dc, eri_sph, D_bc, D_bd, V_ad, V_ac); break;
            default: break;
        }
        scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_d, da, dd, V_ad);
        scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_c, da, dc, V_ac);
        return;
    }
    if (diff_cd == 0) {
        gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
        gather_dm_sub_vec(dm, nao, ao_a, ao_c, da, dc, D_ac, dm_sym);
        switch (dd) {
            case 1: contract_k2_cd_dd<1>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 3: contract_k2_cd_dd<3>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 5: contract_k2_cd_dd<5>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            case 7: contract_k2_cd_dd<7>(da, db, dc, eri_sph, D_bc, D_ac, V_ad, V_bd); break;
            default: break;
        }
        scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_d, da, dd, V_ad);
        scatter_m_sub_vec_tiled(cache, h, cnt, ao_b, ao_d, db, dd, V_bd);
        return;
    }

    gather_dm_sub_vec(dm, nao, ao_b, ao_c, db, dc, D_bc, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_b, ao_d, db, dd, D_bd, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_a, ao_c, da, dc, D_ac, dm_sym);
    gather_dm_sub_vec(dm, nao, ao_a, ao_d, da, dd, D_ad, dm_sym);

    switch (dd) {
        case 1: contract_k4_dd<1>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 3: contract_k4_dd<3>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 5: contract_k4_dd<5>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        case 7: contract_k4_dd<7>(da, db, dc, eri_sph, D_bc, D_bd, D_ac, D_ad, V_ad, V_ac, V_bd, V_bc); break;
        default: break;
    }

    scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_d, da, dd, V_ad);
    scatter_m_sub_vec_tiled(cache, h, cnt, ao_a, ao_c, da, dc, V_ac);
    scatter_m_sub_vec_tiled(cache, h, cnt, ao_b, ao_d, db, dd, V_bd);
    scatter_m_sub_vec_tiled(cache, h, cnt, ao_b, ao_c, db, dc, V_bc);
}
