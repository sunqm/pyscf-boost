// Parameterized SIMD Rys engine for high angular momentum (4 <= l <= 6, g/h/i).
// Uses W-wide SIMD 1D Rys VRR + CSR (ey, ez)-factored [e,0|f,0] 3D assembly
// + zero-allocation vectorized 3D pair HRR and flat-table solid-harmonic C2S.
// Included inside namespace jk_avx2 (JK_SIMD_WIDTH == 4) or jk_avx512 (JK_SIMD_WIDTH == 8).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
#include "jk_data.h"
#include "special_simd.h"

#if JK_SIMD_WIDTH == 4
namespace jk_avx2 {
#else
namespace jk_avx512 {
#endif

struct HighLQ1Item {
    double p, q, h2p, h2q, g;
    double pa[3], qc[3], pq[3], ab[3], cd[3];
    int32_t si, sj, sk, sl;
    uint8_t diag_abcd;
};

struct HighLQ1Bucket {
    uint16_t key = 0;
    int count = 0;
    HighLQ1Item items[kSimdW];
};

struct HighLScratch {
    std::vector<Vec> vrr_1d;         // [3 * (LAB+1) * (LCD+1) * Nr]
    std::vector<Vec> I1d_vec;        // [3 * sa * sb * sc * sd * Nr] (for 1D-HRR two-center lb/ld>=3)
    std::vector<Vec> h1_vec;         // [(LAB+1) * (lb+1) * (LCD+1)]
    std::vector<Vec> row_vec;        // [ncd_pad]
    std::vector<Vec> e0f0_vec;       // [ne * nf]
    std::vector<double> e0f0_dbl;    // [ne * nf] or [nab * ncd]
    std::vector<double> stage_e0f0;  // [M_ket * (ne * nf or nab * ncd_pad)]
    std::vector<double> blocks_buf;  // [M_bra * M_ket * (ne*nf or nab*nscd or nsph_q)]
    std::vector<double> row_lanes;   // [kSimdW * max(nf_pad, ncd_pad)]
    std::vector<double> hrr_b0;      // ping-pong buffer 0 for 3D HRR
    std::vector<double> hrr_b1;      // ping-pong buffer 1 for 3D HRR
    std::vector<double> work_a;      // intermediate [nab*nf] or [nsab*nf] or [ncd*nsab]
    std::vector<double> work_b;      // intermediate [nf*nsab] or [nscd*nsab] or [nsab*nscd]
    std::vector<double> canon_sph;   // [nsab * nscd] or [nab * ncd]
    std::vector<std::pair<int, int>> surv;

    // Batched independent m==1 high-L quartets keyed by canonical (la, lb, lc, ld)
    std::vector<int16_t> q1_key_to_slot;
    std::vector<HighLQ1Bucket> q1_buckets;
    std::vector<int> q1_nonempty;
    std::vector<double> q1_lanes;
};

static inline void hl_scale_pd(double* __restrict__ dst, const double* __restrict__ src,
                               double w, int n) {
    int i = 0;
#if JK_SIMD_WIDTH == 8
    if (n >= 8) {
        const __m512d zw = _mm512_set1_pd(w);
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(dst + i, _mm512_mul_pd(zw, _mm512_loadu_pd(src + i)));
    }
#endif
    if (i + 4 <= n) {
        const __m256d vw = _mm256_set1_pd(w);
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_mul_pd(vw, _mm256_loadu_pd(src + i)));
    }
    for (; i < n; ++i) dst[i] = w * src[i];
}

static inline void hl_axpy_pd(double* __restrict__ dst, const double* __restrict__ src,
                              double w, int n) {
    int i = 0;
#if JK_SIMD_WIDTH == 8
    if (n >= 8) {
        const __m512d zw = _mm512_set1_pd(w);
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(dst + i, _mm512_fmadd_pd(zw, _mm512_loadu_pd(src + i), _mm512_loadu_pd(dst + i)));
    }
#endif
    if (i + 4 <= n) {
        const __m256d vw = _mm256_set1_pd(w);
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(vw, _mm256_loadu_pd(src + i), _mm256_loadu_pd(dst + i)));
    }
    for (; i < n; ++i) dst[i] = std::fma(w, src[i], dst[i]);
}

template <bool ZeroInit>
static inline void hl_fma4_pd(double* __restrict__ dst,
                              const double* __restrict__ l0, const double* __restrict__ l1,
                              const double* __restrict__ l2, const double* __restrict__ l3,
                              double w0, double w1, double w2, double w3, int n) {
    int i = 0;
#if JK_SIMD_WIDTH == 8
    if (n >= 8) {
        const __m512d z0 = _mm512_set1_pd(w0), z1 = _mm512_set1_pd(w1);
        const __m512d z2 = _mm512_set1_pd(w2), z3 = _mm512_set1_pd(w3);
        for (; i + 8 <= n; i += 8) {
            __m512d acc = ZeroInit
                          ? _mm512_mul_pd(z0, _mm512_loadu_pd(l0 + i))
                          : _mm512_fmadd_pd(z0, _mm512_loadu_pd(l0 + i), _mm512_loadu_pd(dst + i));
            acc = _mm512_fmadd_pd(z1, _mm512_loadu_pd(l1 + i), acc);
            acc = _mm512_fmadd_pd(z2, _mm512_loadu_pd(l2 + i), acc);
            acc = _mm512_fmadd_pd(z3, _mm512_loadu_pd(l3 + i), acc);
            _mm512_storeu_pd(dst + i, acc);
        }
    }
#endif
    if (i + 4 <= n) {
        const __m256d v0 = _mm256_set1_pd(w0), v1 = _mm256_set1_pd(w1);
        const __m256d v2 = _mm256_set1_pd(w2), v3 = _mm256_set1_pd(w3);
        for (; i + 4 <= n; i += 4) {
            __m256d acc = ZeroInit
                          ? _mm256_mul_pd(v0, _mm256_loadu_pd(l0 + i))
                          : _mm256_fmadd_pd(v0, _mm256_loadu_pd(l0 + i), _mm256_loadu_pd(dst + i));
            acc = _mm256_fmadd_pd(v1, _mm256_loadu_pd(l1 + i), acc);
            acc = _mm256_fmadd_pd(v2, _mm256_loadu_pd(l2 + i), acc);
            acc = _mm256_fmadd_pd(v3, _mm256_loadu_pd(l3 + i), acc);
            _mm256_storeu_pd(dst + i, acc);
        }
    }
    for (; i < n; ++i) {
        double acc = ZeroInit ? (w0 * l0[i]) : std::fma(w0, l0[i], dst[i]);
        acc = std::fma(w1, l1[i], acc);
        acc = std::fma(w2, l2[i], acc);
        acc = std::fma(w3, l3[i], acc);
        dst[i] = acc;
    }
}

#if JK_SIMD_WIDTH == 8
template <bool ZeroInit>
static inline void hl_fma8_pd(double* __restrict__ dst,
                              const double* __restrict__ l0, const double* __restrict__ l1,
                              const double* __restrict__ l2, const double* __restrict__ l3,
                              const double* __restrict__ l4, const double* __restrict__ l5,
                              const double* __restrict__ l6, const double* __restrict__ l7,
                              double w0, double w1, double w2, double w3,
                              double w4, double w5, double w6, double w7, int n) {
    int i = 0;
    if (n >= 8) {
        const __m512d z0 = _mm512_set1_pd(w0), z1 = _mm512_set1_pd(w1);
        const __m512d z2 = _mm512_set1_pd(w2), z3 = _mm512_set1_pd(w3);
        const __m512d z4 = _mm512_set1_pd(w4), z5 = _mm512_set1_pd(w5);
        const __m512d z6 = _mm512_set1_pd(w6), z7 = _mm512_set1_pd(w7);
        for (; i + 8 <= n; i += 8) {
            __m512d acc = ZeroInit
                          ? _mm512_mul_pd(z0, _mm512_loadu_pd(l0 + i))
                          : _mm512_fmadd_pd(z0, _mm512_loadu_pd(l0 + i), _mm512_loadu_pd(dst + i));
            acc = _mm512_fmadd_pd(z1, _mm512_loadu_pd(l1 + i), acc);
            acc = _mm512_fmadd_pd(z2, _mm512_loadu_pd(l2 + i), acc);
            acc = _mm512_fmadd_pd(z3, _mm512_loadu_pd(l3 + i), acc);
            acc = _mm512_fmadd_pd(z4, _mm512_loadu_pd(l4 + i), acc);
            acc = _mm512_fmadd_pd(z5, _mm512_loadu_pd(l5 + i), acc);
            acc = _mm512_fmadd_pd(z6, _mm512_loadu_pd(l6 + i), acc);
            acc = _mm512_fmadd_pd(z7, _mm512_loadu_pd(l7 + i), acc);
            _mm512_storeu_pd(dst + i, acc);
        }
    }
    if (i + 4 <= n) {
        const __m256d v0 = _mm256_set1_pd(w0), v1 = _mm256_set1_pd(w1);
        const __m256d v2 = _mm256_set1_pd(w2), v3 = _mm256_set1_pd(w3);
        const __m256d v4 = _mm256_set1_pd(w4), v5 = _mm256_set1_pd(w5);
        const __m256d v6 = _mm256_set1_pd(w6), v7 = _mm256_set1_pd(w7);
        for (; i + 4 <= n; i += 4) {
            __m256d acc = ZeroInit
                          ? _mm256_mul_pd(v0, _mm256_loadu_pd(l0 + i))
                          : _mm256_fmadd_pd(v0, _mm256_loadu_pd(l0 + i), _mm256_loadu_pd(dst + i));
            acc = _mm256_fmadd_pd(v1, _mm256_loadu_pd(l1 + i), acc);
            acc = _mm256_fmadd_pd(v2, _mm256_loadu_pd(l2 + i), acc);
            acc = _mm256_fmadd_pd(v3, _mm256_loadu_pd(l3 + i), acc);
            acc = _mm256_fmadd_pd(v4, _mm256_loadu_pd(l4 + i), acc);
            acc = _mm256_fmadd_pd(v5, _mm256_loadu_pd(l5 + i), acc);
            acc = _mm256_fmadd_pd(v6, _mm256_loadu_pd(l6 + i), acc);
            acc = _mm256_fmadd_pd(v7, _mm256_loadu_pd(l7 + i), acc);
            _mm256_storeu_pd(dst + i, acc);
        }
    }
    for (; i < n; ++i) {
        double acc = ZeroInit ? (w0 * l0[i]) : std::fma(w0, l0[i], dst[i]);
        acc = std::fma(w1, l1[i], acc);
        acc = std::fma(w2, l2[i], acc);
        acc = std::fma(w3, l3[i], acc);
        acc = std::fma(w4, l4[i], acc);
        acc = std::fma(w5, l5[i], acc);
        acc = std::fma(w6, l6[i], acc);
        acc = std::fma(w7, l7[i], acc);
        dst[i] = acc;
    }
}
#endif

// Flat fixed-size solid harmonics table (zero std::vector indirection in hot C2S loops)
struct FlatSolidHarm {
    uint8_t nterms[7][13];
    uint8_t cidx[7][13][28];
    double cval[7][13][28];
};

static inline const FlatSolidHarm& get_flat_sh() {
    static const FlatSolidHarm tbl = []() {
        FlatSolidHarm t{};
        const auto& sh = jk::get_solid_harmonics();
        for (int l = 0; l <= 6; ++l) {
            for (int s = 0; s < jk::nsph(l); ++s) {
                const auto& terms = sh.by_sph[l][s];
                t.nterms[l][s] = uint8_t(terms.size());
                for (size_t k = 0; k < terms.size(); ++k) {
                    t.cidx[l][s][k] = terms[k].first;
                    t.cval[l][s][k] = terms[k].second;
                }
            }
        }
        return t;
    }();
    return tbl;
}

// Fast flat-table ISA-vectorized C2S: [n_outer, ncart(l), n_inner] -> [n_outer, nsph(l), n_inner]
static inline void hl_c2s_axis(int l, int n_outer, int n_inner,
                               const double* __restrict__ in_cart,
                               double* __restrict__ out_sph) {
    const int nc = jk::ncart(l);
    const int ns = jk::nsph(l);
    if (l <= 1) {
        std::memcpy(out_sph, in_cart, size_t(n_outer) * nc * n_inner * sizeof(double));
        return;
    }
    const auto& sh = get_flat_sh();
    for (int o = 0; o < n_outer; ++o) {
        const double* src_o = in_cart + size_t(o) * nc * n_inner;
        double* dst_o = out_sph + size_t(o) * ns * n_inner;
        for (int s = 0; s < ns; ++s) {
            double* dst_s = dst_o + size_t(s) * n_inner;
            const int nt = sh.nterms[l][s];
            const uint8_t* cidx = sh.cidx[l][s];
            const double* cval = sh.cval[l][s];
            hl_scale_pd(dst_s, src_o + size_t(cidx[0]) * n_inner, cval[0], n_inner);
            for (int t = 1; t < nt; ++t) {
                hl_axpy_pd(dst_s, src_o + size_t(cidx[t]) * n_inner, cval[t], n_inner);
            }
        }
    }
}

// Precomputed Cartesian lists & CSR (ey, ez) grouping for [e, 0] (la <= |e| <= la+lb)
struct HlCartList {
    uint8_t lx[91], ly[91], lz[91];
    int8_t idx[13][13];
};

static inline const std::array<HlCartList, 13>& get_hl_carts() {
    static const std::array<HlCartList, 13> arr = []() {
        std::array<HlCartList, 13> a{};
        for (int l = 0; l <= 12; ++l) {
            for (int x = 0; x <= 12; ++x)
                for (int y = 0; y <= 12; ++y)
                    a[l].idx[x][y] = -1;
            int cnt = 0;
            for (int x = l; x >= 0; --x) {
                for (int y = l - x; y >= 0; --y) {
                    a[l].lx[cnt] = uint8_t(x);
                    a[l].ly[cnt] = uint8_t(y);
                    a[l].lz[cnt] = uint8_t(l - x - y);
                    a[l].idx[x][y] = int8_t(cnt);
                    ++cnt;
                }
            }
        }
        return a;
    }();
    return arr;
}

struct EyzGroup {
    uint8_t y, z, cnt;
    uint8_t x[7];
    uint16_t idx[7];
};

struct PairEyzPlan {
    int ne;
    int n_yz;
    EyzGroup groups[91]; // max (12+1)*(12+2)/2 = 91
};

static inline const PairEyzPlan& get_eyz_plan(int la, int lb) {
    static const auto plans = []() {
        std::array<std::array<PairEyzPlan, 7>, 7> p{};
        const auto& carts = get_hl_carts();
        for (int a = 0; a <= 6; ++a) {
            for (int b = 0; b <= a; ++b) {
                auto& pl = p[a][b];
                const int LAB = a + b;
                int yz_map[13][13];
                for (int i = 0; i <= 12; ++i)
                    for (int j = 0; j <= 12; ++j)
                        yz_map[i][j] = -1;
                pl.n_yz = 0;
                int e_idx = 0;
                for (int L = a; L <= LAB; ++L) {
                    const int nL = (L + 1) * (L + 2) / 2;
                    for (int c = 0; c < nL; ++c, ++e_idx) {
                        const int ex = carts[L].lx[c];
                        const int ey = carts[L].ly[c];
                        const int ez = carts[L].lz[c];
                        int g = yz_map[ey][ez];
                        if (g < 0) {
                            g = pl.n_yz++;
                            yz_map[ey][ez] = g;
                            pl.groups[g].y = uint8_t(ey);
                            pl.groups[g].z = uint8_t(ez);
                            pl.groups[g].cnt = 0;
                        }
                        auto& grp = pl.groups[g];
                        grp.x[grp.cnt] = uint8_t(ex);
                        grp.idx[grp.cnt] = uint16_t(e_idx);
                        grp.cnt++;
                    }
                }
                pl.ne = e_idx;
            }
        }
        return p;
    }();
    return plans[la][lb];
}

// Zero-allocation ISA-vectorized 3D Pair HRR: [ne, n_cols] -> [na*nb, n_cols]
static inline void hl_pair_hrr(int la, int lb, int n_cols, const double* AB,
                               const double* __restrict__ in_e,
                               double* __restrict__ out_ab,
                               std::vector<double>& buf0, std::vector<double>& buf1) {
    if (lb == 0) {
        std::memcpy(out_ab, in_e, size_t(jk::ncart(la)) * n_cols * sizeof(double));
        return;
    }
    const auto& carts = get_hl_carts();
    const int Lmax = la + lb;
    int cur_off[14];
    int tot = 0;
    for (int L = la; L <= Lmax; ++L) {
        cur_off[L] = tot;
        tot += (L + 1) * (L + 2) / 2;
    }
    if (buf0.size() < size_t(tot) * n_cols) buf0.resize(size_t(tot) * n_cols);
    std::memcpy(buf0.data(), in_e, size_t(tot) * n_cols * sizeof(double));

    for (int b_cur = 0; b_cur < lb; ++b_cur) {
        const int b_next = b_cur + 1;
        const int nb_cur = (b_cur + 1) * (b_cur + 2) / 2;
        const int nb_next = (b_next + 1) * (b_next + 2) / 2;
        int next_off[14];
        int next_tot = 0;
        for (int L = la; L <= Lmax - b_next; ++L) {
            next_off[L] = next_tot;
            next_tot += ((L + 1) * (L + 2) / 2) * nb_next;
        }
        const bool is_last = (b_next == lb);
        double* dst_base = is_last ? out_ab : nullptr;
        if (!is_last) {
            if (buf1.size() < size_t(next_tot) * n_cols) buf1.resize(size_t(next_tot) * n_cols);
            dst_base = buf1.data();
        }
        const double* src_base = buf0.data();

        for (int L = la; L <= Lmax - b_next; ++L) {
            const int na = (L + 1) * (L + 2) / 2;
            const double* src_L = src_base + size_t(cur_off[L]) * n_cols;
            const double* src_L1 = src_base + size_t(cur_off[L + 1]) * n_cols;
            double* dst = dst_base + size_t(next_off[L]) * n_cols;

            for (int ib = 0; ib < nb_next; ++ib) {
                const int bx = carts[b_next].lx[ib];
                const int by = carts[b_next].ly[ib];
                const int axis = (bx > 0) ? 0 : ((by > 0) ? 1 : 2);
                const int bpx = bx - (axis == 0);
                const int bpy = by - (axis == 1);
                const int ib_prev = carts[b_cur].idx[bpx][bpy];
                const double ab_val = AB[axis];

                for (int ia = 0; ia < na; ++ia) {
                    const int ax = carts[L].lx[ia] + (axis == 0);
                    const int ay = carts[L].ly[ia] + (axis == 1);
                    const int ia_plus = carts[L + 1].idx[ax][ay];
                    const double* p_plus = src_L1 + size_t(ia_plus * nb_cur + ib_prev) * n_cols;
                    const double* p_same = src_L + size_t(ia * nb_cur + ib_prev) * n_cols;
                    double* p_out = dst + size_t(ia * nb_next + ib) * n_cols;
                    int c = 0;
#if JK_SIMD_WIDTH == 8
                    if (n_cols >= 8) {
                        const __m512d zab = _mm512_set1_pd(ab_val);
                        for (; c + 8 <= n_cols; c += 8) {
                            _mm512_storeu_pd(p_out + c,
                                _mm512_fmadd_pd(zab, _mm512_loadu_pd(p_same + c), _mm512_loadu_pd(p_plus + c)));
                        }
                    }
#endif
                    if (c + 4 <= n_cols) {
                        const __m256d vab = _mm256_set1_pd(ab_val);
                        for (; c + 4 <= n_cols; c += 4) {
                            _mm256_storeu_pd(p_out + c,
                                _mm256_fmadd_pd(vab, _mm256_loadu_pd(p_same + c), _mm256_loadu_pd(p_plus + c)));
                        }
                    }
                    for (; c < n_cols; ++c) p_out[c] = std::fma(ab_val, p_same[c], p_plus[c]);
                }
            }
        }
        if (!is_last) {
            buf0.swap(buf1);
            for (int L = la; L <= Lmax - b_next; ++L) cur_off[L] = next_off[L];
        }
    }
}

static inline void hl_pair_hrr_c2s(int la, int lb, int n_cols, const double* AB, bool cart,
                                   const double* __restrict__ in_e,
                                   double* __restrict__ out_ab,
                                   std::vector<double>& hrr_b0, std::vector<double>& hrr_b1,
                                   std::vector<double>& tmp_c2s) {
    const int na = jk::ncart(la), nb = jk::ncart(lb);
    const int nsa = jk::nsph(la), nsb = jk::nsph(lb);
    if (cart || (la <= 1 && lb <= 1)) {
        hl_pair_hrr(la, lb, n_cols, AB, in_e, out_ab, hrr_b0, hrr_b1);
        return;
    }
    const size_t nab_cols = size_t(na) * nb * n_cols;
    if (lb == 0) {
        // [na, n_cols] -> [nsa, n_cols] directly (no HRR!)
        hl_c2s_axis(la, 1, n_cols, in_e, out_ab);
        return;
    }
    if (tmp_c2s.size() < nab_cols) tmp_c2s.resize(nab_cols);
    hl_pair_hrr(la, lb, n_cols, AB, in_e, tmp_c2s.data(), hrr_b0, hrr_b1);
    if (lb <= 1) {
        hl_c2s_axis(la, 1, nb * n_cols, tmp_c2s.data(), out_ab);
    } else if (la <= 1) {
        hl_c2s_axis(lb, na, n_cols, tmp_c2s.data(), out_ab);
    } else {
        // tmp_c2s[na, nb, n_cols] -> hrr_b0[nsa, nb, n_cols] -> out_ab[nsa, nsb, n_cols]
        const size_t mid_sz = size_t(nsa) * nb * n_cols;
        if (hrr_b0.size() < mid_sz) hrr_b0.resize(mid_sz);
        hl_c2s_axis(la, 1, nb * n_cols, tmp_c2s.data(), hrr_b0.data());
        hl_c2s_axis(lb, nsa, n_cols, hrr_b0.data(), out_ab);
    }
}

static inline void hl_transpose_2d(int rows, int cols,
                                   const double* __restrict__ src,
                                   double* __restrict__ dst) {
    for (int r = 0; r < rows; ++r) {
        const double* sr = src + size_t(r) * cols;
        for (int c = 0; c < cols; ++c) {
            dst[size_t(c) * rows + r] = sr[c];
        }
    }
}

static inline void eval_rys_vec_dyn(int Nr, Vec vx, Vec vw, Vec* R, Vec* W) {
    switch (Nr) {
        case 1:  eval_rys<1>(vx, vw, R, W); break;
        case 2:  eval_rys<2>(vx, vw, R, W); break;
        case 3:  eval_rys<3>(vx, vw, R, W); break;
        case 4:  eval_rys<4>(vx, vw, R, W); break;
        case 5:  eval_rys<5>(vx, vw, R, W); break;
        case 6:  eval_rys<6>(vx, vw, R, W); break;
        case 7:  eval_rys<7>(vx, vw, R, W); break;
        case 8:  eval_rys<8>(vx, vw, R, W); break;
        case 9:  eval_rys<9>(vx, vw, R, W); break;
        case 10: eval_rys<10>(vx, vw, R, W); break;
        case 11: eval_rys<11>(vx, vw, R, W); break;
        case 12: eval_rys<12>(vx, vw, R, W); break;
        case 13: eval_rys<13>(vx, vw, R, W); break;
    }
}

// W-wide SIMD 1D Rys VRR ONLY (zero 1D HRR): fills vrr_1d[3][LAB+1][LCD+1][Nr].
static inline void compute_1d_rys_vrr_vec(
    int LAB, int LCD, int Nr,
    Vec vp, Vec vq, Vec vh2p, Vec vh2q,
    const Vec PA[3], const Vec QC[3], const Vec PQ[3],
    Vec raw_g, Vec* __restrict__ vrr_1d) {

    const int Lp1 = LAB + 1, Fp1 = LCD + 1;
    const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
    const Vec inv_pq = v_mul(inv_sqrt, inv_sqrt);
    const Vec rp = v_mul(vq, inv_pq);
    const Vec rq = v_mul(vp, inv_pq);
    const Vec rho = v_mul(vp, rp);
    const Vec d2 = v_fmadd(PQ[0], PQ[0], v_fmadd(PQ[1], PQ[1], v_mul(PQ[2], PQ[2])));
    const Vec vx = v_mul(rho, d2);
    const Vec vws = v_mul(raw_g, inv_sqrt);

    Vec R[13], W[13];
    eval_rys_vec_dyn(Nr, vx, vws, R, W);

    const Vec h2pq = v_mul(v_set1(0.5), inv_pq);
    const Vec vone = v_set1(1.0);
    const int ax_stride = Lp1 * Fp1 * Nr;

    for (int ax = 0; ax < 3; ++ax) {
        Vec* dst_ax = vrr_1d + size_t(ax) * ax_stride;
        const Vec vPA = PA[ax];
        const Vec vQC = QC[ax];
        const Vec vPQ = PQ[ax];

        for (int r = 0; r < Nr; ++r) {
            const Vec u = R[r];
            const Vec rpu = v_mul(rp, u);
            const Vec rqu = v_mul(rq, u);
            const Vec B00 = v_mul(h2pq, u);
            const Vec B10 = v_mul(vh2p, v_sub(vone, rpu));
            const Vec B01 = v_mul(vh2q, v_sub(vone, rqu));
            const Vec C00 = v_fnmadd(rpu, vPQ, vPA);
            const Vec D00 = v_fmadd(rqu, vPQ, vQC);
            const Vec w0 = (ax == 2) ? W[r] : vone;

            const int e_stride = Fp1 * Nr;
            Vec g_prev = w0;
            dst_ax[r] = g_prev;
            if (LAB >= 1) {
                Vec g_cur = v_mul(C00, g_prev);
                dst_ax[e_stride + r] = g_cur;
                Vec eB10 = B10;
                for (int e = 1; e < LAB; ++e) {
                    Vec g_next = v_fmadd(C00, g_cur, v_mul(eB10, g_prev));
                    dst_ax[(e + 1) * e_stride + r] = g_next;
                    g_prev = g_cur;
                    g_cur = g_next;
                    eB10 = v_add(eB10, B10);
                }
            }
            if (LCD >= 1) {
                // f == 0 -> f + 1 == 1 (no f - 1 term)
                {
                    Vec* col_0 = dst_ax + r;
                    Vec* col_1 = col_0 + Nr;
                    Vec g_em1 = col_0[0];
                    col_1[0] = v_mul(D00, g_em1);
                    Vec eB00 = B00;
                    for (int e = 1; e <= LAB; ++e) {
                        const int off = e * e_stride;
                        const Vec g_e = col_0[off];
                        col_1[off] = v_fmadd(eB00, g_em1, v_mul(D00, g_e));
                        g_em1 = g_e;
                        eB00 = v_add(eB00, B00);
                    }
                }
                Vec fB01 = B01;
                for (int f = 1; f < LCD; ++f) {
                    Vec* col_f = dst_ax + f * Nr + r;
                    Vec* col_fm1 = col_f - Nr;
                    Vec* col_fp1 = col_f + Nr;
                    Vec g_em1 = col_f[0];
                    col_fp1[0] = v_fmadd(fB01, col_fm1[0], v_mul(D00, g_em1));
                    Vec eB00 = B00;
                    for (int e = 1; e <= LAB; ++e) {
                        const int off = e * e_stride;
                        const Vec g_e = col_f[off];
                        col_fp1[off] = v_fmadd(eB00, g_em1, v_fmadd(fB01, col_fm1[off], v_mul(D00, g_e)));
                        g_em1 = g_e;
                        eB00 = v_add(eB00, B00);
                    }
                    fB01 = v_add(fB01, B01);
                }
            }
        }
    }
}

// Apply 1D Bra/Ket HRR onto vrr_1d[3][LAB+1][LCD+1][Nr] -> I1d_vec[3][sa][sb][sc][sd][Nr]
// Used for two-center lb >= 3 or ld >= 3 quartets where 3D HRR loses mantissa digits.
static inline void apply_1d_hrr_from_vrr(
    int la, int lb, int lc, int ld, int Nr,
    const double* AB, const double* CD,
    const Vec* __restrict__ vrr_1d,
    Vec* __restrict__ I1d_vec, std::vector<Vec>& h1_buf) {

    const int LAB = la + lb, LCD = lc + ld;
    const int Lp1 = LAB + 1, Fp1 = LCD + 1;
    const int sa = la + 1, sb = lb + 1, sc = lc + 1, sd = ld + 1;
    const int ax_vrr_stride = Lp1 * Fp1 * Nr;
    const int str_d = Nr;
    const int str_c = sd * str_d;
    const int str_b = sc * str_c;
    const int str_a = sb * str_b;
    const int tot_ax = sa * str_a;

    if ((int)h1_buf.size() < Lp1 * sb * Fp1) h1_buf.resize(Lp1 * sb * Fp1);
    Vec* h1 = h1_buf.data();

    for (int ax = 0; ax < 3; ++ax) {
        const Vec* src_ax = vrr_1d + size_t(ax) * ax_vrr_stride;
        Vec* dst_ax = I1d_vec + size_t(ax) * tot_ax;
        const Vec vAB = v_set1(AB[ax]);
        const Vec vCD = v_set1(CD[ax]);
        for (int r = 0; r < Nr; ++r) {
            for (int e = 0; e <= LAB; ++e)
                for (int f = 0; f <= LCD; ++f)
                    h1[(e * sb + 0) * Fp1 + f] = src_ax[(e * Fp1 + f) * Nr + r];
            for (int b = 0; b < lb; ++b) {
                for (int a = 0; a <= LAB - (b + 1); ++a) {
                    for (int f = 0; f <= LCD; ++f) {
                        h1[(a * sb + (b + 1)) * Fp1 + f] =
                            v_fmadd(vAB, h1[(a * sb + b) * Fp1 + f], h1[((a + 1) * sb + b) * Fp1 + f]);
                    }
                }
            }
            for (int a = 0; a <= la; ++a) {
                for (int b = 0; b <= lb; ++b) {
                    Vec tmp[13][7];
                    for (int f = 0; f <= LCD; ++f) tmp[f][0] = h1[(a * sb + b) * Fp1 + f];
                    for (int d = 0; d < ld; ++d) {
                        for (int c = 0; c <= LCD - (d + 1); ++c) {
                            tmp[c][d + 1] = v_fmadd(vCD, tmp[c][d], tmp[c + 1][d]);
                        }
                    }
                    for (int c = 0; c <= lc; ++c) {
                        for (int d = 0; d <= ld; ++d) {
                            dst_ax[a * str_a + b * str_b + c * str_c + d * str_d + r] = tmp[c][d];
                        }
                    }
                }
            }
        }
    }
}

// CSR (ey, ez)-factored [e,0|f,0] assembly from vrr_1d[3][LAB+1][LCD+1][Nr].
template <bool Accum>
static inline void assemble_e0f0_vec(const PairEyzPlan& pe, const PairEyzPlan& pf,
                                     int LAB, int LCD, int Nr,
                                     const Vec* __restrict__ vrr_1d,
                                     Vec* __restrict__ out_e0f0) {
    const int Lp1 = LAB + 1, Fp1 = LCD + 1;
    const int ax_stride = Lp1 * Fp1 * Nr;
    const Vec* Ix = vrr_1d;
    const Vec* Iy = vrr_1d + ax_stride;
    const Vec* Iz = vrr_1d + 2 * ax_stride;
    const int nf = pf.ne;

    for (int gy = 0; gy < pe.n_yz; ++gy) {
        const auto& eg = pe.groups[gy];
        const Vec* Iy_e = Iy + eg.y * Fp1 * Nr;
        const Vec* Iz_e = Iz + eg.z * Fp1 * Nr;
        for (int fy_i = 0; fy_i < pf.n_yz; ++fy_i) {
            const auto& fg = pf.groups[fy_i];
            const Vec* Iy_ef = Iy_e + fg.y * Nr;
            const Vec* Iz_ef = Iz_e + fg.z * Nr;
            Vec yz[13];
            for (int r = 0; r < Nr; ++r) yz[r] = v_mul(Iy_ef[r], Iz_ef[r]);

            for (int ie = 0; ie < eg.cnt; ++ie) {
                const Vec* Ix_e = Ix + eg.x[ie] * Fp1 * Nr;
                Vec* dst_e = out_e0f0 + size_t(eg.idx[ie]) * nf;
                for (int jf = 0; jf < fg.cnt; ++jf) {
                    const Vec* Ix_ef = Ix_e + fg.x[jf] * Nr;
                    Vec acc = v_mul(Ix_ef[0], yz[0]);
                    for (int r = 1; r < Nr; ++r) acc = v_fmadd(Ix_ef[r], yz[r], acc);
                    if constexpr (Accum) {
                        dst_e[fg.idx[jf]] = v_add(dst_e[fg.idx[jf]], acc);
                    } else {
                        dst_e[fg.idx[jf]] = acc;
                    }
                }
            }
        }
    }
}

static inline void assemble_e0f0_hsum_add(const PairEyzPlan& pe, const PairEyzPlan& pf,
                                          int LAB, int LCD, int Nr,
                                          const Vec* __restrict__ vrr_1d,
                                          double* __restrict__ out_e0f0) {
    const int Lp1 = LAB + 1, Fp1 = LCD + 1;
    const int ax_stride = Lp1 * Fp1 * Nr;
    const Vec* Ix = vrr_1d;
    const Vec* Iy = vrr_1d + ax_stride;
    const Vec* Iz = vrr_1d + 2 * ax_stride;
    const int nf = pf.ne;

    for (int gy = 0; gy < pe.n_yz; ++gy) {
        const auto& eg = pe.groups[gy];
        const Vec* Iy_e = Iy + eg.y * Fp1 * Nr;
        const Vec* Iz_e = Iz + eg.z * Fp1 * Nr;
        for (int fy_i = 0; fy_i < pf.n_yz; ++fy_i) {
            const auto& fg = pf.groups[fy_i];
            const Vec* Iy_ef = Iy_e + fg.y * Nr;
            const Vec* Iz_ef = Iz_e + fg.z * Nr;
            Vec yz[13];
            for (int r = 0; r < Nr; ++r) yz[r] = v_mul(Iy_ef[r], Iz_ef[r]);

            for (int ie = 0; ie < eg.cnt; ++ie) {
                const Vec* Ix_e = Ix + eg.x[ie] * Fp1 * Nr;
                double* dst_e = out_e0f0 + size_t(eg.idx[ie]) * nf;
                for (int jf = 0; jf < fg.cnt; ++jf) {
                    const Vec* Ix_ef = Ix_e + fg.x[jf] * Nr;
                    Vec acc = v_mul(Ix_ef[0], yz[0]);
                    for (int r = 1; r < Nr; ++r) acc = v_fmadd(Ix_ef[r], yz[r], acc);
                    dst_e[fg.idx[jf]] += v_hsum(acc);
                }
            }
        }
    }
}

static inline void hl_finish_e0f0_to_target(
    int la, int lb, int lc, int ld, int nf, bool cart,
    const double* AB, const double* CD, const double* e0f0_src,
    double* dst_out, HighLScratch& sc) {
    const int na = jk::ncart(la), nb = jk::ncart(lb), nc = jk::ncart(lc), nd = jk::ncart(ld);
    const int nsa = jk::nsph(la), nsb = jk::nsph(lb), nsc = jk::nsph(lc), nsd = jk::nsph(ld);
    const int bra_out = cart ? (na * nb) : (nsa * nsb);
    const int ket_out = cart ? (nc * nd) : (nsc * nsd);
    const bool ket_triv = cart ? (ld == 0) : (lc <= 1 && ld == 0);
    if (ket_triv) {
        hl_pair_hrr_c2s(la, lb, nf, AB, cart, e0f0_src, dst_out,
                        sc.hrr_b0, sc.hrr_b1, sc.work_a);
        return;
    }
    const size_t sz_bra_nf = size_t(bra_out) * nf;
    const size_t sz_ket_bra = size_t(ket_out) * bra_out;
    const size_t need = std::max(sz_bra_nf, sz_ket_bra);
    if (sc.work_a.size() < need) sc.work_a.resize(need);
    if (sc.work_b.size() < need) sc.work_b.resize(need);
    hl_pair_hrr_c2s(la, lb, nf, AB, cart, e0f0_src, sc.work_a.data(),
                    sc.hrr_b0, sc.hrr_b1, sc.work_b);
    if (sc.work_b.size() < sz_bra_nf) sc.work_b.resize(sz_bra_nf);
    hl_transpose_2d(bra_out, nf, sc.work_a.data(), sc.work_b.data());
    std::vector<double>& ktmp = (e0f0_src != sc.e0f0_dbl.data()) ? sc.e0f0_dbl : sc.row_lanes;
    hl_pair_hrr_c2s(lc, ld, bra_out, CD, cart, sc.work_b.data(), sc.work_a.data(),
                    sc.hrr_b0, sc.hrr_b1, ktmp);
    hl_transpose_2d(ket_out, bra_out, sc.work_a.data(), dst_out);
}

template <typename ContractFn, typename ContractStripFn>
static void hl_flush_q1_bucket(
    int slot, bool cart, HighLScratch& sc,
    ContractFn&& contract_full, ContractStripFn&& contract_strip) {
    auto& b = sc.q1_buckets[slot];
    const int cnt = b.count;
    if (cnt == 0) return;
    const uint16_t key = b.key;
    const int la = (key >> 9) & 7, lb = (key >> 6) & 7;
    const int lc = (key >> 3) & 7, ld = key & 7;
    const int LAB = la + lb, LCD = lc + ld;
    const int Nr = (LAB + LCD) / 2 + 1;
    const auto& pe = get_eyz_plan(la, lb);
    const auto& pf = get_eyz_plan(lc, ld);
    const int ne = pe.ne, nf = pf.ne;
    const size_t nene = size_t(ne) * nf;
    const int lstr = ((int(nene) + 7) & ~7) + 8;

    const size_t need_vrr = size_t(3) * (LAB + 1) * (LCD + 1) * Nr;
    if (sc.vrr_1d.size() < need_vrr) sc.vrr_1d.resize(need_vrr);
    if (sc.e0f0_vec.size() < nene) sc.e0f0_vec.resize(nene);
    if (sc.q1_lanes.size() < size_t(kSimdW) * lstr) sc.q1_lanes.resize(size_t(kSimdW) * lstr);

    alignas(64) double p_a[kSimdW], q_a[kSimdW], h2p_a[kSimdW], h2q_a[kSimdW], g_a[kSimdW];
    alignas(64) double pax[kSimdW], pay[kSimdW], paz[kSimdW];
    alignas(64) double qcx[kSimdW], qcy[kSimdW], qcz[kSimdW];
    alignas(64) double pqx[kSimdW], pqy[kSimdW], pqz[kSimdW];
    for (int l = 0; l < kSimdW; ++l) {
        const auto& it = b.items[l < cnt ? l : 0];
        p_a[l] = it.p; q_a[l] = it.q;
        h2p_a[l] = it.h2p; h2q_a[l] = it.h2q;
        pax[l] = it.pa[0]; pay[l] = it.pa[1]; paz[l] = it.pa[2];
        qcx[l] = it.qc[0]; qcy[l] = it.qc[1]; qcz[l] = it.qc[2];
        pqx[l] = it.pq[0]; pqy[l] = it.pq[1]; pqz[l] = it.pq[2];
        g_a[l] = (l < cnt) ? it.g : 0.0;
    }
    const Vec PA_v[3] = {v_loadu(pax), v_loadu(pay), v_loadu(paz)};
    const Vec QC_v[3] = {v_loadu(qcx), v_loadu(qcy), v_loadu(qcz)};
    const Vec PQ_v[3] = {v_loadu(pqx), v_loadu(pqy), v_loadu(pqz)};
    compute_1d_rys_vrr_vec(LAB, LCD, Nr,
                           v_loadu(p_a), v_loadu(q_a), v_loadu(h2p_a), v_loadu(h2q_a),
                           PA_v, QC_v, PQ_v, v_loadu(g_a), sc.vrr_1d.data());
    assemble_e0f0_vec<false>(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), sc.e0f0_vec.data());
    v_unpack_lanes(sc.e0f0_vec.data(), sc.q1_lanes.data(), lstr, int(nene));

    const int na = jk::ncart(la), nb = jk::ncart(lb), nc = jk::ncart(lc), nd = jk::ncart(ld);
    const int nab = na * nb, ncd = nc * nd;
    const int nsa = jk::nsph(la), nsb = jk::nsph(lb), nsc = jk::nsph(lc), nsd = jk::nsph(ld);
    const int nsph_q = nsa * nsb * nsc * nsd;

    if (cart) {
        const size_t n_cart_q = size_t(nab) * ncd;
        if (sc.canon_sph.size() < n_cart_q) sc.canon_sph.resize(n_cart_q);
        for (int l = 0; l < cnt; ++l) {
            const auto& it = b.items[l];
            hl_finish_e0f0_to_target(la, lb, lc, ld, nf, true, it.ab, it.cd,
                                     sc.q1_lanes.data() + size_t(l) * lstr,
                                     sc.canon_sph.data(), sc);
            constexpr int B_TILE = 32;
            const bool dab = (it.si == it.sj), dcd = (it.sk == it.sl);
            for (int ab0 = 0; ab0 < nab; ab0 += B_TILE) {
                const int B = std::min(B_TILE, nab - ab0);
                contract_strip(sc.canon_sph.data() + size_t(ab0) * ncd,
                               it.si, it.sj, it.sk, it.sl, na, nb, nc, nd, ab0, B, ncd,
                               dab, dcd, it.diag_abcd != 0);
            }
        }
    } else {
        if ((int)sc.canon_sph.size() < nsph_q) sc.canon_sph.resize(nsph_q);
        for (int l = 0; l < cnt; ++l) {
            const auto& it = b.items[l];
            hl_finish_e0f0_to_target(la, lb, lc, ld, nf, false, it.ab, it.cd,
                                     sc.q1_lanes.data() + size_t(l) * lstr,
                                     sc.canon_sph.data(), sc);
            contract_full(sc.canon_sph.data(), it.si, it.sj, it.sk, it.sl,
                          nsa, nsb, nsc, nsd, it.si == it.sj, it.sk == it.sl, it.diag_abcd != 0);
        }
    }
    b.count = 0;
}

template <typename ContractFn, typename ContractStripFn>
static void hl_drain_q1_buckets(
    bool cart, HighLScratch& sc,
    ContractFn&& contract_full, ContractStripFn&& contract_strip) {
    for (int slot : sc.q1_nonempty) {
        if (sc.q1_buckets[slot].count > 0) {
            hl_flush_q1_bucket(slot, cart, sc, contract_full, contract_strip);
        }
    }
    sc.q1_nonempty.clear();
}

template <typename ContractFn, typename ContractStripFn>
static void rys_eval_high_l(
    const jk::DirectJKOpt& opt, int ig, int jg, double rem_m,
    HighLScratch& sc, ContractFn&& contract_full, ContractStripFn&& contract_strip) {

    const auto& gh_i = opt.groups_hot[ig];
    const auto& gh_j = opt.groups_hot[jg];
    const int li = (gh_i.flags >> 12) & 0xF, lj = (gh_i.flags >> 8) & 0xF;
    const int lk = (gh_j.flags >> 12) & 0xF, ll = (gh_j.flags >> 8) & 0xF;

    const bool swap_ab = (li < lj);
    const bool swap_cd = (lk < ll);
    const int la1 = swap_ab ? lj : li, lb1 = swap_ab ? li : lj;
    const int lc1 = swap_cd ? ll : lk, ld1 = swap_cd ? lk : ll;
    const bool swap_bk = (la1 < lc1) || (la1 == lc1 && lb1 < ld1);

    const int g_bra = swap_bk ? jg : ig;
    const int g_ket = swap_bk ? ig : jg;
    const bool sw_bra = swap_bk ? swap_cd : swap_ab;
    const bool sw_ket = swap_bk ? swap_ab : swap_cd;
    const int la = swap_bk ? lc1 : la1, lb = swap_bk ? ld1 : lb1;
    const int lc = swap_bk ? la1 : lc1, ld = swap_bk ? lb1 : ld1;

    const auto& gb = opt.groups_hot[g_bra];
    const auto& gk = opt.groups_hot[g_ket];
    const int M_bra = gb.nm, M_ket = gk.nm;

    const double* cA = sw_bra ? &opt.group_coord_b[g_bra * 3] : &opt.group_coord_a[g_bra * 3];
    const double* cB = sw_bra ? &opt.group_coord_a[g_bra * 3] : &opt.group_coord_b[g_bra * 3];
    const double* cC = sw_ket ? &opt.group_coord_b[g_ket * 3] : &opt.group_coord_a[g_ket * 3];
    const double* cD = sw_ket ? &opt.group_coord_a[g_ket * 3] : &opt.group_coord_b[g_ket * 3];
    const double AB[3] = {cA[0] - cB[0], cA[1] - cB[1], cA[2] - cB[2]};
    const double CD[3] = {cC[0] - cD[0], cC[1] - cD[1], cC[2] - cD[2]};

    const int na_p = (int)gb.nprim, nb_p = (int)gk.nprim;
    const double* sb_suf = opt.flat_suf_bounds.data() + gb.suf_off;
    const double* sk_suf = opt.flat_suf_bounds.data() + gk.suf_off;
    const double* sb_bnd = opt.flat_bound.data() + gb.prim_off;

    // Trim surviving primitive pairs (pa, pb)
    int pa_lim = na_p;
    double row_rem = 0.0;
    if (rem_m > 0.0) {
        if (sb_suf[0] * sk_suf[0] <= rem_m) return;
        const double half_rem = 0.5 * rem_m;
        while (pa_lim > 0 && sb_suf[pa_lim - 1] * sk_suf[0] <= half_rem) --pa_lim;
        if (pa_lim == 0) return;
        double rem_after = rem_m - sb_suf[pa_lim] * sk_suf[0];
        row_rem = rem_after * opt.inv_int_inward[pa_lim];
    }

    auto& surv = sc.surv;
    surv.clear();
    int pb_end = nb_p;
    for (int pa = 0; pa < pa_lim; ++pa) {
        if (rem_m > 0.0) {
            while (pb_end > 0 && sb_bnd[pa] * sk_suf[pb_end - 1] <= row_rem) --pb_end;
        }
        for (int pb = 0; pb < pb_end; ++pb) surv.push_back({pa, pb});
    }
    if (surv.empty()) return;

    const int LAB = la + lb, LCD = lc + ld;
    const int Nr = (LAB + LCD) / 2 + 1;
    const auto& pe = get_eyz_plan(la, lb);
    const auto& pf = get_eyz_plan(lc, ld);
    const int ne = pe.ne, nf = pf.ne;
    const int nf_pad = (nf + 7) & ~7;
    const size_t nene = size_t(ne) * nf;

    const int na = jk::ncart(la), nb = jk::ncart(lb), nc = jk::ncart(lc), nd = jk::ncart(ld);
    const int nab = na * nb, ncd = nc * nd;
    const int nsa = jk::nsph(la), nsb = jk::nsph(lb), nsc = jk::nsph(lc), nsd = jk::nsph(ld);
    const int nsab = nsa * nsb, nscd = nsc * nsd;
    const int nsph_q = nsab * nscd;

    const size_t need_vrr = size_t(3) * (LAB + 1) * (LCD + 1) * Nr;
    if (sc.vrr_1d.size() < need_vrr) sc.vrr_1d.resize(need_vrr);

    auto eval_vrr_for_pairs = [&](const uint32_t* p_idx, const uint32_t* q_idx, int cnt) {
        alignas(64) double p_a[kSimdW], q_a[kSimdW], h2p_a[kSimdW], h2q_a[kSimdW], g_a[kSimdW];
        alignas(64) double pax[kSimdW], pay[kSimdW], paz[kSimdW];
        alignas(64) double qcx[kSimdW], qcy[kSimdW], qcz[kSimdW];
        alignas(64) double pqx[kSimdW], pqy[kSimdW], pqz[kSimdW];
        for (int l = 0; l < kSimdW; ++l) {
            const int s = (l < cnt) ? l : 0;
            const uint32_t pi = p_idx[s], pj = q_idx[s];
            p_a[l] = opt.flat_p[pi];
            q_a[l] = opt.flat_p[pj];
            h2p_a[l] = opt.flat_h2p[pi];
            h2q_a[l] = opt.flat_h2p[pj];
            pax[l] = opt.flat_px[pi] - cA[0];
            pay[l] = opt.flat_py[pi] - cA[1];
            paz[l] = opt.flat_pz[pi] - cA[2];
            qcx[l] = opt.flat_px[pj] - cC[0];
            qcy[l] = opt.flat_py[pj] - cC[1];
            qcz[l] = opt.flat_pz[pj] - cC[2];
            pqx[l] = opt.flat_px[pi] - opt.flat_px[pj];
            pqy[l] = opt.flat_py[pi] - opt.flat_py[pj];
            pqz[l] = opt.flat_pz[pi] - opt.flat_pz[pj];
            g_a[l] = (l < cnt) ? (opt.flat_g_over_p[pi] * opt.flat_g_over_p[pj]) : 0.0;
        }
        const Vec PA_v[3] = {v_loadu(pax), v_loadu(pay), v_loadu(paz)};
        const Vec QC_v[3] = {v_loadu(qcx), v_loadu(qcy), v_loadu(qcz)};
        const Vec PQ_v[3] = {v_loadu(pqx), v_loadu(pqy), v_loadu(pqz)};
        compute_1d_rys_vrr_vec(LAB, LCD, Nr,
                               v_loadu(p_a), v_loadu(q_a), v_loadu(h2p_a), v_loadu(h2q_a),
                               PA_v, QC_v, PQ_v, v_loadu(g_a), sc.vrr_1d.data());
    };

    // Transform [ne, nf] -> final spherical [nsab, nscd] (or Cartesian [nab, ncd])
    // All HRR and C2S passes run vectorized along the inner dimension.
    auto finish_e0f0_to_target = [&](const double* e0f0_src, double* dst_out) {
        const int bra_out = opt.cart ? nab : nsab;
        const int ket_out = opt.cart ? ncd : nscd;
        const bool ket_triv = opt.cart ? (ld == 0) : (lc <= 1 && ld == 0);
        if (ket_triv) {
            // [ne, nf] -> [bra_out, nf] directly into dst_out (nf == ket_out)
            hl_pair_hrr_c2s(la, lb, nf, AB, opt.cart, e0f0_src, dst_out,
                            sc.hrr_b0, sc.hrr_b1, sc.work_a);
            return;
        }
        const size_t sz_bra_nf = size_t(bra_out) * nf;
        const size_t sz_ket_bra = size_t(ket_out) * bra_out;
        if (sc.work_a.size() < std::max(sz_bra_nf, sz_ket_bra))
            sc.work_a.resize(std::max(sz_bra_nf, sz_ket_bra));
        if (sc.work_b.size() < std::max(sz_bra_nf, sz_ket_bra))
            sc.work_b.resize(std::max(sz_bra_nf, sz_ket_bra));

        // Step 1: Bra HRR + C2S: [ne, nf] -> work_a[bra_out, nf]
        // (use hrr_b0/hrr_b1/canon_sph as temp; canon_sph >= max(nab*nf) is ensured via e0f0_dbl or separate tmp)
        // Use sc.work_b as tmp_c2s so work_a is cleanly written
        hl_pair_hrr_c2s(la, lb, nf, AB, opt.cart, e0f0_src, sc.work_a.data(),
                        sc.hrr_b0, sc.hrr_b1, sc.work_b);
        // Step 2: Transpose work_a[bra_out, nf] -> work_b[nf, bra_out]
        if (sc.work_b.size() < sz_bra_nf) sc.work_b.resize(sz_bra_nf);
        hl_transpose_2d(bra_out, nf, sc.work_a.data(), sc.work_b.data());
        // Step 3: Ket HRR + C2S: work_b[nf, bra_out] -> work_a[ket_out, bra_out]
        // Use sc.hrr_b0/hrr_b1 and ensure a non-aliasing tmp (sc.e0f0_dbl or scratch)
        std::vector<double>& ktmp = (e0f0_src != sc.e0f0_dbl.data()) ? sc.e0f0_dbl : sc.row_lanes;
        hl_pair_hrr_c2s(lc, ld, bra_out, CD, opt.cart, sc.work_b.data(), sc.work_a.data(),
                        sc.hrr_b0, sc.hrr_b1, ktmp);
        // Step 4: Transpose work_a[ket_out, bra_out] -> dst_out[bra_out, ket_out]
        hl_transpose_2d(ket_out, bra_out, sc.work_a.data(), dst_out);
    };

    // Numerically safe hybrid dispatch:
    //   - CSR [e,0|f,0] + 3D HRR when (lb <= 2 || AB == 0) && (ld <= 2 || CD == 0) (95%+ of quartets, <= 1e-13 err)
    //   - W-wide SIMD 1D-HRR + flat-table vectorized C2S for two-center lb >= 3 or ld >= 3 (avoids |AB|^3..6 cancellation)
    const bool ab_zero = (AB[0] == 0.0 && AB[1] == 0.0 && AB[2] == 0.0);
    const bool cd_zero = (CD[0] == 0.0 && CD[1] == 0.0 && CD[2] == 0.0);
    const bool use_e0f0 = ((lb <= 2 || ab_zero) && (ld <= 2 || cd_zero));

    if (!use_e0f0) {
        const auto& carts = get_hl_carts();
        const int ncd_pad = (ncd + 7) & ~7;
        const int str_d = Nr;
        const int str_c = (ld + 1) * str_d;
        const int str_b = (lc + 1) * str_c;
        const int str_a = (lb + 1) * str_b;
        const int tot_ax = (la + 1) * str_a;
        if (sc.I1d_vec.size() < size_t(3) * tot_ax) sc.I1d_vec.resize(size_t(3) * tot_ax);

        int cd_xoff[784], cd_yoff[784], cd_zoff[784];
        for (int c = 0; c < nc; ++c) {
            for (int d = 0; d < nd; ++d) {
                const int idx = c * nd + d;
                cd_xoff[idx] = carts[lc].lx[c] * str_c + carts[ld].lx[d] * str_d;
                cd_yoff[idx] = carts[lc].ly[c] * str_c + carts[ld].ly[d] * str_d;
                cd_zoff[idx] = carts[lc].lz[c] * str_c + carts[ld].lz[d] * str_d;
            }
        }

        auto eval_1dhrr_pairs = [&](const uint32_t* p_idx, const uint32_t* q_idx, int cnt) {
            eval_vrr_for_pairs(p_idx, q_idx, cnt);
            apply_1d_hrr_from_vrr(la, lb, lc, ld, Nr, AB, CD, sc.vrr_1d.data(), sc.I1d_vec.data(), sc.h1_vec);
        };

        auto accum_1dhrr_hsum = [&](double* dst_base, int dst_stride) {
            const Vec* Ix = sc.I1d_vec.data();
            const Vec* Iy = Ix + tot_ax;
            const Vec* Iz = Iy + tot_ax;
            for (int ab = 0; ab < nab; ++ab) {
                const int a = ab / nb, b = ab % nb;
                const Vec* px_ab = Ix + carts[la].lx[a] * str_a + carts[lb].lx[b] * str_b;
                const Vec* py_ab = Iy + carts[la].ly[a] * str_a + carts[lb].ly[b] * str_b;
                const Vec* pz_ab = Iz + carts[la].lz[a] * str_a + carts[lb].lz[b] * str_b;
                double* dst = dst_base + size_t(ab) * dst_stride;
                for (int cd = 0; cd < ncd; ++cd) {
                    const Vec* px = px_ab + cd_xoff[cd];
                    const Vec* py = py_ab + cd_yoff[cd];
                    const Vec* pz = pz_ab + cd_zoff[cd];
                    Vec acc = v_mul(px[0], v_mul(py[0], pz[0]));
                    for (int r = 1; r < Nr; ++r) acc = v_fmadd(px[r], v_mul(py[r], pz[r]), acc);
                    dst[cd] += v_hsum(acc);
                }
            }
        };

        // Transform [nab, ncd] -> [nsab, nscd] using vectorized flat-table C2S
        auto cart_abcd_to_sph = [&](const double* cart_src, double* sph_dst) {
            const size_t sz_bra_ket = size_t(nsab) * ncd;
            const size_t sz_ket_bra = size_t(ncd) * nsab;
            const size_t sz_sph = size_t(nsph_q);
            if (sc.work_a.size() < std::max({sz_bra_ket, sz_ket_bra, size_t(nsa) * nb * ncd}))
                sc.work_a.resize(std::max({sz_bra_ket, sz_ket_bra, size_t(nsa) * nb * ncd}));
            if (sc.work_b.size() < std::max({sz_bra_ket, sz_ket_bra, size_t(nsc) * nd * nsab, sz_sph}))
                sc.work_b.resize(std::max({sz_bra_ket, sz_ket_bra, size_t(nsc) * nd * nsab, sz_sph}));
            // Bra C2S: [na, nb, ncd] -> work_b[nsab, ncd]
            if (lb <= 1) {
                hl_c2s_axis(la, 1, nb * ncd, cart_src, sc.work_b.data());
            } else {
                hl_c2s_axis(la, 1, nb * ncd, cart_src, sc.work_a.data());
                hl_c2s_axis(lb, nsa, ncd, sc.work_a.data(), sc.work_b.data());
            }
            if (lc <= 1 && ld <= 1) {
                std::memcpy(sph_dst, sc.work_b.data(), sz_sph * sizeof(double));
                return;
            }
            // Transpose [nsab, ncd] -> work_a[ncd, nsab]
            hl_transpose_2d(nsab, ncd, sc.work_b.data(), sc.work_a.data());
            // Ket C2S: [nc, nd, nsab] -> work_b[nscd, nsab]
            if (ld <= 1) {
                hl_c2s_axis(lc, 1, nd * nsab, sc.work_a.data(), sc.work_b.data());
            } else if (lc <= 1) {
                hl_c2s_axis(ld, nc, nsab, sc.work_a.data(), sc.work_b.data());
            } else {
                if (sc.hrr_b0.size() < size_t(nsc) * nd * nsab) sc.hrr_b0.resize(size_t(nsc) * nd * nsab);
                hl_c2s_axis(lc, 1, nd * nsab, sc.work_a.data(), sc.hrr_b0.data());
                hl_c2s_axis(ld, nsc, nsab, sc.hrr_b0.data(), sc.work_b.data());
            }
            hl_transpose_2d(nscd, nsab, sc.work_b.data(), sph_dst);
        };

        if (M_bra == 1 && M_ket == 1) {
            const int si = sw_bra ? gb.sj : gb.si, sj = sw_bra ? gb.si : gb.sj;
            const int sk = sw_ket ? gk.sj : gk.si, sl = sw_ket ? gk.si : gk.sj;
            const bool diag_ab = (si == sj), diag_cd = (sk == sl), diag_abcd = (ig == jg);
            const size_t full_cart = size_t(nab) * ncd;
            if (sc.e0f0_dbl.size() < full_cart) sc.e0f0_dbl.resize(full_cart);
            std::memset(sc.e0f0_dbl.data(), 0, full_cart * sizeof(double));
            const size_t n_surv = surv.size();
            for (size_t k0 = 0; k0 < n_surv; k0 += kSimdW) {
                const int cnt = int(std::min<size_t>(kSimdW, n_surv - k0));
                uint32_t pi_a[kSimdW], pj_a[kSimdW];
                for (int l = 0; l < cnt; ++l) {
                    pi_a[l] = gb.prim_off + surv[k0 + l].first;
                    pj_a[l] = gk.prim_off + surv[k0 + l].second;
                }
                eval_1dhrr_pairs(pi_a, pj_a, cnt);
                accum_1dhrr_hsum(sc.e0f0_dbl.data(), ncd);
            }
            if (opt.cart) {
                constexpr int B_TILE = 32;
                for (int ab0 = 0; ab0 < nab; ab0 += B_TILE) {
                    const int B = std::min(B_TILE, nab - ab0);
                    contract_strip(sc.e0f0_dbl.data() + size_t(ab0) * ncd,
                                   si, sj, sk, sl, na, nb, nc, nd, ab0, B, ncd,
                                   diag_ab, diag_cd, diag_abcd);
                }
            } else {
                if ((int)sc.canon_sph.size() < nsph_q) sc.canon_sph.resize(nsph_q);
                cart_abcd_to_sph(sc.e0f0_dbl.data(), sc.canon_sph.data());
                contract_full(sc.canon_sph.data(), si, sj, sk, sl,
                              nsa, nsb, nsc, nsd, diag_ab, diag_cd, diag_abcd);
            }
            return;
        }

        // Case 2 (two-center lb >= 3 or ld >= 3, spherical): W-wide SIMD 1D-HRR + deferred flat C2S
        const size_t cart_q = size_t(nab) * ncd;
        if (sc.stage_e0f0.size() < size_t(M_ket) * cart_q) sc.stage_e0f0.resize(size_t(M_ket) * cart_q);
        if (sc.blocks_buf.size() < size_t(M_bra) * size_t(M_ket) * nsph_q)
            sc.blocks_buf.resize(size_t(M_bra) * size_t(M_ket) * nsph_q);
        if ((int)sc.row_vec.size() < ncd_pad) sc.row_vec.resize(ncd_pad);
        if ((int)sc.row_lanes.size() < kSimdW * ncd_pad) sc.row_lanes.resize(size_t(kSimdW) * ncd_pad);
        if ((int)sc.canon_sph.size() < nsph_q) sc.canon_sph.resize(nsph_q);

        auto accum_1dhrr_pb_stage = [&](const uint32_t* pj_a, int cnt, uint32_t& stage_mask) {
            if (M_ket == 1) {
                double* dst = sc.stage_e0f0.data();
                if ((stage_mask & 1u) == 0) {
                    stage_mask = 1u;
                    std::memset(dst, 0, cart_q * sizeof(double));
                }
                accum_1dhrr_hsum(dst, ncd);
                return;
            }
            double w_mat[kSimdW][32];
            uint32_t batch_mask = 0;
            for (int l = 0; l < cnt; ++l) {
                std::memset(w_mat[l], 0, size_t(M_ket) * sizeof(double));
                const uint32_t pj = pj_a[l];
                for (uint32_t mwi = opt.member_offsets[pj]; mwi < opt.member_offsets[pj + 1]; ++mwi) {
                    w_mat[l][opt.member_weights[mwi].im] = opt.member_weights[mwi].w;
                    batch_mask |= (1u << opt.member_weights[mwi].im);
                }
            }
            if (batch_mask == 0) return;
            const uint32_t new_mask = batch_mask & ~stage_mask;
            const Vec* Ix = sc.I1d_vec.data();
            const Vec* Iy = Ix + tot_ax;
            const Vec* Iz = Iy + tot_ax;
            double* rl = sc.row_lanes.data();
            for (int ab = 0; ab < nab; ++ab) {
                const int a = ab / nb, b = ab % nb;
                const Vec* px_ab = Ix + carts[la].lx[a] * str_a + carts[lb].lx[b] * str_b;
                const Vec* py_ab = Iy + carts[la].ly[a] * str_a + carts[lb].ly[b] * str_b;
                const Vec* pz_ab = Iz + carts[la].lz[a] * str_a + carts[lb].lz[b] * str_b;
                Vec* rv = sc.row_vec.data();
                for (int cd = 0; cd < ncd; ++cd) {
                    const Vec* px = px_ab + cd_xoff[cd];
                    const Vec* py = py_ab + cd_yoff[cd];
                    const Vec* pz = pz_ab + cd_zoff[cd];
                    Vec acc = v_mul(px[0], v_mul(py[0], pz[0]));
                    for (int r = 1; r < Nr; ++r) acc = v_fmadd(px[r], v_mul(py[r], pz[r]), acc);
                    rv[cd] = acc;
                }
                v_unpack_lanes(rv, rl, ncd_pad, ncd);
                uint32_t m = batch_mask;
                while (m) {
                    const int jm = __builtin_ctz(m);
                    m &= (m - 1);
                    double* dst = sc.stage_e0f0.data() + size_t(jm) * cart_q + size_t(ab) * ncd;
                    bool cur_z = ((new_mask & (1u << jm)) != 0);
                    int l = 0;
#if JK_SIMD_WIDTH == 8
                    if (cnt == 8) {
                        if (cur_z)
                            hl_fma8_pd<true>(dst, rl+0*ncd_pad, rl+1*ncd_pad, rl+2*ncd_pad, rl+3*ncd_pad,
                                             rl+4*ncd_pad, rl+5*ncd_pad, rl+6*ncd_pad, rl+7*ncd_pad,
                                             w_mat[0][jm], w_mat[1][jm], w_mat[2][jm], w_mat[3][jm],
                                             w_mat[4][jm], w_mat[5][jm], w_mat[6][jm], w_mat[7][jm], ncd);
                        else
                            hl_fma8_pd<false>(dst, rl+0*ncd_pad, rl+1*ncd_pad, rl+2*ncd_pad, rl+3*ncd_pad,
                                              rl+4*ncd_pad, rl+5*ncd_pad, rl+6*ncd_pad, rl+7*ncd_pad,
                                              w_mat[0][jm], w_mat[1][jm], w_mat[2][jm], w_mat[3][jm],
                                              w_mat[4][jm], w_mat[5][jm], w_mat[6][jm], w_mat[7][jm], ncd);
                        cur_z = false; l = 8;
                    }
#endif
                    for (; l + 4 <= cnt; l += 4) {
                        if (cur_z) {
                            hl_fma4_pd<true>(dst, rl+(l+0)*ncd_pad, rl+(l+1)*ncd_pad, rl+(l+2)*ncd_pad, rl+(l+3)*ncd_pad,
                                             w_mat[l+0][jm], w_mat[l+1][jm], w_mat[l+2][jm], w_mat[l+3][jm], ncd);
                            cur_z = false;
                        } else {
                            hl_fma4_pd<false>(dst, rl+(l+0)*ncd_pad, rl+(l+1)*ncd_pad, rl+(l+2)*ncd_pad, rl+(l+3)*ncd_pad,
                                              w_mat[l+0][jm], w_mat[l+1][jm], w_mat[l+2][jm], w_mat[l+3][jm], ncd);
                        }
                    }
                    for (; l < cnt; ++l) {
                        const double wl = w_mat[l][jm];
                        if (wl == 0.0) { if (cur_z) { std::memset(dst, 0, size_t(ncd)*sizeof(double)); cur_z = false; } continue; }
                        if (cur_z) { hl_scale_pd(dst, rl + size_t(l)*ncd_pad, wl, ncd); cur_z = false; }
                        else hl_axpy_pd(dst, rl + size_t(l)*ncd_pad, wl, ncd);
                    }
                }
            }
            stage_mask |= batch_mask;
        };

        uint32_t row_nz_mask[32] = {0};
        const size_t n_surv = surv.size();
        size_t idx = 0;
        while (idx < n_surv) {
            const int pa = surv[idx].first;
            size_t idx_end = idx + 1;
            while (idx_end < n_surv && surv[idx_end].first == pa) ++idx_end;
            const uint32_t pi = gb.prim_off + pa;
            uint16_t bra_im[32]; double bra_w[32]; int n_bra_act = 0;
            if (M_bra == 1) { bra_im[0] = 0; bra_w[0] = 1.0; n_bra_act = 1; }
            else {
                for (uint32_t mwi = opt.member_offsets[pi]; mwi < opt.member_offsets[pi + 1]; ++mwi) {
                    bra_im[n_bra_act] = opt.member_weights[mwi].im;
                    bra_w[n_bra_act] = opt.member_weights[mwi].w;
                    ++n_bra_act;
                }
            }
            if (n_bra_act == 0) { idx = idx_end; continue; }

            uint32_t stage_mask = 0;
            uint32_t pi_a[kSimdW], pj_a[kSimdW]; int cnt = 0;
            for (size_t k = idx; k < idx_end; ++k) {
                const uint32_t pj = gk.prim_off + surv[k].second;
                if (M_ket > 1 && opt.member_offsets[pj] == opt.member_offsets[pj + 1]) continue;
                pi_a[cnt] = pi; pj_a[cnt] = pj;
                if (++cnt == kSimdW) { eval_1dhrr_pairs(pi_a, pj_a, cnt); accum_1dhrr_pb_stage(pj_a, cnt, stage_mask); cnt = 0; }
            }
            if (cnt > 0) { eval_1dhrr_pairs(pi_a, pj_a, cnt); accum_1dhrr_pb_stage(pj_a, cnt, stage_mask); }

            uint32_t m_ket = stage_mask;
            while (m_ket) {
                const int jm = __builtin_ctz(m_ket); m_ket &= (m_ket - 1);
                cart_abcd_to_sph(sc.stage_e0f0.data() + size_t(jm) * cart_q, sc.canon_sph.data());
                const uint32_t bit = (1u << jm);
                for (int bi = 0; bi < n_bra_act; ++bi) {
                    const int im = bra_im[bi];
                    if (ig == jg && jm > im) continue;
                    const double wi = bra_w[bi];
                    double* dst = sc.blocks_buf.data() + size_t(im * M_ket + jm) * nsph_q;
                    if ((row_nz_mask[im] & bit) == 0) {
                        row_nz_mask[im] |= bit;
                        if (wi == 1.0) std::memcpy(dst, sc.canon_sph.data(), size_t(nsph_q)*sizeof(double));
                        else hl_scale_pd(dst, sc.canon_sph.data(), wi, nsph_q);
                    } else {
                        hl_axpy_pd(dst, sc.canon_sph.data(), wi, nsph_q);
                    }
                }
            }
            idx = idx_end;
        }
        const uint32_t moff_b = opt.group_mem_off[g_bra], moff_k = opt.group_mem_off[g_ket];
        for (int im = 0; im < M_bra; ++im) {
            uint32_t nz = row_nz_mask[im];
            if (nz == 0) continue;
            const int s0b = opt.group_mem_si[moff_b + im], s1b = opt.group_mem_sj[moff_b + im];
            const int si = sw_bra ? s1b : s0b, sj = sw_bra ? s0b : s1b;
            const bool diag_ab = (si == sj);
            while (nz) {
                const int jm = __builtin_ctz(nz); nz &= (nz - 1);
                const int s0k = opt.group_mem_si[moff_k + jm], s1k = opt.group_mem_sj[moff_k + jm];
                const int sk = sw_ket ? s1k : s0k, sl = sw_ket ? s0k : s1k;
                contract_full(sc.blocks_buf.data() + size_t(im * M_ket + jm) * nsph_q,
                              si, sj, sk, sl, nsa, nsb, nsc, nsd, diag_ab, sk == sl, (ig == jg && im == jm));
            }
        }
        return;
    }

    if (M_bra == 1 && M_ket == 1) {
        const int si = sw_bra ? gb.sj : gb.si;
        const int sj = sw_bra ? gb.si : gb.sj;
        const int sk = sw_ket ? gk.sj : gk.si;
        const int sl = sw_ket ? gk.si : gk.sj;
        const bool diag_ab = (si == sj), diag_cd = (sk == sl), diag_abcd = (ig == jg);

        const size_t n_surv = surv.size();
        if (n_surv == 1 && nene <= 8192ULL) {
            const uint16_t key = uint16_t((la << 9) | (lb << 6) | (lc << 3) | ld);
            if (sc.q1_key_to_slot.empty()) sc.q1_key_to_slot.assign(4096, -1);
            int16_t slot = sc.q1_key_to_slot[key];
            if (slot < 0) {
                slot = int16_t(sc.q1_buckets.size());
                sc.q1_buckets.push_back(HighLQ1Bucket{key, 0, {}});
                sc.q1_key_to_slot[key] = slot;
            }
            auto& b = sc.q1_buckets[slot];
            if (b.count == 0) sc.q1_nonempty.push_back(slot);
            const uint32_t pi = gb.prim_off + surv[0].first;
            const uint32_t pj = gk.prim_off + surv[0].second;
            auto& it = b.items[b.count++];
            it.p = opt.flat_p[pi];
            it.q = opt.flat_p[pj];
            it.h2p = opt.flat_h2p[pi];
            it.h2q = opt.flat_h2p[pj];
            it.g = opt.flat_g_over_p[pi] * opt.flat_g_over_p[pj];
            it.pa[0] = opt.flat_px[pi] - cA[0];
            it.pa[1] = opt.flat_py[pi] - cA[1];
            it.pa[2] = opt.flat_pz[pi] - cA[2];
            it.qc[0] = opt.flat_px[pj] - cC[0];
            it.qc[1] = opt.flat_py[pj] - cC[1];
            it.qc[2] = opt.flat_pz[pj] - cC[2];
            it.pq[0] = opt.flat_px[pi] - opt.flat_px[pj];
            it.pq[1] = opt.flat_py[pi] - opt.flat_py[pj];
            it.pq[2] = opt.flat_pz[pi] - opt.flat_pz[pj];
            it.ab[0] = AB[0]; it.ab[1] = AB[1]; it.ab[2] = AB[2];
            it.cd[0] = CD[0]; it.cd[1] = CD[1]; it.cd[2] = CD[2];
            it.si = si; it.sj = sj; it.sk = sk; it.sl = sl;
            it.diag_abcd = diag_abcd ? 1 : 0;
            if (b.count == kSimdW) {
                hl_flush_q1_bucket(slot, opt.cart, sc, contract_full, contract_strip);
            }
            return;
        }

        if (sc.e0f0_dbl.size() < nene) sc.e0f0_dbl.resize(nene);

        if (nene <= 24576ULL && n_surv > size_t(kSimdW)) {
            // Accumulate in Vec across all W-batches, then single v_hsum pass at the end
            if (sc.e0f0_vec.size() < nene) sc.e0f0_vec.resize(nene);
            bool first = true;
            for (size_t k0 = 0; k0 < n_surv; k0 += kSimdW) {
                const int cnt = int(std::min<size_t>(kSimdW, n_surv - k0));
                uint32_t pi_a[kSimdW], pj_a[kSimdW];
                for (int l = 0; l < cnt; ++l) {
                    pi_a[l] = gb.prim_off + surv[k0 + l].first;
                    pj_a[l] = gk.prim_off + surv[k0 + l].second;
                }
                eval_vrr_for_pairs(pi_a, pj_a, cnt);
                if (first) {
                    assemble_e0f0_vec<false>(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), sc.e0f0_vec.data());
                    first = false;
                } else {
                    assemble_e0f0_vec<true>(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), sc.e0f0_vec.data());
                }
            }
            for (size_t i = 0; i < nene; ++i) sc.e0f0_dbl[i] = v_hsum(sc.e0f0_vec[i]);
        } else {
            std::memset(sc.e0f0_dbl.data(), 0, nene * sizeof(double));
            for (size_t k0 = 0; k0 < n_surv; k0 += kSimdW) {
                const int cnt = int(std::min<size_t>(kSimdW, n_surv - k0));
                uint32_t pi_a[kSimdW], pj_a[kSimdW];
                for (int l = 0; l < cnt; ++l) {
                    pi_a[l] = gb.prim_off + surv[k0 + l].first;
                    pj_a[l] = gk.prim_off + surv[k0 + l].second;
                }
                eval_vrr_for_pairs(pi_a, pj_a, cnt);
                assemble_e0f0_hsum_add(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), sc.e0f0_dbl.data());
            }
        }

        if (opt.cart) {
            const size_t n_cart_q = size_t(nab) * ncd;
            if (sc.canon_sph.size() < n_cart_q) sc.canon_sph.resize(n_cart_q);
            finish_e0f0_to_target(sc.e0f0_dbl.data(), sc.canon_sph.data());
            constexpr int B_TILE = 32;
            for (int ab0 = 0; ab0 < nab; ab0 += B_TILE) {
                const int B = std::min(B_TILE, nab - ab0);
                contract_strip(sc.canon_sph.data() + size_t(ab0) * ncd,
                               si, sj, sk, sl, na, nb, nc, nd, ab0, B, ncd,
                               diag_ab, diag_cd, diag_abcd);
            }
        } else {
            if ((int)sc.canon_sph.size() < nsph_q) sc.canon_sph.resize(nsph_q);
            finish_e0f0_to_target(sc.e0f0_dbl.data(), sc.canon_sph.data());
            contract_full(sc.canon_sph.data(), si, sj, sk, sl,
                          nsa, nsb, nsc, nsd, diag_ab, diag_cd, diag_abcd);
        }
        return;
    }

    // Case 2: General contraction (M_bra > 1 || M_ket > 1, spherical !opt.cart)
    // Two-stage factored contraction ENTIRELY in compact [e,0|f,0] space!
    // Both ket HRR+C2S and bra HRR+C2S are deferred until AFTER all primitive contractions finish
    // (runs ONCE per nonzero (im, jm) shell quartet!).
    if (sc.e0f0_vec.size() < nene) sc.e0f0_vec.resize(nene);
    if (sc.stage_e0f0.size() < size_t(M_ket) * nene) sc.stage_e0f0.resize(size_t(M_ket) * nene);
    if (sc.row_lanes.size() < size_t(kSimdW) * nf_pad) sc.row_lanes.resize(size_t(kSimdW) * nf_pad);
    if ((int)sc.canon_sph.size() < nsph_q) sc.canon_sph.resize(nsph_q);

    auto accum_pb_batch_e0f0 = [&](const uint32_t* pj_a, int cnt, uint32_t& stage_mask) {
        if (M_ket == 1) {
            double* dst = sc.stage_e0f0.data();
            if ((stage_mask & 1u) == 0) {
                stage_mask = 1u;
                std::memset(dst, 0, nene * sizeof(double));
            }
            assemble_e0f0_hsum_add(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), dst);
            return;
        }

        double w_mat[kSimdW][32];
        uint32_t batch_mask = 0;
        for (int l = 0; l < cnt; ++l) {
            std::memset(w_mat[l], 0, size_t(M_ket) * sizeof(double));
            const uint32_t pj = pj_a[l];
            for (uint32_t mwi = opt.member_offsets[pj]; mwi < opt.member_offsets[pj + 1]; ++mwi) {
                const auto& mw = opt.member_weights[mwi];
                w_mat[l][mw.im] = mw.w;
                batch_mask |= (1u << mw.im);
            }
        }
        if (batch_mask == 0) return;

        assemble_e0f0_vec<false>(pe, pf, LAB, LCD, Nr, sc.vrr_1d.data(), sc.e0f0_vec.data());

        const uint32_t new_mask = batch_mask & ~stage_mask;
        double* rl = sc.row_lanes.data();
        for (int e = 0; e < ne; ++e) {
            v_unpack_lanes(sc.e0f0_vec.data() + size_t(e) * nf, rl, nf_pad, nf);
            uint32_t m = batch_mask;
            while (m) {
                const int jm = __builtin_ctz(m);
                m &= (m - 1);
                double* dst = sc.stage_e0f0.data() + size_t(jm) * nene + size_t(e) * nf;
                const bool zinit = ((new_mask & (1u << jm)) != 0);
                int l = 0;
#if JK_SIMD_WIDTH == 8
                if (cnt == 8) {
                    if (zinit) {
                        hl_fma8_pd<true>(dst,
                                         rl + 0 * nf_pad, rl + 1 * nf_pad, rl + 2 * nf_pad, rl + 3 * nf_pad,
                                         rl + 4 * nf_pad, rl + 5 * nf_pad, rl + 6 * nf_pad, rl + 7 * nf_pad,
                                         w_mat[0][jm], w_mat[1][jm], w_mat[2][jm], w_mat[3][jm],
                                         w_mat[4][jm], w_mat[5][jm], w_mat[6][jm], w_mat[7][jm], nf);
                    } else {
                        hl_fma8_pd<false>(dst,
                                          rl + 0 * nf_pad, rl + 1 * nf_pad, rl + 2 * nf_pad, rl + 3 * nf_pad,
                                          rl + 4 * nf_pad, rl + 5 * nf_pad, rl + 6 * nf_pad, rl + 7 * nf_pad,
                                          w_mat[0][jm], w_mat[1][jm], w_mat[2][jm], w_mat[3][jm],
                                          w_mat[4][jm], w_mat[5][jm], w_mat[6][jm], w_mat[7][jm], nf);
                    }
                    l = 8;
                }
#endif
                bool cur_z = zinit;
                for (; l + 4 <= cnt; l += 4) {
                    if (cur_z) {
                        hl_fma4_pd<true>(dst,
                                         rl + (l + 0) * nf_pad, rl + (l + 1) * nf_pad,
                                         rl + (l + 2) * nf_pad, rl + (l + 3) * nf_pad,
                                         w_mat[l + 0][jm], w_mat[l + 1][jm],
                                         w_mat[l + 2][jm], w_mat[l + 3][jm], nf);
                        cur_z = false;
                    } else {
                        hl_fma4_pd<false>(dst,
                                          rl + (l + 0) * nf_pad, rl + (l + 1) * nf_pad,
                                          rl + (l + 2) * nf_pad, rl + (l + 3) * nf_pad,
                                          w_mat[l + 0][jm], w_mat[l + 1][jm],
                                          w_mat[l + 2][jm], w_mat[l + 3][jm], nf);
                    }
                }
                for (; l < cnt; ++l) {
                    const double wl = w_mat[l][jm];
                    if (wl == 0.0) {
                        if (cur_z) { std::memset(dst, 0, size_t(nf) * sizeof(double)); cur_z = false; }
                        continue;
                    }
                    if (cur_z) {
                        hl_scale_pd(dst, rl + size_t(l) * nf_pad, wl, nf);
                        cur_z = false;
                    } else {
                        hl_axpy_pd(dst, rl + size_t(l) * nf_pad, wl, nf);
                    }
                }
            }
        }
        stage_mask |= batch_mask;
    };

    // Fast subcase: M_bra == 1 && M_ket > 1 -> accumulate ALL (pa, pb) into stage_e0f0,
    // then run HRR+C2S + contract_full ONCE per active jm!
    if (M_bra == 1) {
        uint32_t stage_mask = 0;
        const size_t n_surv = surv.size();
        for (size_t k0 = 0; k0 < n_surv; k0 += kSimdW) {
            uint32_t pi_a[kSimdW], pj_a[kSimdW];
            int cnt = 0;
            for (size_t k = k0; k < std::min(n_surv, k0 + size_t(kSimdW)); ++k) {
                const uint32_t pj = gk.prim_off + surv[k].second;
                if (opt.member_offsets[pj] == opt.member_offsets[pj + 1]) continue;
                pi_a[cnt] = gb.prim_off + surv[k].first;
                pj_a[cnt] = pj;
                ++cnt;
            }
            if (cnt == 0) continue;
            eval_vrr_for_pairs(pi_a, pj_a, cnt);
            accum_pb_batch_e0f0(pj_a, cnt, stage_mask);
        }
        if (stage_mask == 0) return;

        const uint32_t moff_b = opt.group_mem_off[g_bra];
        const uint32_t moff_k = opt.group_mem_off[g_ket];
        const int s0b = opt.group_mem_si[moff_b], s1b = opt.group_mem_sj[moff_b];
        const int si = sw_bra ? s1b : s0b, sj = sw_bra ? s0b : s1b;
        const bool diag_ab = (si == sj);
        uint32_t m = stage_mask;
        while (m) {
            const int jm = __builtin_ctz(m);
            m &= (m - 1);
            if (ig == jg && jm > 0) break;
            finish_e0f0_to_target(sc.stage_e0f0.data() + size_t(jm) * nene, sc.canon_sph.data());
            const int s0k = opt.group_mem_si[moff_k + jm], s1k = opt.group_mem_sj[moff_k + jm];
            const int sk = sw_ket ? s1k : s0k, sl = sw_ket ? s0k : s1k;
            contract_full(sc.canon_sph.data(), si, sj, sk, sl,
                          nsa, nsb, nsc, nsd, diag_ab, sk == sl, (ig == jg && jm == 0));
        }
        return;
    }

    // General subcase: M_bra > 1 (M_ket >= 1)
    // Defer BOTH ket and bra HRR+C2S to the very end if blocks_buf fits <= 4 MB (covers all g pairs!).
    const bool defer_all_hrr = (size_t(M_bra) * size_t(M_ket) * nene <= 524288ULL);
    const size_t blk_stride = defer_all_hrr ? nene : size_t(nsph_q);
    const size_t need_blocks = size_t(M_bra) * size_t(M_ket) * blk_stride;
    if (sc.blocks_buf.size() < need_blocks) sc.blocks_buf.resize(need_blocks);

    uint32_t row_nz_mask[32] = {0};
    const size_t n_surv = surv.size();
    size_t idx = 0;
    while (idx < n_surv) {
        const int pa = surv[idx].first;
        size_t idx_end = idx + 1;
        while (idx_end < n_surv && surv[idx_end].first == pa) ++idx_end;

        const uint32_t pi = gb.prim_off + pa;
        uint16_t bra_im[32];
        double bra_w[32];
        int n_bra_act = 0;
        for (uint32_t mwi = opt.member_offsets[pi]; mwi < opt.member_offsets[pi + 1]; ++mwi) {
            bra_im[n_bra_act] = opt.member_weights[mwi].im;
            bra_w[n_bra_act] = opt.member_weights[mwi].w;
            ++n_bra_act;
        }
        if (n_bra_act == 0) { idx = idx_end; continue; }

        uint32_t stage_mask = 0;
        uint32_t pi_a[kSimdW], pj_a[kSimdW];
        int cnt = 0;
        for (size_t k = idx; k < idx_end; ++k) {
            const uint32_t pj = gk.prim_off + surv[k].second;
            if (M_ket > 1 && opt.member_offsets[pj] == opt.member_offsets[pj + 1]) continue;
            pi_a[cnt] = pi;
            pj_a[cnt] = pj;
            if (++cnt == kSimdW) {
                eval_vrr_for_pairs(pi_a, pj_a, cnt);
                accum_pb_batch_e0f0(pj_a, cnt, stage_mask);
                cnt = 0;
            }
        }
        if (cnt > 0) {
            eval_vrr_for_pairs(pi_a, pj_a, cnt);
            accum_pb_batch_e0f0(pj_a, cnt, stage_mask);
        }

        uint32_t m_ket = stage_mask;
        while (m_ket) {
            const int jm = __builtin_ctz(m_ket);
            m_ket &= (m_ket - 1);
            const double* src_blk = sc.stage_e0f0.data() + size_t(jm) * nene;
            if (!defer_all_hrr) {
                finish_e0f0_to_target(src_blk, sc.canon_sph.data());
                src_blk = sc.canon_sph.data();
            }
            const uint32_t bit = (1u << jm);
            for (int bi = 0; bi < n_bra_act; ++bi) {
                const int im = bra_im[bi];
                if (ig == jg && jm > im) continue;
                const double wi = bra_w[bi];
                double* dst = sc.blocks_buf.data() + size_t(im * M_ket + jm) * blk_stride;
                if ((row_nz_mask[im] & bit) == 0) {
                    row_nz_mask[im] |= bit;
                    if (wi == 1.0) std::memcpy(dst, src_blk, blk_stride * sizeof(double));
                    else hl_scale_pd(dst, src_blk, wi, int(blk_stride));
                } else {
                    hl_axpy_pd(dst, src_blk, wi, int(blk_stride));
                }
            }
        }
        idx = idx_end;
    }

    const uint32_t moff_b = opt.group_mem_off[g_bra];
    const uint32_t moff_k = opt.group_mem_off[g_ket];
    for (int im = 0; im < M_bra; ++im) {
        uint32_t nz = row_nz_mask[im];
        if (nz == 0) continue;
        const int s0b = opt.group_mem_si[moff_b + im];
        const int s1b = opt.group_mem_sj[moff_b + im];
        const int si = sw_bra ? s1b : s0b;
        const int sj = sw_bra ? s0b : s1b;
        const bool diag_ab = (si == sj);
        while (nz) {
            const int jm = __builtin_ctz(nz);
            nz &= (nz - 1);
            const int s0k = opt.group_mem_si[moff_k + jm];
            const int s1k = opt.group_mem_sj[moff_k + jm];
            const int sk = sw_ket ? s1k : s0k;
            const int sl = sw_ket ? s0k : s1k;
            const bool diag_abcd = (ig == jg && im == jm);
            const double* blk_ptr = sc.blocks_buf.data() + size_t(im * M_ket + jm) * blk_stride;
            if (defer_all_hrr) {
                finish_e0f0_to_target(blk_ptr, sc.canon_sph.data());
                contract_full(sc.canon_sph.data(), si, sj, sk, sl,
                              nsa, nsb, nsc, nsd, diag_ab, sk == sl, diag_abcd);
            } else {
                contract_full(blk_ptr, si, sj, sk, sl,
                              nsa, nsb, nsc, nsd, diag_ab, sk == sl, diag_abcd);
            }
        }
    }
}

#if JK_SIMD_WIDTH == 4
} // namespace jk_avx2
#else
} // namespace jk_avx512
#endif
