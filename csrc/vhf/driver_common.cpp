// Shared ISA-independent + AVX2 helper TU:
// - prepare_vhfopt (env_work deduplicated s/p scaling, union-find splitting, 3D Morton order,
//   T=0 self-ERI Schwarz bounds, 32B GroupHot, 40B hot SoA streams, suffix arrays, M_contrib)
// - Solid harmonics C^(l) (l = 0..6 in long double), cart_to_sph_general, pair_hrr_general
// - contract_k_general, contract_k_strip_cart
// - Entry dm gather + shell-block Frobenius norms + sign-coherence metric, exit Regime 1 & Regime 2 reductions.

#include "jk_data.h"
#include "special_tables.h"

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>

namespace jk {

const uint8_t kClassL[55][4] = {
    {0,0,0,0},
    {1,0,0,0}, {1,0,1,0},
    {1,1,0,0}, {1,1,1,0}, {1,1,1,1},
    {2,0,0,0}, {2,0,1,0}, {2,0,1,1}, {2,0,2,0},
    {2,1,0,0}, {2,1,1,0}, {2,1,1,1}, {2,1,2,0}, {2,1,2,1},
    {2,2,0,0}, {2,2,1,0}, {2,2,1,1}, {2,2,2,0}, {2,2,2,1}, {2,2,2,2},
    {3,0,0,0}, {3,0,1,0}, {3,0,1,1}, {3,0,2,0}, {3,0,2,1}, {3,0,2,2}, {3,0,3,0},
    {3,1,0,0}, {3,1,1,0}, {3,1,1,1}, {3,1,2,0}, {3,1,2,1}, {3,1,2,2}, {3,1,3,0}, {3,1,3,1},
    {3,2,0,0}, {3,2,1,0}, {3,2,1,1}, {3,2,2,0}, {3,2,2,1}, {3,2,2,2}, {3,2,3,0}, {3,2,3,1}, {3,2,3,2},
    {3,3,0,0}, {3,3,1,0}, {3,3,1,1}, {3,3,2,0}, {3,3,2,1}, {3,3,2,2}, {3,3,3,0}, {3,3,3,1}, {3,3,3,2}, {3,3,3,3}
};

// Direct lookup for canonical (la>=lb, lc>=ld, (la,lb) >= (lc,ld))
const int8_t kClassIdTable[4][4][4][4] = {
    // la = 0
    {{{0,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}}},
    // la = 1
    {{{1,-1,-1,-1},{2,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{3,-1,-1,-1},{4,5,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}}},
    // la = 2
    {{{6,-1,-1,-1},{7,8,-1,-1},{9,-1,-1,-1},{-1,-1,-1,-1}},
     {{10,-1,-1,-1},{11,12,-1,-1},{13,14,-1,-1},{-1,-1,-1,-1}},
     {{15,-1,-1,-1},{16,17,-1,-1},{18,19,20,-1},{-1,-1,-1,-1}},
     {{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1},{-1,-1,-1,-1}}},
    // la = 3
    {{{21,-1,-1,-1},{22,23,-1,-1},{24,25,26,-1},{27,-1,-1,-1}},
     {{28,-1,-1,-1},{29,30,-1,-1},{31,32,33,-1},{34,35,-1,-1}},
     {{36,-1,-1,-1},{37,38,-1,-1},{39,40,41,-1},{42,43,44,-1}},
     {{45,-1,-1,-1},{46,47,-1,-1},{48,49,50,-1},{51,52,53,54}}}
};

static constexpr uint16_t pair_ne(int la, int lb) {
    uint16_t s = 0;
    for (int l = la; l <= la + lb; ++l) s += uint16_t((l + 1) * (l + 2) / 2);
    return s;
}

#define CLASS_PROP(fn) \
    fn(0),fn(1),fn(2),fn(3),fn(4),fn(5),fn(6),fn(7),fn(8),fn(9), \
    fn(10),fn(11),fn(12),fn(13),fn(14),fn(15),fn(16),fn(17),fn(18),fn(19), \
    fn(20),fn(21),fn(22),fn(23),fn(24),fn(25),fn(26),fn(27),fn(28),fn(29), \
    fn(30),fn(31),fn(32),fn(33),fn(34),fn(35),fn(36),fn(37),fn(38),fn(39), \
    fn(40),fn(41),fn(42),fn(43),fn(44),fn(45),fn(46),fn(47),fn(48),fn(49), \
    fn(50),fn(51),fn(52),fn(53),fn(54)

#define C_NE(i) pair_ne(kClassL[i][0], kClassL[i][1])
#define C_NF(i) pair_ne(kClassL[i][2], kClassL[i][3])
#define C_NENF(i) uint16_t(C_NE(i) * C_NF(i))
#define C_NABCD(i) uint16_t(ncart(kClassL[i][0]) * ncart(kClassL[i][1]) * ncart(kClassL[i][2]) * ncart(kClassL[i][3]))

const uint16_t kClassNe[55] = { CLASS_PROP(C_NE) };
const uint16_t kClassNf[55] = { CLASS_PROP(C_NF) };
const uint16_t kClassNeNf[55] = { CLASS_PROP(C_NENF) };
const uint16_t kClassNabcd[55] = { CLASS_PROP(C_NABCD) };

#undef CLASS_PROP
#undef C_NE
#undef C_NF
#undef C_NENF
#undef C_NABCD

// Cartesian component (lx, ly, lz) tables for l = 0..12
struct CartList {
    uint8_t lx[91], ly[91], lz[91];
    int8_t idx[13][13]; // idx[lx][ly] for fixed l
    int count;
};

static const std::array<CartList, 13>& get_cart_lists() {
    static const std::array<CartList, 13> lists = []() {
        std::array<CartList, 13> arr{};
        for (int l = 0; l <= 12; ++l) {
            for (int a = 0; a <= 12; ++a)
                for (int b = 0; b <= 12; ++b)
                    arr[l].idx[a][b] = -1;
            int cnt = 0;
            for (int lx = l; lx >= 0; --lx) {
                for (int ly = l - lx; ly >= 0; --ly) {
                    int lz = l - lx - ly;
                    arr[l].lx[cnt] = uint8_t(lx);
                    arr[l].ly[cnt] = uint8_t(ly);
                    arr[l].lz[cnt] = uint8_t(lz);
                    arr[l].idx[lx][ly] = int8_t(cnt);
                    ++cnt;
                }
            }
            arr[l].count = cnt;
        }
        return arr;
    }();
    return lists;
}

static long double fact_ld(int n) {
    long double r = 1.0L;
    for (int i = 2; i <= n; ++i) r *= (long double)i;
    return r;
}

static long double binom_ld(int n, int k) {
    if (k < 0 || k > n) return 0.0L;
    return fact_ld(n) / (fact_ld(k) * fact_ld(n - k));
}

const SolidHarmonicsTable& get_solid_harmonics() {
    static const SolidHarmonicsTable tbl = []() {
        SolidHarmonicsTable t{};
        std::memset(t.mat, 0, sizeof(t.mat));
        const auto& carts = get_cart_lists();
        t.mat[0][0][0] = 1.0;
        t.nz[0].push_back({0, 0, 1.0});
        t.by_sph[0][0].push_back({0, 1.0});
        for (int i = 0; i < 3; ++i) {
            t.mat[1][i][i] = 1.0;
            t.nz[1].push_back({uint8_t(i), uint8_t(i), 1.0});
            t.by_sph[1][i].push_back({uint8_t(i), 1.0});
        }
        for (int l = 2; l <= 6; ++l) {
            for (int col = 0; col < 2 * l + 1; ++col) {
                int m = col - l;
                int mu = std::abs(m);
                long double pre = std::sqrt((long double)(2 - (m == 0 ? 1 : 0)) *
                                            fact_ld(l - mu) / fact_ld(l + mu));
                long double acc[28] = {0.0L};
                for (int k = 0; k <= (l - mu) / 2; ++k) {
                    long double ck = ((k & 1) ? -1.0L : 1.0L) * fact_ld(2 * l - 2 * k) /
                                     (std::ldexp(1.0L, l) * fact_ld(k) * fact_ld(l - k) * fact_ld(l - mu - 2 * k));
                    for (int p = 0; p <= k; ++p) {
                        for (int q = 0; q <= k - p; ++q) {
                            int s = k - p - q;
                            long double cmult = fact_ld(k) / (fact_ld(p) * fact_ld(q) * fact_ld(s));
                            int parity = (m < 0) ? 1 : 0;
                            for (int j = parity; j <= mu; j += 2) {
                                long double cj = (((j / 2) & 1) ? -1.0L : 1.0L) * binom_ld(mu, j);
                                int lx = 2 * p + mu - j;
                                int ly = 2 * q + j;
                                int ci = carts[l].idx[lx][ly];
                                acc[ci] += pre * ck * cmult * cj;
                            }
                        }
                    }
                }
                for (int ci = 0; ci < ncart(l); ++ci) {
                    double v = (double)acc[ci];
                    if (std::abs(v) > 1e-15) {
                        t.mat[l][ci][col] = v;
                        t.nz[l].push_back({uint8_t(ci), uint8_t(col), v});
                        t.by_sph[l][col].push_back({uint8_t(ci), v});
                    }
                }
            }
        }
        return t;
    }();
    return tbl;
}

// General pair HRR: transforms [e, 0] (la <= |e| <= la+lb) with n_cols trailing columns -> [a, b] (na*nb, n_cols)
void pair_hrr_general(int la, int lb, int n_cols, const double* AB,
                      const double* in_e, double* out_ab) {
    const auto& carts = get_cart_lists();
    if (lb == 0) {
        std::memcpy(out_ab, in_e, size_t(ncart(la)) * n_cols * sizeof(double));
        return;
    }
    const int Lmax = la + lb;
    // Offset of shell L in flattened [la..Lmax]
    int shell_off[14];
    int tot = 0;
    for (int L = la; L <= Lmax; ++L) {
        shell_off[L] = tot;
        tot += ncart(L);
    }
    // Work buffers ping-pong by current lb_cur = 0..lb
    // At step b_cur, we hold shells (L, b_cur) for L = la .. Lmax - b_cur
    std::vector<double> buf0(size_t(tot) * n_cols);
    std::vector<double> buf1;
    std::memcpy(buf0.data(), in_e, size_t(tot) * n_cols * sizeof(double));

    int cur_off[14];
    for (int L = la; L <= Lmax; ++L) cur_off[L] = shell_off[L];

    for (int b_cur = 0; b_cur < lb; ++b_cur) {
        const int b_next = b_cur + 1;
        const int nb_cur = ncart(b_cur);
        const int nb_next = ncart(b_next);
        int next_off[14];
        int next_tot = 0;
        for (int L = la; L <= Lmax - b_next; ++L) {
            next_off[L] = next_tot;
            next_tot += ncart(L) * nb_next;
        }
        buf1.resize(size_t(next_tot) * n_cols);

        for (int L = la; L <= Lmax - b_next; ++L) {
            const int na = ncart(L);
            const int na1 = ncart(L + 1);
            const double* src_L = buf0.data() + size_t(cur_off[L]) * n_cols;
            const double* src_L1 = buf0.data() + size_t(cur_off[L + 1]) * n_cols;
            double* dst = buf1.data() + size_t(next_off[L]) * n_cols;

            for (int ib = 0; ib < nb_next; ++ib) {
                int bx = carts[b_next].lx[ib];
                int by = carts[b_next].ly[ib];
                int bz = carts[b_next].lz[ib];
                int axis = (bx > 0) ? 0 : ((by > 0) ? 1 : 2);
                int bpx = bx - (axis == 0);
                int bpy = by - (axis == 1);
                int ib_prev = carts[b_cur].idx[bpx][bpy];
                const double ab_val = AB[axis];

                for (int ia = 0; ia < na; ++ia) {
                    int ax = carts[L].lx[ia] + (axis == 0);
                    int ay = carts[L].ly[ia] + (axis == 1);
                    int ia_plus = carts[L + 1].idx[ax][ay];
                    const double* p_plus = src_L1 + size_t(ia_plus * nb_cur + ib_prev) * n_cols;
                    const double* p_same = src_L + size_t(ia * nb_cur + ib_prev) * n_cols;
                    double* p_out = dst + size_t(ia * nb_next + ib) * n_cols;
                    int c = 0;
                    __m256d vab = _mm256_set1_pd(ab_val);
                    for (; c + 4 <= n_cols; c += 4) {
                        __m256d vp = _mm256_loadu_pd(p_plus + c);
                        __m256d vs = _mm256_loadu_pd(p_same + c);
                        _mm256_storeu_pd(p_out + c, _mm256_fmadd_pd(vab, vs, vp));
                    }
                    for (; c < n_cols; ++c) {
                        p_out[c] = p_plus[c] + ab_val * p_same[c];
                    }
                }
            }
        }
        buf0.swap(buf1);
        for (int L = la; L <= Lmax - b_next; ++L) cur_off[L] = next_off[L];
    }
    std::memcpy(out_ab, buf0.data(), size_t(ncart(la) * ncart(lb)) * n_cols * sizeof(double));
}

// General cart->sph transformation along axis of length ncart(l) -> nsph(l)
// Input shape: [n_outer, ncart(l), n_inner], Output shape: [n_outer, nsph(l), n_inner]
void cart_to_sph_general(int l, int n_outer, int n_inner,
                         const double* in_cart, double* out_sph) {
    const int nc = ncart(l);
    const int ns = nsph(l);
    if (l <= 1) {
        std::memcpy(out_sph, in_cart, size_t(n_outer) * nc * n_inner * sizeof(double));
        return;
    }
    const auto& sh = get_solid_harmonics();
    for (int o = 0; o < n_outer; ++o) {
        const double* src_o = in_cart + size_t(o) * nc * n_inner;
        double* dst_o = out_sph + size_t(o) * ns * n_inner;
        for (int s = 0; s < ns; ++s) {
            double* dst_s = dst_o + size_t(s) * n_inner;
            const auto& terms = sh.by_sph[l][s];
            const int nterms = (int)terms.size();
            if (nterms == 0) {
                std::memset(dst_s, 0, size_t(n_inner) * sizeof(double));
                continue;
            }
            const double* src0 = src_o + size_t(terms[0].first) * n_inner;
            const double c0 = terms[0].second;
            int k = 0;
            __m256d vc0 = _mm256_set1_pd(c0);
            for (; k + 4 <= n_inner; k += 4) {
                _mm256_storeu_pd(dst_s + k, _mm256_mul_pd(vc0, _mm256_loadu_pd(src0 + k)));
            }
            for (; k < n_inner; ++k) dst_s[k] = c0 * src0[k];

            for (int t = 1; t < nterms; ++t) {
                const double* srct = src_o + size_t(terms[t].first) * n_inner;
                const double ct = terms[t].second;
                __m256d vct = _mm256_set1_pd(ct);
                k = 0;
                for (; k + 4 <= n_inner; k += 4) {
                    __m256d vd = _mm256_loadu_pd(dst_s + k);
                    __m256d vs = _mm256_loadu_pd(srct + k);
                    _mm256_storeu_pd(dst_s + k, _mm256_fmadd_pd(vct, vs, vd));
                }
                for (; k < n_inner; ++k) dst_s[k] += ct * srct[k];
            }
        }
    }
}

// Reusable scratch for pair diagonal self-ERI evaluation (zero heap churn inside OpenMP loop)
struct PairDiagScratch {
    std::vector<double> I1d;
    std::vector<double> vrr;
    std::vector<double> h1;
};

static inline void eval_rys_roots_scalar(int Nr, double x, double* R, double* W) {
    if (x <= 0.0) {
        for (int r = 0; r < Nr; ++r) {
            R[r] = jk_tables::kRysZeroR[Nr][r];
            W[r] = jk_tables::kRysZeroW[Nr][r];
        }
        return;
    }
    const int xmax = jk_tables::kRysXmax[Nr];
    if (x >= double(xmax)) {
        const double inv_sx = 1.0 / std::sqrt(x);
        const double inv_x = inv_sx * inv_sx;
        const double* gh_z2 = jk_tables::kGHZ2Ptr[Nr];
        const double* gh_om = jk_tables::kGHOmegaPtr[Nr];
        for (int r = 0; r < Nr; ++r) {
            R[r] = gh_z2[r] * inv_x;
            W[r] = gh_om[r] * inv_sx;
        }
        return;
    }
    const int vecw = jk_tables::kRysVecW[Nr];
    const int it = std::min(int(x), xmax - 1);
    const double dx = x - (double(it) + 0.5);
    const double* row = jk_tables::kRysTabPtr[Nr] + size_t(it) * (12 * vecw);
    const __m256d vdx = _mm256_set1_pd(dx);
    alignas(32) double out[28];
    for (int off = 0; off < vecw; off += 4) {
        __m256d acc = _mm256_load_pd(row + 11 * vecw + off);
        for (int p = 10; p >= 0; --p) {
            acc = _mm256_fmadd_pd(acc, vdx, _mm256_load_pd(row + p * vecw + off));
        }
        _mm256_store_pd(out + off, acc);
    }
    for (int r = 0; r < Nr; ++r) {
        R[r] = out[2 * r];
        W[r] = out[2 * r + 1];
    }
}

// Evaluate diagonal pair self-ERI (ab_1 | ab_2) for primitive pairs (p, P) and (q, Q)
// with combined radial prefactor w_pref = g1 * g2 / sqrt(p + q).
static void eval_pair_self_eri_diag(int la, int lb,
                                    double p, const double* P,
                                    double q, const double* Q,
                                    double w_pref,
                                    const double* A, const double* B, bool cart,
                                    PairDiagScratch& sc, double* diag_out) {
    const int N_r = la + lb + 1;
    const int L = la + lb;
    const double inv_pq = 1.0 / (p + q);
    const double rp = q * inv_pq;
    const double rq = p * inv_pq;
    const double rho = p * rp;
    const double inv_2p = 0.5 / p;
    const double inv_2q = 0.5 / q;
    const double inv_2pq = 0.5 * inv_pq;
    const double PA[3] = {P[0] - A[0], P[1] - A[1], P[2] - A[2]};
    const double QA[3] = {Q[0] - A[0], Q[1] - A[1], Q[2] - A[2]};
    const double PQ[3] = {P[0] - Q[0], P[1] - Q[1], P[2] - Q[2]};
    const double AB[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    const double x = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);

    double R[16], W[16];
    eval_rys_roots_scalar(N_r, x, R, W);

    const int sa = la + 1, sb = lb + 1;
    const int stride_d = N_r;
    const int stride_c = sb * stride_d;
    const int stride_b = sa * stride_c;
    const int stride_a = sb * stride_b;
    const int total_1d = sa * stride_a;
    if ((int)sc.I1d.size() < 3 * total_1d) sc.I1d.resize(3 * total_1d);

    const int Lp1 = L + 1;
    if ((int)sc.vrr.size() < Lp1 * Lp1) sc.vrr.resize(Lp1 * Lp1);
    if ((int)sc.h1.size() < Lp1 * sb * Lp1) sc.h1.resize(Lp1 * sb * Lp1);
    double* vrr = sc.vrr.data();
    double* h1 = sc.h1.data();

    for (int ax = 0; ax < 3; ++ax) {
        double* dst_ax = sc.I1d.data() + ax * total_1d;
        for (int r = 0; r < N_r; ++r) {
            const double u = R[r];
            const double rpu = rp * u, rqu = rq * u;
            const double B00 = inv_2pq * u;
            const double B10 = inv_2p * (1.0 - rpu);
            const double B01 = inv_2q * (1.0 - rqu);
            const double C00 = PA[ax] - rpu * PQ[ax];
            const double D00 = QA[ax] + rqu * PQ[ax];
            const double w0 = (ax == 2) ? (w_pref * W[r]) : 1.0;

            vrr[0] = w0;
            for (int e = 0; e < L; ++e) {
                double val = C00 * vrr[e * Lp1 + 0];
                if (e > 0) val += e * B10 * vrr[(e - 1) * Lp1 + 0];
                vrr[(e + 1) * Lp1 + 0] = val;
            }
            for (int f = 0; f < L; ++f) {
                for (int e = 0; e <= L; ++e) {
                    double val = D00 * vrr[e * Lp1 + f];
                    if (f > 0) val += f * B01 * vrr[e * Lp1 + (f - 1)];
                    if (e > 0) val += e * B00 * vrr[(e - 1) * Lp1 + f];
                    vrr[e * Lp1 + (f + 1)] = val;
                }
            }
            for (int e = 0; e <= L; ++e)
                for (int f = 0; f <= L; ++f)
                    h1[(e * sb + 0) * Lp1 + f] = vrr[e * Lp1 + f];
            for (int b = 0; b < lb; ++b) {
                for (int a = 0; a <= L - (b + 1); ++a) {
                    for (int f = 0; f <= L; ++f) {
                        h1[(a * sb + (b + 1)) * Lp1 + f] =
                            h1[((a + 1) * sb + b) * Lp1 + f] + AB[ax] * h1[(a * sb + b) * Lp1 + f];
                    }
                }
            }
            for (int a = 0; a <= la; ++a) {
                for (int b = 0; b <= lb; ++b) {
                    double tmp[13][7];
                    for (int f = 0; f <= L; ++f) tmp[f][0] = h1[(a * sb + b) * Lp1 + f];
                    for (int d = 0; d < lb; ++d) {
                        for (int c = 0; c <= L - (d + 1); ++c) {
                            tmp[c][d + 1] = tmp[c + 1][d] + AB[ax] * tmp[c][d];
                        }
                    }
                    for (int c = 0; c <= la; ++c) {
                        for (int d = 0; d <= lb; ++d) {
                            dst_ax[a * stride_a + b * stride_b + c * stride_c + d * stride_d + r] = tmp[c][d];
                        }
                    }
                }
            }
        }
    }

    const auto& carts = get_cart_lists();
    const double* Ix = sc.I1d.data();
    const double* Iy = sc.I1d.data() + total_1d;
    const double* Iz = sc.I1d.data() + 2 * total_1d;

    if (cart) {
        const int na = ncart(la), nb = ncart(lb);
        for (int a = 0; a < na; ++a) {
            int ax = carts[la].lx[a], ay = carts[la].ly[a], az = carts[la].lz[a];
            for (int b = 0; b < nb; ++b) {
                int bx = carts[lb].lx[b], by = carts[lb].ly[b], bz = carts[lb].lz[b];
                const double* px = Ix + ax * stride_a + bx * stride_b + ax * stride_c + bx * stride_d;
                const double* py = Iy + ay * stride_a + by * stride_b + ay * stride_c + by * stride_d;
                const double* pz = Iz + az * stride_a + bz * stride_b + az * stride_c + bz * stride_d;
                double s = 0.0;
                for (int r = 0; r < N_r; ++r) s += px[r] * py[r] * pz[r];
                diag_out[a * nb + b] = s;
            }
        }
    } else {
        const auto& sh = get_solid_harmonics();
        const int nsa = nsph(la), nsb = nsph(lb);
        for (int mu = 0; mu < nsa; ++mu) {
            const auto& ta = sh.by_sph[la][mu];
            for (int nu = 0; nu < nsb; ++nu) {
                const auto& tb = sh.by_sph[lb][nu];
                double val = 0.0;
                for (const auto& [a1, ca1] : ta) {
                    int ax1 = carts[la].lx[a1], ay1 = carts[la].ly[a1], az1 = carts[la].lz[a1];
                    for (const auto& [b1, cb1] : tb) {
                        int bx1 = carts[lb].lx[b1], by1 = carts[lb].ly[b1], bz1 = carts[lb].lz[b1];
                        double w1 = ca1 * cb1;
                        for (const auto& [a2, ca2] : ta) {
                            int ax2 = carts[la].lx[a2], ay2 = carts[la].ly[a2], az2 = carts[la].lz[a2];
                            double w12 = w1 * ca2;
                            for (const auto& [b2, cb2] : tb) {
                                int bx2 = carts[lb].lx[b2], by2 = carts[lb].ly[b2], bz2 = carts[lb].lz[b2];
                                const double* px = Ix + ax1 * stride_a + bx1 * stride_b + ax2 * stride_c + bx2 * stride_d;
                                const double* py = Iy + ay1 * stride_a + by1 * stride_b + ay2 * stride_c + by2 * stride_d;
                                const double* pz = Iz + az1 * stride_a + bz1 * stride_b + az2 * stride_c + bz2 * stride_d;
                                double s = 0.0;
                                for (int r = 0; r < N_r; ++r) s += px[r] * py[r] * pz[r];
                                val += (w12 * cb2) * s;
                            }
                        }
                    }
                }
                diag_out[mu * nsb + nu] = val;
            }
        }
    }
}

// Evaluate unattenuated T=0 diagonal self-ERI I_0(ab|ab) for Schwarz bounds
static void eval_self_eri_diag_t0(int la, int lb, double p, const double* P,
                                  const double* A, const double* B, bool cart,
                                  double* diag_out) {
    PairDiagScratch sc;
    const double pref = k2Pi52 / (p * p * std::sqrt(2.0 * p));
    eval_pair_self_eri_diag(la, lb, p, P, p, P, pref, A, B, cart, sc, diag_out);
    const int n_ab = (cart ? ncart(la) : nsph(la)) * (cart ? ncart(lb) : nsph(lb));
    for (int i = 0; i < n_ab; ++i) diag_out[i] = std::max(0.0, diag_out[i]);
}

static uint32_t part1by2(uint32_t x) {
    x &= 0x3ffu;
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8))  & 0x0300f00fu;
    x = (x | (x << 4))  & 0x030c30c3u;
    x = (x | (x << 2))  & 0x09249249u;
    return x;
}

static uint32_t morton3d(uint32_t x, uint32_t y, uint32_t z) {
    return (part1by2(x) << 2) | (part1by2(y) << 1) | part1by2(z);
}

DirectJKOpt* prepare_vhfopt(int natm, const int* atm, int nbas, const int* bas,
                            int nenv, const double* env, bool cart,
                            size_t l2_bytes, bool enable_sp_fusion, bool enable_spatial_sort) {
    auto* opt = new DirectJKOpt();
    opt->natm = natm;
    opt->cart = cart;
    opt->sp_fusion_enabled = enable_sp_fusion && !cart;
    opt->spatial_sort_enabled = enable_spatial_sort;

    // 1. Copy env_work and deduplicate shared PTR_COEFF slices for s/p normalization
    std::vector<double> env_work(env, env + nenv);
    std::set<std::pair<int, int>> scaled_slices;
    for (int ib = 0; ib < nbas; ++ib) {
        int l = bas[ib * 8 + 1];
        if (l > 1) continue;
        int nprim = bas[ib * 8 + 2];
        int nctr = bas[ib * 8 + 3];
        int pcoeff = bas[ib * 8 + 6];
        int len = nprim * nctr;
        if (scaled_slices.insert({pcoeff, len}).second) {
            double fac = (l == 0) ? kSpFac0 : kSpFac1;
            for (int k = 0; k < len; ++k) env_work[pcoeff + k] *= fac;
        }
    }

    // 2. Unroll bas rows into logical shells and group by (atom_id, l, exps)
    struct RawShell {
        int atom_id;
        int l;
        int orig_ao_off;
        int nao;
        double coord[3];
        std::vector<double> exps;
        std::vector<double> coeffs;
        int family_id;
        int member_idx;
    };

    std::vector<RawShell> raw_shells;
    int cur_ao = 0;
    for (int ib = 0; ib < nbas; ++ib) {
        int atom_id = bas[ib * 8 + 0];
        int l = bas[ib * 8 + 1];
        int nprim = bas[ib * 8 + 2];
        int nctr = bas[ib * 8 + 3];
        int pexp = bas[ib * 8 + 5];
        int pcoeff = bas[ib * 8 + 6];
        int pcoord = atm[atom_id * 6 + 1];
        int nao_s = cart ? ncart(l) : nsph(l);
        if (l >= 4) opt->has_high_l = true;
        double sph_fac = (cart || l <= 1) ? 1.0 : std::sqrt(double(2 * l + 1) / (4.0 * M_PI));

        std::vector<double> exps(env_work.begin() + pexp, env_work.begin() + pexp + nprim);
        for (int ic = 0; ic < nctr; ++ic) {
            RawShell rs;
            rs.atom_id = atom_id;
            rs.l = l;
            rs.orig_ao_off = cur_ao;
            rs.nao = nao_s;
            rs.coord[0] = env_work[pcoord + 0];
            rs.coord[1] = env_work[pcoord + 1];
            rs.coord[2] = env_work[pcoord + 2];
            rs.exps = exps;
            rs.coeffs.resize(nprim);
            // Fortran column-major: c(p, c) = env[pcoeff + p + c * nprim]
            for (int ip = 0; ip < nprim; ++ip) {
                rs.coeffs[ip] = env_work[pcoeff + ip + ic * nprim] * sph_fac;
            }
            rs.family_id = -1;
            rs.member_idx = 0;
            raw_shells.push_back(std::move(rs));
            cur_ao += nao_s;
        }
    }
    opt->nao = cur_ao;
    opt->nshells = (int)raw_shells.size();
    static std::atomic<uint64_t> g_next_opt_id{1};
    opt->opt_id = g_next_opt_id.fetch_add(1, std::memory_order_relaxed);

    // Group shells sharing (atom_id, l, exponent_array) and apply union-find over primitives
    struct FamilyKey {
        int atom_id;
        int l;
        std::vector<uint64_t> exp_bits;
        bool operator<(const FamilyKey& o) const {
            if (atom_id != o.atom_id) return atom_id < o.atom_id;
            if (l != o.l) return l < o.l;
            return exp_bits < o.exp_bits;
        }
    };
    std::map<FamilyKey, std::vector<int>> families;
    for (int i = 0; i < (int)raw_shells.size(); ++i) {
        FamilyKey fk;
        fk.atom_id = raw_shells[i].atom_id;
        fk.l = raw_shells[i].l;
        fk.exp_bits.resize(raw_shells[i].exps.size());
        for (size_t k = 0; k < raw_shells[i].exps.size(); ++k) {
            std::memcpy(&fk.exp_bits[k], &raw_shells[i].exps[k], sizeof(uint64_t));
        }
        families[fk].push_back(i);
    }

    int next_fam_id = 0;
    for (auto& kv : families) {
        const auto& sh_ids = kv.second;
        int nprim = (int)raw_shells[sh_ids[0]].exps.size();
        std::vector<int> parent(nprim);
        std::iota(parent.begin(), parent.end(), 0);
        auto find_root = [&](int x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](int a, int b) {
            a = find_root(a); b = find_root(b);
            if (a != b) parent[b] = a;
        };
        for (int sid : sh_ids) {
            int first_nz = -1;
            for (int ip = 0; ip < nprim; ++ip) {
                if (raw_shells[sid].coeffs[ip] != 0.0) {
                    if (first_nz < 0) first_nz = ip;
                    else unite(first_nz, ip);
                }
            }
        }
        // Map each root to sorted primitive indices
        std::map<int, std::vector<int>> comp_prims;
        for (int ip = 0; ip < nprim; ++ip) comp_prims[find_root(ip)].push_back(ip);
        std::map<int, int> root_to_fam;
        std::map<int, int> root_mem_cnt;

        for (int sid : sh_ids) {
            int first_nz = -1;
            for (int ip = 0; ip < nprim; ++ip) {
                if (raw_shells[sid].coeffs[ip] != 0.0) { first_nz = ip; break; }
            }
            if (first_nz < 0) {
                raw_shells[sid].exps.clear();
                raw_shells[sid].coeffs.clear();
                raw_shells[sid].family_id = next_fam_id++;
                raw_shells[sid].member_idx = 0;
                continue;
            }
            int rt = find_root(first_nz);
            if (root_to_fam.find(rt) == root_to_fam.end()) {
                root_to_fam[rt] = next_fam_id++;
                root_mem_cnt[rt] = 0;
            }
            raw_shells[sid].family_id = root_to_fam[rt];
            raw_shells[sid].member_idx = root_mem_cnt[rt]++;
            const auto& pids = comp_prims[rt];
            std::vector<double> new_e, new_c;
            new_e.reserve(pids.size());
            new_c.reserve(pids.size());
            for (int ip : pids) {
                new_e.push_back(raw_shells[sid].exps[ip]);
                new_c.push_back(raw_shells[sid].coeffs[ip]);
            }
            raw_shells[sid].exps = std::move(new_e);
            raw_shells[sid].coeffs = std::move(new_c);
        }
    }

    // 3. 3D Morton spatial shell permutation
    double cmin[3] = {1e30, 1e30, 1e30}, cmax[3] = {-1e30, -1e30, -1e30};
    for (int ia = 0; ia < natm; ++ia) {
        int pc = atm[ia * 6 + 1];
        for (int d = 0; d < 3; ++d) {
            cmin[d] = std::min(cmin[d], env_work[pc + d]);
            cmax[d] = std::max(cmax[d], env_work[pc + d]);
        }
    }
    std::vector<uint32_t> atom_morton(natm, 0);
    for (int ia = 0; ia < natm; ++ia) {
        int pc = atm[ia * 6 + 1];
        uint32_t q[3];
        for (int d = 0; d < 3; ++d) {
            double span = cmax[d] - cmin[d];
            if (span <= 1e-12) q[d] = 0;
            else {
                double f = (env_work[pc + d] - cmin[d]) / span;
                int v = (int)std::floor(f * 1023.0 + 0.5);
                q[d] = uint32_t(std::clamp(v, 0, 1023));
            }
        }
        atom_morton[ia] = morton3d(q[0], q[1], q[2]);
    }

    std::vector<int> shell_order(opt->nshells);
    std::iota(shell_order.begin(), shell_order.end(), 0);
    std::sort(shell_order.begin(), shell_order.end(), [&](int a, int b) {
        const auto& sa = raw_shells[a];
        const auto& sb = raw_shells[b];
        uint32_t ma = atom_morton[sa.atom_id], mb = atom_morton[sb.atom_id];
        if (ma != mb) return ma < mb;
        if (sa.atom_id != sb.atom_id) return sa.atom_id < sb.atom_id;
        if (sa.l != sb.l) return sa.l < sb.l;
        if (sa.family_id != sb.family_id) return sa.family_id < sb.family_id;
        return sa.member_idx < sb.member_idx;
    });

    std::vector<RawShell> int_shells(opt->nshells);
    opt->shells.resize(opt->nshells);
    opt->shell_ao_off.resize(opt->nshells);
    opt->shell_nao.resize(opt->nshells);
    opt->tri_row.resize(opt->nshells);
    opt->ao_perm.resize(opt->nao);

    int int_ao = 0;
    for (int s = 0; s < opt->nshells; ++s) {
        int_shells[s] = std::move(raw_shells[shell_order[s]]);
        opt->shells[s].atom_id = int_shells[s].atom_id;
        opt->shells[s].l = int_shells[s].l;
        opt->shells[s].orig_ao_off = int_shells[s].orig_ao_off;
        opt->shells[s].int_ao_off = int_ao;
        opt->shells[s].nao = int_shells[s].nao;
        for (int d = 0; d < 3; ++d) opt->shells[s].coord[d] = int_shells[s].coord[d];
        opt->shell_ao_off[s] = int_ao;
        opt->shell_nao[s] = int_shells[s].nao;
        opt->tri_row[s] = s * (s + 1) / 2;
        for (int a = 0; a < int_shells[s].nao; ++a) {
            opt->ao_perm[int_ao + a] = int_shells[s].orig_ao_off + a;
        }
        int_ao += int_shells[s].nao;
    }

    // 4. Homogeneous-l radial groups over unordered pairs (si >= sj)
    struct GroupKey {
        int la, lb;
        int atom_a, atom_b;
        int fam_a, fam_b;
        bool operator<(const GroupKey& o) const {
            return std::tie(la, lb, atom_a, atom_b, fam_a, fam_b) <
                   std::tie(o.la, o.lb, o.atom_a, o.atom_b, o.fam_a, o.fam_b);
        }
    };
    std::map<GroupKey, std::vector<std::pair<int, int>>> raw_groups;
    for (int si = 0; si < opt->nshells; ++si) {
        if (int_shells[si].exps.empty()) continue;
        for (int sj = 0; sj <= si; ++sj) {
            if (int_shells[sj].exps.empty()) continue;
            int s0 = si, s1 = sj;
            if (int_shells[s0].l < int_shells[s1].l) std::swap(s0, s1);
            GroupKey gk{
                int_shells[s0].l, int_shells[s1].l,
                int_shells[s0].atom_id, int_shells[s1].atom_id,
                int_shells[s0].family_id, int_shells[s1].family_id
            };
            raw_groups[gk].push_back({s0, s1});
        }
    }

    struct BuiltPrim {
        double p, px, py, pz, g_over_p, bound;
        std::vector<MemberWeight> mws;
    };
    struct BuiltGroup {
        int la, lb;
        double coord_a[3], coord_b[3];
        std::vector<std::pair<int, int>> members; // (si, sj)
        std::vector<BuiltPrim> prims;
        std::vector<double> suf;
        double shell_bound;
    };

    std::vector<BuiltGroup> built_groups;
    built_groups.reserve(raw_groups.size());

    std::vector<double> diag_buf(kMaxNcart * kMaxNcart);
    for (auto& kv : raw_groups) {
        const auto& gk = kv.first;
        const auto& pairs = kv.second;
        int max_nm = cart
                     ? 1
                     : (std::max(gk.la, gk.lb) >= 4
                        ? std::min(8, std::max(4, 800 / (nsph(gk.la) * nsph(gk.lb))))
                        : std::min(32, std::max(8, 800 / (ncart(gk.la) * ncart(gk.lb)))));

        for (size_t off = 0; off < pairs.size(); off += max_nm) {
            size_t end = std::min(pairs.size(), off + max_nm);
            BuiltGroup bg;
            bg.la = gk.la;
            bg.lb = gk.lb;
            bg.members.assign(pairs.begin() + off, pairs.begin() + end);
            const auto& sh_a0 = int_shells[bg.members[0].first];
            const auto& sh_b0 = int_shells[bg.members[0].second];
            for (int d = 0; d < 3; ++d) {
                bg.coord_a[d] = sh_a0.coord[d];
                bg.coord_b[d] = sh_b0.coord[d];
            }
            const double dx = bg.coord_a[0] - bg.coord_b[0];
            const double dy = bg.coord_a[1] - bg.coord_b[1];
            const double dz = bg.coord_a[2] - bg.coord_b[2];
            const double rab2 = dx * dx + dy * dy + dz * dz;
            const int nm = (int)bg.members.size();
            const int npa = (int)sh_a0.exps.size();
            const int npb = (int)sh_b0.exps.size();
            // Fold symmetric on-atom same-family primitive pairs (ia, ib) + (ib, ia) into ia >= ib!
            const bool sym_ab_prims = (gk.fam_a == gk.fam_b && npa == npb && rab2 == 0.0);
            const bool all_diag_mem = (nm == 1 && bg.members[0].first == bg.members[0].second);

            for (int ia = 0; ia < npa; ++ia) {
                const double ai = sh_a0.exps[ia];
                const int ib_lim = sym_ab_prims ? (ia + 1) : npb;
                for (int ib = 0; ib < ib_lim; ++ib) {
                    const double aj = sh_b0.exps[ib];
                    const double p = ai + aj;
                    const double inv_p = 1.0 / p;
                    const double P[3] = {
                        (ai * bg.coord_a[0] + aj * bg.coord_b[0]) * inv_p,
                        (ai * bg.coord_a[1] + aj * bg.coord_b[1]) * inv_p,
                        (ai * bg.coord_a[2] + aj * bg.coord_b[2]) * inv_p
                    };
                    const double kab = sym_ab_prims ? 1.0 : std::exp(-ai * aj * rab2 * inv_p);

                    std::vector<MemberWeight> mws;
                    mws.reserve(nm);
                    double max_abs_w = 0.0;
                    for (int m = 0; m < nm; ++m) {
                        int si = bg.members[m].first;
                        int sj = bg.members[m].second;
                        double w = (sym_ab_prims && ia != ib)
                                   ? (int_shells[si].coeffs[ia] * int_shells[sj].coeffs[ib] +
                                      int_shells[si].coeffs[ib] * int_shells[sj].coeffs[ia])
                                   : (int_shells[si].coeffs[ia] * int_shells[sj].coeffs[ib]);
                        if (w != 0.0) {
                            mws.push_back({uint16_t(m), si, sj, w});
                            max_abs_w = std::max(max_abs_w, std::abs(w));
                        }
                    }
                    if (mws.empty()) continue;
                    // Exact IEEE-754 underflow pruning (§2.4 item 1)
                    if (kab == 0.0 && max_abs_w < 1e100) continue;

                    // Target-basis T=0 self-ERI Schwarz bound (§2.4 item 2)
                    eval_self_eri_diag_t0(bg.la, bg.lb, p, P, bg.coord_a, bg.coord_b, cart, diag_buf.data());
                    const int na_t = cart ? ncart(bg.la) : nsph(bg.la);
                    const int nb_t = cart ? ncart(bg.lb) : nsph(bg.lb);
                    long double max_sqrt_i0 = 0.0L;
                    for (int mu = 0; mu < na_t; ++mu) {
                        int nu_lim = all_diag_mem ? (mu + 1) : nb_t;
                        for (int nu = 0; nu < nu_lim; ++nu) {
                            long double s = std::sqrt((long double)diag_buf[mu * nb_t + nu]);
                            if (s > max_sqrt_i0) max_sqrt_i0 = s;
                        }
                    }
                    double b_val = std::nextafter(
                        (double)((long double)max_abs_w * (long double)kab * max_sqrt_i0),
                        INFINITY) * (1.0 + 1e-11);
                    if (b_val == 0.0) continue;

                    BuiltPrim bp;
                    bp.p = p;
                    bp.px = P[0];
                    bp.py = P[1];
                    bp.pz = P[2];
                    bp.g_over_p = kSqrt2Pi52 * kab * inv_p;
                    if (nm == 1) bp.g_over_p *= mws[0].w;
                    bp.bound = b_val;
                    bp.mws = std::move(mws);
                    bg.prims.push_back(std::move(bp));
                }
            }
            if (bg.prims.empty()) continue;

            std::sort(bg.prims.begin(), bg.prims.end(),
                      [](const BuiltPrim& a, const BuiltPrim& b) { return a.bound > b.bound; });
            const int npr = (int)bg.prims.size();
            bg.suf.resize(npr + 1);
            bg.suf[npr] = 0.0;
            for (int k = npr; k >= 1; --k) {
                bg.suf[k - 1] = std::nextafter((bg.suf[k] + bg.prims[k - 1].bound) * (1.0 + 1e-11), INFINITY);
            }
            bg.shell_bound = bg.suf[0];
            if (nm > 1) opt->has_gen_ctr = true;
            built_groups.push_back(std::move(bg));
        }
    }

    // 4b. Certified exact contracted Cauchy-Schwarz q_bound per group (Scheme 4)
    //     Uses Minkowski triangle inequality on prefix K_act <= 48 + certified tail bg.suf[K_act].
    #pragma omp parallel if(built_groups.size() >= 64)
    {
        PairDiagScratch psc;
        std::vector<double> d_j(kMaxNcart * kMaxNcart);
        std::vector<double> acc_i;
        std::vector<double> acc_abs;
        #pragma omp for schedule(dynamic, 4)
        for (int g = 0; g < (int)built_groups.size(); ++g) {
            auto& bg = built_groups[g];
            const int npr = (int)bg.prims.size();
            if (npr <= 1 || bg.suf[0] <= 1e-11) continue;
            int K_act = 1;
            const int K_cap = std::min(npr, 48);
            const double tail_cut = 1e-3 * bg.suf[0];
            while (K_act < K_cap && bg.suf[K_act] > tail_cut) ++K_act;

            const int nm = (int)bg.members.size();
            const int na_t = cart ? ncart(bg.la) : nsph(bg.la);
            const int nb_t = cart ? ncart(bg.lb) : nsph(bg.lb);
            const int n_ab = na_t * nb_t;
            acc_i.assign(size_t(nm) * n_ab, 0.0);
            acc_abs.assign(size_t(nm) * n_ab, 0.0);

            for (int k1 = 0; k1 < K_act; ++k1) {
                const auto& bp1 = bg.prims[k1];
                const double P1[3] = {bp1.px, bp1.py, bp1.pz};
                for (int k2 = k1; k2 < K_act; ++k2) {
                    const auto& bp2 = bg.prims[k2];
                    const double P2[3] = {bp2.px, bp2.py, bp2.pz};
                    const double sym = (k1 == k2) ? 1.0 : 2.0;
                    const double w_pref = sym * bp1.g_over_p * bp2.g_over_p / std::sqrt(bp1.p + bp2.p);
                    eval_pair_self_eri_diag(bg.la, bg.lb, bp1.p, P1, bp2.p, P2, w_pref,
                                            bg.coord_a, bg.coord_b, cart, psc, d_j.data());
                    if (nm == 1) {
                        for (int idx = 0; idx < n_ab; ++idx) {
                            const double v = d_j[idx];
                            acc_i[idx] += v;
                            acc_abs[idx] += std::abs(v);
                        }
                    } else {
                        // Sparse outer product of member weights for k1 and k2
                        for (const auto& mw1 : bp1.mws) {
                            const int im = mw1.im;
                            double w2 = 0.0;
                            for (const auto& mw2 : bp2.mws) {
                                if (mw2.im == im) { w2 = mw2.w; break; }
                            }
                            if (w2 == 0.0) continue;
                            const double ww = mw1.w * w2;
                            double* dst_i = acc_i.data() + size_t(im) * n_ab;
                            double* dst_a = acc_abs.data() + size_t(im) * n_ab;
                            for (int idx = 0; idx < n_ab; ++idx) {
                                const double v = ww * d_j[idx];
                                dst_i[idx] += v;
                                dst_a[idx] += std::abs(v);
                            }
                        }
                    }
                }
            }
            double q_pre = 0.0;
            for (int m = 0; m < nm; ++m) {
                const bool diag_m = (bg.members[m].first == bg.members[m].second);
                const double* si_p = acc_i.data() + size_t(m) * n_ab;
                const double* sa_p = acc_abs.data() + size_t(m) * n_ab;
                for (int mu = 0; mu < na_t; ++mu) {
                    const int nu_lim = diag_m ? (mu + 1) : nb_t;
                    for (int nu = 0; nu < nu_lim; ++nu) {
                        const int idx = mu * nb_t + nu;
                        const double i_safe = std::max(0.0, si_p[idx] + 1e-13 * sa_p[idx]);
                        const double qv = std::sqrt(i_safe) * (1.0 + 1e-10);
                        if (qv > q_pre) q_pre = qv;
                    }
                }
            }
            bg.shell_bound = std::min(bg.suf[0], std::nextafter(q_pre + bg.suf[K_act], INFINITY));
        }
    }

    // 5. Partition groups by canonical pair class (0..9 for l<=3, 10 for l>=4),
    //    and within each class sort by shell_bound (or §9.2 L2-aware spatial-bucket order)
    auto pair_cls_of = [](int la, int lb) -> int {
        if (la >= 4 || lb >= 4) return 10;
        return la * (la + 1) / 2 + lb;
    };
    bool use_spatial = enable_spatial_sort && (size_t(opt->nao) * size_t(opt->nao) * 8 > l2_bytes);
    if (use_spatial) {
        auto half_octave = [](double b) -> int {
            if (b <= 0.0) return -100000;
            int e = 0;
            double m = std::frexp(b, &e);
            return 2 * e + (m >= 0.70710678118654752 ? 1 : 0);
        };
        std::sort(built_groups.begin(), built_groups.end(), [&](const BuiltGroup& a, const BuiltGroup& b) {
            int ca = pair_cls_of(a.la, a.lb), cb = pair_cls_of(b.la, b.lb);
            if (ca != cb) return ca < cb;
            int ba = half_octave(a.shell_bound), bb = half_octave(b.shell_bound);
            if (ba != bb) return ba > bb;
            int sia = a.members[0].first >> 3, sib = b.members[0].first >> 3;
            if (sia != sib) return sia < sib;
            int sja = a.members[0].second >> 3, sjb = b.members[0].second >> 3;
            if (sja != sjb) return sja < sjb;
            return a.shell_bound > b.shell_bound;
        });
    } else {
        std::sort(built_groups.begin(), built_groups.end(), [&](const BuiltGroup& a, const BuiltGroup& b) {
            int ca = pair_cls_of(a.la, a.lb), cb = pair_cls_of(b.la, b.lb);
            if (ca != cb) return ca < cb;
            return a.shell_bound > b.shell_bound;
        });
    }

    const int n_groups = (int)built_groups.size();
    opt->n_groups = n_groups;
    opt->groups_hot.resize(n_groups);
    opt->group_cls.resize(n_groups);
    opt->cls_suf_max_b.resize(n_groups, 0.0);
    for (int c = 0; c <= kNumPairClasses; ++c) opt->cls_off[c] = 0;
    for (int g = 0; g < n_groups; ++g) {
        int c = pair_cls_of(built_groups[g].la, built_groups[g].lb);
        opt->group_cls[g] = uint8_t(c);
        opt->cls_off[c + 1]++;
    }
    for (int c = 0; c < kNumPairClasses; ++c) opt->cls_off[c + 1] += opt->cls_off[c];
    for (int c = 0; c < kNumPairClasses; ++c) {
        int beg = opt->cls_off[c], end = opt->cls_off[c + 1];
        double mx = 0.0;
        for (int g = end - 1; g >= beg; --g) {
            mx = std::max(mx, built_groups[g].shell_bound);
            opt->cls_suf_max_b[g] = mx;
        }
    }
    opt->group_coord_a.resize(size_t(n_groups) * 3);
    opt->group_coord_b.resize(size_t(n_groups) * 3);
    opt->group_ab.resize(size_t(n_groups) * 3);
    opt->group_mem_off.resize(n_groups + 1, 0);
    opt->group_sh_off.resize(n_groups + 1, 0);

    size_t tot_prims = 0, tot_sufs = 0, tot_mws = 0;
    int max_nprim_in_group = 1;
    for (const auto& bg : built_groups) {
        tot_prims += bg.prims.size();
        tot_sufs += bg.suf.size();
        max_nprim_in_group = std::max(max_nprim_in_group, (int)bg.prims.size());
        if (opt->has_gen_ctr) {
            for (const auto& bp : bg.prims) tot_mws += bp.mws.size();
        }
    }

    opt->flat_p.reserve(tot_prims + 8);
    opt->flat_px.reserve(tot_prims + 8);
    opt->flat_py.reserve(tot_prims + 8);
    opt->flat_pz.reserve(tot_prims + 8);
    opt->flat_g_over_p.reserve(tot_prims + 8);
    opt->flat_h2p.reserve(tot_prims + 8);
    opt->prim_vec64.reserve(tot_prims + 8);
    opt->flat_bound.reserve(tot_prims + 8);
    opt->flat_suf_bounds.reserve(tot_sufs + 8);
    if (opt->has_gen_ctr) {
        opt->member_offsets.reserve(tot_prims + 1);
        opt->member_weights.reserve(tot_mws);
    }

    for (int g = 0; g < n_groups; ++g) {
        const auto& bg = built_groups[g];
        GroupHot gh{};
        gh.shell_bound = bg.shell_bound;
        gh.prim_off = uint32_t(opt->flat_p.size());
        gh.suf_off = uint32_t(opt->flat_suf_bounds.size());
        gh.nprim = uint32_t(bg.prims.size());
        gh.nm = uint16_t(bg.members.size());
        uint16_t flags = uint16_t(((bg.la & 0xF) << 12) | ((bg.lb & 0xF) << 8));
        if (gh.nm == 1 && gh.nprim == 1) flags |= 1u;
        if (std::max(bg.la, bg.lb) >= 4) flags |= 2u;
        gh.flags = flags;
        gh.si = bg.members[0].first;
        gh.sj = bg.members[0].second;
        opt->groups_hot[g] = gh;

        for (int d = 0; d < 3; ++d) {
            opt->group_coord_a[g * 3 + d] = bg.coord_a[d];
            opt->group_coord_b[g * 3 + d] = bg.coord_b[d];
            opt->group_ab[g * 3 + d] = bg.coord_a[d] - bg.coord_b[d];
        }
        for (const auto& bp : bg.prims) {
            opt->flat_p.push_back(bp.p);
            opt->flat_px.push_back(bp.px);
            opt->flat_py.push_back(bp.py);
            opt->flat_pz.push_back(bp.pz);
            opt->flat_g_over_p.push_back(bp.g_over_p);
            opt->flat_h2p.push_back(0.5 / bp.p);
            opt->prim_vec64.push_back({
                bp.p, bp.g_over_p,
                bp.px, bp.py, bp.pz,
                bp.px - bg.coord_a[0], bp.py - bg.coord_a[1], bp.pz - bg.coord_a[2]
            });
            opt->flat_bound.push_back(bp.bound);
            if (opt->has_gen_ctr) {
                opt->member_offsets.push_back(uint32_t(opt->member_weights.size()));
                for (const auto& mw : bp.mws) opt->member_weights.push_back(mw);
            }
        }
        for (double sv : bg.suf) opt->flat_suf_bounds.push_back(sv);

        opt->group_mem_off[g] = uint32_t(opt->group_mem_si.size());
        std::vector<int32_t> uniq_sh;
        uniq_sh.reserve(bg.members.size() * 2);
        for (const auto& mp : bg.members) {
            opt->group_mem_si.push_back(mp.first);
            opt->group_mem_sj.push_back(mp.second);
            uniq_sh.push_back(mp.first);
            uniq_sh.push_back(mp.second);
        }
        std::sort(uniq_sh.begin(), uniq_sh.end());
        uniq_sh.erase(std::unique(uniq_sh.begin(), uniq_sh.end()), uniq_sh.end());
        opt->group_sh_off[g] = uint32_t(opt->group_sh_ids.size());
        for (int32_t sid : uniq_sh) opt->group_sh_ids.push_back(sid);
    }
    opt->group_mem_off[n_groups] = uint32_t(opt->group_mem_si.size());
    opt->group_sh_off[n_groups] = uint32_t(opt->group_sh_ids.size());
    if (opt->has_gen_ctr) opt->member_offsets.push_back(uint32_t(opt->member_weights.size()));

    // Pad hot SoA streams by 8 doubles so 8-wide SIMD loads at tail never over-read
    for (int k = 0; k < 8; ++k) {
        opt->flat_p.push_back(1.0);
        opt->flat_px.push_back(0.0);
        opt->flat_py.push_back(0.0);
        opt->flat_pz.push_back(0.0);
        opt->flat_g_over_p.push_back(0.0);
        opt->flat_h2p.push_back(0.5);
        opt->prim_vec64.push_back({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
        opt->flat_bound.push_back(0.0);
        opt->flat_suf_bounds.push_back(0.0);
    }

    // 6. Group backward suffix arrays & thread-invariant M_contrib
    opt->group_suf_b_nm.assign(n_groups + 1, 0.0);
    opt->group_suf_max_b.assign(n_groups + 1, 0.0);
    opt->group_suf_max_nm.assign(n_groups + 1, 0);
    for (int g = n_groups - 1; g >= 0; --g) {
        opt->group_suf_b_nm[g] = std::nextafter(
            (opt->group_suf_b_nm[g + 1] + double(opt->groups_hot[g].nm) * opt->groups_hot[g].shell_bound) * (1.0 + 1e-11),
            INFINITY);
        opt->group_suf_max_b[g] = std::max(opt->groups_hot[g].shell_bound, opt->group_suf_max_b[g + 1]);
        opt->group_suf_max_nm[g] = std::max<uint32_t>(opt->groups_hot[g].nm, opt->group_suf_max_nm[g + 1]);
    }

    double max_suf0 = 0.0;
    for (int g = 0; g < n_groups; ++g) {
        max_suf0 = std::max(max_suf0, opt->flat_suf_bounds[opt->groups_hot[g].suf_off]);
    }
    std::vector<int> deg(opt->nshells, 0);
    for (int g = 0; g < n_groups; ++g) {
        if (opt->flat_suf_bounds[opt->groups_hot[g].suf_off] * max_suf0 > 1e-14) {
            uint32_t m0 = opt->group_mem_off[g], m1 = opt->group_mem_off[g + 1];
            for (uint32_t m = m0; m < m1; ++m) {
                int si = opt->group_mem_si[m];
                int sj = opt->group_mem_sj[m];
                deg[si] += 1;
                if (sj != si) deg[sj] += 1;
            }
        }
    }
    int max_deg = 0;
    for (int d : deg) max_deg = std::max(max_deg, d);
    opt->M_contrib = std::max(2.0, 2.0 * double(max_deg) * double(max_deg));

    // Build static bidirectional CSR QPartner index (sorted descending by Q per shell)
    opt->q_shell_max.assign(opt->nshells, 0.0);
    opt->q_global_max = 0.0;
    opt->qp_off.assign(opt->nshells + 1, 0);
    for (int g = 0; g < n_groups; ++g) {
        const double qg = opt->groups_hot[g].shell_bound;
        if (qg > opt->q_global_max) opt->q_global_max = qg;
        const uint32_t s0 = opt->group_sh_off[g], s1 = opt->group_sh_off[g + 1];
        for (uint32_t a = s0; a < s1; ++a) {
            const int u = opt->group_sh_ids[a];
            opt->qp_off[u + 1]++;
            if (qg > opt->q_shell_max[u]) opt->q_shell_max[u] = qg;
        }
    }
    for (int s = 0; s < opt->nshells; ++s) opt->qp_off[s + 1] += opt->qp_off[s];
    opt->qp_list.resize(opt->qp_off[opt->nshells]);
    {
        std::vector<uint32_t> cur(opt->qp_off.begin(), opt->qp_off.end());
        for (int g = 0; g < n_groups; ++g) {
            const double qg = opt->groups_hot[g].shell_bound;
            const int32_t cls = int32_t(opt->group_cls[g]);
            const uint32_t s0 = opt->group_sh_off[g], s1 = opt->group_sh_off[g + 1];
            for (uint32_t a = s0; a < s1; ++a) {
                const int u = opt->group_sh_ids[a];
                opt->qp_list[cur[u]++] = {g, cls, qg};
            }
        }
        for (int s = 0; s < opt->nshells; ++s) {
            auto beg = opt->qp_list.begin() + opt->qp_off[s];
            auto end = opt->qp_list.begin() + opt->qp_off[s + 1];
            std::sort(beg, end, [](const QPartner& a, const QPartner& b) {
                if (a.Q != b.Q) return a.Q > b.Q;
                return a.group_id < b.group_id;
            });
        }
    }

    // Build symmetric shell-pair Q_uv CSR (sorted descending by Q per shell) for quota calibration
    opt->shq_off.assign(opt->nshells + 1, 0);
    for (int g = 0; g < n_groups; ++g) {
        const uint32_t m0 = opt->group_mem_off[g], m1 = opt->group_mem_off[g + 1];
        for (uint32_t m = m0; m < m1; ++m) {
            const int u = opt->group_mem_si[m], v = opt->group_mem_sj[m];
            opt->shq_off[u + 1]++;
            if (v != u) opt->shq_off[v + 1]++;
        }
    }
    for (int s = 0; s < opt->nshells; ++s) opt->shq_off[s + 1] += opt->shq_off[s];
    opt->shq_edges.resize(opt->shq_off[opt->nshells]);
    {
        std::vector<uint32_t> cur(opt->shq_off.begin(), opt->shq_off.end());
        for (int g = 0; g < n_groups; ++g) {
            const double qg = opt->groups_hot[g].shell_bound;
            const uint32_t m0 = opt->group_mem_off[g], m1 = opt->group_mem_off[g + 1];
            for (uint32_t m = m0; m < m1; ++m) {
                const int u = opt->group_mem_si[m], v = opt->group_mem_sj[m];
                opt->shq_edges[cur[u]++] = {v, 0, qg};
                if (v != u) opt->shq_edges[cur[v]++] = {u, 0, qg};
            }
        }
        for (int s = 0; s < opt->nshells; ++s) {
            auto beg = opt->shq_edges.begin() + opt->shq_off[s];
            auto end = opt->shq_edges.begin() + opt->shq_off[s + 1];
            std::sort(beg, end, [](const ShellQEdge& a, const ShellQEdge& b) {
                if (a.Q != b.Q) return a.Q > b.Q;
                return a.sh < b.sh;
            });
        }
    }

    // Precompute inv_int_inward[n] = (1 - 1e-11) / n
    opt->inv_int_inward.resize(max_nprim_in_group + 2, 1.0);
    for (int n = 1; n <= max_nprim_in_group + 1; ++n) {
        opt->inv_int_inward[n] = (1.0 - 1e-11) / double(n);
    }

    // 7. Stage F §9.1 shared-exponent sp sibling pairing (when enabled and !cart)
    opt->sp_sib.resize(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        opt->sp_sib[g] = {-1, -1, -1, 0, 0, -1, -1, -1, 0, 0, 0, 0.0, 0.0};
    }
    opt->sp_outer_guard.assign(n_groups + 1, 0);

    if (opt->sp_fusion_enabled && n_groups > 1) {
        // Find same-center (sh_s, sh_p) sharing identical effective exponents
        struct ExpKey {
            int atom_id;
            std::vector<uint64_t> bits;
            bool operator<(const ExpKey& o) const {
                if (atom_id != o.atom_id) return atom_id < o.atom_id;
                return bits < o.bits;
            }
        };
        std::map<ExpKey, std::pair<std::vector<int>, std::vector<int>>> sp_shells;
        for (int s = 0; s < opt->nshells; ++s) {
            int l = int_shells[s].l;
            if (l > 1 || int_shells[s].exps.empty()) continue;
            ExpKey ek;
            ek.atom_id = int_shells[s].atom_id;
            ek.bits.resize(int_shells[s].exps.size());
            for (size_t k = 0; k < int_shells[s].exps.size(); ++k) {
                std::memcpy(&ek.bits[k], &int_shells[s].exps[k], sizeof(uint64_t));
            }
            if (l == 0) sp_shells[ek].first.push_back(s);
            else sp_shells[ek].second.push_back(s);
        }
        // Map (sh_s -> sh_p) 1-to-1 for shared-exponent sp pairs
        std::vector<int> s_to_p(opt->nshells, -1);
        for (auto& kv : sp_shells) {
            auto& sv = kv.second.first;
            auto& pv = kv.second.second;
            size_t n = std::min(sv.size(), pv.size());
            for (size_t k = 0; k < n; ++k) s_to_p[sv[k]] = pv[k];
        }
        // Index nm==1 s/p groups by unordered shell pair (min(si,sj), max(si,sj))
        std::map<std::pair<int, int>, int> pair_to_g;
        for (int g = 0; g < n_groups; ++g) {
            const auto& gh = opt->groups_hot[g];
            int la = (gh.flags >> 12) & 0xF, lb = (gh.flags >> 8) & 0xF;
            if (gh.nm == 1 && la <= 1 && lb <= 1 && gh.si != gh.sj) {
                int u = std::min(gh.si, gh.sj), v = std::max(gh.si, gh.sj);
                pair_to_g[{u, v}] = g;
            }
        }
        std::vector<uint8_t> used(n_groups, 0);
        for (int sh_s = 0; sh_s < opt->nshells; ++sh_s) {
            int sh_p = s_to_p[sh_s];
            if (sh_p < 0) continue;
            for (int sh_x = 0; sh_x < opt->nshells; ++sh_x) {
                if (sh_x == sh_s || sh_x == sh_p) continue;
                int lx = int_shells[sh_x].l;
                if (lx > 1) continue;
                auto it_s = pair_to_g.find({std::min(sh_s, sh_x), std::max(sh_s, sh_x)});
                auto it_p = pair_to_g.find({std::min(sh_p, sh_x), std::max(sh_p, sh_x)});
                if (it_s == pair_to_g.end() || it_p == pair_to_g.end()) continue;
                int gs = it_s->second, gp = it_p->second;
                if (used[gs] || used[gp] || gs == gp) continue;
                const auto& bgs = built_groups[gs];
                const auto& bgp = built_groups[gp];
                if (bgs.prims.size() != bgp.prims.size()) continue;
                // Match primitives 1-to-1 by (p, P)
                struct SpPrim { double p, px, py, pz, gs_v, gp_v, bs, bp; };
                std::vector<SpPrim> sp_prims;
                sp_prims.reserve(bgs.prims.size());
                std::vector<uint8_t> p_matched(bgp.prims.size(), 0);
                bool ok = true;
                for (const auto& ps : bgs.prims) {
                    int found = -1;
                    for (size_t j = 0; j < bgp.prims.size(); ++j) {
                        if (p_matched[j]) continue;
                        if (std::abs(bgp.prims[j].p - ps.p) <= 1e-14 * ps.p &&
                            std::abs(bgp.prims[j].px - ps.px) <= 1e-13 &&
                            std::abs(bgp.prims[j].py - ps.py) <= 1e-13 &&
                            std::abs(bgp.prims[j].pz - ps.pz) <= 1e-13) {
                            found = (int)j;
                            break;
                        }
                    }
                    if (found < 0) { ok = false; break; }
                    p_matched[found] = 1;
                    sp_prims.push_back({ps.p, ps.px, ps.py, ps.pz,
                                        ps.g_over_p, bgp.prims[found].g_over_p,
                                        ps.bound, bgp.prims[found].bound});
                }
                if (!ok || sp_prims.empty()) continue;

                std::sort(sp_prims.begin(), sp_prims.end(), [](const SpPrim& a, const SpPrim& b) {
                    return std::max(a.bs, a.bp) > std::max(b.bs, b.bp);
                });
                const int npr = (int)sp_prims.size();
                uint32_t poff = uint32_t(opt->sp_p.size());
                uint32_t soff = uint32_t(opt->sp_sufs.size());
                for (const auto& sp : sp_prims) {
                    opt->sp_p.push_back(sp.p);
                    opt->sp_h2p.push_back(0.5 / sp.p);
                    opt->sp_px.push_back(sp.px);
                    opt->sp_py.push_back(sp.py);
                    opt->sp_pz.push_back(sp.pz);
                    opt->sp_gs.push_back(sp.gs_v);
                    opt->sp_gp.push_back(sp.gp_v);
                    opt->sp_bs.push_back(sp.bs);
                    opt->sp_bp.push_back(sp.bp);
                }
                std::vector<double> sufs(npr + 1, 0.0), sufp(npr + 1, 0.0);
                for (int k = npr; k >= 1; --k) {
                    sufs[k - 1] = std::nextafter((sufs[k] + sp_prims[k - 1].bs) * (1.0 + 1e-11), INFINITY);
                    sufp[k - 1] = std::nextafter((sufp[k] + sp_prims[k - 1].bp) * (1.0 + 1e-11), INFINITY);
                }
                for (double v : sufs) opt->sp_sufs.push_back(v);
                for (double v : sufp) opt->sp_sufp.push_back(v);

                int g1 = std::min(gs, gp), g2 = std::max(gs, gp);
                used[gs] = used[gp] = 1;
                SpSibling info1{g2, g1, g2, 1, uint8_t(lx), sh_s, sh_p, sh_x, poff, soff, uint32_t(npr), sufs[0], sufp[0]};
                SpSibling info2{g1, g1, g2, 2, uint8_t(lx), sh_s, sh_p, sh_x, poff, soff, uint32_t(npr), sufs[0], sufp[0]};
                opt->sp_sib[g1] = info1;
                opt->sp_sib[g2] = info2;
            }
        }
        // Pad sp arrays by 8 safe trailing elements
        for (int k = 0; k < 8; ++k) {
            opt->sp_p.push_back(1.0);
            opt->sp_h2p.push_back(0.5);
            opt->sp_px.push_back(0.0);
            opt->sp_py.push_back(0.0);
            opt->sp_pz.push_back(0.0);
            opt->sp_gs.push_back(0.0);
            opt->sp_gp.push_back(0.0);
            opt->sp_bs.push_back(0.0);
            opt->sp_bp.push_back(0.0);
            opt->sp_sufs.push_back(0.0);
            opt->sp_sufp.push_back(0.0);
        }
        // Compute sp_outer_guard[ig] = max_{g1 < ig} (g2 + 1)
        int cur_max_g2 = 0;
        for (int ig = 0; ig <= n_groups; ++ig) {
            opt->sp_outer_guard[ig] = cur_max_g2;
            if (ig < n_groups && opt->sp_sib[ig].role == 1) {
                cur_max_g2 = std::max(cur_max_g2, opt->sp_sib[ig].g2 + 1);
            }
        }
    }

    return opt;
}

void destroy_vhfopt(DirectJKOpt* opt) {
    delete opt;
}

// General K contraction (handles cart, l >= 4, diag coincidences, hermi != 1, n_dm > 2)
void contract_k_general(const double* __restrict__ eri,
                        const double* __restrict__ D_int,
                        double* __restrict__ K_out,
                        int nao, int n_dm, int hermi,
                        int oi, int oj, int ok, int ol,
                        int ni, int nj, int nk, int nl,
                        bool diag_ab, bool diag_cd, bool diag_abcd) {
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const double wK = (hermi != 0 && diag_abcd) ? 0.5 : 1.0;

    for (int h = 0; h < n_dm; ++h) {
        const double* Dh = D_int + size_t(h) * mat_sz;
        double* Kh = K_out + size_t(h) * mat_sz;

        for (int a = 0; a < ni; ++a) {
            const int ia = oi + a;
            for (int b = 0; b < nj; ++b) {
                const int jb = oj + b;
                const double* e_ab = eri + size_t(a * nj + b) * size_t(nk * nl);
                const double* D_jb_ol = Dh + size_t(jb) * nao + ol;
                const double* D_jb_ok = Dh + size_t(jb) * nao + ok;
                const double* D_ia_ol = Dh + size_t(ia) * nao + ol;
                const double* D_ia_ok = Dh + size_t(ia) * nao + ok;
                double* K_ia_ok = Kh + size_t(ia) * nao + ok;
                double* K_ia_ol = Kh + size_t(ia) * nao + ol;
                double* K_jb_ok = Kh + size_t(jb) * nao + ok;
                double* K_jb_ol = Kh + size_t(jb) * nao + ol;

                if (!diag_ab && !diag_cd) {
                    for (int c = 0; c < nk; ++c) {
                        const double* e_abc = e_ab + size_t(c) * nl;
                        const double w_jb_ok = wK * D_jb_ok[c];
                        const double w_ia_ok = wK * D_ia_ok[c];
                        double s_jl = 0.0, s_il = 0.0;
                        for (int d = 0; d < nl; ++d) {
                            const double v = e_abc[d];
                            s_jl += v * D_jb_ol[d];
                            s_il += v * D_ia_ol[d];
                            K_ia_ol[d] += v * w_jb_ok;
                            K_jb_ol[d] += v * w_ia_ok;
                        }
                        K_ia_ok[c] += wK * s_jl;
                        K_jb_ok[c] += wK * s_il;
                    }
                } else {
                    for (int c = 0; c < nk; ++c) {
                        const double* e_abc = e_ab + size_t(c) * nl;
                        const double w_jb_ok = wK * D_jb_ok[c];
                        const double w_ia_ok = wK * D_ia_ok[c];
                        double s_jl = 0.0, s_il = 0.0;
                        for (int d = 0; d < nl; ++d) {
                            const double v = e_abc[d];
                            s_jl += v * D_jb_ol[d];
                            if (!diag_ab) s_il += v * D_ia_ol[d];
                            if (!diag_cd) {
                                K_ia_ol[d] += v * w_jb_ok;
                                if (!diag_ab) K_jb_ol[d] += v * w_ia_ok;
                            }
                        }
                        K_ia_ok[c] += wK * s_jl;
                        if (!diag_ab) K_jb_ok[c] += wK * s_il;
                    }
                }

                if (hermi == 0 && !diag_abcd) {
                    // 4 ket-bra swapped blocks with unit weight 1.0
                    for (int c = 0; c < nk; ++c) {
                        const int kc = ok + c;
                        const double* e_abc = e_ab + size_t(c) * nl;
                        double* K_kc = Kh + size_t(kc) * nao;
                        const double D_kc_jb = Dh[size_t(kc) * nao + jb];
                        const double D_kc_ia = Dh[size_t(kc) * nao + ia];
                        double s_lj = 0.0, s_li = 0.0;
                        for (int d = 0; d < nl; ++d) {
                            const int ld = ol + d;
                            const double v = e_abc[d];
                            s_lj += v * Dh[size_t(ld) * nao + jb];
                            if (!diag_ab) s_li += v * Dh[size_t(ld) * nao + ia];
                            if (!diag_cd) {
                                Kh[size_t(ld) * nao + ia] += v * D_kc_jb;
                                if (!diag_ab) Kh[size_t(ld) * nao + jb] += v * D_kc_ia;
                            }
                        }
                        K_kc[ia] += s_lj;
                        if (!diag_ab) K_kc[jb] += s_li;
                    }
                }
            }
        }
    }
}

void contract_k_strip_cart(const double* __restrict__ strip_eri,
                           const double* __restrict__ D_int,
                           double* __restrict__ K_out,
                           int nao, int n_dm, int hermi,
                           int oi, int oj, int ok, int ol,
                           int ni, int nj, int nk, int nl,
                           int ab0, int n_ab, int ncd_pad,
                           bool diag_ab, bool diag_cd, bool diag_abcd) {
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const double wK = (hermi != 0 && diag_abcd) ? 0.5 : 1.0;

    for (int h = 0; h < n_dm; ++h) {
        const double* Dh = D_int + size_t(h) * mat_sz;
        double* Kh = K_out + size_t(h) * mat_sz;

        for (int row = 0; row < n_ab; ++row) {
            const int ab = ab0 + row;
            const int a = ab / nj;
            const int b = ab % nj;
            const int ia = oi + a;
            const int jb = oj + b;
            const double* e_ab = strip_eri + size_t(row) * ncd_pad;
            const double* D_jb_ol = Dh + size_t(jb) * nao + ol;
            const double* D_jb_ok = Dh + size_t(jb) * nao + ok;
            const double* D_ia_ol = Dh + size_t(ia) * nao + ol;
            const double* D_ia_ok = Dh + size_t(ia) * nao + ok;
            double* K_ia_ok = Kh + size_t(ia) * nao + ok;
            double* K_ia_ol = Kh + size_t(ia) * nao + ol;
            double* K_jb_ok = Kh + size_t(jb) * nao + ok;
            double* K_jb_ol = Kh + size_t(jb) * nao + ol;

            for (int c = 0; c < nk; ++c) {
                const double* e_abc = e_ab + size_t(c) * nl;
                double s_jl = 0.0, s_il = 0.0;
                for (int d = 0; d < nl; ++d) {
                    const double v = e_abc[d];
                    s_jl += v * D_jb_ol[d];
                    if (!diag_ab) s_il += v * D_ia_ol[d];
                    if (!diag_cd) {
                        K_ia_ol[d] += wK * v * D_jb_ok[c];
                        if (!diag_ab) K_jb_ol[d] += wK * v * D_ia_ok[c];
                    }
                }
                K_ia_ok[c] += wK * s_jl;
                if (!diag_ab) K_jb_ok[c] += wK * s_il;
            }

            if (hermi == 0 && !diag_abcd) {
                for (int c = 0; c < nk; ++c) {
                    const int kc = ok + c;
                    const double* e_abc = e_ab + size_t(c) * nl;
                    double* K_kc = Kh + size_t(kc) * nao;
                    const double D_kc_jb = Dh[size_t(kc) * nao + jb];
                    const double D_kc_ia = Dh[size_t(kc) * nao + ia];
                    double s_lj = 0.0, s_li = 0.0;
                    for (int d = 0; d < nl; ++d) {
                        const int ld = ol + d;
                        const double v = e_abc[d];
                        s_lj += v * Dh[size_t(ld) * nao + jb];
                        if (!diag_ab) s_li += v * Dh[size_t(ld) * nao + ia];
                        if (!diag_cd) {
                            Kh[size_t(ld) * nao + ia] += v * D_kc_jb;
                            if (!diag_ab) Kh[size_t(ld) * nao + jb] += v * D_kc_ia;
                        }
                    }
                    K_kc[ia] += s_lj;
                    if (!diag_ab) K_kc[jb] += s_li;
                }
            }
        }
    }
}

void gather_dm_and_norms(const DirectJKOpt& opt, const double* dm, int n_dm, int hermi,
                         std::vector<double>& D_int, std::vector<double>& d_frob,
                         double& W_max, double& rho_pos) {
    const int nao = opt.nao;
    const int ns = opt.nshells;
    const size_t mat_sz = size_t(nao) * size_t(nao);
    D_int.resize(size_t(n_dm) * mat_sz);

    for (int h = 0; h < n_dm; ++h) {
        const double* src = dm + size_t(h) * mat_sz;
        double* dst = D_int.data() + size_t(h) * mat_sz;
        if (hermi == 1) {
            // Explicit O(N^2) symmetrization on entry (§2.1 item 3)
            for (int i = 0; i < nao; ++i) {
                const int pi = opt.ao_perm[i];
                for (int j = 0; j <= i; ++j) {
                    const int pj = opt.ao_perm[j];
                    double v = 0.5 * (src[size_t(pi) * nao + pj] + src[size_t(pj) * nao + pi]);
                    dst[size_t(i) * nao + j] = v;
                    dst[size_t(j) * nao + i] = v;
                }
            }
        } else if (hermi == 2) {
            for (int i = 0; i < nao; ++i) {
                const int pi = opt.ao_perm[i];
                dst[size_t(i) * nao + i] = 0.0;
                for (int j = 0; j < i; ++j) {
                    const int pj = opt.ao_perm[j];
                    double v = 0.5 * (src[size_t(pi) * nao + pj] - src[size_t(pj) * nao + pi]);
                    dst[size_t(i) * nao + j] = v;
                    dst[size_t(j) * nao + i] = -v;
                }
            }
        } else {
            for (int i = 0; i < nao; ++i) {
                const int pi = opt.ao_perm[i];
                const double* src_row = src + size_t(pi) * nao;
                double* dst_row = dst + size_t(i) * nao;
                for (int j = 0; j < nao; ++j) {
                    dst_row[j] = src_row[opt.ao_perm[j]];
                }
            }
        }
    }

    // Off-diagonal sign-coherence ratio rho_pos = max_h |sum_{i!=j} D_ij| / sum_{i!=j} |D_ij|
    double rho_pos_max = 0.0;
    for (int h = 0; h < n_dm; ++h) {
        const double* Dh = D_int.data() + size_t(h) * mat_sz;
        double sum_signed = 0.0;
        double sum_abs = 0.0;
        for (int i = 0; i < nao; ++i) {
            const double* row = Dh + size_t(i) * nao;
            for (int j = 0; j < i; ++j) {
                const double v = row[j];
                sum_signed += v;
                sum_abs += std::abs(v);
            }
            for (int j = i + 1; j < nao; ++j) {
                const double v = row[j];
                sum_signed += v;
                sum_abs += std::abs(v);
            }
        }
        if (sum_abs > 0.0) {
            const double r = std::abs(sum_signed) / sum_abs;
            if (r > rho_pos_max) rho_pos_max = r;
        }
    }
    rho_pos = std::min(1.0, rho_pos_max);

    double max_norm = 0.0;
    if (hermi == 1) {
        d_frob.assign(size_t(ns) * size_t(ns + 1) / 2, 0.0);
        for (int u = 0; u < ns; ++u) {
            int ou = opt.shell_ao_off[u], nu = opt.shell_nao[u];
            int row_off = opt.tri_row[u];
            for (int v = 0; v <= u; ++v) {
                int ov = opt.shell_ao_off[v], nv = opt.shell_nao[v];
                double mx = 0.0;
                for (int h = 0; h < n_dm; ++h) {
                    const double* Dh = D_int.data() + size_t(h) * mat_sz;
                    double s2 = 0.0;
                    for (int a = 0; a < nu; ++a) {
                        const double* r = Dh + size_t(ou + a) * nao + ov;
                        for (int b = 0; b < nv; ++b) s2 += r[b] * r[b];
                    }
                    const double fn = std::sqrt(s2);
                    if (fn > mx) mx = fn;
                }
                double nrm = mx * (1.0 + 1e-11);
                d_frob[row_off + v] = nrm;
                if (nrm > max_norm) max_norm = nrm;
            }
        }
    } else {
        d_frob.assign(size_t(ns) * size_t(ns), 0.0);
        for (int u = 0; u < ns; ++u) {
            int ou = opt.shell_ao_off[u], nu = opt.shell_nao[u];
            for (int v = 0; v < ns; ++v) {
                int ov = opt.shell_ao_off[v], nv = opt.shell_nao[v];
                double mx = 0.0;
                for (int h = 0; h < n_dm; ++h) {
                    const double* Dh = D_int.data() + size_t(h) * mat_sz;
                    double s2 = 0.0;
                    for (int a = 0; a < nu; ++a) {
                        const double* r = Dh + size_t(ou + a) * nao + ov;
                        for (int b = 0; b < nv; ++b) s2 += r[b] * r[b];
                    }
                    const double fn = std::sqrt(s2);
                    if (fn > mx) mx = fn;
                }
                double nrm = mx * (1.0 + 1e-11);
                d_frob[size_t(u) * ns + v] = nrm;
                if (nrm > max_norm) max_norm = nrm;
            }
        }
    }
    W_max = 2.0 * max_norm * (1.0 + 1e-11);
}

void calibrate_screening_quotas(const DirectJKOpt& opt, const std::vector<double>& d_frob,
                                int hermi, double tol, int screening_mode, double rho_pos,
                                int nthreads, double& group_quota_out, double& prim_quota_out) {
    if (tol <= 0.0) {
        group_quota_out = 0.0;
        prim_quota_out = 0.0;
        return;
    }
    const int ns = opt.nshells;
    const double tol_safe = tol * (1.0 - 1e-7);
    if (ns <= 0 || opt.n_groups <= 0 || opt.q_global_max <= 0.0) {
        group_quota_out = tol_safe;
        prim_quota_out = tol_safe;
        return;
    }

    // Build dense symmetric shell-block Frobenius norm table d_sym[v * ns + t]
    std::vector<double> d_sym(size_t(ns) * size_t(ns), 0.0);
    double max_d = 0.0;
    if (hermi == 1) {
        for (int u = 0; u < ns; ++u) {
            const int roff = opt.tri_row[u];
            for (int v = 0; v <= u; ++v) {
                const double val = d_frob[roff + v];
                d_sym[size_t(u) * ns + v] = val;
                d_sym[size_t(v) * ns + u] = val;
                if (val > max_d) max_d = val;
            }
        }
    } else {
        for (int u = 0; u < ns; ++u) {
            for (int v = 0; v <= u; ++v) {
                const double val = std::max(d_frob[size_t(u) * ns + v], d_frob[size_t(v) * ns + u]);
                d_sym[size_t(u) * ns + v] = val;
                d_sym[size_t(v) * ns + u] = val;
                if (val > max_d) max_d = val;
            }
        }
    }
    if (max_d <= 0.0) {
        group_quota_out = tol_safe;
        prim_quota_out = tol_safe;
        return;
    }

    // Budget split: 0.03 * tol_safe for ultra-tiny Q/D edges, 0.82 * tol_safe for quartet skipping.
    const double tol_tiny = 0.03 * tol_safe;
    const double tol_q = 0.82 * tol_safe;
    const double ns2 = double(ns) * double(ns);
    const double tiny_q_cut = (0.5 * tol_tiny) / std::max(1e-300, 2.0 * ns2 * max_d * opt.q_global_max);

    static constexpr int kCalBins = 84;
    static constexpr int kCalExpBase = -70; // 2^-70 .. 2^+13
    auto exp2_bin = [](double val) -> int {
        if (val <= 0.0) return 0;
        uint64_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        int e = int((bits >> 52) & 0x7FFu) - 1023 - kCalExpBase;
        return (e < 0) ? 0 : ((e >= kCalBins) ? (kCalBins - 1) : e);
    };

    // G_bar[v * kCalBins + b] = max_w sum_{t: exp2_bin(D_{vt}*Q_{tw}) <= b} D_{vt}*Q_{tw}
    // Bit-exact associative/commutative max across threads guarantees thread-count invariance.
    std::vector<double> G_bar(size_t(ns) * kCalBins, 0.0);
    const int cal_threads = (nthreads > 1 && ns >= 32) ? std::min(nthreads, ns) : 1;
    std::vector<std::vector<double>> G_tls(cal_threads);

    #pragma omp parallel if(cal_threads > 1) num_threads(cal_threads)
    {
        const int tid = (cal_threads > 1) ? omp_get_thread_num() : 0;
        auto& g_loc = G_tls[tid];
        g_loc.assign(size_t(ns) * kCalBins, 0.0);
        double h[kCalBins] = {0.0};

        #pragma omp for schedule(dynamic, 4)
        for (int w = 0; w < ns; ++w) {
            const uint32_t e0 = opt.shq_off[w];
            uint32_t e1 = e0;
            const uint32_t e_end = opt.shq_off[w + 1];
            while (e1 < e_end && opt.shq_edges[e1].Q > tiny_q_cut) ++e1;
            if (e1 == e0) continue;

            for (int v = 0; v < ns; ++v) {
                const double* dv = d_sym.data() + size_t(v) * ns;
                int min_b = kCalBins;
                int max_b = -1;
                for (uint32_t ei = e0; ei < e1; ++ei) {
                    const auto& ed = opt.shq_edges[ei];
                    const double prod = dv[ed.sh] * ed.Q;
                    if (prod <= 0.0) continue;
                    const int b = exp2_bin(prod);
                    if (b < min_b) min_b = b;
                    if (b > max_b) max_b = b;
                    h[b] += prod;
                }
                if (max_b < 0) continue;
                double* gv = g_loc.data() + size_t(v) * kCalBins;
                double pref = 0.0;
                for (int b = min_b; b <= max_b; ++b) {
                    pref += h[b];
                    h[b] = 0.0;
                    if (pref > gv[b]) gv[b] = pref;
                }
                for (int b = max_b + 1; b < kCalBins; ++b) {
                    if (pref > gv[b]) gv[b] = pref;
                }
            }
        }
    }

    for (const auto& src : G_tls) {
        for (size_t i = 0; i < src.size(); ++i) {
            if (src[i] > G_bar[i]) G_bar[i] = src[i];
        }
    }

    double lo = tol_q / opt.M_contrib;
    double hi = tol_q;
    if (lo < hi) {
        for (int iter = 0; iter < 28; ++iter) {
            const double mid = std::sqrt(lo * hi);
            double max_row = 0.0;
            for (int u = 0; u < ns; ++u) {
                double s_u = 0.0;
                const uint32_t e0 = opt.shq_off[u], e_end = opt.shq_off[u + 1];
                for (uint32_t ei = e0; ei < e_end; ++ei) {
                    const auto& ed = opt.shq_edges[ei];
                    if (ed.Q <= tiny_q_cut) break;
                    const int bc = exp2_bin(mid / ed.Q);
                    s_u += ed.Q * G_bar[size_t(ed.sh) * kCalBins + bc];
                }
                if (s_u > max_row) max_row = s_u;
                if (2.000002 * max_row > tol_q) break;
            }
            if (2.000002 * max_row <= tol_q) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    const double tau_q_cert = lo;
    const double M_cert = std::max(1.0, tol_safe / std::max(tau_q_cert, 1e-300));
    const double prim_frac = opt.has_gen_ctr ? 0.08 : 0.22;

    if (screening_mode == 1) {
        // Pure statistical mode
        const double M_stat = std::max(1.0, 0.45 * std::sqrt(M_cert));
        group_quota_out = tol_safe / M_stat;
        prim_quota_out = (opt.has_gen_ctr ? 0.10 : 0.28) * group_quota_out;
    } else {
        // Default calibrated root-N mode with smooth sign-coherence fallback for high rho_pos
        const double M_stat = std::max(1.0, 0.55 * std::sqrt(M_cert));
        double M_eff = M_stat;
        double pf = prim_frac;
        if (rho_pos > 0.65 && M_cert > M_stat) {
            const double t = std::min(1.0, (rho_pos - 0.65) / 0.30);
            M_eff = M_stat * std::pow(M_cert / M_stat, t);
            pf = prim_frac * (1.0 - t) + 0.05 * t;
        }
        group_quota_out = tol_safe / M_eff;
        prim_quota_out = pf * group_quota_out;
    }
}

void finalize_k_regime1(const DirectJKOpt& opt, int n_dm, int hermi, int nthreads,
                        std::vector<double*>& K_tls_ptrs, double* vk_out) {
    const int nao = opt.nao;
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const int* perm = opt.ao_perm.data();

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1 && nao >= 32)
    for (int i = 0; i < nao; ++i) {
        const int pi = perm[i];
        for (int h = 0; h < n_dm; ++h) {
            const size_t hoff = size_t(h) * mat_sz;
            double* out_h = vk_out + hoff;
            if (hermi == 1) {
                for (int j = 0; j < nao; ++j) {
                    double s = 0.0;
                    const size_t ij = hoff + size_t(i) * nao + j;
                    const size_t ji = hoff + size_t(j) * nao + i;
                    for (int t = 0; t < nthreads; ++t) {
                        if (K_tls_ptrs[t]) s += K_tls_ptrs[t][ij] + K_tls_ptrs[t][ji];
                    }
                    out_h[size_t(pi) * nao + perm[j]] = s;
                }
            } else if (hermi == 2) {
                for (int j = 0; j < nao; ++j) {
                    if (i == j) {
                        out_h[size_t(pi) * nao + perm[j]] = 0.0;
                    } else {
                        double s = 0.0;
                        const size_t ij = hoff + size_t(i) * nao + j;
                        const size_t ji = hoff + size_t(j) * nao + i;
                        for (int t = 0; t < nthreads; ++t) {
                            if (K_tls_ptrs[t]) s += K_tls_ptrs[t][ij] - K_tls_ptrs[t][ji];
                        }
                        out_h[size_t(pi) * nao + perm[j]] = s;
                    }
                }
            } else {
                for (int j = 0; j < nao; ++j) {
                    double s = 0.0;
                    const size_t ij = hoff + size_t(i) * nao + j;
                    for (int t = 0; t < nthreads; ++t) {
                        if (K_tls_ptrs[t]) s += K_tls_ptrs[t][ij];
                    }
                    out_h[size_t(pi) * nao + perm[j]] = s;
                }
            }
        }
    }
}

void finalize_k_regime2(const DirectJKOpt& opt, int n_dm, int hermi, int nthreads,
                        double* K_global, double* vk_out) {
    const int nao = opt.nao;
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const int* perm = opt.ao_perm.data();

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1 && nao >= 32)
    for (int i = 0; i < nao; ++i) {
        const int pi = perm[i];
        for (int h = 0; h < n_dm; ++h) {
            const size_t hoff = size_t(h) * mat_sz;
            const double* src_h = K_global + hoff;
            double* out_h = vk_out + hoff;
            if (hermi == 1) {
                for (int j = 0; j < nao; ++j) {
                    out_h[size_t(pi) * nao + perm[j]] =
                        src_h[size_t(i) * nao + j] + src_h[size_t(j) * nao + i];
                }
            } else if (hermi == 2) {
                for (int j = 0; j < nao; ++j) {
                    out_h[size_t(pi) * nao + perm[j]] =
                        (i == j) ? 0.0 : (src_h[size_t(i) * nao + j] - src_h[size_t(j) * nao + i]);
                }
            } else {
                for (int j = 0; j < nao; ++j) {
                    out_h[size_t(pi) * nao + perm[j]] = src_h[size_t(i) * nao + j];
                }
            }
        }
    }
}

} // namespace jk
