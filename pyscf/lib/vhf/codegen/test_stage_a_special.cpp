// Stage A ULP verification for Boys (m = 0..12, <= 1.0 ULP) and Rys (N_r = 1..13, <= 2.0 ULP)
// Tests both AVX2 (W=4) and AVX-512 (W=8) SIMD paths against __float128 references.
#include <quadmath.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../special_tables.h"

extern "C" {
void eval_boys_avx2_test(int max_m, const double* t4, double* out_m4);
void eval_boys_avx512_test(int max_m, const double* t8, double* out_m8);
void eval_rys_avx2_test(int N, const double* x4, const double* ws4, double* r_n4, double* w_n4);
void eval_rys_avx512_test(int N, const double* x8, const double* ws8, double* r_n8, double* w_n8);
}

static void boys_q128(int m_max, __float128 x, __float128* out) {
    if (x == 0.0q) {
        for (int m = 0; m <= m_max; ++m) out[m] = 1.0q / (__float128)(2 * m + 1);
        return;
    }
    const int m_top = std::max(300, m_max + 220);
    __float128 term = 1.0q / (__float128)(2 * m_top + 1);
    __float128 sum = term;
    const __float128 two_x = 2.0q * x;
    for (int k = 1; k < 4000; ++k) {
        term *= two_x / (__float128)(2 * m_top + 2 * k + 1);
        sum += term;
        if (term < sum * 1e-38q) break;
    }
    const __float128 emx = expq(-x);
    __float128 val = emx * sum;
    if (m_top <= m_max) out[m_top] = val;
    for (int m = m_top; m >= 1; --m) {
        val = (two_x * val + emx) / (__float128)(2 * m - 1);
        if (m - 1 <= m_max) out[m - 1] = val;
    }
}

static void jacobi_sym_q128(int n, std::vector<__float128>& A,
                            std::vector<__float128>& evals,
                            std::vector<__float128>& V) {
    V.assign(n * n, 0.0q);
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0q;
    for (int sweep = 0; sweep < 200; ++sweep) {
        __float128 max_off = 0.0q;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                max_off = std::max(max_off, fabsq(A[p * n + q]));
        if (max_off < 1e-33q) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                __float128 apq = A[p * n + q];
                if (fabsq(apq) < 1e-36q) continue;
                __float128 app = A[p * n + p], aqq = A[q * n + q];
                __float128 tau = (aqq - app) / (2.0q * apq);
                __float128 t = (tau >= 0.0q) ? 1.0q / (tau + sqrtq(1.0q + tau * tau))
                                             : -1.0q / (-tau + sqrtq(1.0q + tau * tau));
                __float128 c = 1.0q / sqrtq(1.0q + t * t), s = t * c, h = t * apq;
                A[p * n + p] = app - h; A[q * n + q] = aqq + h;
                A[p * n + q] = A[q * n + p] = 0.0q;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    __float128 arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    __float128 vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

static void rys_q128(int N, __float128 x, __float128* roots, __float128* weights) {
    __float128 mu[32];
    boys_q128(2 * N - 1, x, mu);
    if (N == 1) { roots[0] = mu[1] / mu[0]; weights[0] = mu[0]; return; }
    const int M = 2 * N;
    std::vector<std::vector<__float128>> sig(N + 1, std::vector<__float128>(M, 0.0q));
    for (int l = 0; l < M; ++l) sig[0][l] = mu[l];
    std::vector<__float128> alpha(N, 0.0q), beta(N, 0.0q);
    alpha[0] = sig[0][1] / sig[0][0];
    for (int k = 1; k < N; ++k) {
        for (int l = k; l < M - k; ++l) {
            __float128 prev2 = (k >= 2) ? sig[k - 2][l] : 0.0q;
            sig[k][l] = sig[k - 1][l + 1] - alpha[k - 1] * sig[k - 1][l] - beta[k - 1] * prev2;
        }
        beta[k] = sig[k][k] / sig[k - 1][k - 1];
        alpha[k] = (sig[k][k + 1] / sig[k][k]) - (sig[k - 1][k] / sig[k - 1][k - 1]);
    }
    std::vector<__float128> J(N * N, 0.0q);
    for (int i = 0; i < N; ++i) {
        J[i * N + i] = alpha[i];
        if (i + 1 < N) {
            __float128 b = sqrtq(beta[i + 1]);
            J[i * N + (i + 1)] = J[(i + 1) * N + i] = b;
        }
    }
    std::vector<__float128> evals, V;
    jacobi_sym_q128(N, J, evals, V);
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals[a] < evals[b]; });
    for (int i = 0; i < N; ++i) {
        int j = idx[i];
        roots[i] = evals[j];
        __float128 q0 = V[0 * N + j];
        weights[i] = mu[0] * q0 * q0;
    }
}

static int64_t ulp_dist_i64(double a, double b) {
    int64_t ia, ib;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = INT64_MIN - ia;
    if (ib < 0) ib = INT64_MIN - ib;
    return ia >= ib ? (ia - ib) : (ib - ia);
}

static double ulp_err(double got, __float128 ref_q) {
    return (double)ulp_dist_i64(got, (double)ref_q);
}

int main() {
    // 1. Test Boys m = 0..12 across [0, 150] including 0.0, 0.06249, 44.999, 45.0, mixed batches
    std::vector<double> t_pts = {
        0.0, 1e-12, 0.03124, 0.03125, 0.03126, 0.06249, 0.0625, 0.06251,
        1.23456, 10.5, 25.03125, 44.96875, 44.999, 44.999999, 45.0, 45.0001,
        47.99, 48.0, 50.5, 55.0, 60.0, 65.0, 68.99, 69.0, 75.0, 100.0, 150.0
    };
    for (int i = 0; i <= 1500; ++i) t_pts.push_back(0.1 * i);
    // Pad to multiple of 8
    while (t_pts.size() % 8 != 0) t_pts.push_back(12.345);

    double max_boys_avx2 = 0.0, max_boys_avx512 = 0.0;
    double worst_t_b2 = 0, worst_t_b5 = 0;
    int worst_m_b2 = 0, worst_m_b5 = 0;

    for (size_t i = 0; i < t_pts.size(); i += 8) {
        // Mixed batch check
        double out512[13 * 8];
        eval_boys_avx512_test(12, &t_pts[i], out512);
        double out256_a[13 * 4], out256_b[13 * 4];
        eval_boys_avx2_test(12, &t_pts[i], out256_a);
        eval_boys_avx2_test(12, &t_pts[i + 4], out256_b);
        for (int l = 0; l < 8; ++l) {
            __float128 ref[13];
            boys_q128(12, (__float128)t_pts[i + l], ref);
            for (int m = 0; m <= 12; ++m) {
                double v2 = (l < 4) ? out256_a[m * 4 + l] : out256_b[m * 4 + (l - 4)];
                double v5 = out512[m * 8 + l];
                double e2 = ulp_err(v2, ref[m]);
                double e5 = ulp_err(v5, ref[m]);
                if (e2 > max_boys_avx2) { max_boys_avx2 = e2; worst_t_b2 = t_pts[i + l]; worst_m_b2 = m; }
                if (e5 > max_boys_avx512) { max_boys_avx512 = e5; worst_t_b5 = t_pts[i + l]; worst_m_b5 = m; }
            }
        }
    }
    // Also test M=0 specifically
    {
        double t8[8] = {0.0, 0.06249, 44.999, 45.0, 45.001, 60.0, 100.0, 150.0};
        double o5[8], o2a[4], o2b[4];
        eval_boys_avx512_test(0, t8, o5);
        eval_boys_avx2_test(0, t8, o2a);
        eval_boys_avx2_test(0, t8 + 4, o2b);
        for (int l = 0; l < 8; ++l) {
            __float128 ref[1];
            boys_q128(0, (__float128)t8[l], ref);
            max_boys_avx2 = std::max(max_boys_avx2, ulp_err(l < 4 ? o2a[l] : o2b[l - 4], ref[0]));
            max_boys_avx512 = std::max(max_boys_avx512, ulp_err(o5[l], ref[0]));
        }
    }
    printf("Boys m=0..12 [0,150]: AVX2 max=%.3f ULP (t=%.5f,m=%d), AVX512 max=%.3f ULP (t=%.5f,m=%d)\n",
           max_boys_avx2, worst_t_b2, worst_m_b2, max_boys_avx512, worst_t_b5, worst_m_b5);

    // 2. Test Rys N_r = 1..13 across [0, 200] including 0.0, 104.0, and XMAX(N)
    double max_rys_avx2 = 0.0, max_rys_avx512 = 0.0;
    int worst_N2 = 0, worst_N5 = 0;
    double worst_x2 = 0, worst_x5 = 0;
    for (int N = 1; N <= 13; ++N) {
        double xm = (double)jk_tables::kRysXmax[N];
        std::vector<double> x_pts = {
            0.0, 1e-9, 0.25, 0.5, 0.999999, 1.0, 1.5, 10.3, 25.7,
            xm - 1.0, xm - 0.5, xm - 1e-6, xm, xm + 1e-6, xm + 0.5, 104.0, 120.0, 150.0, 200.0
        };
        for (int i = 0; i <= 400; ++i) x_pts.push_back(0.5 * i);
        while (x_pts.size() % 8 != 0) x_pts.push_back(3.14159);

        double ws8[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        for (size_t i = 0; i < x_pts.size(); i += 8) {
            double r5[13 * 8], w5[13 * 8];
            double r2a[13 * 4], w2a[13 * 4], r2b[13 * 4], w2b[13 * 4];
            eval_rys_avx512_test(N, &x_pts[i], ws8, r5, w5);
            eval_rys_avx2_test(N, &x_pts[i], ws8, r2a, w2a);
            eval_rys_avx2_test(N, &x_pts[i + 4], ws8 + 4, r2b, w2b);
            for (int l = 0; l < 8; ++l) {
                __float128 rr[13], rw[13];
                rys_q128(N, (__float128)x_pts[i + l], rr, rw);
                for (int k = 0; k < N; ++k) {
                    double rv2 = (l < 4) ? r2a[k * 4 + l] : r2b[k * 4 + (l - 4)];
                    double wv2 = (l < 4) ? w2a[k * 4 + l] : w2b[k * 4 + (l - 4)];
                    double rv5 = r5[k * 8 + l], wv5 = w5[k * 8 + l];
                    double e2 = std::max(ulp_err(rv2, rr[k]), ulp_err(wv2, rw[k]));
                    double e5 = std::max(ulp_err(rv5, rr[k]), ulp_err(wv5, rw[k]));
                    if (e2 > max_rys_avx2) { max_rys_avx2 = e2; worst_N2 = N; worst_x2 = x_pts[i + l]; }
                    if (e5 > max_rys_avx512) { max_rys_avx512 = e5; worst_N5 = N; worst_x5 = x_pts[i + l]; }
                }
            }
        }
    }
    printf("Rys N=1..13 [0,200]: AVX2 max=%.3f ULP (N=%d,x=%.5f), AVX512 max=%.3f ULP (N=%d,x=%.5f)\n",
           max_rys_avx2, worst_N2, worst_x2, max_rys_avx512, worst_N5, worst_x5);

    if (max_boys_avx2 > 1.0 || max_boys_avx512 > 1.0) {
        fprintf(stderr, "FAIL: Boys ULP > 1.0!\n");
        return 1;
    }
    if (max_rys_avx2 > 2.0 || max_rys_avx512 > 2.0) {
        fprintf(stderr, "FAIL: Rys ULP > 2.0!\n");
        return 1;
    }
    printf("STAGE A SPECIAL FUNCTIONS PASSED!\n");
    return 0;
}
