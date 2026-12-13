// Offline __float128 generator for Boys (m = 0..12) and Rys (N_r = 1..13) tables.
// Emits special_tables.h and generated/special_tables.cpp with single .rodata copies.
#include <quadmath.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void boys_q128(int m_max, __float128 x, __float128* out) {
    if (x == 0.0q) {
        for (int m = 0; m <= m_max; ++m) {
            out[m] = 1.0q / (__float128)(2 * m + 1);
        }
        return;
    }
    const int m_top = std::max(260, m_max + 200);
    __float128 term = 1.0q / (__float128)(2 * m_top + 1);
    __float128 sum = term;
    const __float128 two_x = 2.0q * x;
    for (int k = 1; k < 2000; ++k) {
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
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                __float128 apq = fabsq(A[p * n + q]);
                if (apq > max_off) max_off = apq;
            }
        }
        if (max_off < 1e-33q) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                __float128 apq = A[p * n + q];
                if (fabsq(apq) < 1e-36q) continue;
                __float128 app = A[p * n + p];
                __float128 aqq = A[q * n + q];
                __float128 tau = (aqq - app) / (2.0q * apq);
                __float128 t;
                if (tau >= 0.0q) {
                    t = 1.0q / (tau + sqrtq(1.0q + tau * tau));
                } else {
                    t = -1.0q / (-tau + sqrtq(1.0q + tau * tau));
                }
                __float128 c = 1.0q / sqrtq(1.0q + t * t);
                __float128 s = t * c;
                __float128 h = t * apq;
                A[p * n + p] = app - h;
                A[q * n + q] = aqq + h;
                A[p * n + q] = 0.0q;
                A[q * n + p] = 0.0q;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    __float128 arp = A[r * n + p];
                    __float128 arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    __float128 vrp = V[r * n + p];
                    __float128 vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

// Compute N-point Rys quadrature (r_k = t_k^2 in (0,1), w_k > 0) in __float128
// using shifted Chebyshev modified moments + Wheeler's algorithm + Jacobi.
static void rys_q128(int N, __float128 x, __float128* roots, __float128* weights) {
    __float128 mu[32];
    boys_q128(2 * N - 1, x, mu);

    if (N == 1) {
        roots[0] = mu[1] / mu[0];
        weights[0] = mu[0];
        return;
    }

    // Standard Wheeler's algorithm on monomial moments mu[l] = F_l(x) in __float128.
    // Scaling by x^m is naturally preserved without mixing mu[0] into high moments.
    const int M = 2 * N;
    std::vector<std::vector<__float128>> sig(N + 1, std::vector<__float128>(M, 0.0q));
    for (int l = 0; l < M; ++l) sig[0][l] = mu[l];

    std::vector<__float128> alpha(N, 0.0q), beta(N, 0.0q);
    alpha[0] = sig[0][1] / sig[0][0];
    beta[0] = 0.0q;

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
            J[i * N + (i + 1)] = b;
            J[(i + 1) * N + i] = b;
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

    // Moment verification in __float128
    for (int m = 0; m < 2 * N; ++m) {
        __float128 sum = 0.0q;
        for (int i = 0; i < N; ++i) {
            __float128 rp = 1.0q;
            for (int p = 0; p < m; ++p) rp *= roots[i];
            sum += weights[i] * rp;
        }
        __float128 err = fabsq(sum - mu[m]) / (fabsq(mu[m]) + 1e-35q);
        if (err > 1e-24q) {
            fprintf(stderr, "FATAL: Rys moment check failed N=%d x=%.6f m=%d rel_err=%.3e\n",
                    N, (double)x, m, (double)err);
            std::exit(1);
        }
    }
}

static void gauss_hermite_pos_q128(int N, __float128* z2_out, __float128* om_out) {
    const int M = 2 * N;
    std::vector<__float128> J(M * M, 0.0q);
    for (int k = 1; k < M; ++k) {
        __float128 b = sqrtq(0.5q * (__float128)k);
        J[(k - 1) * M + k] = b;
        J[k * M + (k - 1)] = b;
    }
    std::vector<__float128> evals, V;
    jacobi_sym_q128(M, J, evals, V);

    std::vector<int> pos;
    for (int i = 0; i < M; ++i) {
        if (evals[i] > 0.0q) pos.push_back(i);
    }
    std::sort(pos.begin(), pos.end(), [&](int a, int b) { return evals[a] < evals[b]; });
    const __float128 sqrt_pi = sqrtq(M_PIq);
    for (int i = 0; i < N; ++i) {
        int j = pos[i];
        z2_out[i] = evals[j] * evals[j];
        __float128 q0 = V[0 * M + j];
        om_out[i] = sqrt_pi * q0 * q0;
    }
}

static std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <out_header.h> <out_source.cpp>\n", argv[0]);
        return 1;
    }
    const std::string hdr_path = argv[1];
    const std::string cpp_path = argv[2];

    std::ofstream hdr(hdr_path);
    std::ofstream cpp(cpp_path);
    if (!hdr || !cpp) {
        fprintf(stderr, "Failed to open output files\n");
        return 1;
    }

    hdr << "#pragma once\n"
        << "#include <cstddef>\n\n"
        << "namespace jk_tables {\n\n"
        << "constexpr int kBoysGridPts = 897;\n"
        << "constexpr int kBoysGridStride = 16;\n"
        << "constexpr double kBoysGridStep = 0.0625;\n"
        << "constexpr double kBoysAsymX = 45.0;\n\n"
        << "alignas(64) extern const double kBoysGrid[897][16];\n"
        << "alignas(64) extern const double kBoysGridHigh[721][8];\n"
        << "alignas(64) extern const double kBoysAsymHi[13];\n"
        << "alignas(64) extern const double kBoysAsymLo[13];\n"
        << "alignas(64) extern const double kBoysTailCutoff[13];\n\n"
        << "constexpr int kRysXmax[14] = {0, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114};\n"
        << "constexpr int kRysVecW[14] = {0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28};\n\n"
        << "alignas(64) extern const double kRysZeroR[14][16];\n"
        << "alignas(64) extern const double kRysZeroW[14][16];\n\n";

    for (int N = 1; N <= 13; ++N) {
        int xmax = 42 + 6 * (N - 1);
        int vecw = (2 * N + 3) & ~3;
        hdr << "alignas(64) extern const double kRysTab_" << N << "[" << xmax << "][12][" << vecw << "];\n";
        hdr << "alignas(64) extern const double kGHZ2_" << N << "[" << N << "];\n";
        hdr << "alignas(64) extern const double kGHOmega_" << N << "[" << N << "];\n";
    }
    hdr << "\nextern const double* const kRysTabPtr[14];\n"
        << "extern const double* const kGHZ2Ptr[14];\n"
        << "extern const double* const kGHOmegaPtr[14];\n"
        << "\n} // namespace jk_tables\n";

    cpp << "// Auto-generated by gen_special_tables.cpp (__float128). Single shared .rodata TU.\n"
        << "#include \"../special_tables.h\"\n\n"
        << "namespace jk_tables {\n\n";

    // 1. Keep F0..F15 in two cache lines. Only orders 9..12 need
    // F16..F19, and only the low-order MD rows use 45 < t <= 56.
    auto write_grid = [&](const char* name, int last, int first_m, int end_m) {
        cpp << "alignas(64) const double " << name << "[" << last+1 << "]["
            << (first_m == 0 ? 16 : 8) << "] = {\n";
        for (int k = 0; k <= last; ++k) {
            __float128 F[20];
            boys_q128(19, 0.0625q * k, F);
            cpp << "  {";
            for (int m = first_m; m < end_m; ++m)
                cpp << fmt_double((double)F[m]) << ",";
            cpp << "},\n";
        }
        cpp << "};\n\n";
    };
    write_grid("kBoysGrid", 896, 0, 16);
    write_grid("kBoysGridHigh", 720, 16, 20);

    // 2. Boys Asymptotic double-double constants: 0.5 * sqrt(pi) * (2m-1)!! / 2^m
    double asym_hi[13], asym_lo[13];
    __float128 c_q = 0.5q * sqrtq(M_PIq);
    for (int m = 0; m <= 12; ++m) {
        if (m > 0) c_q *= (__float128)(2 * m - 1) * 0.5q;
        asym_hi[m] = (double)c_q;
        asym_lo[m] = (double)(c_q - (__float128)asym_hi[m]);
    }
    cpp << "alignas(64) const double kBoysAsymHi[13] = {";
    for (int m = 0; m <= 12; ++m) cpp << fmt_double(asym_hi[m]) << (m < 12 ? "," : "");
    cpp << "};\n";
    cpp << "alignas(64) const double kBoysAsymLo[13] = {";
    for (int m = 0; m <= 12; ++m) cpp << fmt_double(asym_lo[m]) << (m < 12 ? "," : "");
    cpp << "};\n";
    cpp << "alignas(64) const double kBoysTailCutoff[13] = {45,45,45,48,51,53,56,58,61,63,65,67,69};\n\n";

    // 3. Rys x=0 tables
    cpp << "alignas(64) const double kRysZeroR[14][16] = {\n  {0},\n";
    double zero_r[14][16] = {{0}}, zero_w[14][16] = {{0}};
    for (int N = 1; N <= 13; ++N) {
        __float128 r[13], w[13];
        rys_q128(N, 0.0q, r, w);
        for (int i = 0; i < N; ++i) {
            zero_r[N][i] = (double)r[i];
            zero_w[N][i] = (double)w[i];
        }
    }
    for (int N = 1; N <= 13; ++N) {
        cpp << "  {";
        for (int i = 0; i < 16; ++i) cpp << fmt_double(zero_r[N][i]) << (i < 15 ? "," : "");
        cpp << "},\n";
    }
    cpp << "};\n";
    cpp << "alignas(64) const double kRysZeroW[14][16] = {\n  {0},\n";
    for (int N = 1; N <= 13; ++N) {
        cpp << "  {";
        for (int i = 0; i < 16; ++i) cpp << fmt_double(zero_w[N][i]) << (i < 15 ? "," : "");
        cpp << "},\n";
    }
    cpp << "};\n\n";

    // 4. Precompute Chebyshev T_k(2 * dx) expansion in dx = [-0.5, 0.5] for degree 11
    // u_cheb = 2 * dx in [-1, 1], T_k(u_cheb) = sum_{p=0}^k t2m[k][p] * dx^p
    const int DEG = 11;
    const int NPTS = DEG + 1;
    __float128 t2m[NPTS][NPTS];
    std::memset(t2m, 0, sizeof(t2m));
    t2m[0][0] = 1.0q;
    t2m[1][1] = 2.0q; // T_1(2*dx) = 2*dx
    for (int k = 2; k < NPTS; ++k) {
        for (int p = 0; p <= k; ++p) {
            __float128 v = -t2m[k - 2][p];
            if (p > 0) v += 4.0q * t2m[k - 1][p - 1]; // 2*(2*dx)*T_{k-1}
            t2m[k][p] = v;
        }
    }
    __float128 cheb_nodes[NPTS];
    __float128 cos_mat[NPTS][NPTS]; // cos(k * theta_j)
    for (int j = 0; j < NPTS; ++j) {
        __float128 theta = M_PIq * (__float128)(2 * j + 1) / (__float128)(2 * NPTS);
        cheb_nodes[j] = 0.5q * cosq(theta);
        for (int k = 0; k < NPTS; ++k) {
            cos_mat[k][j] = cosq((__float128)k * theta);
        }
    }

    // 5. Generate Rys tables N = 1..13
    for (int N = 1; N <= 13; ++N) {
        const int xmax = 42 + 6 * (N - 1);
        const int vecw = (2 * N + 3) & ~3;
        cpp << "alignas(64) const double kRysTab_" << N << "[" << xmax << "][12][" << vecw << "] = {\n";
        for (int it = 0; it < xmax; ++it) {
            __float128 xmid = (__float128)it + 0.5q;
            __float128 vals[NPTS][28];
            std::memset(vals, 0, sizeof(vals));
            for (int j = 0; j < NPTS; ++j) {
                __float128 r[13], w[13];
                rys_q128(N, xmid + cheb_nodes[j], r, w);
                for (int k = 0; k < N; ++k) {
                    vals[j][2 * k] = r[k];
                    vals[j][2 * k + 1] = w[k];
                }
            }
            // Chebyshev coefficients -> monomial coefficients in dx
            __float128 mono[NPTS][28];
            std::memset(mono, 0, sizeof(mono));
            for (int c = 0; c < 2 * N; ++c) {
                __float128 ck[NPTS];
                for (int k = 0; k < NPTS; ++k) {
                    __float128 s = 0.0q;
                    for (int j = 0; j < NPTS; ++j) s += vals[j][c] * cos_mat[k][j];
                    ck[k] = s * ((k == 0 ? 1.0q : 2.0q) / (__float128)NPTS);
                }
                for (int p = 0; p < NPTS; ++p) {
                    __float128 s = 0.0q;
                    for (int k = p; k < NPTS; ++k) s += ck[k] * t2m[k][p];
                    mono[p][c] = s;
                }
            }
            cpp << "  {\n";
            for (int p = 0; p < NPTS; ++p) {
                cpp << "    {";
                for (int c = 0; c < vecw; ++c) {
                    cpp << fmt_double((double)mono[p][c]) << (c + 1 < vecw ? "," : "");
                }
                cpp << "},\n";
            }
            cpp << "  },\n";
        }
        cpp << "};\n";

        __float128 z2[13], om[13];
        gauss_hermite_pos_q128(N, z2, om);
        cpp << "alignas(64) const double kGHZ2_" << N << "[" << N << "] = {";
        for (int k = 0; k < N; ++k) cpp << fmt_double((double)z2[k]) << (k + 1 < N ? "," : "");
        cpp << "};\n";
        cpp << "alignas(64) const double kGHOmega_" << N << "[" << N << "] = {";
        for (int k = 0; k < N; ++k) cpp << fmt_double((double)om[k]) << (k + 1 < N ? "," : "");
        cpp << "};\n\n";
    }

    cpp << "const double* const kRysTabPtr[14] = {nullptr";
    for (int N = 1; N <= 13; ++N) cpp << ", &kRysTab_" << N << "[0][0][0]";
    cpp << "};\n";
    cpp << "const double* const kGHZ2Ptr[14] = {nullptr";
    for (int N = 1; N <= 13; ++N) cpp << ", kGHZ2_" << N;
    cpp << "};\n";
    cpp << "const double* const kGHOmegaPtr[14] = {nullptr";
    for (int N = 1; N <= 13; ++N) cpp << ", kGHOmega_" << N;
    cpp << "};\n\n} // namespace jk_tables\n";

    fprintf(stderr, "Generated %s and %s successfully.\n", hdr_path.c_str(), cpp_path.c_str());
    return 0;
}
