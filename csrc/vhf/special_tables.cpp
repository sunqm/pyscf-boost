#include "special_tables.h"
#include "quadrature.h"
#include <mutex>

namespace jk_tables {

alignas(64) double kBoysGrid[kBoysGridPts][8];
alignas(64) double kBoysGridMid[kBoysGridPts][8];
alignas(64) double kBoysGridHigh[kBoysGridPts][4];
alignas(64) double kBoysAsym[13];

// Sum the positive series for F19 where upward recurrence loses digits.
// At large x, start with the analytic F0 and recur upward.
static void build_boys() {
    // SIMD evaluates the tail using powers of 8/x.
    long double factor = std::sqrt(std::acos(-1.L)) / 2;
    for (int m = 0; m <= 12; ++m) {
        kBoysAsym[m] = factor;
        factor *= (2*m+1) / 16.L;
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < kBoysGridPts; ++i) {
        long double x = i * kBoysGridStep, ex = std::exp(-x), f[20];
        if (x > 30) {
            f[0] = std::sqrt(std::acos(-1.L) / x) * std::erf(std::sqrt(x)) / 2;
            for (int m = 1; m < 20; ++m)
                f[m] = ((2*m-1)*f[m-1] - ex) / (2*x);
        } else {
            long double term = 1.L/39, sum = term;
            for (int j = 1; term > sum*std::numeric_limits<long double>::epsilon()/4; ++j) {
                term *= 2*x / (39+2*j);
                sum += term;
            }
            f[19] = ex * sum;
            for (int m = 18; m >= 0; --m)
                f[m] = (2*x*f[m+1] + ex) / (2*m+1);
        }
        std::copy_n(f, 8, kBoysGrid[i]);
        std::copy_n(f+8, 8, kBoysGridMid[i]);
        std::copy_n(f+16, 4, kBoysGridHigh[i]);
    }
}

void prepare_boys() {
    static std::once_flag once;
    std::call_once(once, build_boys);
}

alignas(64) double kRysZeroR[14][16], kRysZeroW[14][16];
alignas(64) double kGHZ2[14][16], kGHOmega[14][16];
const double* kRysTabPtr[14];

// Each unit interval stores degree-11 polynomials in x - (i + 1/2).
// Combine the discrete cosine transform with expansion of T_j(2*dx)
// into powers of dx so the SIMD kernels can use the existing Horner fit.
struct ChebyshevFit {
    long double node[12], transform[12][12] = {};
    ChebyshevFit() {
        long double poly[12][12] = {};
        poly[0][0] = 1;
        poly[1][1] = 2;
        for (int j = 2; j < 12; ++j)
            for (int p = 0; p <= j; ++p)
                poly[j][p] = (p ? 4*poly[j-1][p-1] : 0) - poly[j-2][p];
        for (int i = 0; i < 12; ++i) {
            long double theta = std::acos(-1.L) * (2*i+1) / 24;
            node[i] = (1 + std::cos(theta)) / 2;
            for (int j = 0; j < 12; ++j) {
                long double c = std::cos(j*theta) * (j ? 2 : 1) / 12;
                for (int p = 0; p <= j; ++p)
                    transform[p][i] += c * poly[j][p];
            }
        }
    }
};

static void regular_rule(int n, long double x, long double* r, long double* w) {
    const auto& gl = jk::legendre(n);
    long double t[jk::max_ng], wt[jk::max_ng];
    for (int i = 0; i < gl.ng; ++i) {
        t[i] = gl.u[i] * gl.u[i];
        wt[i] = gl.w[i] * std::exp(-x*t[i]);
    }
    jk::stieltjes(n, gl.ng, t, wt, r, w);
    jk::sort_rule(n, r, w);
}

static constexpr int table_size(int n) {
    return kRysXmax[n] * 12 * kRysVecW[n];
}

static void build_rys(int n) {
    // Reserve aligned zero-initialized storage without embedding coefficients.
    // Only the pages of initialized orders are touched.
    static const ChebyshevFit fit;
    constexpr int size = [] {
        int total = 0;
        for (int i = 1; i <= 13; ++i) total += table_size(i);
        return total;
    }();
    alignas(64) static double data[size];
    double* tab = data;
    for (int i = 1; i < n; ++i) tab += table_size(i);
    kRysTabPtr[n] = tab;

    long double r[13], w[13], e[13];
    regular_rule(n, 0, r, w);
    std::copy_n(r, n, kRysZeroR[n]);
    std::copy_n(w, n, kRysZeroW[n]);
    // The large-x limit in t=x*u^2 is a Laguerre rule with alpha=-1/2.
    for (int i = 0; i < n; ++i) {
        r[i] = 2*i + .5L;
        e[i] = std::sqrt((i+1)*(i+.5L));
    }
    jk::gauss_rule(n, r, e, w, std::sqrt(std::acos(-1.L))/2);
    jk::sort_rule(n, r, w);
    std::copy_n(r, n, kGHZ2[n]);
    std::copy_n(w, n, kGHOmega[n]);

    const int stride = kRysVecW[n];
    #pragma omp parallel for schedule(static) private(r, w)
    for (int q = 0; q < kRysXmax[n]; ++q) {
        long double samples[12][26];
        for (int j = 0; j < 12; ++j) {
            regular_rule(n, q + fit.node[j], r, w);
            for (int k = 0; k < n; ++k) {
                samples[j][2*k] = r[k];
                samples[j][2*k+1] = w[k];
            }
        }
        for (int p = 0; p < 12; ++p) {
            for (int k = 0; k < 2*n; ++k) {
                long double sum = 0;
                for (int j = 0; j < 12; ++j)
                    sum += fit.transform[p][j] * samples[j][k];
                tab[(12*q+p)*stride+k] = sum;
            }
        }
    }
}

void prepare_rys(int max_roots) {
    prepare_boys();
    static std::once_flag once[14];
    for (int n = 1; n <= max_roots; ++n)
        std::call_once(once[n], build_rys, n);
}

} // namespace jk_tables
