#include "rsh.h"
#include "quadrature.h"
#include <mutex>
#include <immintrin.h>

namespace jk {

static void interval(const Legendre& gl, double x, double a, double b,
                     double factor, double* t, double* w) {
    for (int i = 0; i < gl.ng; ++i) {
        double u = a + (b-a) * double(gl.u[i]);
        t[i] = u*u;
        w[i] = factor * (b-a) * double(gl.w[i]) * std::exp(-x*t[i]);
    }
}

// Direct SR also covers Boys kernels. Normalize the support of the
// Stieltjes recurrence to keep norms representable for narrow intervals.
static void short_range(int n, double x, double low, double end,
                        double* roots, double* weights) {
    if (low >= end) {
        if (roots) std::fill_n(roots, n, 0.);
        std::fill_n(weights, n, 0.);
        return;
    }
    const auto& gl = legendre(n);
    double t[max_ng], w[max_ng];
    interval(gl, x, low, end, 1, t, w);
    if (!roots) {
        for (int m = 0; m < n; ++m) {
            double sum = 0;
            for (int i = 0; i < gl.ng; ++i) {
                sum += w[i];
                w[i] *= t[i];
            }
            weights[m] = sum;
        }
        return;
    }
    const double width = (end-low) * (end+low);
    for (int i = 0; i < gl.ng; ++i) t[i] = (t[i] - low*low) / width;
    stieltjes(n, gl.ng, t, w, roots, weights);
    for (int k = 0; k < n; ++k) roots[k] = low*low + width * roots[k];
}

constexpr int degree = 11;
constexpr int nodes = degree + 1;
// Resolution counts cells, not interpolation nodes. Orders 10..13
// use a finer grid on both axes. At fixed n, increasing both counts
// by 25% raises the fully populated coefficient footprint by 56.25%.
static int x_bins(int n) { return n <= 9 ? 16 : 20; }
static int split_bins(int n) { return n <= 9 ? 64 : 80; }

struct Cell {
    std::once_flag once;
    std::unique_ptr<double[]> coeff;
};

struct MixedTable {
    explicit MixedTable(double ratio) : ratio(ratio) {}
    double ratio;
    std::unique_ptr<Cell[]> grid[14];
};

// The dimensionless split coordinate absorbs omega and the exponents.
// Only the LR/SR ratio changes the measure at fixed table coordinates.
// Cache the latest ratio, keeping earlier tables alive for in-flight builds.
// Allocate cell descriptors by root count here. The first worker to use a
// cell builds its coefficients, so unvisited cells cost no coefficient storage.
std::shared_ptr<MixedTable> mixed_table(int max_roots, double ratio) {
    static std::mutex mutex;
    static std::shared_ptr<MixedTable> cache;
    std::lock_guard<std::mutex> lock(mutex);
    if (!cache || cache->ratio != ratio)
        cache = std::make_shared<MixedTable>(ratio);
    for (int n = 1; n <= max_roots; ++n) {
        if (!cache->grid[n])
            cache->grid[n] = std::make_unique<Cell[]>(x_bins(n) * split_bins(n));
    }
    return cache;
}

// First-kind Chebyshev nodes on [0,1] and the discrete cosine transform
// from function values at those nodes to polynomial coefficients.
struct Interpolation {
    double node[nodes], projection[nodes][nodes];

    Interpolation() {
        for (int i = 0; i < nodes; ++i) {
            long double angle = std::acos(-1.L) * (2*i+1) / (2*nodes);
            node[i] = .5L + .5L * std::cos(angle);
            for (int k = 0; k < nodes; ++k)
                projection[k][i] = (k ? 2.L : 1.L) / nodes * std::cos(k*angle);
        }
    }

    // Transform each row and transpose. Two passes restore the original
    // axis order, keeping all roots and weights of one grid point together.
    void project(const double* src, double* dst, int width) const {
        for (int i = 0; i < nodes; ++i) {
            for (int j = 0; j < nodes; ++j) {
                double* row = dst + (j*nodes+i)*width;
                std::fill_n(row, width, 0.);
                for (int a = 0; a < nodes; ++a) {
                    const double* values = src + (i*nodes+a)*width;
                    for (int k = 0; k < width; ++k)
                        row[k] += projection[j][a] * values[k];
                }
            }
        }
    }
};

static void chebyshev_basis(double x, double* c) {
    c[0] = 1.;
    c[1] = 2*x - 1.;
    for (int k = 2; k < nodes; ++k)
        c[k] = 2*c[1]*c[k-1] - c[k-2];
}

// Inverse of the coordinate maps in range_quadrature. The rational grid
// concentrates cells near x=0 and maps x=100 to z=1 (1.36 = 1 + 36/100).
// The outer quarters in s resolve narrow LR/SR intervals quadratically.
// They join the linear middle at b=1/6 and 5/6 with matching slopes.
// Each cell stores [x degree][split degree][root0, weight0, ...].
// At 12*12*2*n doubles per cell this is 2304*n bytes, independent of ISA.
static void build_cell(Cell& cell, const Interpolation& fit, int n,
                       int ix, int is, double ratio) {
    const auto& gl = legendre(n);
    cell.coeff.reset(new double[nodes*nodes*2*n]);
    double* out = cell.coeff.get();
    for (double u : fit.node) {
        double z = (ix+u) / x_bins(n);
        double x = 36*z / (1.36-z);
        for (double v : fit.node) {
            double s = (is+v) / split_bins(n);
            double b = s < .25 ? (8./3)*s*s :
                       s > .75 ? 1 - (8./3)*(1-s)*(1-s) : (4*s-.5)/3;
            // Split at the discontinuity and compress both intervals into
            // one n-root rule for the Cartesian recurrence.
            double t[2*max_ng], w[2*max_ng], r[13], wt[13];
            interval(gl, x, 0, b, ratio, t, w);
            interval(gl, x, b, 1, 1, t+gl.ng, w+gl.ng);
            stieltjes(n, 2*gl.ng, t, w, r, wt);
            sort_rule(n, r, wt);
            for (int k = 0; k < n; ++k) {
                *out++ = r[k];
                *out++ = wt[k];
            }
        }
    }
    // Project once per cell so repeated lookups need no barycentric divisions.
    double tmp[nodes*nodes*26];
    fit.project(cell.coeff.get(), tmp, 2*n);
    fit.project(tmp, cell.coeff.get(), 2*n);
}

// Interpolate four columns at once. Each root and weight sees
// the same two 12-point sums as in the scalar formula. For odd n
// the last load overlaps by two columns to stay within the row.
template<int N>
static void interpolate(const double* p, const double* cx, const double* cs, double* result) {
    constexpr int blocks = (N+1)/2;
    __m256d out[blocks] = {};
    for (int i = 0; i < nodes; ++i) {
        __m256d row[blocks] = {};
        for (int j = 0; j < nodes; ++j, p += 2*N) {
            __m256d c = _mm256_set1_pd(cs[j]);
            for (int k = 0; k < blocks; ++k) {
                __m256d v = _mm256_loadu_pd(p + std::min(4*k, 2*N-4));
                row[k] = _mm256_fmadd_pd(c, v, row[k]);
            }
        }
        __m256d c = _mm256_set1_pd(cx[i]);
        for (int k = 0; k < blocks; ++k)
            out[k] = _mm256_fmadd_pd(c, row[k], out[k]);
    }
    for (int k = 0; k < blocks; ++k)
        _mm256_storeu_pd(result + std::min(4*k, 2*N-4), out[k]);
}

void range_quadrature(int n, double x, double rho, double* roots, double* weights) {
    const double low = -rsh.omega / std::sqrt(rsh.omega*rsh.omega + rho);
    // Beyond x*u^2=100 the omitted moment is bounded by 7 exp(-100).
    // Substitute u = end*v on the retained interval. The new argument
    // x*end^2 is at most 100. Undo the change of variable with end^2
    // for each squared node and end for each weight. If low >= end,
    // only the LR part of a mixed rule remains.
    const double end = x > 100 ? std::sqrt(100/x) : 1;
    if (rsh.ratio == 0)
        return short_range(n, x, low, end, roots, weights);

    static const Interpolation fit;
    const double b = std::min(low/end, 1.);
    const double z = std::min(x, 100.);
    double u = x_bins(n) * (1.36*z / (z+36));
    double v = split_bins(n) * (b < 1./6 ? std::sqrt(.375*b) :
               b > 5./6 ? 1 - std::sqrt(.375*(1-b)) : .75*b + .125);
    int ix = std::min(x_bins(n)-1, int(u));
    int is = std::min(split_bins(n)-1, int(v));
    Cell& cell = rsh.table->grid[n][is*x_bins(n) + ix];
    std::call_once(cell.once, [&] { build_cell(cell, fit, n, ix, is, rsh.ratio); });

    double cx[nodes], cs[nodes], result[26] = {};
    chebyshev_basis(u-ix, cx);
    chebyshev_basis(v-is, cs);
    const double* p = cell.coeff.get();
    if (n == 4) interpolate<4>(p, cx, cs, result);
    else if (n == 5) interpolate<5>(p, cx, cs, result);
    else if (n == 3) interpolate<3>(p, cx, cs, result);
    else if (n == 6) interpolate<6>(p, cx, cs, result);
    else if (n == 7) interpolate<7>(p, cx, cs, result);
    else {
        for (int i = 0; i < nodes; ++i) {
            double row[26] = {};
            for (int j = 0; j < nodes; ++j, p += 2*n)
                for (int k = 0; k < 2*n; ++k) row[k] += cs[j] * p[k];
            for (int k = 0; k < 2*n; ++k) result[k] += cx[i] * row[k];
        }
    }
    for (int k = 0; k < n; ++k) {
        roots[k] = result[2*k] * end * end;
        weights[k] = result[2*k+1] * end;
    }
}

} // namespace jk
