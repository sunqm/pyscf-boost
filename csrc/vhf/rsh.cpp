#include "rsh.h"
#include "quadrature.h"
#include <mutex>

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
static int x_bins(int n) { return n <= 9 ? 16 : 20; }
static int split_bins(int n) { return n <= 9 ? 64 : 80; }

struct Cell {
    std::once_flag once;
    std::unique_ptr<double[]> samples;
};

struct MixedTable {
    explicit MixedTable(double ratio) : ratio(ratio) {}
    double ratio;
    std::unique_ptr<Cell[]> grid[14];
};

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

// First-kind Chebyshev nodes and barycentric weights on [0,1].
struct Interpolation {
    double node[nodes], weight[nodes];
    Interpolation() {
        for (int i = 0; i < nodes; ++i) {
            long double angle = std::acos(-1.L) * (2*i+1) / (2*nodes);
            node[i] = .5L + .5L * std::cos(angle);
            weight[i] = (i%2 ? -1 : 1) * std::sin(angle);
        }
    }

    double coefficients(double x, double* c) const {
        double sum = 0;
        for (int i = 0; i < nodes; ++i) {
            if (x == node[i]) {
                std::fill_n(c, nodes, 0.);
                c[i] = 1;
                return 1;
            }
            c[i] = weight[i] / (x - node[i]);
            sum += c[i];
        }
        return 1 / sum;
    }
};

// The rational x grid resolves the rapid change near zero. Quadratic
// spacing at both ends of the split grid resolves narrow LR/SR intervals.
static void build_cell(Cell& cell, const Interpolation& fit, int n,
                       int ix, int is, double ratio) {
    const auto& gl = legendre(n);
    cell.samples.reset(new double[nodes*nodes*2*n]);
    double* out = cell.samples.get();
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
}

void range_quadrature(int n, double x, double rho, double* roots, double* weights) {
    const double low = -rsh.omega / std::sqrt(rsh.omega*rsh.omega + rho);
    // Beyond x*u^2=100 the omitted moment is bounded by 7 exp(-100).
    // Rescale u to [0,1] so the same table covers the entire tail.
    const double end = x > 100 ? std::sqrt(100/x) : 1;
    if (!rsh.ratio)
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
    double scale = fit.coefficients(u-ix, cx) * fit.coefficients(v-is, cs);
    const double* p = cell.samples.get();
    for (int i = 0; i < nodes; ++i) {
        double row[26] = {};
        for (int j = 0; j < nodes; ++j, p += 2*n)
            for (int k = 0; k < 2*n; ++k) row[k] += cs[j] * p[k];
        for (int k = 0; k < 2*n; ++k) result[k] += cx[i] * row[k];
    }
    for (int k = 0; k < n; ++k) {
        roots[k] = result[2*k] * scale * end * end;
        weights[k] = result[2*k+1] * scale * end;
    }
}

} // namespace jk
