#include "rsh.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace jk {

// Golub-Welsch for a symmetric tridiagonal Jacobi matrix. Implicit QL
// rotations need only the first eigenvector row to recover the weights.
template<class T>
static void gauss_rule(int n, T* d, T* e, T* w, T mass) {
    std::fill_n(w, n, T(0));
    w[0] = 1;
    e[n-1] = 0;
    for (int l = 0; l < n-1; ++l) {
        while (true) {
            int m = l;
            while (m < n-1 && std::abs(e[m]) > std::numeric_limits<T>::epsilon() *
                   (std::abs(d[m]) + std::abs(d[m+1]))) ++m;
            if (m == l) break;
            T g = (d[l+1] - d[l]) / (2 * e[l]);
            T shift = e[l] / (g + std::copysign(std::hypot(g, T(1)), g));
            g = d[m] - d[l] + shift;
            T s = 1, c = 1, p = 0;
            for (int i = m-1; i >= l; --i) {
                T f = s * e[i], b = c * e[i];
                e[i+1] = std::hypot(f, g);
                s = f / e[i+1];
                c = g / e[i+1];
                g = d[i+1] - p;
                T r = (d[i] - g) * s + 2 * c * b;
                p = s * r;
                d[i+1] = g + p;
                g = c * r - b;
                T v = w[i+1];
                w[i+1] = s * w[i] + c * v;
                w[i] = c * w[i] - s * v;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0;
        }
    }
    for (int i = 0; i < n; ++i) w[i] *= mass * w[i];
}

// One reusable Gauss-Legendre rule on [0,1] for all operators and orders.
constexpr int ng = 64;
struct Legendre {
    double u[ng], w[ng];
    Legendre() {
        long double d[ng], e[ng], v[ng];
        for (int i = 1; i <= ng; ++i) {
            d[i-1] = 0.5L;
            e[i-1] = 0.5L * i / std::sqrt(4.L*i*i - 1);
        }
        gauss_rule(ng, d, e, v, 1.L);
        std::copy_n(d, ng, u);
        std::copy_n(v, ng, w);
    }
};

void range_quadrature(int n, double x, double rho, double* roots, double* weights) {
    static const Legendre gl;
    const double low = -rsh.omega / std::sqrt(rsh.omega*rsh.omega + rho);
    // Split at the discontinuity of the mixed measure. Beyond x*u^2=100
    // the omitted absolute contribution to every moment is at most 7 exp(-100).
    const double end = x > 100 ? std::sqrt(100 / x) : 1;
    double t[2*ng], w[2*ng];
    int count = 0;
    auto interval = [&](double a, double b, double factor) {
        for (int i = 0; i < ng; ++i) {
            double u = a + (b-a) * gl.u[i];
            t[count] = u*u;
            w[count] = factor * (b-a) * gl.w[i] * std::exp(-x*t[count]);
            ++count;
        }
    };
    if (rsh.ratio) interval(0, std::min(low, end), rsh.ratio);
    if (low < end) interval(low, end, 1);

    if (!roots) {
        for (int m = 0; m < n; ++m) {
            double sum = 0;
            for (int i = 0; i < count; ++i) {
                sum += w[i];
                w[i] *= t[i];
            }
            weights[m] = sum;
        }
        return;
    }
    if (!count) {
        std::fill_n(roots, n, 0.);
        std::fill_n(weights, n, 0.);
        return;
    }

    // Map the support to [0,1] so high-order polynomial norms stay
    // representable even for a narrow SR interval.
    const double start = rsh.ratio ? 0 : low;
    const double width = (end - start) * (end + start);
    for (int i = 0; i < count; ++i) t[i] = (t[i] - start*start) / width;

    // Discrete Stieltjes recurrence in t=u^2. Compress both intervals
    // into a single n-root rule before entering the Cartesian recurrence.
    double prev[2*ng] = {}, curr[2*ng], e[13];
    std::fill_n(curr, count, 1.);
    double mass = 0, beta = 0;
    for (int k = 0; k < n; ++k) {
        double norm = 0, moment = 0;
        for (int i = 0; i < count; ++i) {
            double v = w[i] * curr[i] * curr[i];
            norm += v;
            moment += t[i] * v;
        }
        if (k == 0) mass = norm;
        roots[k] = moment / norm;
        if (k == n-1) break;
        double next = 0;
        for (int i = 0; i < count; ++i) {
            double p = (t[i] - roots[k]) * curr[i] - beta * prev[i];
            prev[i] = curr[i];
            curr[i] = p;
            next += w[i] * p * p;
        }
        beta = next / norm;
        e[k] = std::sqrt(beta);
    }
    gauss_rule(n, roots, e, weights, mass);
    for (int k = 0; k < n; ++k) roots[k] = start*start + width * roots[k];
}

} // namespace jk
