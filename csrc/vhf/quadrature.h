#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace jk {

// Golub-Welsch for a symmetric tridiagonal Jacobi matrix. Implicit QL
// rotations need only the first eigenvector row to recover the weights.
template<class T>
void gauss_rule(int n, T* d, T* e, T* w, T mass) {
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

// Interpolate corresponding roots in adjacent samples.
template<class T>
void sort_rule(int n, T* roots, T* weights) {
    for (int i = 1; i < n; ++i) {
        for (int j = i; j && roots[j] < roots[j-1]; --j) {
            std::swap(roots[j], roots[j-1]);
            std::swap(weights[j], weights[j-1]);
        }
    }
}

constexpr int max_ng = 48;
struct Legendre {
    int ng;
    long double u[max_ng], w[max_ng];
    explicit Legendre(int count) : ng(count) {
        long double e[max_ng];
        for (int i = 1; i <= ng; ++i) {
            u[i-1] = 0.5L;
            e[i-1] = 0.5L * i / std::sqrt(4.L*i*i - 1);
        }
        gauss_rule(ng, u, e, w, 1.L);
    }
};

inline const Legendre& legendre(int n) {
    static const Legendre low(40), high(48);
    return n <= 9 ? low : high;
}

// Discrete Stieltjes recurrence in t=u^2. The ratios of successive
// polynomial norms give the squared off-diagonals of the Jacobi matrix.
template<class T>
void stieltjes(int n, int count, const T* t, const T* w, T* roots, T* weights) {
    T prev[2*max_ng] = {}, curr[2*max_ng], e[13];
    std::fill_n(curr, count, T(1));
    T mass = 0, last = 1;
    for (int k = 0; k < n; ++k) {
        T norm = 0, moment = 0;
        for (int i = 0; i < count; ++i) {
            T v = w[i] * curr[i] * curr[i];
            norm += v;
            moment += t[i] * v;
        }
        roots[k] = moment / norm;
        T beta = k ? norm / last : 0;
        if (k) e[k-1] = std::sqrt(beta);
        else mass = norm;
        if (k == n-1) break;
        last = norm;
        for (int i = 0; i < count; ++i) {
            T p = (t[i] - roots[k]) * curr[i] - beta * prev[i];
            prev[i] = curr[i];
            curr[i] = p;
        }
    }
    gauss_rule(n, roots, e, weights, mass);
}

} // namespace jk
