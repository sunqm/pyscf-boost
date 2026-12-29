#pragma once
#include "../dispatch.h"
#include <algorithm>
#include <cmath>

namespace DFT_SIMD {
namespace {

// Shared short-range exchange attenuation and its derivative for
// range-separated hybrid (RSH) functionals using erf range separation.
// CAM-B3LYP uses the B88 effective wave vector, while ωB97 uses k_F.
// value multiplies full-range exchange to retain its short-range part.
// dlogk is the derivative of that factor with respect to log(k).
struct Attenuation {
    double value, dlogk;
};

inline Attenuation attenuation_series(double a) {
    // The erf expression cancels in the low-density limit. Expand in
    // y = (kf/omega)^2, differentiating the polynomial alongside it.
    const double y = 0.25/(a*a);
    constexpr double coeff[] = {1./9, -1./60, 1./420, -1./3240,
                                1./27720, -1./262080, 1./2721600, -1./30844800};
    double p = coeff[7], dp = 0.;
#pragma GCC unroll 7
    for (int j = 6; j >= 0; --j) {
        dp = p + y*dp;
        p = coeff[j] + y*p;
    }
    return {y*p, 2*y*(p + y*dp)};
}

inline Attenuation attenuation_direct(double a, double m, double erf_z) {
    constexpr double pi = 3.14159265358979323846;
    const double h = std::sqrt(pi)*erf_z + 2*a*((1 - 2*a*a)*m - 0.5);
    // d h / d a = -3 - 12*a^2*m and d a / d log(k) = -a.
    const double loss = (8./3)*a*h;
    return {1 - loss, loss - 8*a*a*(1 + 4*a*a*m)};
}

inline Attenuation exchange_attenuation(double kf, double omega) {
    const double a = 0.5*omega/kf;
    if (a > 1.35) return attenuation_series(a);
    const double z = 0.5/a;
    return attenuation_direct(a, std::exp(-z*z) - 1., std::erf(z));
}

// Cody (1969) rational approximations to erfcx(x) = exp(x^2) * erfc(x).
// The attenuation already needs exp(-x^2), so the same exponential
// recovers erfc. The caller limits x to [0.5/1.35, 6].
__attribute__((always_inline)) inline double fast_erfcx(double x) {
    // Evaluate both intervals branch-free for SIMD vectorization.
    // Clamp unused branch argument to avoid division by zero or overflow.
    const double x1 = std::min(x, 4.0);
    double n1 = 2.15311535474403846e-8 * x1 + 5.64188496988670089e-1;
    n1 = n1 * x1 + 8.88314979438837594e0;
    n1 = n1 * x1 + 6.61191906371416295e1;
    n1 = n1 * x1 + 2.98635138197400131e2;
    n1 = n1 * x1 + 8.81952221241769090e2;
    n1 = n1 * x1 + 1.71204761263407058e3;
    n1 = n1 * x1 + 2.05107837782607147e3;
    n1 = n1 * x1 + 1.23033935479799725e3;
    double d1 = x1 + 1.57449261107098347e1;
    d1 = d1 * x1 + 1.17693950891312499e2;
    d1 = d1 * x1 + 5.37181101862009858e2;
    d1 = d1 * x1 + 1.62138957456669019e3;
    d1 = d1 * x1 + 3.29079923573345963e3;
    d1 = d1 * x1 + 4.36261909014324716e3;
    d1 = d1 * x1 + 3.43936767414372164e3;
    d1 = d1 * x1 + 1.23033935480374942e3;
    const double v1 = n1 / d1;

    const double x2 = std::max(x, 4.0);
    const double ysq = 1.0 / (x2 * x2);
    double n2 = 1.63153871373020978e-2 * ysq + 3.05326634961232344e-1;
    n2 = n2 * ysq + 3.60344899949804439e-1;
    n2 = n2 * ysq + 1.25781726111229246e-1;
    n2 = n2 * ysq + 1.60837851487422766e-2;
    n2 = n2 * ysq + 6.58749161529837803e-4;
    double d2 = ysq + 2.56852019228982242e0;
    d2 = d2 * ysq + 1.87295284992346047e0;
    d2 = d2 * ysq + 5.27905102951428412e-1;
    d2 = d2 * ysq + 6.05183413124413191e-2;
    d2 = d2 * ysq + 2.33520497626869185e-3;
    constexpr double inv_sqrt_pi = 0.5641895835477563;
    const double v2 = (inv_sqrt_pi - ysq * (n2 / d2)) / x2;

    return (x < 4.0) ? v1 : v2;
}

// Evaluate both regimes and select per lane so a low-density point
// does not force a scalar branch. Clamp the unused arguments. For z >= 6
// the discarded erfc is below 2.2e-17, so erf(z) rounds to 1 in binary64.
// Check both outputs near a = 1.35 (cancellation in the direct formula)
// and z = 4 and 6 (erfcx intervals and cutoff). Against 180-bit MPFR
// the sampled maximum absolute errors were 5.57e-15 for value and
// 2.47e-14 for dlogk, which enters the density derivative.
inline Attenuation exchange_attenuation_simd(double kf, double omega) {
    const double a = 0.5*omega/kf;
    const double lo = std::min(a, 1.35);
    const double z = 0.5/lo;
    const double em = std::exp(-z*z);
    const double erf_z = z < 6. ? 1. - em*fast_erfcx(std::min(z, 6.)) : 1.;
    const auto direct = attenuation_direct(lo, em - 1., erf_z);
    const auto tail = attenuation_series(std::max(a, 1.35));
    return {a >= 1.35 ? tail.value : direct.value, a >= 1.35 ? tail.dlogk : direct.dlogk};
}

} // namespace
} // namespace DFT_SIMD
