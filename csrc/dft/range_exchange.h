#pragma once
#include "dispatch.h"
#include <cmath>

namespace DFT_SIMD {
namespace {

// Short-range attenuation of exchange for the erf range separation.
// CAM-B3LYP uses the B88 effective wave vector, while ωB97 uses k_F.
struct Attenuation {
    double value, dlogk;
};

inline Attenuation exchange_attenuation(double kf, double omega) {
    constexpr double pi = 3.14159265358979323846;
    const double a = 0.5*omega/kf;
    if (a > 1.35) {
        // The erf expression cancels in the low-density limit. Expand in
        // y = (kf/omega)^2, differentiating the polynomial alongside it.
        const double y = 0.25/(a*a);
        constexpr double coeff[] = {1./9, -1./60, 1./420, -1./3240,
                                    1./27720, -1./262080, 1./2721600, -1./30844800};
        double p = coeff[7], dp = 0.;
        for (int j = 6; j >= 0; --j) {
            dp = p + y*dp;
            p = coeff[j] + y*p;
        }
        return {y*p, 2*y*(p + y*dp)};
    }
    const double z = 0.5/a;
    const double m = std::exp(-z*z) - 1.;
    const double h = std::sqrt(pi)*std::erf(z) + 2*a*((1 - 2*a*a)*m - 0.5);
    // d h / d a = -3 - 12*a^2*m and d a / d log(k) = -a.
    const double loss = (8./3)*a*h;
    return {1 - loss, loss - 8*a*a*(1 + 4*a*a*m)};
}

} // namespace
} // namespace DFT_SIMD
