#pragma once
#include "../dispatch.h"
#include <cmath>

namespace DFT_SIMD {
namespace {

// The ωB97X series uses the original PW92 constants. PBE and ωB97M-V
// use the higher-precision modified set.
struct PW92Params {
    double unpolarized, polarized, stiffness, fzz;
};
constexpr PW92Params original_pw92 = {0.031091, 0.015545, 0.016887, 1.709921};
constexpr PW92Params modified_pw92 = {0.0310907, 0.01554535, 0.0168869, 1.7099209341613656};

struct Uniform {
    double e, dn; // energy and derivative with respect to log(d)
};

inline Uniform pw92(double rs, double root_rs, double A, double alpha,
                    double b1, double b2, double b3, double b4) {
    const double q = 2.0 * A * (b1 * root_rs + b2 * rs + b3 * root_rs * rs + b4 * rs * rs);
    const double dq = 2.0 * A * (b1 * root_rs + 2.0 * b2 * rs + 3.0 * b3 * root_rs * rs + 4.0 * b4 * rs * rs);
    const double l = std::log(1.0 + 1.0 / q);
    return {
        -2.0 * A * (1.0 + alpha * rs) * l,
        (A / 3.0) * (2.0 * alpha * rs * l - (1.0 + alpha * rs) * dq / (q * (1.0 + q))),
    };
}

inline Uniform unpolarized_pw92(double rs, const PW92Params &params = modified_pw92) {
    return pw92(rs, std::sqrt(rs), params.unpolarized, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
}

inline Uniform polarized_pw92(double rs, const PW92Params &params = modified_pw92) {
    return pw92(rs, std::sqrt(rs), params.polarized, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
}

// a,b are 1 +/- zeta, ca,cb their cube roots. dpz differentiates e in zeta.
template <bool spin>
inline Uniform uniform_pw92(double rs, double a, double b, double ca, double cb, double &dpz,
                            const PW92Params &params = modified_pw92) {
    Uniform pw = unpolarized_pw92(rs, params);
    if constexpr (spin) {
        const double zeta = 0.5 * (a - b);
        const double z3 = zeta * zeta * zeta;
        const double z4 = z3 * zeta;
        constexpr double c = 0.51984209978974638;
        const double fzz = params.fzz;
        const double f = (a * ca + b * cb - 2.0) / c;
        const double df = 4.0 * (ca - cb) / (3.0 * c);
        const Uniform pol = polarized_pw92(rs, params);
        const Uniform st = pw92(rs, std::sqrt(rs), params.stiffness, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
        const double gap = pol.e - pw.e + st.e / fzz;
        const double mix = z4 * gap - st.e / fzz;
        dpz = df * mix + 4.0 * f * z3 * gap;
        pw.e += f * mix;
        pw.dn += f * (z4 * (pol.dn - pw.dn + st.dn / fzz) - st.dn / fzz);
    }
    return pw;
}

} // namespace
} // namespace DFT_SIMD
