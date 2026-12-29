#include "../dispatch.h"
#include "pw92.h"
#include <cmath>

namespace DFT_SIMD {

// PBE (Phys. Rev. Lett. 77, 3865) with the modified PW92 uniform gas.
// xfrac is 1 for PBE and 3/4 for PBE0. The SCF driver handles exact
// exchange separately. Correlation always has its full PBE weight.
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double beta = 0.06672455060314922;
constexpr double gamma = 0.031090690869654895;

struct Energy {
    // e is per electron. The potentials differentiate d*e, as in LibXC.
    double e, vrho, vsigma;
};

inline Energy exchange(double d, double g, double kf, double xfrac) {
    // g = |grad d|^2 and s is the squared reduced gradient. At fixed g,
    // s scales as d^(-8/3) and the LDA exchange scales as d^(1/3).
    // This gives the factors -8/3 and 4/3 in the density derivative.
    constexpr double kappa = 0.804;
    constexpr double mu = 0.2195149727645171;
    const double xs = 0.25 / (kf * kf * d * d);
    const double s = g * xs;
    const double ldx = -0.75 * xfrac * kf / pi;
    const double f = kappa / (kappa + mu * s);
    const double ex = ldx * (1.0 + mu * s * f);
    const double dx = ldx * mu * f * f;
    return {ex, (4.0 * ex - 8.0 * s * dx) / 3.0, d * dx * xs};
}

template <bool spin>
void evaluate(int n, double xfrac, const double *rho, const double *sigma, double *out) {
    double *v = out + n;
    double *vs = v + (spin ? 2 * n : n);
#pragma omp simd
    for (int i = 0; i < n; ++i) {
        const double d = spin ? rho[2 * i] + rho[2 * i + 1] : rho[i];
        const double g = spin ? sigma[3 * i] + 2.0 * sigma[3 * i + 1] + sigma[3 * i + 2] : sigma[i];
        const double root = std::exp(std::log(d) / 3.0);
        // In atomic units kF = (3*pi^2*d)^(1/3), rs = (3/(4*pi*d))^(1/3).
        const double kf = 3.093667726280136 * root;
        const double rs = 0.6203504908994001 / root;
        double a = 1.0, b = 1.0, ca = 1.0, cb = 1.0, phi = 1.0, dphi = 0.0, dpz = 0.0;
        if constexpr (spin) {
            // a and b are 1 +/- zeta. Interpolate the PW92 spin states.
            a = 2.0 * rho[2 * i] / d;
            b = 2.0 * rho[2 * i + 1] / d;
            ca = std::exp(std::log(a) / 3.0);
            cb = std::exp(std::log(b) / 3.0);
            phi = 0.5 * (ca * ca + cb * cb);
            dphi = (1.0 / ca - 1.0 / cb) / 3.0;
        }
        const Uniform pw = uniform_pw92<spin>(rs, a, b, ca, cb, dpz);
        // Differentiate H through t^2 and its dependence on the
        // uniform-gas energy and spin-scaling factor phi.
        const double ts = pi / (16.0 * kf * d * d * phi * phi);
        const double t = g * ts;
        const double cube = phi * phi * phi;
        const double h = 1.0 / (std::exp(-pw.e / (gamma * cube)) - 1.0);
        const double u = (beta / gamma) * h * t;
        const double z = 1.0 / (1.0 + u + u * u);
        const double w = 1.0 + (beta / gamma) * t * (1.0 + u) * z;
        const double H = gamma * cube * std::log(w);
        const double q = beta * z * z / w;
        const double dt = cube * q * (1.0 + 2.0 * u);
        const double de = 1.0 - q * t * u * u * (2.0 + u) * (1.0 + h) / gamma;
        const double ec = pw.e + H;
        const double vc = ec + de * pw.dn - (7.0 / 3.0) * t * dt;
        const double sc = d * dt * ts;
        if constexpr (spin) {
            const double vz = de * dpz + (3.0 * H - 2.0 * t * dt - 3.0 * pw.e * (de - 1.0)) * dphi / phi;
            // Spin scaling gives half the exchange energy of each doubled
            // spin density. Doubling the density quadruples its sigma, so
            // the sigma derivative keeps a factor of two. Only correlation
            // depends on the mixed gradient through gaa + 2*gab + gbb.
            const Energy x = exchange(2.0 * rho[2 * i], 4.0 * sigma[3 * i], kf * ca, xfrac);
            const Energy y = exchange(2.0 * rho[2 * i + 1], 4.0 * sigma[3 * i + 2], kf * cb, xfrac);
            out[i] = 0.5 * (a * x.e + b * y.e) + ec;
            v[2 * i] = x.vrho + vc + b * vz;
            v[2 * i + 1] = y.vrho + vc - a * vz;
            vs[3 * i] = 2.0 * x.vsigma + sc;
            vs[3 * i + 1] = 2.0 * sc;
            vs[3 * i + 2] = 2.0 * y.vsigma + sc;
        } else {
            const Energy x = exchange(d, g, kf, xfrac);
            out[i] = x.e + ec;
            v[i] = x.vrho + vc;
            vs[i] = x.vsigma + sc;
        }
    }
}
} // namespace

void pbe(int n, double xfrac, const double *rho, const double *sigma, double *out, int ns) {
    if (ns == 1)
        evaluate<false>(n, xfrac, rho, sigma, out);
    else
        evaluate<true>(n, xfrac, rho, sigma, out);
}

} // namespace DFT_SIMD
