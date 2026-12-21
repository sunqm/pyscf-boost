#include "dispatch.h"
#include <algorithm>
#include <cmath>

namespace DFT_SIMD {

// r²SCAN, Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020),
// including the exchange and correlation gradient expansion corrections.
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double eta = 0.001;
constexpr double dp = 0.361;
constexpr double gamma = 0.031090690869654895;

struct Switch {
    double f, df;
};

template <bool exchange>
inline Switch interpolate(double a) {
    constexpr double c1 = exchange ? 0.667 : 0.64;
    constexpr double c2 = exchange ? 0.8 : 1.5;
    constexpr double d = exchange ? 1.24 : 0.7;
    constexpr double c2p = exchange ? -0.4445555 : -0.4352;
    constexpr double c3p = exchange ? -0.663086601049 : -1.535685604549;
    constexpr double c4p = exchange ? 1.451297044490 : 3.061560252175;
    constexpr double c5p = exchange ? -0.887998041597 : -1.915710236206;
    constexpr double c6p = exchange ? 0.234528941479 : 0.516884468372;
    constexpr double c7p = exchange ? -0.023185843322 : -0.051848879792;
    // The two coefficient sets join the seventh-degree polynomial
    // (a <= 2.5) to the exponential tail (a > 2.5). SIMD may evaluate
    // both branches. Clamp the unused arguments to avoid the pole at
    // a = 1 and polynomial growth at large a.
    const double x = std::min(a, 2.5);
    const double p = 1.0 + x * (-c1 + x * (c2p + x * (c3p + x * (c4p + x * (c5p + x * (c6p + x * c7p))))));
    const double df_poly = -c1 + x * (2.0 * c2p + x * (3.0 * c3p + x * (4.0 * c4p + x * (5.0 * c5p + x * (6.0 * c6p + x * 7.0 * c7p)))));
    const double r = 1.0 / (1.0 - std::max(a, 2.5));
    const double f = -d * std::exp(c2 * r);
    return {a > 2.5 ? f : p, a > 2.5 ? f * c2 * r * r : df_poly};
}

// Value and first two derivatives in log(rs). The second derivative
// enters the gradient correction of the slowly varying limit.
struct Gas {
    double e, r, rr;
};

inline Gas pw92(double rs, double root, double A, double alpha,
                double b1, double b2, double b3, double b4) {
    const double t1 = b1 * root;
    const double t2 = b2 * rs;
    const double t3 = b3 * root * rs;
    const double t4 = b4 * rs * rs;
    const double q = 2.0 * A * (t1 + t2 + t3 + t4);
    const double dq = 2.0 * A * (0.5 * t1 + t2 + 1.5 * t3 + 2.0 * t4);
    const double ddq = 2.0 * A * (0.25 * t1 + t2 + 2.25 * t3 + 4.0 * t4);
    const double l = std::log(1.0 + 1.0 / q);
    const double dl = -dq / (q * (1.0 + q));
    const double ddl = (1.0 + 2.0 * q) * dl * dl - ddq / (q * (1.0 + q));
    const double u = alpha * rs;
    return {
        -2.0 * A * (1.0 + u) * l,
        -2.0 * A * (u * l + (1.0 + u) * dl),
        -2.0 * A * (u * (l + 2.0 * dl) + (1.0 + u) * ddl),
    };
}

struct Partial {
    double e, r, p, a, z; // energy and partials in log(rs), s², alpha, zeta
};

inline Partial exchange(double kf, double p, double a, double damp, double ddamp) {
    constexpr double k = 0.065;
    constexpr double h0 = 1.174;
    constexpr double mu = 10.0 / 81.0;
    constexpr double c = (20.0 / 27.0 + 5.0 * eta / 3.0) * (h0 - 1.0) * (-0.935300087551);
    const double x = p * (mu + c * damp);
    const double f = k / (k + x);
    const double h = 1.0 + x * f;
    const double dh = f * f * (mu + c * ddamp);
    // At p = 1e-16 the exponent is already -49479, so exp(-v) rounds
    // to zero in binary64. The floor avoids division by zero at p = 0.
    const double p_safe = std::max(p, 1e-16);
    const double v = 4.9479 / std::sqrt(std::sqrt(p_safe));
    const double g = std::exp(-v);
    const Switch mix = interpolate<true>(a);
    const double ex = -0.75 * kf / pi;
    const double m = h + mix.f * (h0 - h);
    const double e = ex * m * (1.0 - g);
    const double dg = -0.25 * v * g / p_safe;
    return {
        e,
        -e,
        ex * ((1.0 - mix.f) * dh * (1.0 - g) + m * dg),
        ex * (h0 - h) * mix.df * (1.0 - g),
        0.0,
    };
}

// Spin factors and their derivatives with respect to zeta.
struct Polarization {
    double z, phi, dphi, D, dD, f, df, gc, dgc;
};

inline Polarization polarization(double a, double b, double ca, double cb) {
    constexpr double norm = 0.51984209978974638;
    constexpr double c = 2.363 * norm / 2.0;
    const double z = 0.5 * (a - b);
    const double f = (a * ca + b * cb - 2.0) / norm;
    const double df = 4.0 * (ca - cb) / (3.0 * norm);
    const double z2 = z * z;
    const double z4 = z2 * z2;
    const double z11 = z4 * z4 * z2 * z;
    return {
        z,
        0.5 * (ca * ca + cb * cb),
        (1.0 / ca - 1.0 / cb) / 3.0,
        0.5 * (a * ca * ca + b * cb * cb),
        (5.0 / 6.0) * (ca * ca - cb * cb),
        f,
        df,
        (1.0 - c * f) * (1.0 - z * z11),
        -c * df * (1.0 - z * z11) - 12.0 * z11 * (1.0 - c * f),
    };
}

template <bool spin>
inline Partial correlation(double kf, double rs, double p, double a, double damp,
                           double ddamp, Polarization s) {
    constexpr double b = 0.0285764;
    constexpr double chi = 0.12802585262625815;
    const double root = std::sqrt(rs);
    const double den = 1.0 + 0.0889 * root + 0.125541 * rs;
    const double dr = (0.5 * 0.0889 * root + 0.125541 * rs) / den;
    const double ddr = (0.25 * 0.0889 * root + 0.125541 * rs) / den;
    const Gas iso = {-b / den, (b / den) * dr, (-b / den) * (2.0 * dr * dr - ddr)};
    Gas pw = pw92(rs, root, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
    double pz = 0.0, prz = 0.0;
    if constexpr (spin) {
        const Gas pol = pw92(rs, root, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
        const Gas st = pw92(rs, root, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
        constexpr double fzz = 1.7099209341613656;
        const double z3 = s.z * s.z * s.z;
        const double z4 = z3 * s.z;
        const double gap = pol.e - pw.e + st.e / fzz;
        const double gr = pol.r - pw.r + st.r / fzz;
        const double mix = z4 * gap - st.e / fzz;
        const double mr = z4 * gr - st.r / fzz;
        pz = s.df * mix + 4.0 * s.f * z3 * gap;
        prz = s.df * mr + 4.0 * s.f * z3 * gr;
        pw.e += s.f * mix;
        pw.r += s.f * mr;
        pw.rr += s.f * (z4 * (pol.rr - pw.rr + st.rr / fzz) - st.rr / fzz);
    }
    const double w0 = std::exp(-iso.e / b) - 1.0;
    const double g0 = 1.0 / std::sqrt(std::sqrt(1.0 + 4.0 * chi * p));
    const double l0 = 1.0 + w0 * (1.0 - g0);
    const double unpol = iso.e + b * std::log(l0);
    const double e0 = s.gc * unpol;
    const double r0 = s.gc * (g0 / l0) * iso.r;
    const double p0 = s.gc * b * w0 * g0 * chi / ((1.0 + 4.0 * chi * p) * l0);

    // The gradient correction in Eq. S34 involves both the energy
    // difference between the two LSDA limits and its radial derivative.
    const double cube = s.phi * s.phi * s.phi;
    const double K = gamma * cube;
    const double w = std::exp(-pw.e / K) - 1.0;
    const double beta = 0.06672455060314922 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs);
    const double slope = beta * pi * kf / (4.0 * s.phi * s.phi);
    const double ds = slope * (0.1 * rs / (1.0 + 0.1 * rs) - 0.1778 * rs / (1.0 + 0.1778 * rs) - 1.0);
    const double c = -0.711402334289 / (27.0 * s.D * cube);
    const double corr = c * (20.0 * (s.gc * iso.r - pw.r) - 45.0 * eta * (s.gc * iso.e - pw.e));
    const double dc = c * (20.0 * (s.gc * iso.rr - pw.rr) - 45.0 * eta * (s.gc * iso.r - pw.r));
    const double y = p * (slope - corr * damp) / (gamma * w);
    const double yr = p * (ds - dc * damp) / (gamma * w) + y * (1.0 + w) * pw.r / (K * w);
    const double yp = (slope - corr * ddamp) / (gamma * w);
    const double g = 1.0 / std::sqrt(std::sqrt(1.0 + 4.0 * y));
    const double l = 1.0 + w * (1.0 - g);
    const double e1 = pw.e + K * std::log(l);
    const double ey = K * w * g / ((1.0 + 4.0 * y) * l);
    const double r1 = (g / l) * pw.r + ey * yr;
    const double p1 = ey * yp;
    const Switch mix = interpolate<false>(a);
    double ez = 0.0;
    if constexpr (spin) {
        const double h = s.dphi / s.phi;
        const double cz = c * (20.0 * (s.dgc * iso.r - prz) - 45.0 * eta * (s.dgc * iso.e - pz))
                        - corr * (s.dD / s.D + 3.0 * h);
        const double yz = p * (-2.0 * h * slope - cz * damp) / (gamma * w)
                        + y * (1.0 + w) * (pz - 3.0 * h * pw.e) / (K * w);
        const double z1 = (g / l) * (pz - 3.0 * h * pw.e) + 3.0 * h * e1 + ey * yz;
        ez = z1 + mix.f * (s.dgc * unpol - z1);
    }
    return {
        e1 + mix.f * (e0 - e1),
        r1 + mix.f * (r0 - r1),
        p1 + mix.f * (p0 - p1),
        mix.df * (e0 - e1),
        ez,
    };
}

struct Result {
    double e, v, vs, vt, vz;
};

// Transform from partials of epsilon to derivatives of d*epsilon.
// tw and tu are the von Weizsaecker and spin-scaled uniform-gas kinetic
// densities. eta regularizes the denominator of the orbital indicator a.
// At fixed sigma and polarization, p scales as d^(-8/3), tw as d^(-1)
// and tu as d^(5/3). The spin derivative vz is per electron. Converting
// it to potentials multiplies it by d times the derivative of zeta
// with respect to rho_s, i.e. 1-zeta for alpha and -(1+zeta) for beta.
template <bool spin, bool with_exchange, bool with_correlation>
inline Result evaluate(double d, double sigma, double tau, double kf, Polarization s) {
    const double tw = sigma / (8.0 * d);
    const double tu = 0.3 * kf * kf * d * s.D;
    const double den = tu + eta * tw;
    const double a = (tau - tw) / den;
    const double ds = 0.25 / (kf * kf * d * d);
    const double p = sigma * ds;
    const double t = p * p / (dp * dp * dp * dp);
    // Both gradient corrections use p*damp. ddamp differentiates that
    // entire product with respect to p.
    const double damp = std::exp(-t);
    const double ddamp = damp * (1.0 - 2.0 * t);
    Partial x = {}, c = {};
    if constexpr (with_exchange) x = exchange(kf, p, a, damp, ddamp);
    if constexpr (with_correlation) {
        const double rs = 1.9191582926775128 / kf;
        c = correlation<spin>(kf, rs, p, a, damp, ddamp, s);
    }
    const double e = x.e + c.e;
    const double ep = x.p + c.p;
    const double ea = (x.a + c.a) / den;
    return {
        e,
        e - (x.r + c.r + 8.0 * p * ep) / 3.0 + ea * (tw * (1.0 + eta * a) - (5.0 / 3.0) * a * tu),
        d * ep * ds - ea * (1.0 + eta * a) / 8.0,
        d * ea,
        c.z - ea * a * tu * s.dD / s.D,
    };
}
} // namespace

int r2scan(int n, const double *rho, const double *sigma,
           const double *tau, double *out, int ns) {
    // Return 0 before writing output if any point requires LibXC's
    // low-density or kinetic-energy treatment. Compare each spin to its
    // own tau_W = sigma_ss/(8*rho_s). In UKS sigma is packed aa, ab, bb.
    // Equality at tau_W gives a = 0 and is valid for the polynomial.
    for (int i = 0; i < n * ns; ++i) {
        const int j = (ns == 1) ? i : 3 * (i / 2) + 2 * (i % 2);
        if (rho[i] < 1e-7 || tau[i] < 1e-14 || 8.0 * rho[i] * tau[i] < sigma[j]) return 0;
    }
    constexpr Polarization unpolarized = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    double *v = out + n;
    double *vs = v + ns * n;
    double *vt = vs + (ns == 1 ? n : 3 * n);
    if (ns == 1) {
#pragma omp simd
        for (int i = 0; i < n; ++i) {
            const double d = rho[i];
            const double kf = 3.093667726280136 * std::exp(std::log(d) / 3.0);
            const Result r = evaluate<false, true, true>(d, sigma[i], tau[i], kf, unpolarized);
            out[i] = r.e;
            v[i] = r.v;
            vs[i] = r.vs;
            vt[i] = r.vt;
        }
        return 1;
    }
    // The derivative of phi contains inverse cube roots of the spin
    // fractions. Hand nearly fully polarized panels back to LibXC.
    for (int i = 0; i < n; ++i) {
        const double a = rho[2 * i], b = rho[2 * i + 1];
        if (a < 1e-4 * b || b < 1e-4 * a) return 0;
    }
#pragma omp simd
    for (int i = 0; i < n; ++i) {
        const double d = rho[2 * i] + rho[2 * i + 1];
        const double kf = 3.093667726280136 * std::exp(std::log(d) / 3.0);
        const double a = 2.0 * rho[2 * i] / d;
        const double b = 2.0 * rho[2 * i + 1] / d;
        const double ca = std::exp(std::log(a) / 3.0);
        const double cb = std::exp(std::log(b) / 3.0);
        const double g = sigma[3 * i] + 2.0 * sigma[3 * i + 1] + sigma[3 * i + 2];
        // Correlation sees total density, gradient and tau. Exchange is
        // half the sum for doubled spin densities. Its arguments scale
        // by (2,4,2) for (rho,sigma,tau), leaving (1,2,1) in the potentials.
        const Result c = evaluate<true, false, true>(d, g, tau[2 * i] + tau[2 * i + 1], kf,
                                                     polarization(a, b, ca, cb));
        const Result x = evaluate<false, true, false>(2.0 * rho[2 * i], 4.0 * sigma[3 * i],
                                                      2.0 * tau[2 * i], kf * ca, unpolarized);
        const Result y = evaluate<false, true, false>(2.0 * rho[2 * i + 1], 4.0 * sigma[3 * i + 2],
                                                      2.0 * tau[2 * i + 1], kf * cb, unpolarized);
        out[i] = 0.5 * (a * x.e + b * y.e) + c.e;
        v[2 * i] = x.v + c.v + b * c.vz;
        v[2 * i + 1] = y.v + c.v - a * c.vz;
        vs[3 * i] = 2.0 * x.vs + c.vs;
        vs[3 * i + 1] = 2.0 * c.vs;
        vs[3 * i + 2] = 2.0 * y.vs + c.vs;
        vt[2 * i] = x.vt + c.vt;
        vt[2 * i + 1] = y.vt + c.vt;
    }
    return 1;
}

} // namespace DFT_SIMD
