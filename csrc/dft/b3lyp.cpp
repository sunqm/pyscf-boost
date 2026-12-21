#include "dispatch.h"
#include <cmath>

namespace DFT_SIMD {
namespace {
// PySCF B3LYP uses 80% Slater exchange, 72% of the B88 gradient
// correction, 19% VWN-RPA and 81% LYP. SCF adds 20% exact exchange.
struct Exchange {
    double e, vrho, vsigma;
};

// Spin-channel energy per electron and derivatives of rho * e.
// Differentiate in x^2 = sigma / rho^(8/3) to keep the limit at x=0 finite.
inline Exchange exchange(double rho, double root, double sigma) {
    constexpr double beta = 0.0042;
    const double inv = 1.0 / (rho * root);
    const double x2 = sigma * inv * inv;
    const double x = std::sqrt(x2);
    const double r = std::sqrt(1.0 + x2);
    const double t = 3.0 * beta * x * std::log(x + r);
    const double f = 0.72 * beta / (1.0 + 2.0 * t);
    const double df = f * (1.0 + t - 3.0 * beta * x2 / r) / (1.0 + 2.0 * t);
    const double e = -root * (0.8 * 0.9305257363491000 + x2 * f);
    return {e, (4.0 / 3.0) * (e + 2.0 * root * x2 * df), -inv * df};
}

struct Gas {
    double e, dn;
};

// VWN-RPA at x = sqrt(rs), with dn = d e / d log(rho).
inline Gas vwn(double x, double A, double b, double c, double x0) {
    const double q2 = 4.0 * c - b * b;
    const double m = b * x0 / (x0 * (x0 + b) + c);
    const double X = x * (x + b) + c;
    // For both RPA fits, t = q/(2x+b) < 0.059. Expand atan(t)/q
    // through t^11 so the loop vectorizes. The next term relative to
    // the leading term is bounded by 0.059^12/13 < 1.4e-16.
    const double inv = 1.0 / (2.0 * x + b);
    const double t2 = q2 * inv * inv;
    const double angle_over_q = inv * (1.0 - t2 * (1.0/3 - t2 * (1.0/5
        - t2 * (1.0/7 - t2 * (1.0/9 - t2/11)))));
    const double e = std::log(x * x / X) - m * std::log((x - x0) * (x - x0) / X)
                   + 2.0 * (b - m * (2.0 * x0 + b)) * angle_over_q;
    return {A * e, -A * (c - b * x0 * x / (x - x0)) / (3.0 * X)};
}

template<bool spin>
void evaluate(int n, const double *rho, const double *sigma, double *out) {
    double *vrho = out + n;
    double *vsigma = vrho + (spin ? 2 * n : n);
#pragma omp simd
    for (int i = 0; i < n; ++i) {
        const double ra = spin ? rho[2*i] : 0.5 * rho[i];
        const double rb = spin ? rho[2*i+1] : ra;
        const double aa = spin ? sigma[3*i] : 0.25 * sigma[i];
        const double ab = spin ? sigma[3*i+1] : aa;
        const double bb = spin ? sigma[3*i+2] : aa;
        const double d = ra + rb;
        const double root = std::exp(std::log(d) / 3.0);
        const double r = 1.0 / root;
        // a = 1 + zeta, b = 1 - zeta. Form both directly for unequal spins.
        const double a = spin ? 2.0 * ra / d : 1.0;
        const double b = spin ? 2.0 * rb / d : 1.0;
        const double ca = spin ? std::exp(std::log(a) / 3.0) : 1.0;
        const double cb = spin ? std::exp(std::log(b) / 3.0) : 1.0;
        const double h = a * b;
        const double dh = b - a;
        const double x = std::sqrt(0.6203504908994001 * r);
        Gas gas = vwn(x, 0.0310907, 13.0720, 42.7198, -0.409286);
        double gas_z = 0.0;
        if constexpr (spin) {
            const Gas pol = vwn(x, 0.01554535, 20.1231, 101.578, -0.743294);
            constexpr double norm = 1.9236610509315362; // 1 / (2^(4/3) - 2)
            const double f = norm * (a * ca + b * cb - 2.0);
            gas_z = (4.0 / 3.0) * norm * (ca - cb) * (pol.e - gas.e);
            gas.e += f * (pol.e - gas.e);
            gas.dn += f * (pol.dn - gas.dn);
        }

        // LYP is linear in the three gradient invariants. Collect their
        // coefficients before differentiating in log(d) and zeta.
        constexpr double A = 0.81 * 0.04918;
        constexpr double C = 0.2533, D = 0.349;
        constexpr double cf = 2.871234000188191; // 3/10 (3 pi^2)^(2/3)
        const double u = 1.0 / (1.0 + D * r);
        const double omega = 0.132 * u * std::exp(-C * r);
        const double delta = r * (C + D * u);
        const double delta_n = -r * (C + D * u * u) / 3.0;
        const double ta = a * ca, tb = b * cb;
        const double kinetic = -0.5 * cf * (ta * ta + tb * tb);
        const double ga = (6.0 * delta - 2.0 + a * (delta - 11.0)) / 72.0;
        const double gb = (6.0 * delta - 2.0 + b * (delta - 11.0)) / 72.0;
        const double gab = (7.0 * delta - 47.0) / 36.0;
        const double la = h * ga + 0.25 * b * b;
        const double lb = h * gb + 0.25 * a * a;
        const double lab = h * gab + 4.0 / 3.0;
        const double inv = r / d;
        const double grad = inv * inv * (la * aa + lab * ab + lb * bb);
        const double grad_delta = inv * inv * h / 72.0 *
            ((6.0 + a) * aa + 14.0 * ab + (6.0 + b) * bb);
        const double t = h * kinetic + grad;
        const double lyp = -h * u + omega * t;
        const double lyp_n = -h * D * r * u * u / 3.0
            + omega * ((delta * t - 8.0 * grad) / 3.0 + delta_n * grad_delta);
        const double ec = 0.19 * gas.e + A * lyp;
        const double vc = ec + 0.19 * gas.dn + A * lyp_n;
        const double sc = A * omega * inv * r;
        constexpr double half_root = 0.7937005259840998; // 2^(-1/3)
        const Exchange xa = exchange(ra, half_root * root * ca, aa);
        if constexpr (spin) {
            const Exchange xb = exchange(rb, half_root * root * cb, bb);
            const double kinetic_z = -(4.0 / 3.0) * cf * (ta * ca - tb * cb);
            const double grad_z = inv * inv * (
                dh * (ga * aa + gab * ab + gb * bb)
                + h * (delta - 11.0) / 72.0 * (aa - bb) + 0.5 * (a * bb - b * aa));
            const double lyp_z = -dh * u + omega * (dh * kinetic + h * kinetic_z + grad_z);
            const double vz = 0.19 * gas_z + A * lyp_z;
            out[i] = 0.5 * (a * xa.e + b * xb.e) + ec;
            vrho[2*i] = xa.vrho + vc + b * vz;
            vrho[2*i+1] = xb.vrho + vc - a * vz;
            vsigma[3*i] = xa.vsigma + sc * la;
            vsigma[3*i+1] = sc * lab;
            vsigma[3*i+2] = xb.vsigma + sc * lb;
        } else {
            out[i] = xa.e + ec;
            vrho[i] = xa.vrho + vc;
            vsigma[i] = 0.5 * xa.vsigma + 0.25 * sc * (la + lab + lb);
        }
    }
}
} // namespace

void b3lyp(int n, const double *rho, const double *sigma, double *out, int ns) {
    if (ns == 1)
        evaluate<false>(n, rho, sigma, out);
    else
        evaluate<true>(n, rho, sigma, out);
}
} // namespace DFT_SIMD
