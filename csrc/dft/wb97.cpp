#include "pw92.h"
#include "range_exchange.h"

namespace DFT_SIMD {
namespace {

// Uniform::dn differentiates the energy per electron with respect to log(rho).
inline Uniform short_range_exchange(double kf, Attenuation f) {
    constexpr double pi = 3.14159265358979323846;
    const double lda = -0.75*kf/pi;
    return {lda*f.value, lda*(f.value + f.dlogk)/3};
}

// Chai and Head-Gordon (ωB97X, ωB97X-D), Mardirossian and Head-Gordon
// (ωB97X-V). Each row gives coefficients in ascending powers of u.
// Exact exchange, dispersion and VV10 are outside the semilocal kernel.
struct B97Parameters {
    double omega;
    double exchange[5], parallel[5], opposite[5];
};

constexpr B97Parameters wb97x_params = {
    0.3,
    {0.842294, 0.726479, 1.04760, -5.70635, 13.2794},
    {1., -4.33879, 18.2308, -31.7430, 17.2901},
    {1., 2.37031, -11.3995, 6.58405, -3.78132}
};
constexpr B97Parameters wb97xd_params = {
    0.2,
    {0.777964, 0.661160, 0.574541, -5.25671, 11.6386},
    {1., -6.90539, 31.3343, -51.0533, 26.4423},
    {1., 1.79413, -12.0477, 14.0847, -8.50809}
};
constexpr B97Parameters wb97xv_params = {
    0.3,
    {0.833, 0.603, 1.194},
    {0.556, -0.257},
    {1.219, -1.850}
};

struct GradientFactor {
    double value, dx;
};

// x = sigma/rho^(8/3) for one spin, averaged over spins for opposite pairs.
inline GradientFactor b97_factor(double x, double gamma, const double *c) {
    const double inv = 1./(1 + gamma*x);
    const double u = gamma*x*inv;
    const double value = c[0] + u*(c[1] + u*(c[2] + u*(c[3] + u*c[4])));
    const double du = c[1] + u*(2*c[2] + u*(3*c[3] + u*4*c[4]));
    return {value, du*gamma*inv*inv};
}

template<bool spin>
void evaluate_gga(const B97Parameters &p, const double *rho, const double *sigma, double *out) {
    constexpr int n = DFT_PANEL_SIZE;
    constexpr int ns = spin ? 2 : 1;
    double *v = out + n;
    double *vs = v + ns*n;
    // As in evaluate_rks, GCC 9 vectorized both spin cases only after
    // replacing both cbrt and erf. Forcing omp simd inhibited vectorization.
    for (int i = 0; i < n; ++i) {
        const int j = ns*i;
        const double d = spin ? rho[j] + rho[j+1] : rho[i];
        const double root = std::exp(std::log(d)/3.);
        // RKS evaluates one of two identical channels at rho/2, sigma/4.
        const double a = spin ? rho[j] : 0.5*d;
        const double b = spin ? rho[j+1] : a;
        const double ra = spin ? std::exp(std::log(a)/3.) : 0.7937005259840998*root;
        const double rb = spin ? std::exp(std::log(b)/3.) : ra;
        const double ca = 1.2599210498948732/root;
        double dz = 0.;
        const auto pw = uniform_pw92<spin>(0.6203504908994001/root, 2*a/d, 2*b/d,
                                           ca*ra, ca*rb, dz, original_pw92);
        const auto pa = polarized_pw92(0.6203504908994001/ra, original_pw92);
        const auto pb = spin ? polarized_pw92(0.6203504908994001/rb, original_pw92) : pa;
        const double dx_a = 1./(a*a*ra*ra), dx_b = 1./(b*b*rb*rb);
        const double xa = (spin ? sigma[3*i] : 0.25*sigma[i])*dx_a;
        const double xb = spin ? sigma[3*i+2]*dx_b : xa;
        const auto os = b97_factor(0.5*(xa + xb), 0.006, p.opposite);
        // Stoll decomposition. Subtract both same-spin contributions from
        // the full PW92 energy before applying the opposite-spin factor.
        const double ec = d*pw.e - a*pa.e - b*pb.e;
        auto channel_energy = [&](double r, double r13, double x, double dx, Uniform par,
                                  double total_v, double &vrho, double &vsigma) {
            const double kf = 3.8977770897207535*r13;
            const auto ex = short_range_exchange(kf, exchange_attenuation_simd(kf, p.omega));
            const auto fx = b97_factor(x, 0.004, p.exchange);
            const auto fc = b97_factor(x, 0.2, p.parallel);
            const double de = r*(ex.e*fx.dx + par.e*fc.dx) + 0.5*ec*os.dx;
            vrho = (ex.e + ex.dn)*fx.value + (par.e + par.dn)*(fc.value - os.value)
                   + total_v*os.value - (8./3)*x*de/r;
            vsigma = de*dx;
            return r*(ex.e*fx.value + par.e*fc.value);
        };
        const double ea = channel_energy(a, ra, xa, dx_a, pa, pw.e + pw.dn + 2*b/d*dz,
                                         v[j], vs[spin ? 3*i : i]);
        if constexpr (spin) {
            const double eb = channel_energy(b, rb, xb, dx_b, pb, pw.e + pw.dn - 2*a/d*dz,
                                             v[j+1], vs[3*i+2]);
            vs[3*i+1] = 0.; // No dependence on grad(rho_a) dot grad(rho_b).
            out[i] = (ea + eb + ec*os.value)/d;
        } else {
            vs[i] *= 0.5;
            out[i] = (2*ea + ec*os.value)/d;
        }
    }
}

// Semilocal ωB97M-V, Mardirossian and Head-Gordon, JCP 144, 214110 (2016).
// Dimensionless spin variables x = |grad rho|^2/rho^(8/3), t = tau/tau_UEG.
struct Channel {
    double rho, x, t, dx_dsigma, dt_dtau;
    Uniform exchange, parallel;
};

inline Channel channel(double rho, double sigma, double tau, double root, bool spin) {
    // root = rho^(1/3), kf = (6*pi^2*rho)^(1/3) for one spin.
    const double kf = 3.8977770897207535*root;
    const double dx = 1./(rho*rho*root*root);
    const double dt = 1./(0.3*kf*kf*rho);
    const auto f = spin ? exchange_attenuation(kf, 0.3) : exchange_attenuation_simd(kf, 0.3);
    return {rho, sigma*dx, tau*dt, dx, dt, short_range_exchange(kf, f),
            polarized_pw92(0.6203504908994001/root)};
}

struct Enhancement {
    double value, dx, dt;
};

// Opposite-spin enhancement uses the arithmetic mean of x and harmonic
// mean of t. The mixed gradient sigma_ab does not enter this functional.
inline Enhancement opposite_spin(double x, double t) {
    const double inv = 1./(1 + 0.006*x);
    const double u = 0.006*x*inv;
    const double w = (1 - t)/(1 + t);
    const double w2 = w*w, w4 = w2*w2;
    const double c2 = 2.924 - 8.812*u;
    const double c6 = -1.39 + 9.142*u;
    return {1 + 1.358*w + w2*(c2 + w4*c6),
            w2*(9.142*w4 - 8.812)*0.006*inv*inv,
            -2*(1.358 + w*(2*c2 + 6*w4*c6))/((1 + t)*(1 + t))};
}

// Add one spin's exchange and parallel correlation. The opposite-spin
// PW92 energy is the total minus both parallel terms. Its derivatives
// enter through the common enhancement and the harmonic mean of t.
inline double spin_energy(const Channel &s, const Enhancement &os, double os_energy,
                          double dt_mean, double total_v, double &v, double &vs, double &vt) {
    const double w = (1 - s.t)/(1 + s.t);
    const double w2 = w*w, w4 = w2*w2;
    const double ix = 1./(1 + 0.004*s.x);
    const double ic = 1./(1 + 0.2*s.x);
    const double u = 0.2*s.x*ic, u3 = u*u*u;
    const double fx = 0.85 + 1.007*0.004*s.x*ix + 0.259*w;
    const double fc = 0.443 - 1.437*u3*u - 4.535*w - 3.39*w2 + 4.278*w4*u3;
    const double dc_du = -4*1.437*u3 + 3*4.278*w4*u*u;
    const double dc_dw = -4.535 - 2*3.39*w + 4*4.278*w2*w*u3;
    const double ex = s.rho*s.exchange.e, ec = s.rho*s.parallel.e;
    const double dx = ex*1.007*0.004*ix*ix + ec*dc_du*0.2*ic*ic + 0.5*os_energy*os.dx;
    const double dt = -2*(ex*0.259 + ec*dc_dw)/((1 + s.t)*(1 + s.t)) + os_energy*os.dt*dt_mean;
    // At fixed sigma and tau, x and t scale as rho^(-8/3) and rho^(-5/3).
    v = (s.exchange.e + s.exchange.dn)*fx + (s.parallel.e + s.parallel.dn)*(fc - os.value)
        + total_v*os.value - (8*s.x*dx + 5*s.t*dt)/(3*s.rho);
    vs = dx*s.dx_dsigma;
    vt = dt*s.dt_dtau;
    return ex*fx + ec*fc;
}

inline void evaluate_rks(const double *__restrict__ rho, const double *__restrict__ sigma,
                         const double *__restrict__ tau, double *__restrict__ out) {
    constexpr int n = DFT_PANEL_SIZE;
    double *v = out + n, *vs = v + n, *vt = vs + n;
    // GCC 9 kept the entire point loop scalar if either std::cbrt here
    // or std::erf in the attenuation remained. A runtime panel length
    // added too many alias checks, and omp simd spilled the Channel
    // aggregate. Check both AVX2 and AVX-512 when changing this loop.
    for (int i = 0; i < n; ++i) {
        const double d = rho[i];
        // Panel screening guarantees d > 0. Against 180-bit MPFR the
        // largest relative error of exp(log(d)/3) was 2.34e-15 over
        // 32,768 samples spanning densities from 1e-13 to 1e5.
        const double root = std::exp(std::log(d)/3.);
        // Each spin carries half the density and tau, and a quarter of sigma.
        const auto s = channel(0.5*d, 0.25*sigma[i], 0.5*tau[i], 0.7937005259840998*root, false);
        const auto pw = unpolarized_pw92(0.6203504908994001/root);
        const auto os = opposite_spin(s.x, s.t);
        const double ec = d*(pw.e - s.parallel.e);
        double vrho, vsigma, vtau;
        const double e = spin_energy(s, os, ec, 0.5, pw.e + pw.dn, vrho, vsigma, vtau);
        out[i] = (2*e + ec*os.value)/d;
        v[i] = vrho;
        vs[i] = 0.5*vsigma;
        vt[i] = vtau;
    }
}

} // namespace

void wb97x(LocalXC xc, const double *rho, const double *sigma, double *__restrict__ out, int ns) {
    const auto &params = xc == LocalXC::WB97X ? wb97x_params :
                         xc == LocalXC::WB97XD ? wb97xd_params : wb97xv_params;
    if (ns == 1) evaluate_gga<false>(params, rho, sigma, out);
    else evaluate_gga<true>(params, rho, sigma, out);
}

void wb97mv(const double *rho, const double *sigma,
            const double *tau, double *out, int ns) {
    constexpr int n = DFT_PANEL_SIZE;
    if (ns == 1) {
        evaluate_rks(rho, sigma, tau, out);
    } else {
        double *v = out + n;
        double *vs = v + 2*n;
        double *vt = vs + 3*n;
#pragma omp simd
        for (int i = 0; i < n; ++i) {
            const int j = 2*i;
            const double d = rho[j] + rho[j+1];
            const double root = std::cbrt(d);
            const double ra = std::cbrt(rho[j]), rb = std::cbrt(rho[j+1]);
            const auto a = channel(rho[j], sigma[3*i], tau[j], ra, true);
            const auto b = channel(rho[j+1], sigma[3*i+2], tau[j+1], rb, true);
            double dz = 0.;
            const double ca = 1.2599210498948732/root;
            const auto pw = uniform_pw92<true>(0.6203504908994001/root, 2*a.rho/d, 2*b.rho/d,
                                               ca*ra, ca*rb, dz);
            const double ec = d*pw.e - a.rho*a.parallel.e - b.rho*b.parallel.e;
            const double inv = 1./(a.t + b.t);
            const auto os = opposite_spin(0.5*(a.x + b.x), 2*a.t*b.t*inv);
            const double ea = spin_energy(a, os, ec, 2*b.t*b.t*inv*inv, pw.e + pw.dn + 2*b.rho/d*dz,
                                          v[j], vs[3*i], vt[j]);
            const double eb = spin_energy(b, os, ec, 2*a.t*a.t*inv*inv, pw.e + pw.dn - 2*a.rho/d*dz,
                                          v[j+1], vs[3*i+2], vt[j+1]);
            out[i] = (ea + eb + ec*os.value)/d;
            vs[3*i+1] = 0.;
        }
    }
}

} // namespace DFT_SIMD
