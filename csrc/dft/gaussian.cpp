#include "gaussian.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace DFT_SIMD {

// For x = alpha * distance^2 >= 0, write exp(-x) = 2^(-k) exp(r).
// Round k to the nearest x/log(2) and subtract with a split log(2)
// to retain the low bits of r. With |r| <= log(2)/2, the degree-12
// Taylor remainder is at most sqrt(2)*(log(2)/2)^13/13! in absolute
// value for exp(r), before rounding. Estrin groups independent FMAs.
static inline double radial(double x) {
    // Cap k at 1023 so the biased binary64 exponent 1023-k cannot
    // go negative. At k=1023 the zero mantissa gives zero exactly.
    x = std::min(x, 709.0);
    // Binary64 spacing is one near 1.5 * 2^52. The FMA rounds to an
    // integer in that range, with 1023-k in the low bits. The same
    // rounded value supplies k and the exponent field of 2^(-k).
    constexpr double bias = 0x1.8p52 + 1023.0;
    const double shift = std::fma(x, -1.4426950408889634, bias);
    const double k = bias - shift;
    double r = std::fma(k, 0.6931471805582987, -x);
    r = std::fma(k, 1.6465949582897082e-12, r);
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double p2 = 0.5 + r / 6.0;
    const double p4 = 1.0 / 24.0 + r / 120.0;
    const double p6 = 1.0 / 720.0 + r / 5040.0;
    const double p8 = 1.0 / 40320.0 + r / 362880.0;
    const double p10 = 1.0 / 3628800.0 + r * (1.0 / 39916800.0 + r / 479001600.0);
    const double p = (p2 + r2 * p4) + r4 * (p6 + r2 * p8) + r4 * r4 * p10;
    uint64_t bits;
    std::memcpy(&bits, &shift, sizeof(bits));
    bits <<= 52;
    double scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return scale * (1.0 + (r + r2 * p));
}

namespace {
constexpr int B = DFT_PANEL_SIZE;

// Each contraction stores one row of values and an optional derivative. Multiplying
// the second row (twice the derivative in r^2) by x, y or z gives the
// Cartesian derivative without dividing by the radius at the nucleus.
// For energy gradients, also retain 4*d^2R/d(r^2)^2 as the third row.
template <int order>
void contract_radial(double *out, const double *rr, const double *alpha,
                     const double *coeff, int nprim, int nctr, double factor) {
    constexpr int stride = (order + 1) * B;
    double prim[B];
    // At alpha*r^2 > 128 the radial factor is below 3e-56. Leave
    // ample headroom for angular powers and first derivatives.
    const double min_rr = *std::min_element(rr, rr + B);
    bool first = true;
    for (int i = 0; i < nprim; ++i) {
        if (alpha[i] * min_rr > 128.0) continue;
#pragma omp simd
        for (int g = 0; g < B; ++g)
            prim[g] = factor * radial(alpha[i] * rr[g]);
        for (int j = 0; j < nctr; ++j) {
            const double c = coeff[j * nprim + i];
            const double d = -2.0 * alpha[i] * c;
            const double d2 = 4.0 * alpha[i] * alpha[i] * c;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const int h = stride * j + g;
                out[h] = (first ? 0.0 : out[h]) + c * prim[g];
                if constexpr (order >= 1)
                    out[h + B] = (first ? 0.0 : out[h + B]) + d * prim[g];
                if constexpr (order == 2)
                    out[h + 2 * B] = (first ? 0.0 : out[h + 2 * B]) + d2 * prim[g];
            }
        }
        first = false;
    }
    if (first) std::fill_n(out, stride * nctr, 0.0);
}

// Real solid harmonics in libcint order. For s and p, cart_normalization
// supplies the normalization through factor. For d through g the constants
// in put() include the angular normalization of the Cartesian polynomials.
// Forward evaluation and the derivative contraction use the same angular
// polynomials. Pass the callback by reference so GCC vectorizes both
// point loops. The last six arguments are xx, xy, xz, yy, yz, zz
// derivatives, all zero for s and p and unused in the forward pass.
template <int L, class F>
__attribute__((always_inline)) inline void angular_terms(double x, double y, double z, F &put) {
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, yz = y * z, xz = x * z;
    const double r = xx + yy, q = xx - yy;
    if constexpr (L == 0) {
        put(0, 1.0, 1.0, 0.0, 0.0, 0.0);
    } else if constexpr (L == 1) {
        put(0, 1.0, x, 1.0, 0.0, 0.0);
        put(1, 1.0, y, 0.0, 1.0, 0.0);
        put(2, 1.0, z, 0.0, 0.0, 1.0);
    } else if constexpr (L == 2) {
        constexpr double a = 1.0925484305920792;
        constexpr double b = 0.31539156525252;
        put(0, a, xy, y, x, 0.0, 0, 1, 0, 0, 0, 0);
        put(1, a, yz, 0.0, z, y, 0, 0, 0, 0, 1, 0);
        put(2, b, 2.0 * zz - r, -2.0 * x, -2.0 * y, 4.0 * z, -2, 0, 0, -2, 0, 4);
        put(3, a, xz, z, 0.0, x, 0, 0, 1, 0, 0, 0);
        put(4, 0.5 * a, q, 2.0 * x, -2.0 * y, 0.0, 2, 0, 0, -2, 0, 0);
    } else if constexpr (L == 3) {
        constexpr double a = 0.59004358992664352;
        constexpr double b = 2.8906114426405543;
        constexpr double c = 0.45704579946446572;
        constexpr double h = 0.37317633259011540;
        const double u = 4.0 * zz - r;
        put(0, a, y * (3.0 * xx - yy), 6.0 * xy, 3.0 * q, 0.0, 6*y, 6*x, 0, -6*y, 0, 0);
        put(1, b, xy * z, yz, xz, xy, 0, z, y, 0, x, 0);
        put(2, c, y * u, -2.0 * xy, u - 2.0 * yy, 8.0 * yz, -2*y, -2*x, 0, -6*y, 8*z, 8*y);
        put(3, h, z * (2.0 * zz - 3.0 * r), -6.0 * xz, -6.0 * yz, 6.0 * zz - 3.0 * r,
            -6*z, 0, -6*x, -6*z, -6*y, 12*z);
        put(4, c, x * u, u - 2.0 * xx, -2.0 * xy, 8.0 * xz, -6*x, -2*y, 8*z, -2*x, 0, 8*x);
        put(5, 0.5 * b, z * q, 2.0 * xz, -2.0 * yz, q, 2*z, 0, 2*x, -2*z, -2*y, 0);
        put(6, a, x * (xx - 3.0 * yy), 3.0 * q, -6.0 * xy, 0.0, 6*x, -6*y, 0, -6*x, 0, 0);
    } else {
        constexpr double a = 2.5033429417967046;
        constexpr double b = 1.7701307697799304;
        constexpr double c = 0.94617469575755997;
        constexpr double h = 0.66904654355728921;
        constexpr double j = 0.10578554691520431;
        const double u = 6.0 * zz - r;
        const double v = 4.0 * zz - 3.0 * r;
        const double w = 4.0 * zz - r;
        const double xyz3 = xy * z;
        const double s = 3.0 * xx - yy;
        const double t = xx - 3.0 * yy;
        put(0, a, xy * q, y * s, x * t, 0.0,
            6.0 * xy, 3.0 * q, 0.0, -6.0 * xy, 0.0, 0.0);
        put(1, b, yz * s, 6.0 * xyz3, 3.0 * z * q, y * s,
            6.0 * yz, 6.0 * xz, 6.0 * xy, -6.0 * yz, 3.0 * q, 0.0);
        put(2, c, xy * u, y * (u - 2.0 * xx), x * (u - 2.0 * yy), 12.0 * xyz3,
            -6.0 * xy, 6.0 * zz - 3.0 * r, 12.0 * yz, -6.0 * xy, 12.0 * xz, 12.0 * xy);
        put(3, h, yz * v, -6.0 * xyz3, z * (v - 6.0 * yy), 3.0 * y * w,
            -6.0 * yz, -6.0 * xz, -6.0 * xy, -18.0 * yz, 12.0 * zz - 3.0 * xx - 9.0 * yy, 24.0 * yz);
        put(4, j, 8.0 * zz * zz - 24.0 * r * zz + 3.0 * r * r,
            12.0 * x * (r - 4.0 * zz), 12.0 * y * (r - 4.0 * zz),
            16.0 * z * (2.0 * zz - 3.0 * r),
            12.0 * (3.0 * xx + yy - 4.0 * zz), 24.0 * xy, -96.0 * xz,
            12.0 * (xx + 3.0 * yy - 4.0 * zz), -96.0 * yz, 96.0 * zz - 48.0 * r);
        put(5, h, xz * v, z * (v - 6.0 * xx), -6.0 * xyz3, 3.0 * x * w,
            -18.0 * xz, -6.0 * yz, 12.0 * zz - 9.0 * xx - 3.0 * yy, -6.0 * xz, -6.0 * xy, 24.0 * xz);
        put(6, 0.5 * c, q * u, 4.0 * x * (3.0 * zz - xx), -4.0 * y * (3.0 * zz - yy),
            12.0 * z * q,
            12.0 * (zz - xx), 0.0, 24.0 * xz, 12.0 * (yy - zz), -24.0 * yz, 12.0 * q);
        put(7, b, xz * t, 3.0 * z * q, -6.0 * xyz3, x * t,
            6.0 * xz, -6.0 * yz, 3.0 * q, -6.0 * xz, -6.0 * xy, 0.0);
        put(8, 0.25 * a, q * q - 4.0 * xy * xy, 4.0 * x * t, -4.0 * y * s, 0.0,
            12.0 * q, -24.0 * xy, 0.0, -12.0 * q, 0.0, 0.0);
    }
}

// Point g stays contiguous for both layouts. ao_stride advances one AO and
// field_stride advances one field (value, dx, dy, dz), both in doubles.
template <int L, bool single_primitive, bool gradients>
inline void harmonics(double *out, int ao_stride, int field_stride, const double *xyz,
                      const double *prim, double alpha, double coeff, double *save = nullptr) {
#pragma omp simd
    for (int g = 0; g < B; ++g) {
        const double x = xyz[g];
        const double y = xyz[B + g];
        const double z = xyz[2 * B + g];
        const double e = single_primitive ? coeff * radial(alpha * xyz[3 * B + g]) : prim[g];
        if (save) save[g] = e;
        double d = 0.0;
        if constexpr (gradients)
            d = single_primitive ? -2.0 * alpha * e : prim[B + g];
        const double dx = d * x, dy = d * y, dz = d * z;
        auto put = [&](int i, double c, double p, double px, double py, double pz, auto...) {
            double *dst = out + i * ao_stride + g;
            dst[0] = c * e * p;
            if constexpr (!gradients) return;
            dst[field_stride] = c * (dx * p + e * px);
            dst[2 * field_stride] = c * (dy * p + e * py);
            dst[3 * field_stride] = c * (dz * p + e * pz);
        };
        angular_terms<L>(x, y, z, put);
    }
}

// Cartesian order descends first in the x power and then in the y power.
// Share powers across monomials and contractions. A leading zero row
// makes the derivative of t^0 zero even when the coordinate t is zero.
template <bool gradients, int rad_stride>
void cartesian(double *out, int ao_stride, int field_stride, int l, const double *xyz,
               const double *rad, int nctr, double *powers) {
    const int ncart = (l + 1) * (l + 2) / 2;
    const int axis_size = (l + 2) * B;
    for (int axis = 0; axis < 3; ++axis) {
        double *base = powers + axis * axis_size;
        std::fill_n(base, B, 0.0);
        std::fill_n(base + B, B, 1.0);
        for (int k = 1; k <= l; ++k) {
#pragma omp simd
            for (int g = 0; g < B; ++g)
                base[(k + 1) * B + g] = base[k * B + g] * xyz[axis * B + g];
        }
    }
    for (int i = l; i >= 0; --i) {
        const double *xp = powers + (i + 1) * B;
        for (int j = l - i; j >= 0; --j) {
            const int k = l - i - j;
            const double *yp = powers + axis_size + (j + 1) * B;
            const double *zp = powers + 2 * axis_size + (k + 1) * B;
            for (int c = 0; c < nctr; ++c) {
                double *dst = out + c * ncart * ao_stride;
                const double *r = rad + c * rad_stride;
#pragma omp simd
                for (int g = 0; g < B; ++g) {
                    const double xy = xp[g] * yp[g];
                    const double p = xy * zp[g];
                    dst[g] = r[g] * p;
                    if constexpr (!gradients) continue;
                    const double d = r[B + g] * p;
                    dst[field_stride + g] = d * xyz[g] + r[g] * i * xp[g - B] * yp[g] * zp[g];
                    dst[2 * field_stride + g] = d * xyz[B + g] + r[g] * j * xp[g] * yp[g - B] * zp[g];
                    dst[3 * field_stride + g] = d * xyz[2 * B + g] + r[g] * k * xy * zp[g - B];
                }
            }
            out += ao_stride;
        }
    }
}

// Real h and i solid harmonics in m = -l,...,l order. Factor each into
// (x+iy)^m and a real polynomial Q_l(z,r^2) for m >= 0. The real part
// goes to +m, the imaginary part to -m. This avoids Cartesian expansion
// and stays regular at the origin and on the polar axis.
template <bool gradients, int rad_stride>
void solid_harmonics(double *out, int ao_stride, int field_stride, int l, const double *xyz,
                     const double *rad, int nctr) {
    double re[B], im[B];
    std::fill_n(re, B, 1.0);
    std::fill_n(im, B, 0.0);
    double norm = std::sqrt((2 * l + 1) / (4.0 * M_PI));
    for (int m = 0; m <= l; ++m) {
        // Absorb (2m-1)!! into the spherical normalization so Q_m = 1.
        // Real harmonics with nonzero m carry an additional sqrt(2).
        if (m) norm *= (2 * m - 1) * std::sqrt((m == 1 ? 2.0 : 1.0) / ((l + m) * (l - m + 1)));
        for (int g = 0; g < B; ++g) {
            const double x = xyz[g];
            const double y = xyz[B + g];
            const double z = xyz[2 * B + g];
            const double rr = xyz[3 * B + g];
            // Differentiate the associated Legendre recurrence in rr at
            // fixed z. The total z derivative is (l+m)*Q_{l-1}.
            double prev = 0.0, q = 1.0, dprev = 0.0, dq = 0.0;
            for (int n = m + 1; n <= l; ++n) {
                const double a = (2 * n - 1) * z;
                const double b = n + m - 1;
                const double inv = 1.0 / (n - m);
                const double next = (a * q - b * rr * prev) * inv;
                if constexpr (gradients) {
                    const double dnext = (a * dq - b * (prev + rr * dprev)) * inv;
                    dprev = dq;
                    dq = dnext;
                }
                prev = q;
                q = next;
            }
            const double dx = m * re[g];
            const double dy = m * im[g];
            if (m) {
                const double real = x * re[g] - y * im[g];
                im[g] = y * re[g] + x * im[g];
                re[g] = real;
            }
            for (int c = 0; c < nctr; ++c) {
                const double *r = rad + c * rad_stride;
                const double value = norm * r[g] * q;
                const double dr = gradients ? norm * r[B + g] * q : 0.;
                const double dxy = dr + 2.0 * norm * r[g] * dq;
                const double dz = dr * z + norm * r[g] * (l + m) * prev;
                auto put = [&](int order, double p, double px, double py) {
                    double *dst = out + (c * (2 * l + 1) + l + order) * ao_stride + g;
                    dst[0] = value * p;
                    if constexpr (!gradients) return;
                    dst[field_stride] = dxy * x * p + value * px;
                    dst[2 * field_stride] = dxy * y * p + value * py;
                    dst[3 * field_stride] = dz * p;
                };
                put(m, re[g], dx, -dy);
                if (m) put(-m, im[g], dy, dx);
            }
        }
    }
}

template <int L, int order>
void eval_shell(double *out, int ao_stride, int field_stride, const double *xyz,
                const double *alpha, const double *coeff, int nprim, int nctr, double *prim) {
    constexpr bool gradients = order > 0;
    constexpr double factor = cart_normalization(L);
    if (nprim == 1 && nctr == 1) {
        harmonics<L, true, gradients>(out, ao_stride, field_stride, xyz,
                                      nullptr, alpha[0], coeff[0] * factor, order == 2 ? prim : nullptr);
    } else {
        contract_radial<order>(prim, xyz + 3 * B, alpha, coeff, nprim, nctr, factor);
        for (int j = 0; j < nctr; ++j) {
            const double *rad = prim + j * (order + 1) * B;
            harmonics<L, false, gradients>(out + j * (2 * L + 1) * ao_stride,
                                           ao_stride, field_stride, xyz, rad, 0.0, 0.0);
        }
    }
}

template <int order>
void eval_ao_impl(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch, double *rad) {
    constexpr bool gradients = order > 0;
    constexpr int stride = (order + 1) * B;
    // s and p have the same order and normalization in both representations.
    const bool use_cartesian = cart && l >= 2;
    const int radial_size = order == 2 ? 0 : stride * nctr;
    const size_t needed = radial_size + (use_cartesian ? 3 * (l + 2) * B : 0);
    if (scratch.size() < needed) scratch.resize(needed);
    double *prim = order == 2 ? rad : scratch.data();
    if (!use_cartesian && l <= 4) {
        static constexpr decltype(&eval_shell<0, order>) funcs[] = {
            eval_shell<0, order>, eval_shell<1, order>, eval_shell<2, order>,
            eval_shell<3, order>, eval_shell<4, order>
        };
        funcs[l](out, ao_stride, field_stride, xyz, alpha, coeff, nprim, nctr, prim);
        return;
    }
    contract_radial<order>(prim, xyz + 3 * B, alpha, coeff, nprim, nctr, 1.0);
    if (use_cartesian)
        cartesian<gradients, stride>(out, ao_stride, field_stride, l, xyz, prim, nctr, scratch.data() + radial_size);
    else
        solid_harmonics<gradients, stride>(out, ao_stride, field_stride, l, xyz, prim, nctr);
}

} // namespace

void eval_ao(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch, double *rad) {
    auto eval = rad ? eval_ao_impl<2> : (field_stride ? eval_ao_impl<1> : eval_ao_impl<0>);
    eval(out, ao_stride, field_stride, cart, l, xyz, alpha, coeff, nprim, nctr, scratch, rad);
}

namespace {

// At each point let T0 = D phi, Tg = D grad(phi) and q = wv[1..3]
// (the weighted derivative with respect to grad rho). The point derivative
// from one AO is s0 * grad(phi) + Hessian(phi) b. Symmetry gives a factor
// of two on both terms from rho and grad rho. The 1/2 in tau cancels it.
//
// Kernel    s0                              b
// GGA       2*(wv[0]*T0 + H)                2*q*T0
// meta-GGA  2*(wv[0]*T0 + dot(q,Tg))        2*q*T0 + wv[4]*Tg
//
// GGA forms H = D (q . grad phi) after XC, combining three derivative
// products into one. Meta-GGA already needed Tg for tau, so H is unused.
// For phi = c * e(r^2) * P(r), r = point - center, d1 = 2e', d2 = 4e''.
// Expanding the product rule with x_alpha = r[alpha] gives
//   f_alpha = c * [ ((d1*s0 + d2*(r.b))*P + d1*(grad P . b)) * x_alpha
//                 + (e*s0 + d1*(r.b)) * P_alpha + d1 * P * b_alpha + e * (H_P b)_alpha ].
template <int L, bool is_mgga, bool single_prim>
void contract_harmonics_deriv1(
        const double *__restrict__ xyz, const double *__restrict__ rad, double alpha0,
        const double *__restrict__ T, const double *__restrict__ H, const double *__restrict__ wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *__restrict__ grid_fx, double *__restrict__ grid_fy, double *__restrict__ grid_fz) {
    double sx = 0.0, sy = 0.0, sz = 0.0;
    const double m2a = -2.0 * alpha0;

    // Limit the live angular intermediates for f and g shells. Constant
    // ranges let the compiler eliminate the unused terms from each loop.
    auto group = [&](int first, int end) __attribute__((always_inline)) {
#pragma omp simd reduction(+:sx, sy, sz)
        for (int g = 0; g < B; ++g) {
            const double x = xyz[g], y = xyz[B + g], z = xyz[2 * B + g];
            const double e = rad[g];
            const double d1 = single_prim ? m2a * e : rad[B + g];
            const double d2 = single_prim ? m2a * d1 : rad[2 * B + g];
            const double qx = wv[B + g], qy = wv[2 * B + g], qz = wv[3 * B + g];
            const double rq = 2 * (x * qx + y * qy + z * qz);
            double fx = 0., fy = 0., fz = 0.;
            auto put = [&](int i, double c, double p, double px, double py, double pz,
                           double pxx = 0., double pxy = 0., double pxz = 0.,
                           double pyy = 0., double pyz = 0., double pzz = 0.) __attribute__((always_inline)) {
                if (i < first || i >= end) return;
                const double *v = T + i * (is_mgga ? 4 * B : B) + g;
                double s0, bx, by, bz, rb;
                if constexpr (is_mgga) {
                    const double wt = wv[4 * B + g];
                    s0 = 2 * (wv[g] * v[0] + qx * v[B] + qy * v[2 * B] + qz * v[3 * B]);
                    bx = 2 * qx * v[0] + wt * v[B];
                    by = 2 * qy * v[0] + wt * v[2 * B];
                    bz = 2 * qz * v[0] + wt * v[3 * B];
                    rb = x * bx + y * by + z * bz;
                } else {
                    s0 = 2 * (wv[g] * v[0] + H[i * B + g]);
                    bx = 2 * qx * v[0];
                    by = 2 * qy * v[0];
                    bz = 2 * qz * v[0];
                    rb = rq * v[0];
                }
                const double cr = (d1 * s0 + d2 * rb) * p + d1 * (px * bx + py * by + pz * bz);
                const double cp = e * s0 + d1 * rb;
                const double dp = d1 * p;
                fx += c * (cr * x + cp * px + dp * bx + e * (pxx * bx + pxy * by + pxz * bz));
                fy += c * (cr * y + cp * py + dp * by + e * (pxy * bx + pyy * by + pyz * bz));
                fz += c * (cr * z + cp * pz + dp * bz + e * (pxz * bx + pyz * by + pzz * bz));
            };
            angular_terms<L>(x, y, z, put);
            sx += fx; sy += fy; sz += fz;
            grid_fx[g] += fx;
            grid_fy[g] += fy;
            grid_fz[g] += fz;
        }
    };
    if constexpr (L == 4) {
        group(0, 3);
        group(3, 6);
        group(6, 9);
    } else if constexpr (L == 3) {
        group(0, 4);
        group(4, 7);
    } else {
        group(0, 2 * L + 1);
    }
    atom_fx += sx;
    atom_fy += sy;
    atom_fz += sz;
}

template <int L, bool is_mgga>
void contract_shell_deriv1_l(
        const double *xyz, const double *rad, double alpha0, int nprim, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz) {
    if (nprim == 1 && nctr == 1) {
        contract_harmonics_deriv1<L, is_mgga, true>(
            xyz, rad, alpha0, T, H, wv, atom_fx, atom_fy, atom_fz, grid_fx, grid_fy, grid_fz);
    } else {
        constexpr int t_stride = is_mgga ? 4 * B : B;
        for (int j = 0; j < nctr; ++j) {
            const int ao_off = j * (2 * L + 1);
            contract_harmonics_deriv1<L, is_mgga, false>(
                xyz, rad + j * 3 * B, 0.0,
                T + size_t(ao_off) * t_stride,
                is_mgga ? nullptr : (H + size_t(ao_off) * B),
                wv, atom_fx, atom_fy, atom_fz, grid_fx, grid_fy, grid_fz);
        }
    }
}

template <bool is_mgga>
void contract_cartesian_deriv1(
        int l, const double *xyz, const double *rad, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz, double *powers) {
    const int ncart = (l + 1) * (l + 2) / 2;
    const int axis_size = (l + 3) * B;
    // Rows k+2 hold t^k. Two leading zero rows let first and second
    // derivatives read powers k-1 and k-2 even for constant or linear terms.
    for (int axis = 0; axis < 3; ++axis) {
        double *base = powers + axis * axis_size;
        std::fill_n(base, 2 * B, 0.0);
        std::fill_n(base + 2 * B, B, 1.0);
        for (int k = 1; k <= l; ++k) {
#pragma omp simd
            for (int g = 0; g < B; ++g)
                base[(k + 2) * B + g] = base[(k + 1) * B + g] * xyz[axis * B + g];
        }
    }
    constexpr int t_stride = is_mgga ? 4 * B : B;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    int mo = 0;
    for (int i = l; i >= 0; --i) {
        const double *xp = powers + (i + 2) * B;
        for (int j = l - i; j >= 0; --j) {
            const int k = l - i - j;
            const double *yp = powers + axis_size + (j + 2) * B;
            const double *zp = powers + 2 * axis_size + (k + 2) * B;
            for (int c = 0; c < nctr; ++c) {
                const int idx = c * ncart + mo;
                const double *r = rad + c * 3 * B;
                const double *ti = T + size_t(idx) * t_stride;
                const double *hi = is_mgga ? nullptr : (H + size_t(idx) * B);
#pragma omp simd reduction(+:sx, sy, sz)
                for (int g = 0; g < B; ++g) {
                    const double x = xyz[g], y = xyz[B + g], z = xyz[2 * B + g];
                    const double e = r[g], d1 = r[B + g], d2 = r[2 * B + g];
                    const double x0 = xp[g], x1 = xp[g - B], x2 = xp[g - 2 * B];
                    const double y0 = yp[g], y1 = yp[g - B], y2 = yp[g - 2 * B];
                    const double z0 = zp[g], z1 = zp[g - B], z2 = zp[g - 2 * B];
                    const double p = x0 * y0 * z0;
                    const double px = i * x1 * y0 * z0;
                    const double py = j * x0 * y1 * z0;
                    const double pz = k * x0 * y0 * z1;
                    const double pxx = i * (i - 1) * x2 * y0 * z0;
                    const double pxy = i * j * x1 * y1 * z0;
                    const double pxz = i * k * x1 * y0 * z1;
                    const double pyy = j * (j - 1) * x0 * y2 * z0;
                    const double pyz = j * k * x0 * y1 * z1;
                    const double pzz = k * (k - 1) * x0 * y0 * z2;

                    double s0, bx, by, bz;
                    if constexpr (is_mgga) {
                        const double t0 = ti[g], tx = ti[B + g], ty = ti[2 * B + g], tz = ti[3 * B + g];
                        const double q1 = wv[B + g], q2 = wv[2 * B + g], q3 = wv[3 * B + g], wt = wv[4 * B + g];
                        s0 = 2.0 * (wv[g] * t0 + q1 * tx + q2 * ty + q3 * tz);
                        bx = 2.0 * q1 * t0 + wt * tx;
                        by = 2.0 * q2 * t0 + wt * ty;
                        bz = 2.0 * q3 * t0 + wt * tz;
                    } else {
                        const double t0 = ti[g];
                        s0 = 2.0 * (wv[g] * t0 + hi[g]);
                        bx = 2.0 * wv[B + g] * t0;
                        by = 2.0 * wv[2 * B + g] * t0;
                        bz = 2.0 * wv[3 * B + g] * t0;
                    }
                    const double rb = x * bx + y * by + z * bz;
                    const double pb = px * bx + py * by + pz * bz;
                    const double cx = (d1 * s0 + d2 * rb) * p + d1 * pb;
                    const double cp = e * s0 + d1 * rb;
                    const double d1p = d1 * p;
                    const double fx = cx * x + cp * px + d1p * bx + e * (pxx * bx + pxy * by + pxz * bz);
                    const double fy = cx * y + cp * py + d1p * by + e * (pxy * bx + pyy * by + pyz * bz);
                    const double fz = cx * z + cp * pz + d1p * bz + e * (pxz * bx + pyz * by + pzz * bz);
                    sx += fx; sy += fy; sz += fz;
                    grid_fx[g] += fx; grid_fy[g] += fy; grid_fz[g] += fz;
                }
            }
            ++mo;
        }
    }
    atom_fx += sx;
    atom_fy += sy;
    atom_fz += sz;
}

template <bool is_mgga>
void contract_solid_harmonics_deriv1(
        int l, const double *xyz, const double *rad, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz) {
    double re[10][B], im[10][B];
    std::fill_n(re[0], B, 1.0);
    std::fill_n(im[0], B, 0.0);
    for (int m = 1; m <= l; ++m) {
        for (int g = 0; g < B; ++g) {
            const double x = xyz[g], y = xyz[B + g];
            re[m][g] = x * re[m - 1][g] - y * im[m - 1][g];
            im[m][g] = y * re[m - 1][g] + x * im[m - 1][g];
        }
    }
    constexpr int t_stride = is_mgga ? 4 * B : B;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    double norm = std::sqrt((2 * l + 1) / (4.0 * M_PI));
    for (int m = 0; m <= l; ++m) {
        if (m > 0) norm *= (2 * m - 1) * std::sqrt((m == 1 ? 2.0 : 1.0) / ((l + m) * (l - m + 1)));
        for (int g = 0; g < B; ++g) {
            const double x = xyz[g], y = xyz[B + g], z = xyz[2 * B + g], rr = xyz[3 * B + g];
            double q0 = 0.0, q1 = 0.0, q = 1.0;
            double dq0 = 0.0, dq1 = 0.0, dq = 0.0;
            // As in solid_harmonics, differentiate Q_l(z,rr) in rr at
            // fixed z. The total z derivative is (l+m) Q_{l-1}, so the
            // mixed derivatives need dq1 and the zz derivative needs Q_{l-2}.
            double d2q1 = 0.0, d2q = 0.0;
            for (int n = m + 1; n <= l; ++n) {
                const double a = (2 * n - 1) * z;
                const double b = n + m - 1;
                const double inv = 1.0 / (n - m);
                const double next = (a * q - b * rr * q1) * inv;
                const double dnext = (a * dq - b * (q1 + rr * dq1)) * inv;
                const double d2next = (a * d2q - b * (2.0 * dq1 + rr * d2q1)) * inv;
                q0 = q1; q1 = q; q = next;
                dq0 = dq1; dq1 = dq; dq = dnext;
                d2q1 = d2q; d2q = d2next;
            }
            const double qx = 2.0 * x * dq;
            const double qy = 2.0 * y * dq;
            const double qz = (l + m) * q1;
            const double qxx = 2.0 * dq + 4.0 * x * x * d2q;
            const double qxy = 4.0 * x * y * d2q;
            const double qyy = 2.0 * dq + 4.0 * y * y * d2q;
            const double qxz = 2.0 * x * (l + m) * dq1;
            const double qyz = 2.0 * y * (l + m) * dq1;
            const double qzz = (l + m) * (l + m - 1) * q0;

            const double cm = re[m][g], sm = im[m][g];
            const double cm_x = m > 0 ? m * re[m - 1][g] : 0.0;
            const double cm_y = m > 0 ? -m * im[m - 1][g] : 0.0;
            const double sm_x = m > 0 ? m * im[m - 1][g] : 0.0;
            const double sm_y = m > 0 ? m * re[m - 1][g] : 0.0;
            const double cm_xx = m >= 2 ? m * (m - 1) * re[m - 2][g] : 0.0;
            const double cm_xy = m >= 2 ? -m * (m - 1) * im[m - 2][g] : 0.0;
            const double sm_xx = m >= 2 ? m * (m - 1) * im[m - 2][g] : 0.0;
            const double sm_xy = m >= 2 ? m * (m - 1) * re[m - 2][g] : 0.0;

            auto emit = [&](int order, double u, double ux, double uy, double uxx, double uxy) {
                const double p = q * u;
                const double px = qx * u + q * ux;
                const double py = qy * u + q * uy;
                const double pz = qz * u;
                const double pxx = qxx * u + 2.0 * qx * ux + q * uxx;
                const double pxy = qxy * u + qx * uy + qy * ux + q * uxy;
                const double pxz = qxz * u + qz * ux;
                const double pyy = qyy * u + 2.0 * qy * uy - q * uxx;
                const double pyz = qyz * u + qz * uy;
                const double pzz = qzz * u;
                for (int c = 0; c < nctr; ++c) {
                    const double *r = rad + c * 3 * B;
                    const double e = norm * r[g];
                    const double d1 = norm * r[B + g];
                    const double d2 = norm * r[2 * B + g];
                    const int idx = c * (2 * l + 1) + l + order;
                    const double *ti = T + size_t(idx) * t_stride;
                    double s0, bx, by, bz;
                    if constexpr (is_mgga) {
                        const double t0 = ti[g], tx = ti[B + g], ty = ti[2 * B + g], tz = ti[3 * B + g];
                        const double v1 = wv[B + g], v2 = wv[2 * B + g], v3 = wv[3 * B + g], wt = wv[4 * B + g];
                        s0 = 2.0 * (wv[g] * t0 + v1 * tx + v2 * ty + v3 * tz);
                        bx = 2.0 * v1 * t0 + wt * tx;
                        by = 2.0 * v2 * t0 + wt * ty;
                        bz = 2.0 * v3 * t0 + wt * tz;
                    } else {
                        const double t0 = ti[g];
                        s0 = 2.0 * (wv[g] * t0 + H[size_t(idx) * B + g]);
                        bx = 2.0 * wv[B + g] * t0;
                        by = 2.0 * wv[2 * B + g] * t0;
                        bz = 2.0 * wv[3 * B + g] * t0;
                    }
                    const double rb = x * bx + y * by + z * bz;
                    const double pb = px * bx + py * by + pz * bz;
                    const double cx = (d1 * s0 + d2 * rb) * p + d1 * pb;
                    const double cp = e * s0 + d1 * rb;
                    const double d1p = d1 * p;
                    const double fx = cx * x + cp * px + d1p * bx + e * (pxx * bx + pxy * by + pxz * bz);
                    const double fy = cx * y + cp * py + d1p * by + e * (pxy * bx + pyy * by + pyz * bz);
                    const double fz = cx * z + cp * pz + d1p * bz + e * (pxz * bx + pyz * by + pzz * bz);
                    sx += fx; sy += fy; sz += fz;
                    grid_fx[g] += fx; grid_fy[g] += fy; grid_fz[g] += fz;
                }
            };
            emit(m, cm, cm_x, cm_y, cm_xx, cm_xy);
            if (m > 0) emit(-m, sm, sm_x, sm_y, sm_xx, sm_xy);
        }
    }
    atom_fx += sx;
    atom_fy += sy;
    atom_fz += sz;
}

template <bool is_mgga>
void contract_shell_deriv1_impl(
        bool cart, int l, const double *xyz,
        const double *rad, double alpha0, int nprim, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz,
        std::vector<double> &scratch) {
    const bool use_cartesian = cart && l >= 2;
    if (!use_cartesian && l <= 4) {
        static constexpr decltype(&contract_shell_deriv1_l<0, is_mgga>) funcs[] = {
            contract_shell_deriv1_l<0, is_mgga>, contract_shell_deriv1_l<1, is_mgga>,
            contract_shell_deriv1_l<2, is_mgga>, contract_shell_deriv1_l<3, is_mgga>,
            contract_shell_deriv1_l<4, is_mgga>
        };
        funcs[l](xyz, rad, alpha0, nprim, nctr, T, H, wv,
                 atom_fx, atom_fy, atom_fz, grid_fx, grid_fy, grid_fz);
        return;
    }
    if (use_cartesian) {
        const size_t needed = size_t(3) * (l + 3) * B;
        if (scratch.size() < needed) scratch.resize(needed);
        contract_cartesian_deriv1<is_mgga>(
            l, xyz, rad, nctr, T, H, wv, atom_fx, atom_fy, atom_fz,
            grid_fx, grid_fy, grid_fz, scratch.data());
    } else {
        contract_solid_harmonics_deriv1<is_mgga>(
            l, xyz, rad, nctr, T, H, wv, atom_fx, atom_fy, atom_fz,
            grid_fx, grid_fy, grid_fz);
    }
}

} // namespace

void contract_shell_deriv1(
        bool is_mgga, bool cart, int l, const double *xyz,
        const double *rad, double alpha0, int nprim, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz,
        std::vector<double> &scratch) {
    if (is_mgga) {
        contract_shell_deriv1_impl<true>(
            cart, l, xyz, rad, alpha0, nprim, nctr, T, H, wv,
            atom_fx, atom_fy, atom_fz, grid_fx, grid_fy, grid_fz, scratch);
    } else {
        contract_shell_deriv1_impl<false>(
            cart, l, xyz, rad, alpha0, nprim, nctr, T, H, wv,
            atom_fx, atom_fy, atom_fz, grid_fx, grid_fy, grid_fz, scratch);
    }
}

} // namespace DFT_SIMD
