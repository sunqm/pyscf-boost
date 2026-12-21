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
template <bool gradients>
void contract_radial(double *out, const double *rr, const double *alpha,
                     const double *coeff, int nprim, int nctr, double factor) {
    constexpr int stride = gradients ? 2 * B : B;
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
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const int h = stride * j + g;
                out[h] = (first ? 0.0 : out[h]) + c * prim[g];
                if constexpr (gradients)
                    out[h + B] = (first ? 0.0 : out[h + B]) + d * prim[g];
            }
        }
        first = false;
    }
    if (first) std::fill_n(out, stride * nctr, 0.0);
}

// Real solid harmonics in libcint order. For s and p, cart_normalization
// supplies the normalization through factor. For d through g the constants
// in put() include the angular normalization of the Cartesian polynomials.
// Point g stays contiguous for both layouts. ao_stride advances one AO and
// field_stride advances one field (value, dx, dy, dz), both in doubles.
template <int L, bool single_primitive, bool gradients>
inline void harmonics(double *out, int ao_stride, int field_stride, const double *xyz,
                      const double *prim, double alpha, double coeff) {
#pragma omp simd
    for (int g = 0; g < B; ++g) {
        const double x = xyz[g];
        const double y = xyz[B + g];
        const double z = xyz[2 * B + g];
        const double e = single_primitive ? coeff * radial(alpha * xyz[3 * B + g]) : prim[g];
        double d = 0.0;
        if constexpr (gradients)
            d = single_primitive ? -2.0 * alpha * e : prim[B + g];
        const double dx = d * x, dy = d * y, dz = d * z;
        auto put = [&](int i, double c, double p, double px, double py, double pz) {
            double *dst = out + i * ao_stride + g;
            dst[0] = c * e * p;
            if constexpr (!gradients) return;
            dst[field_stride] = c * (dx * p + e * px);
            dst[2 * field_stride] = c * (dy * p + e * py);
            dst[3 * field_stride] = c * (dz * p + e * pz);
        };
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
            put(0, a, xy, y, x, 0.0);
            put(1, a, yz, 0.0, z, y);
            put(2, b, 2.0 * zz - r, -2.0 * x, -2.0 * y, 4.0 * z);
            put(3, a, xz, z, 0.0, x);
            put(4, 0.5 * a, q, 2.0 * x, -2.0 * y, 0.0);
        } else if constexpr (L == 3) {
            constexpr double a = 0.59004358992664352;
            constexpr double b = 2.8906114426405543;
            constexpr double c = 0.45704579946446572;
            constexpr double h = 0.37317633259011540;
            const double u = 4.0 * zz - r;
            put(0, a, y * (3.0 * xx - yy), 6.0 * xy, 3.0 * q, 0.0);
            put(1, b, xy * z, yz, xz, xy);
            put(2, c, y * u, -2.0 * xy, u - 2.0 * yy, 8.0 * yz);
            put(3, h, z * (2.0 * zz - 3.0 * r), -6.0 * xz, -6.0 * yz, 6.0 * zz - 3.0 * r);
            put(4, c, x * u, u - 2.0 * xx, -2.0 * xy, 8.0 * xz);
            put(5, 0.5 * b, z * q, 2.0 * xz, -2.0 * yz, q);
            put(6, a, x * (xx - 3.0 * yy), 3.0 * q, -6.0 * xy, 0.0);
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
            put(0, a, xy * q, y * s, x * t, 0.0);
            put(1, b, yz * s, 6.0 * xyz3, 3.0 * z * q, y * s);
            put(2, c, xy * u, y * (u - 2.0 * xx), x * (u - 2.0 * yy), 12.0 * xyz3);
            put(3, h, yz * v, -6.0 * xyz3, z * (v - 6.0 * yy), 3.0 * y * w);
            put(4, j, 8.0 * zz * zz - 24.0 * r * zz + 3.0 * r * r,
                12.0 * x * (r - 4.0 * zz), 12.0 * y * (r - 4.0 * zz),
                16.0 * z * (2.0 * zz - 3.0 * r));
            put(5, h, xz * v, z * (v - 6.0 * xx), -6.0 * xyz3, 3.0 * x * w);
            put(6, 0.5 * c, q * u, 4.0 * x * (3.0 * zz - xx), -4.0 * y * (3.0 * zz - yy),
                12.0 * z * q);
            put(7, b, xz * t, 3.0 * z * q, -6.0 * xyz3, x * t);
            put(8, 0.25 * a, q * q - 4.0 * xy * xy, 4.0 * x * t, -4.0 * y * s, 0.0);
        }
    }
}

// Cartesian order descends first in the x power and then in the y power.
// Share powers across monomials and contractions. A leading zero row
// makes the derivative of t^0 zero even when the coordinate t is zero.
template <bool gradients>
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
                const double *r = rad + c * (gradients ? 2 * B : B);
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
template <bool gradients>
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
                const double *r = rad + c * (gradients ? 2 * B : B);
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

template <int L, bool gradients>
void eval_shell(double *out, int ao_stride, int field_stride, const double *xyz,
                const double *alpha, const double *coeff, int nprim, int nctr, double *prim) {
    constexpr double factor = cart_normalization(L);
    if (nprim == 1 && nctr == 1) {
        harmonics<L, true, gradients>(out, ao_stride, field_stride, xyz,
                                      nullptr, alpha[0], coeff[0] * factor);
    } else {
        contract_radial<gradients>(prim, xyz + 3 * B, alpha, coeff, nprim, nctr, factor);
        for (int j = 0; j < nctr; ++j) {
            const double *rad = prim + j * (gradients ? 2 * B : B);
            harmonics<L, false, gradients>(out + j * (2 * L + 1) * ao_stride,
                                           ao_stride, field_stride, xyz, rad, 0.0, 0.0);
        }
    }
}

template <bool gradients>
void eval_ao_impl(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch) {
    // s and p have the same order and normalization in both representations.
    const bool use_cartesian = cart && l >= 2;
    const int radial_size = (gradients ? 2 : 1) * nctr * B;
    const size_t needed = radial_size + (use_cartesian ? 3 * (l + 2) * B : 0);
    if (scratch.size() < needed) scratch.resize(needed);
    double *prim = scratch.data();
    if (!use_cartesian && l <= 4) {
        static constexpr decltype(&eval_shell<0, gradients>) funcs[] = {
            eval_shell<0, gradients>, eval_shell<1, gradients>, eval_shell<2, gradients>,
            eval_shell<3, gradients>, eval_shell<4, gradients>
        };
        funcs[l](out, ao_stride, field_stride, xyz, alpha, coeff, nprim, nctr, prim);
        return;
    }
    contract_radial<gradients>(prim, xyz + 3 * B, alpha, coeff, nprim, nctr, 1.0);
    if (use_cartesian)
        cartesian<gradients>(out, ao_stride, field_stride, l, xyz, prim, nctr, prim + radial_size);
    else
        solid_harmonics<gradients>(out, ao_stride, field_stride, l, xyz, prim, nctr);
}

} // namespace

void eval_ao(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch) {
    auto eval = field_stride ? eval_ao_impl<true> : eval_ao_impl<false>;
    eval(out, ao_stride, field_stride, cart, l, xyz, alpha, coeff, nprim, nctr, scratch);
}

} // namespace DFT_SIMD
