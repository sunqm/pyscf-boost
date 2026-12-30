// Molecular VV10 between the two grid passes in nr_numint.cpp.
// Each point's potential depends on densities across the grid. vv10_panel
// saves density fields and two AO bounds while the AOs are available.
// vv10 reorders points for the pair sum, then returns weighted derivatives
// in panel order for eval_panel_matrix. The pair work is quadratic in the
// worst case, but the intermediate storage grows linearly with grid size.

#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif
#include "../common/utils.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <omp.h>
#include <vector>

namespace DFT_SIMD {
using std::vector;
constexpr int panel_size = DFT_PANEL_SIZE;

static inline Vec max_abs(Vec a, Vec x) {
#ifdef __AVX512F__
    return _mm512_max_pd(a, _mm512_abs_pd(x));
#else
    return _mm256_max_pd(a, _mm256_andnot_pd(_mm256_set1_pd(-0.), x));
#endif
}

// Each panel holds panel_size points of the total density (alpha + beta for UKS).
// The last two rows bound the AO factors in an XC matrix element. VV10
// combines these bounds with the density and quadrature weights to estimate
// how much a grid-point pair can contribute to the final matrix. This lets
// the pair loop skip negligible tiles of the nonlocal 1/[g*g'*(g+g')]
// kernel, group weak interactions or evaluate them in lower precision.
// The later AO matrix contraction screens its panels independently.
//
// Rows    Field                            Consumer
// 0..3    rho and its x, y, z derivatives  VV10 kernel and derivatives
// 4       A = max |phi|                    PairScreeningBins::add_point
// 5       D = max |grad rho . grad phi|    PairScreeningBins::add_point
//
// ao[field][orbital][point] holds active_nao orbitals per field.
// Only the first matrix_nao pass the matrix cutoff with the strongest AO.
// A panel with matrix_nao == 0 can still supply density to other panels.
void vv10_panel(int index, int matrix_nao, int active_nao,
                const double *ao, const double *den, double *out) {
    double *panel = out + size_t(index) * vv10_fields * panel_size;
    std::copy_n(den, 4*panel_size, panel);
    double *a = panel + 4*panel_size;
    double *d = panel + 5*panel_size;
    if (!matrix_nao) {
        std::fill_n(a, 2*panel_size, 0.);
        return;
    }
    const int stride = active_nao*panel_size;
    // Keep both maxima in registers across the AO loop. AVX-512 has room
    // for four vectors of each, AVX2 for two. A whole strip below PySCF's
    // density cutoff needs no AO scan. vv10 still counts its electrons.
    constexpr int unroll = lanes == 8 ? 4 : 2;
    for (int off = 0; off < panel_size; off += unroll*lanes) {
        double peak = 0.;
        for (int g = off; g < off + unroll*lanes; ++g)
            peak = std::max(peak, den[g]);
        if (peak < 1e-8) {
            std::fill_n(a + off, unroll*lanes, 0.);
            std::fill_n(d + off, unroll*lanes, 0.);
            continue;
        }
        Vec amplitude[unroll]{}, projection[unroll]{};
        for (int i = 0; i < matrix_nao; ++i) {
            const double *v = ao + i*panel_size;
#pragma GCC unroll 4
            for (int j = 0; j < unroll; ++j) {
                const int g = off + j*lanes;
                const Vec dot = simd::load(v+stride+g)*simd::load(den+panel_size+g)
                              + simd::load(v+2*stride+g)*simd::load(den+2*panel_size+g)
                              + simd::load(v+3*stride+g)*simd::load(den+3*panel_size+g);
                amplitude[j] = max_abs(amplitude[j], simd::load(v+g));
                projection[j] = max_abs(projection[j], dot);
            }
        }
        for (int j = 0; j < unroll; ++j) {
            simd::store(a+off+j*lanes, amplitude[j]);
            simd::store(d+off+j*lanes, projection[j]);
        }
    }
}

constexpr double pi = 3.14159265358979323846;
constexpr double pi43 = 4*pi/3;
constexpr int bins = 128;

// Both histogram callers clamp the input to a positive normal double.
// The 11 exponent bits above the 52 fraction bits have a bias of 1023.
static inline int fast_ilogb(double v) {
    uint64_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return int((bits >> 52) & 0x7ff) - 1023;
}

// For s = sqrt(rho), u = s^(-1/3) gives both rho^(1/6) = s*u^2
// and rho^(-1/4) = u*sqrt(u) without two calls to pow per retained point.
// The binary32 bit pattern divided by 2^23 approximates 127 + log2(s).
// For -log2(s)/3, the seed intercept is 4*127/3 with a bias correction
// of -1/32, giving round((4*127/3 - 1/32)*2^23) = 0x54a6aaab.
// Refine in double using (1-t)^(-1/3) = 1 + t/3 + 2*t^2/9 + O(t^3)
// twice, then a linear correction for the remaining residual t = 1-s*u^3.
static inline double fast_inv_cbrt(double s) {
    float sf = static_cast<float>(s);
    uint32_t bits;
    __builtin_memcpy(&bits, &sf, sizeof(bits));
    bits = 0x54a6aaabu - bits / 3;
    __builtin_memcpy(&sf, &bits, sizeof(sf));
    double u = sf;
    double t = 1. - s*u*u*u;
    u *= 1. + t*(1./3. + t*(2./9.));
    t = 1. - s*u*u*u;
    u *= 1. + t*(1./3. + t*(2./9.));
    t = 1. - s*u*u*u;
    return u + u*(t*(1./3.));
}

// VV10 kernel parameters and screening bounds for one retained point before sorting.
struct PointScreeningData {
    double omega, kappa;      // Kernel denominator kappa + omega*R^2 at separation R
    double length_sq;         // Characteristic squared length kappa/omega in bohr^2
    double source_strength;   // Bounds the point's contribution to the nonlocal potential
    double target_strength;   // Bounds the XC matrix sensitivity to that potential
    int bin;                  // Importance bin for sorting and pair screening
};

// Screen the O(N^2) VV10 kernel 1/[g_i*g_j*(g_i+g_j)] before evaluating
// grid-point pairs. The contribution from source j to any one XC matrix
// element at target i has a separable bound before functional scaling:
//
//     |dV_ij| <= y_i * x_j / 2
//
// x_j (source_strength) measures how strongly j contributes to the
// nonlocal potential. y_i (target_strength) measures how strongly the
// potential at i affects the matrix, including AO and gradient bounds.
// Each point plays both roles. Compute its strengths once in add_point().
//
// Bin points by powers of two, strongest first. The sum of absolute
// contributions from bin b to bin a is bounded by target[a]*source[b]/2.
// This lets cutoff() accumulate the error bound for whole bin pairs
// without visiting individual points. It starts with the weakest pairs
// and adds diagonals of constant a+b while the scaled sum fits the
// omission tolerance.
//
// After sorting, the first point in each tile has the strongest bin.
// If those two bin indices sum to at least the cutoff, eval_vv10_pairs() skips
// the entire tile and all remaining weaker partners for that row.
//
// This absolute bound controls omission only. Region::noise and
// estimate_pair_thresholds use statistical estimates for FP32 and grouping.
struct PairScreeningBins {
    int count[bins]{};       // Number of points per bin, later reused as sort cursors
    double source[bins]{};   // Sum of source strengths per bin
    double target[bins]{};   // Sum of target strengths per bin

    // Let a_i = kappa_i + omega_i*R^2 and lambda = 1/a_i + 1/(a_i+a_j).
    // AM-GM bounds 1/[a_i*a_j*(a_i+a_j)] by 1/[2*(a_i*a_j)^(3/2)].
    // For grid weight w_j the source strength is x_j = |w_j*rho_j|/kappa_j^1.5.
    // The target strength y_i also accounts for derivatives of the kernel.
    //
    // Here dr and ds are rho times the derivatives of log(omega) with
    // respect to rho and sigma = |grad rho|^2. With s = omega_i*R^2/kappa_i,
    // 1 <= lambda*a_i <= 2 and -2 <= dr <= 1/2 give
    //   0 <= 1 - lambda*(kappa_i/6 + dr*omega_i*R^2)
    //     <= (5/6 + (1 + 2*max(0,-dr))*s)/(1+s).
    // The 1/6 comes from kappa proportional to rho^(1/6). Each gradient
    // term uses lambda*R^2 <= 2*s/[omega_i*(1+s)].
    void add_point(double weight, double kappa_prefactor, double inv_K15, double C,
                   const double *density, PointScreeningData &point) {
        const double r = density[0], a = density[4*panel_size], proj = density[5*panel_size];
        const double sigma = density[panel_size]*density[panel_size]
                           + density[2*panel_size]*density[2*panel_size]
                           + density[3*panel_size]*density[3*panel_size];
        const double inv_r = 1. / r;
        const double h = sigma * (inv_r * inv_r);
        const double om2 = C*h*h + pi43*r;
        const double inv_om = 1. / std::sqrt(om2);
        const double om = om2 * inv_om;
        const double inv_om2 = inv_om * inv_om;
        const double sr = std::sqrt(r);
        const double u = fast_inv_cbrt(sr);
        const double k = (kappa_prefactor * sr) * (u * u);
        const double dr = 2.5*pi43*r*inv_om2 - 2;
        const double ds = C*h*(inv_r*inv_om2);
        // Both strengths include |w|/kappa^1.5 = |w|*K^(-1.5)*rho^(-1/4).
        const double scaled_weight = std::abs(weight)*inv_K15*(u*std::sqrt(u));
        const double source_strength = scaled_weight*r;
        // Bound both AO factors by A (a) or D (proj). The kernel factor
        // 3/2 gives 1.25 = (3/2)*(5/6). The gradient coefficient 12 also
        // includes two AO derivatives, d(sigma)/d(grad rho) = 2*grad rho
        // and the factor 2 in the lambda bound. Use one more power of
        // 1+s from a_i^(3/2), leaving a half power for Region::noise.
        // (base + slope*s)/(1+s)^2 peaks at s = 0 if slope <= 2*base,
        // otherwise at s = 1 - 2*base/slope.
        const double base = 1.25*a;
        const double slope = 1.5*(1.+2*std::max(0.,-dr))*a + 12*ds*proj;
        const double target_strength = scaled_weight*a*(slope > 2*base ? .25*slope*slope/(slope-base) : base);
        // Order strongest first, one bin per factor of two. Multiplying the source strength
        // by 16 balances typical source and target scales for sorting only.
        // The exponent offset maps 2^16 to bin 0 and the 2^-100 floor
        // maps zero to bin 116. Both fit in the 128-entry histogram.
        const double key = std::max({16*source_strength, target_strength, 0x1p-100});
        const int bin = std::clamp(16 - fast_ilogb(key), 0, bins-1);
        ++count[bin];
        source[bin] += source_strength;
        target[bin] += target_strength;
        point = {om, k, k * inv_om, source_strength, target_strength, bin};
    }

    // Diagonal k contains all ordered bin pairs with i+j == k. Add the
    // weakest first, including both orientations. If diagonal d-1 would
    // exceed tol, only sums >= d may be skipped. Equality with tol fits.
    // eval_vv10_pairs() applies this to the strongest points of whole tiles, so a
    // tile straddling the cutoff retains its weaker pairs too.
    static int cutoff(const double *source, const double *target, double factor, double tol) {
        double sum = 0.;
        int d = 2*bins-1;
        for (; d > 0; --d) {
            for (int i = std::max(0, d-bins); i < std::min(bins,d); ++i)
                sum += target[i]*source[d-1-i];
            if (factor*sum > tol) break;
        }
        return d;
    }
};

// FP64 stores six aligned arrays in response-bin order. q is the signed
// quadrature weight times rho. A zero charge makes padding inert, and
// kappa = 1 keeps the denominator positive even for two padded points.
struct Points64 {
    std::unique_ptr<double[]> data;
    double *x, *y, *z, *omega, *kappa, *q;
    Points64(int n, int active) : data(new double[size_t(6)*n + 64/sizeof(double)]), x(align64(data.get())),
        y(x+n), z(y+n), omega(z+n), kappa(omega+n), q(kappa+n) {
        for (double *arr : {x, y, z, omega, q})
            std::fill_n(arr + active, n - active, 0.);
        std::fill_n(kappa + active, n - active, 1.);
    }
};

// FP32 streams one aligned chunk per W points to reduce address registers
// and keep partner loads adjacent. W = 8 on AVX2 and 16 on AVX-512.
// chunk(j) requires j divisible by W. at(f,i) handles individual points.
//
// Field f      0       1       2       3       4       5
// W values     x       y       z       omega   kappa   q
//
// Coordinates here are relative to the retained points' centroid.
struct Points32 {
    static constexpr int W = sizeof(Vecf) / sizeof(float);
    std::unique_ptr<float[]> data;
    float *base;
    Points32(int n, int active) : data(new float[size_t(6)*n + 64/sizeof(float)]),
        base(align64(data.get())) {
        const int b0 = (active / W) * W;
        for (int b = b0; b < n; b += W) {
            std::fill_n(base + 6*b, 6*W, 0.f);
            std::fill_n(base + 6*b + 4*W, W, 1.f);
        }
    }
    const float *chunk(int j) const { return base + 6*j; }
    float *chunk(int j) { return base + 6*j; }
    float &at(int f, int i) { return base[6*(i & ~(W-1)) + f*W + (i & (W-1))]; }
    float at(int f, int i) const { return base[6*(i & ~(W-1)) + f*W + (i & (W-1))]; }
};

// A full region spans 32 FP64 vectors. In single-thread water and dimer
// tests, 256-point tiles saved 2-3% on AVX-512. The larger tile with
// two-row accumulation slowed AVX2 by 11-12%, so AVX2 keeps 128 points.
constexpr int block = lanes == 8 ? 256 : 128;

// One block of consecutive points after the stable bin sort. Points in
// the same response range may belong to spatially separated fragments.
// Keep both a centroid and a bounding box for the two distance estimates.
struct Region {
    double center[3]{};
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    double hx = 0., hy = 0., x2 = 0., y2 = 0.;

    void add(const double *xyz, const PointScreeningData &r) {
        for (int a = 0; a < 3; ++a) {
            center[a] += xyz[a*panel_size];
            lo[a] = std::min(lo[a], xyz[a*panel_size]);
            hi[a] = std::max(hi[a], xyz[a*panel_size]);
        }
        const double c = r.length_sq;
        hx += r.source_strength*r.source_strength*c*c*c;
        hy += r.target_strength*r.target_strength*c;
        x2 += r.source_strength*r.source_strength;
        y2 += r.target_strength*r.target_strength;
    }

    // Squaring the bound in PairScreeningBins::add_point leaves three powers of spatial
    // damping at the source and one at the target. At fixed R the factor
    // [c/(c+R^2)]^p is concave in c^p, so Jensen's inequality lets one
    // weighted mean bound each sum. Convert moments to inverse lengths
    // squared here to avoid divisions inside every region pair.
    //
    //              Before finish             After finish
    // hx (source)  sum(x^2*c^3)              1 / cbrt(hx_before/x2)
    // hy (target)  sum(y^2*c)                1 / (hy_before/y2)
    // x2 and y2 are sums of squares. A zero moment leaves its field zero.
    void finish(int n) {
        for (double &v : center) v /= n;
        if (hx) hx = std::cbrt(x2/hx);
        if (hy) hy = y2/hy;
    }

    // For sources here and targets in b the squared scale is
    // x2*b.y2 / [(1+hx*R^2)^3 * (1+b.hy*R^2)]. Add the reverse direction
    // only for distinct regions. x2*y2 already covers the full diagonal.
    // Centroids model typical distances for FP32 rounding. Interpolation
    // can bias an entire group, so use the minimum box distance there.
    // Centroids alone missed close pairs in the 8 angstrom water dimer.
    template<bool rounding>
    double noise(const Region &b) const {
        if (this == &b) return x2*y2;
        double r2 = 0.;
        for (int a = 0; a < 3; ++a) {
            const double d = rounding ? center[a] - b.center[a]
                                      : std::max({0., lo[a]-b.hi[a], b.lo[a]-hi[a]});
            r2 += d*d;
        }
        const double u = 1.+hx*r2, v = 1.+b.hx*r2;
        const double du = u*u*u*(1.+b.hy*r2), dv = v*v*v*(1.+hy*r2);
        return (x2*b.y2*dv + y2*b.x2*du)/(du*dv);
    }
};

// Choose two score cutoffs from the estimated cumulative matrix error.
// Below fp32_cutoff, FP32 rounding fits the RMS target. Below grouping_cutoff,
// eligible FP32 tiles can also replace each four points by one representative.
// Rounding uses centroid distances and FP32 unit roundoff. Grouping can
// bias all four points, so it uses box distances and the full response scale.
//
// Include all region pairs, even those eligible for omission. Recomputing
// noise() in eval_vv10_pairs() avoids storing a quadratic table.
// Each histogram sums the actual scores returned by noise(), indexed by
// floor(log2(score)) + 200 with exponents clamped to [-200,55].
static void estimate_pair_thresholds(const vector<Region> &regions,
                                     double rounding_unit, double rounding_tol,
                                     double grouping_unit, double grouping_tol,
                                     double &fp32_cutoff, double &grouping_cutoff) {
    double rounding_hist[256]{}, grouping_hist[256]{};
    for (size_t i = 0; i < regions.size(); ++i) {
        const Region &ri = regions[i];
        for (size_t j = 0; j < i; ++j) {
            const Region &rj = regions[j];
            const double rounding_score = ri.noise<true>(rj);
            const double grouping_score = ri.noise<false>(rj);
            rounding_hist[std::min(255, 200 + fast_ilogb(std::max(0x1p-200, rounding_score)))] += rounding_score;
            grouping_hist[std::min(255, 200 + fast_ilogb(std::max(0x1p-200, grouping_score)))] += grouping_score;
        }
        const double diagonal_score = ri.x2 * ri.y2;
        const int diagonal_bin = std::min(255, 200 + fast_ilogb(std::max(0x1p-200, diagonal_score)));
        rounding_hist[diagonal_bin] += diagonal_score;
        grouping_hist[diagonal_bin] += diagonal_score;
    }
    // Model errors from rounding either endpoint as coherent over panel_size = 64
    // partners and independent between such groups. The estimated variance
    // is 2*panel_size*unit^2*sum(scores). Use the same model with a full response
    // scale for interpolation. The first bin that exceeds the allowance
    // sets a strict upper cutoff at its lower edge. If all fit, return
    // infinity. The eligibility rules in eval_vv10_pairs() still apply.
    auto scan = [](const double *hist, double unit, double tol) -> double {
        double bound = 0.;
        const double lim = (tol*tol) / (2*panel_size*unit*unit);
        for (int k = 0; k < 256; ++k) {
            bound += hist[k];
            if (bound > lim) return std::ldexp(1., k-200);
        }
        return INFINITY;
    };
    fp32_cutoff = scan(rounding_hist, rounding_unit, rounding_tol);
    grouping_cutoff = scan(grouping_hist, grouping_unit, grouping_tol);
}

#ifdef __AVX512F__
// Force EVEX memory broadcasts of the four row scalars kept in row_s.
// With four simultaneous FP32 rows, separate broadcast temporaries made
// GCC spill vector accumulators and reload the shared partner vectors.
static inline Vecf sub_bcast(Vecf v, const float *s) {
    Vecf out;
    asm("vsubps %1%{1to16%}, %2, %0" : "=v"(out) : "m"(*s), "v"(v));
    return out;
}
static inline Vecf mul_bcast(Vecf v, const float *s) {
    Vecf out;
    asm("vmulps %1%{1to16%}, %2, %0" : "=v"(out) : "m"(*s), "v"(v));
    return out;
}
static inline Vecf fma_bcast(Vecf r2, const float *o, Vecf k) {
    asm("vfmadd132ps %1%{1to16%}, %2, %0" : "+v"(r2) : "m"(*o), "v"(k));
    return r2;
}
#endif

// Reverse contributions to the vector of j points. With reg_rev, several
// i rows update these registers before a single store to the worker sums.
struct Reverse {
    Vec g, w;
};

// At separation R let a = kappa_i + omega_i*R^2 for target i and b be
// the corresponding value for source j. Define s = a+b, t = 1/(a*b*s)
// and lambda = 1/a + 1/s. Before applying the VV10 factor -3/2, write
//   F = sum(q_j*t), U = sum(q_j*t*lambda), W = sum(q_j*t*lambda*R^2).
// Both energy and potential need only G = 6*F - kappa_i*U - omega_i*W
// and W, saving a third accumulator per point.
//
// The coefficient of q_j in G_i is t*(6-a*lambda) = t*(4+b/s).
// Swapping a and b gives the other endpoint. The two coefficients sum
// to 9*t, hence sum(q_i*G_i) = (9/2)*sum(q_i*F_i) on a symmetric grid.
// Accumulating q_i*G_i and q_i*W_i lets both directions share one divide
// for q_i*q_j*t^2. The FP32 loops in eval_pair_tile() use the same identities.
template<bool symmetric, bool reg_rev>
static inline void accumulate_pair_fp64(const Points64 &p, int i, int j, Vec &gi, Vec &wi,
                                        Reverse &reverse, double *__restrict g, double *__restrict w) {
    const Vec dx = p.x[i] - simd::load(&p.x[j]);
    const Vec dy = p.y[i] - simd::load(&p.y[j]);
    const Vec dz = p.z[i] - simd::load(&p.z[j]);
    const Vec r2 = dx*dx + dy*dy + dz*dz;
    const Vec a = p.omega[i]*r2 + p.kappa[i];
    const Vec b = simd::load(&p.omega[j])*r2 + simd::load(&p.kappa[j]);
    const Vec s = a + b;
    const Vec ab = a*b;
    const Vec denominator = ab*s;
    // ab*(4*s+b) gives the G factor and b*(a+s) = s*b+ab gives the
    // W factor after extracting t^2. Both reuse ab from the denominator.
    const Vec weight = (p.q[i]*simd::load(&p.q[j]))/(denominator*denominator);
    const Vec tg = weight*ab;
    const Vec tw = weight*r2;
    gi += tg*(4.0*s + b);
    wi += tw*(s*b + ab);
    if constexpr (symmetric) {
        const Vec dj = tg*(4.0*s + a);
        const Vec tj = tw*(s*a + ab);
        if constexpr (reg_rev) {
            reverse.g += dj;
            reverse.w += tj;
        } else {
            simd::store(g, simd::load(g) + dj);
            simd::store(w, simd::load(w) + tj);
        }
    }
}

// Merge adjacent direct FP32 partner blocks to amortize horizontal sums
// and widening. Four blocks cap a row at 1024 points on AVX-512 and 512
// on AVX2. Longer runs accumulate more rounding error before widening.
constexpr int max_merge = 4;

// Nonoverlapping ranges use symmetric=true to update both endpoints in
// one visit. A diagonal square visits both orientations, so it writes i
// only. Sharing j loads and reverse stores over several rows pays off on
// AVX-512. Two FP32 rows spilled registers on AVX2 and cost about 6% on
// the single-thread WB97M-V water, dimer, pentamer and penicillin V set.
//
// symmetric   precision   rows per sweep (AVX2 / AVX-512)   j updates
// false       either                1 / 1                   none
// true        FP64                  1 / 2                   direct to g,w
// true        FP32                  1 / 4                   scratch, then widen
template<bool symmetric>
static void eval_pair_tile(const Points64 &p, int i0, int i1, int j0, int j1,
                           double *__restrict g, double *__restrict w) {
    double *gj = g+j0, *wj = w+j0;
    constexpr int rows = (symmetric && lanes == 8) ? 2 : 1;
    constexpr bool multi = rows > 1;
    for (int i = i0; i < i1; i += rows) {
        Vec gi[rows]{}, wi[rows]{};
        for (int j = 0; j < j1-j0; j += lanes) {
            Reverse r;
            if constexpr (multi)
                r = {simd::load(gj+j), simd::load(wj+j)};
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m)
                accumulate_pair_fp64<symmetric, multi>(p, i+m, j0+j, gi[m], wi[m], r, gj+j, wj+j);
            if constexpr (multi) {
                simd::store(gj+j, r.g);
                simd::store(wj+j, r.w);
            }
        }
        for (int m = 0; m < rows; ++m) {
            g[i+m] += simd::hsum(gi[m]);
            w[i+m] += simd::hsum(wi[m]);
        }
    }
}

template<bool symmetric>
static void eval_pair_tile(const Points32 &p, int i0, int i1, int j0, int j1,
                           double *__restrict g, double *__restrict w) {
    constexpr int width = Points32::W;
    // Each partner vector has adjacent G and W vectors in scratch.
    // Widen the reverse sums once per tile to limit FP64 traffic.
    alignas(64) float scratch[symmetric ? 2*max_merge*block : 1];
    if constexpr (symmetric)
        std::fill_n(scratch, 2*(j1-j0), 0.f);
#ifdef __AVX512F__
    if constexpr (symmetric) {
        // Keep x and kappa for all four rows in registers. The other
        // four fields per row fit together in one 64-byte cache line.
        // Four independent divides share the same six j vectors.
        for (int i = i0; i < i1; i += 4) {
            const float *ci = p.chunk(i & ~(width-1)) + (i & (width-1));
            alignas(64) float row_s[16];
            Vecf rx[4], rk[4], gi[4]{}, wi[4]{};
            for (int m = 0; m < 4; ++m) {
                rx[m] = _mm512_set1_ps(ci[0*width + m]);
                rk[m] = _mm512_set1_ps(ci[4*width + m]);
                row_s[4*m + 0] = ci[1*width + m];
                row_s[4*m + 1] = ci[2*width + m];
                row_s[4*m + 2] = ci[3*width + m];
                row_s[4*m + 3] = ci[5*width + m];
            }
            for (int j = 0; j < j1-j0; j += width) {
                const float *cj = p.chunk(j0 + j);
                float *cs = scratch + 2*j;
                const Vecf xj = _mm512_load_ps(cj + 0*width);
                const Vecf yj = _mm512_load_ps(cj + 1*width);
                const Vecf zj = _mm512_load_ps(cj + 2*width);
                const Vecf oj = _mm512_load_ps(cj + 3*width);
                const Vecf kj = _mm512_load_ps(cj + 4*width);
                const Vecf qj = _mm512_load_ps(cj + 5*width);
                Vecf rg = _mm512_load_ps(cs), rw = _mm512_load_ps(cs + width);
#pragma GCC unroll 4
                for (int m = 0; m < 4; ++m) {
                    const float *rs = row_s + 4*m;
                    const Vecf dx = rx[m] - xj;
                    const Vecf dy = sub_bcast(yj, rs + 0);
                    const Vecf dz = sub_bcast(zj, rs + 1);
                    const Vecf r2 = dx*dx + dy*dy + dz*dz;
                    const Vecf a = fma_bcast(r2, rs + 2, rk[m]);
                    const Vecf b = oj*r2 + kj;
                    const Vecf s = a + b;
                    const Vecf ab = a*b;
                    const Vecf den = ab*s;
                    const Vecf weight = mul_bcast(qj, rs + 3)/(den*den);
                    const Vecf tg = weight*ab;
                    const Vecf tw = weight*r2;
                    gi[m] += tg*(4.f*s + b);
                    wi[m] += tw*(s*b + ab);
                    rg += tg*(4.f*s + a);
                    rw += tw*(s*a + ab);
                }
                _mm512_store_ps(cs, rg);
                _mm512_store_ps(cs + width, rw);
            }
            for (int m = 0; m < 4; ++m) {
                g[i+m] += simd::hsum(gi[m]);
                w[i+m] += simd::hsum(wi[m]);
            }
        }
        for (int j = 0; j < j1-j0; j += width) {
            simd::store_wide<true>(g+j0+j, _mm512_load_ps(scratch + 2*j));
            simd::store_wide<true>(w+j0+j, _mm512_load_ps(scratch + 2*j + width));
        }
        return;
    }
#endif
    for (int i = i0; i < i1; ++i) {
        const float *ci = p.chunk(i & ~(width-1)) + (i & (width-1));
        const Vecf xi = simd::splat(ci[0*width]);
        const Vecf yi = simd::splat(ci[1*width]);
        const Vecf zi = simd::splat(ci[2*width]);
        const Vecf oi = simd::splat(ci[3*width]);
        const Vecf ki = simd::splat(ci[4*width]);
        const Vecf qi = simd::splat(ci[5*width]);
        Vecf gi{}, wi{};
        for (int j = 0; j < j1-j0; j += width) {
            const float *cj = p.chunk(j0 + j);
            const Vecf dx = xi - simd::load(cj + 0*width);
            const Vecf dy = yi - simd::load(cj + 1*width);
            const Vecf dz = zi - simd::load(cj + 2*width);
            const Vecf r2 = dx*dx + dy*dy + dz*dz;
            const Vecf a = oi*r2 + ki;
            const Vecf b = simd::load(cj + 3*width)*r2 + simd::load(cj + 4*width);
            const Vecf s = a + b;
            const Vecf ab = a*b;
            const Vecf den = ab*s;
            const Vecf weight = (qi*simd::load(cj + 5*width))/(den*den);
            const Vecf tg = weight*ab;
            const Vecf tw = weight*r2;
            gi += tg*(4.f*s + b);
            wi += tw*(s*b + ab);
            if constexpr (symmetric) {
                float *cs = scratch + 2*j;
                simd::store(cs, simd::load(cs) + tg*(4.f*s + a));
                simd::store(cs + width, simd::load(cs + width) + tw*(s*a + ab));
            }
        }
        g[i] += simd::hsum(gi);
        w[i] += simd::hsum(wi);
    }
    if constexpr (symmetric) {
        for (int j = 0; j < j1-j0; j += width) {
            simd::store_wide<true>(g+j0+j, simd::load(scratch + 2*j));
            simd::store_wide<true>(w+j0+j, simd::load(scratch + 2*j + width));
        }
    }
}

// A 32-point strip is a multiple of every SIMD width. Only its small
// diagonal square needs both traversal directions, with one self term
// per point. A full 256-point tile takes (256^2 + 256*32)/2 = 36864
// pair evaluations instead of 65536, without masked vector tails.
template<class Points>
static void eval_diagonal_tile(const Points &p, int i0, int i1,
                               double *__restrict g, double *__restrict w) {
    constexpr int sub = 32;
    for (int r = i0; r < i1; r += sub) {
        const int rend = std::min(i1, r + sub);
        if (r > i0)
            eval_pair_tile<true>(p, r, rend, i0, r, g, w);
        eval_pair_tile<false>(p, r, rend, r, rend, g, w);
    }
}

// Four points per representative replace 16 weak pair evaluations by one.
// Larger groups risk more variation in the kernel. Preserving Hilbert
// order within each bin favors spatial locality without a distance test.
// Average positions, omega and kappa with |q| so signed weights cannot
// move the centroid outside the group. Sum q with its sign to preserve
// cancellation. An all-zero group keeps its inert padding values.
constexpr int group = 4;
static void compress(const Points32 &fp, Points32 &coarse, int n) {
    for (int j = 0; j < n/group; ++j) {
        double mass = 0., q = 0., x = 0., y = 0., z = 0., k = 0., o = 0.;
        for (int l = 0; l < group; ++l) {
            const int i = j*group+l;
            const float qi = fp.at(5, i);
            const double w = std::abs(qi);
            mass += w;
            q += qi;
            x += w*fp.at(0, i);
            y += w*fp.at(1, i);
            z += w*fp.at(2, i);
            o += w*fp.at(3, i);
            k += w*fp.at(4, i);
        }
        if (mass == 0.) continue;
        const double inv_m = 1. / mass;
        coarse.at(0, j) = x*inv_m;
        coarse.at(1, j) = y*inv_m;
        coarse.at(2, j) = z*inv_m;
        coarse.at(3, j) = o*inv_m;
        coarse.at(4, j) = k*inv_m;
        coarse.at(5, j) = q;
    }
}

// n includes padding. Each i block owns a row of the lower triangle,
// but its reverse updates can reach any earlier j block. Private FP64
// sums avoid atomics. Worker zero receives the reduction after the loop.
//
// Arrays   Length each   Contents
// g, w     n             q*G and q*W from direct tiles
// cg, cw   n/group       same fields for the representatives
//
// This costs 2*(1 + 1/group) doubles = 20 bytes per padded point per worker.
static void eval_vv10_pairs(const Points64 &p, int n, const Points32 &fp,
                            const Points32 &coarse, double grouping_cutoff,
                            const uint8_t *bin, int limit, const Region *regions, double fp32_cutoff, double *sums) {
    const size_t stride = size_t(2)*(n+n/group);
#pragma omp parallel
    {
        double *g = sums + stride * omp_get_thread_num();
        double *w = g + n;
        double *cg = w+n, *cw = cg+n/group;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i += block) {
            const int end = std::min(n, i + block);
            // The first bin in each sorted block is its strongest. Once
            // the bin sum reaches limit, all later partners can be skipped.
            // Apply the first matching rule, including j == i below.
            // R = noise<true> uses centroids, I = noise<false> uses boxes.
            //
            // Condition                                      Evaluation
            // bin[i] + bin[j] >= limit                       skip
            // R >= fp32_cutoff                               direct FP64
            // j < i and i+block <= n and I < grouping_cutoff  grouped FP32
            // otherwise (including tails and diagonal)       direct FP32
            const Region &r = regions[i/block];
            for (int j = 0; j < i && bin[i]+bin[j] < limit; j += block) {
                const Region &other = regions[j/block];
                if (r.noise<true>(other) >= fp32_cutoff) {
                    eval_pair_tile<true>(p, i, end, j, j + block, g, w);
                } else if (r.noise<false>(other) < grouping_cutoff && i+block <= n) {
                    eval_pair_tile<true>(coarse, i/group, end/group, j/group, (j+block)/group,
                                         cg, cw);
                } else {
                    const int start = j;
                    // Only merge through retained neighbors with R < fp32_cutoff
                    // and I >= grouping_cutoff, even when i is a partial block.
                    for (int m = 1; m < max_merge && j+block < i && bin[i]+bin[j+block] < limit; ++m) {
                        const Region &next = regions[j/block+1];
                        if (r.noise<true>(next) >= fp32_cutoff || r.noise<false>(next) < grouping_cutoff)
                            break;
                        j += block;
                    }
                    eval_pair_tile<true>(fp, i, end, start, j + block, g, w);
                }
            }
            if (2*bin[i] < limit) {
                if (r.noise<true>(r) < fp32_cutoff)
                    eval_diagonal_tile(fp, i, end, g, w);
                else
                    eval_diagonal_tile(p, i, end, g, w);
            }
        }
#pragma omp for
        for (size_t i = 0; i < stride; ++i)
            for (int t = 1; t < omp_get_num_threads(); ++t)
                sums[i] += sums[t*stride + i];
    }
    if (grouping_cutoff == 0.) return;
    // Each coarse sum includes the representative charge cq. Assign its
    // constant G and W to every member by replacing cq with the original
    // q_i. Zero net charge (including padding) gives no coarse update.
    for (int i = 0; i < n; ++i) {
        const int j = i/group;
        const float cq = coarse.at(5, j);
        if (cq == 0.f) continue;
        const double ratio = p.q[i]/cq;
        sums[i] += ratio*sums[2*n+j];
        sums[n+i] += ratio*sums[2*n+n/group+j];
    }
}

// size counts unpadded points in Hilbert order. Use weights[g] directly.
// Field f of point g in a panel buffer is at (g/panel_size*fields + f)*panel_size + g%panel_size.
//
// Buffer    Fields per panel    Meaning
// coords    3                   x, y, z in bohr
// rho       vv10_fields         density, gradient and AO bounds from vv10_panel
// wv        4                   weighted derivatives for rho and grad rho
//
// Each params row holds (b, c, scale) from PySCF's nlc_coeff. All terms
// contribute to wv and totals[2] (energy in hartree). Count electrons
// once in totals[0], including points below PySCF's 1e-8 density cutoff.
// Those points and unused lanes keep zero derivatives for matrix screening.
void eval_vv10(int size, const double *coords, const double *weights, int n_nlc_terms,
          const double *params, const double *rho, double *wv, double *totals,
          bool group_points) {
    const size_t count = size_t((size+panel_size-1)/panel_size)*4*panel_size;
    std::fill_n(wv, count, 0.);
    vector<int> index;
    index.reserve(size);
    for (int g = 0; g < size; ++g) {
        const double r = rho[(g/panel_size)*vv10_fields*panel_size + g%panel_size];
        totals[0] += weights[g]*r;
        if (r >= 1e-8) index.push_back(g);
    }
    const int n = index.size();
    // Pad enough for whole SIMD vectors even after grouping four points.
    // Both block sizes are multiples of pad_unit, so padding never starts
    // a new region. Only real points need bin, order and point_data entries.
    constexpr int pad_unit = group * Points32::W;
    const int padded = (n + pad_unit - 1) / pad_unit * pad_unit;
    Points64 p(padded, n);
    Points32 fp(padded, n);
    std::unique_ptr<PointScreeningData[]> point_data(new PointScreeningData[n]);
    std::unique_ptr<int[]> order(new int[n]);
    std::unique_ptr<uint8_t[]> bin(new uint8_t[n]);
    for (int k = 0; k < n_nlc_terms; ++k) {
        Points32 coarse(padded/group, 0);
        const double b = params[3*k], c = params[3*k+1], scale = params[3*k+2];
        // VV10 uses kappa = K*rho^(1/6) and
        // omega^2 = c*(sigma/rho^2)^2 + 4*pi*rho/3 in atomic units.
        // beta adds the uniform-density correction at each retained point.
        const double beta = std::pow(3/(b*b), .75)/32;
        const double K = 1.5*pi*b*std::pow(9*pi, -1./6);
        const double inv_K15 = 1. / (K * std::sqrt(K));
        PairScreeningBins pair_bins;
        vector<Region> regions((n+block-1)/block);
        const int n_chunks = ((size + panel_size - 1) / panel_size + 3) / 4;
        vector<double> chunk_y2(std::max(1, n_chunks), 0.);
        double total_y2 = 0.;
        for (int i = 0; i < n; ++i) {
            const int g = index[i];
            const double *d = rho + (g/panel_size)*vv10_fields*panel_size + g%panel_size;
            pair_bins.add_point(weights[g], K, inv_K15, c, d, point_data[i]);
            const double y2 = point_data[i].target_strength * point_data[i].target_strength;
            total_y2 += y2;
            chunk_y2[(g / panel_size) / 4] += y2;
        }
        // Stable counting sort preserves spatial order within each bin.
        // index maps compact points to the grid. Convert counts to write
        // cursors, then save order[sorted point] = original grid index
        // for scattering derivatives back to the AO panels.
        int pos = 0;
        for (int &count : pair_bins.count) {
            const int next = pos + count;
            count = pos;
            pos = next;
        }
        double x0 = 0., y0 = 0., z0 = 0.;
        for (int i = 0; i < n; ++i) {
            const int g = index[i];
            const auto &v = point_data[i];
            const int j = pair_bins.count[v.bin]++;
            const double *xyz = coords + (g/panel_size)*3*panel_size + g%panel_size;
            regions[j/block].add(xyz, v);
            order[j] = g;
            bin[j] = v.bin;
            const double x = xyz[0], y = xyz[panel_size], z = xyz[2*panel_size];
            x0 += x;
            y0 += y;
            z0 += z;
            p.x[j] = x;
            p.y[j] = y;
            p.z[j] = z;
            p.q[j] = rho[(g/panel_size)*vv10_fields*panel_size + g%panel_size]*weights[g];
            p.omega[j] = v.omega;
            p.kappa[j] = v.kappa;
        }
        for (int i = 0; i < n; i += block)
            regions[i/block].finish(std::min(block, n-i));
        const double inv_n = 1. / std::max(1, n);
        x0 *= inv_n;
        y0 *= inv_n;
        z0 *= inv_n;
        // Remove the common offset in FP64 before rounding coordinates.
        // This limits cancellation for close points far from the origin.
        // The remaining FP32 error still depends on the molecular extent.
        for (int b_idx = 0; b_idx < padded; b_idx += Points32::W) {
            float *cf = fp.chunk(b_idx);
            const int stop = std::min(n - b_idx, Points32::W);
            for (int l = 0; l < stop; ++l) {
                cf[0*Points32::W + l] = p.x[b_idx + l] - x0;
                cf[1*Points32::W + l] = p.y[b_idx + l] - y0;
                cf[2*Points32::W + l] = p.z[b_idx + l] - z0;
                cf[3*Points32::W + l] = p.omega[b_idx + l];
                cf[4*Points32::W + l] = p.kappa[b_idx + l];
                cf[5*Points32::W + l] = p.q[b_idx + l];
            }
        }
        vector<double> buffer(size_t(2)*(padded+padded/group)*omp_get_max_threads() + 8);
        double *sums = align64(buffer.data());
        // Use one quarter of the 1e-10 absolute matrix-element test target
        // as a working tolerance for each decision. The 1/2 comes from
        // y_i*x_j/2. Multiplying by n_nlc_terms gives each scaled functional an
        // equal share of tol. Only omission uses an absolute sum bound.
        // The final matrix and energy errors depend on the system. For
        // 47 waters (WB97M-V, cc-pVDZ, grid level 0, AVX-512) the largest
        // matrix difference from the FP64 all-pairs build was 9.28e-11.
        const double factor = .5*std::abs(scale)*n_nlc_terms;
        constexpr double tol = 2.5e-11;
        const int limit = PairScreeningBins::cutoff(pair_bins.source, pair_bins.target, factor, tol);
        // An AO pair typically samples a local part of the grid. Estimate
        // its fraction of total y^2 by the largest four-panel Hilbert
        // chunk (256 original points, before sorting). Its reciprocal loc
        // scales the FP32 variance allowance, hence sqrt(loc) for the RMS
        // target. Diffuse AOs may span more than one such neighborhood.
        //
        // Rounding uses FP32 unit roundoff 2^-24. Grouping can introduce
        // coherent bias, so charge the full response scale without loc.
        // Charging just a tenth exceeded 1e-10 in the SCAN-rVV10 potential
        // on a level-3 water dimer.
        const double rounding_unit = factor*0x1p-24;
        const double max_cy2 = *std::max_element(chunk_y2.begin(), chunk_y2.end());
        const double loc = max_cy2 > 0. ? std::max(1., total_y2 / max_cy2) : 1.;
        double fp32_cutoff = 0., grouping_cutoff = 0.;
        estimate_pair_thresholds(regions, rounding_unit, tol * std::sqrt(loc),
                                 factor, tol, fp32_cutoff, grouping_cutoff);
        // Scores are nonnegative. A zero cutoff keeps all retained pairs direct.
        if (group_points)
            compress(fp, coarse, padded);
        else
            grouping_cutoff = 0.;
        eval_vv10_pairs(p, padded, fp, coarse, grouping_cutoff, bin.get(), limit,
                        regions.data(), fp32_cutoff, sums);
        for (int i = 0; i < n; ++i) {
            const int g = order[i], off = (g/panel_size)*4*panel_size + g%panel_size;
            const double *d = rho + (g/panel_size)*vv10_fields*panel_size + g%panel_size;
            const double r = d[0], om = p.omega[i];
            const double sigma = d[panel_size]*d[panel_size] + d[2*panel_size]*d[2*panel_size] + d[3*panel_size]*d[3*panel_size];
            // Here dr and ds differentiate omega itself, unlike the log
            // derivatives in PairScreeningBins::add_point. Both include a factor rho.
            // Cancel sigma analytically to handle grad rho = 0.
            const double inv_rom = 1. / (r * om);
            const double inv_r = om * inv_rom;
            const double inv_om = r * inv_rom;
            const double ds = c*sigma*(inv_r*inv_r)*inv_rom;
            const double dr = .5*pi43*r*inv_om - 2*ds*sigma*inv_r;
            // response = q_i*G_i and w = q_i*W_i. The symmetry identity
            // in accumulate_pair_fp64() gives -3/4 sum(q*F) = -sum(q*G)/6 for the
            // integrated energy. For the scalar derivative, substitute
            // kappa*U = 6*F - G - omega*W into -1.5*F + 1.5*(kappa*U/6
            // + W*dr). Dividing by rho leaves the grid weight already in q.
            // The gradient term uses d(sigma)/d(grad rho) = 2*grad rho.
            const double response = sums[i], w = sums[padded+i];
            totals[2] += scale*(p.q[i]*beta - response/6);
            const double wt = scale*inv_r;
            wv[off] += wt*(p.q[i]*beta - .25*response + 1.5*w*(dr - om/6));
            for (int a = 1; a <= 3; ++a)
                wv[off+a*panel_size] += wt*3*w*ds*d[a*panel_size];
        }
    }
}
} // namespace DFT_SIMD
